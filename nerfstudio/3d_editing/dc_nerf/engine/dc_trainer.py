import dataclasses
import json
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal, Type

import torch
from nerfstudio.engine.callbacks import (TrainingCallback,
                                         TrainingCallbackAttributes,
                                         TrainingCallbackLocation)
from nerfstudio.engine.trainer import Trainer, TrainerConfig
from nerfstudio.utils import profiler, writer
from nerfstudio.viewer.viewer import Viewer as ViewerState
from nerfstudio.viewer_legacy.server.viewer_state import ViewerLegacyState


@dataclass
class DCTrainerConfig(TrainerConfig):
    _target: Type = field(default_factory=lambda: DCTrainer)


class DCTrainer(Trainer):
    def __init__(self, config: TrainerConfig, local_rank: int = 0, world_size: int = 1):
        super().__init__(config, local_rank, world_size)
        self.base_dir: Path = config.get_base_dir()

    def _write_wandb_run_metadata(self) -> None:
        """Persist the active WandB run info beside the experiment config.

        This gives post-processing scripts a stable, per-run pointer they can
        use to resume the exact training run and append evaluation metrics.
        """
        if not self.config.is_wandb_enabled() or self.local_rank != 0:
            return

        try:
            import wandb
        except Exception:
            return

        if wandb.run is None:
            return

        metadata = {
            "run_id": wandb.run.id,
            "run_name": wandb.run.name,
            "project": wandb.run.project,
            "entity": wandb.run.entity,
            "url": wandb.run.url,
        }
        (self.base_dir / "wandb_run.json").write_text(json.dumps(metadata, indent=2))

    def _start_edit_timer(self, step: int) -> None:
        if getattr(self, "_edit_start", None) is None:
            self._edit_start = time.perf_counter()

    def _write_edit_time(self, step: int) -> None:
        """Save the wall-clock time of the editing loop (edit_time.json).

        From the first iteration to the end of the last one, with logging and
        checkpoint saving, without model loading and image export.
        """
        torch.cuda.synchronize()
        seconds = time.perf_counter() - self._edit_start
        iterations = self.config.max_num_iterations
        report = {"seconds": round(seconds, 1), "iterations": iterations,
                  "seconds_per_iteration": round(seconds / iterations, 4)}
        (self.base_dir / "edit_time.json").write_text(json.dumps(report, indent=2))
        print(f"[edit time] {json.dumps(report)}")

    def _write_gpu_memory_report(self, step: int) -> None:
        """Print and save the peak memory of every visible GPU (gpu_memory.json).

        Nerfstudio's own "GPU Memory" entry covers the current device only, so it
        misses the diffusion model when dc_device is another GPU.
        """
        report = {}
        for index in range(torch.cuda.device_count()):
            report[f"cuda:{index}"] = {
                "name": torch.cuda.get_device_name(index),
                "peak_allocated_gb": round(torch.cuda.max_memory_allocated(index) / 1024**3, 2),
                "peak_reserved_gb": round(torch.cuda.max_memory_reserved(index) / 1024**3, 2),
                "total_gb": round(torch.cuda.get_device_properties(index).total_memory / 1024**3, 2),
            }
        (self.base_dir / "gpu_memory.json").write_text(json.dumps(report, indent=2))
        print(f"[gpu memory] {json.dumps(report)}")

    def setup(self, test_mode: Literal["test", "val", "inference"] = "val"):
        self.pipeline = self.config.pipeline.setup(
            device=self.device,
            test_mode=test_mode,
            world_size=self.world_size,
            local_rank=self.local_rank,
            grad_scaler=self.grad_scaler,
            base_dir=self.base_dir,
            wandb_enabled=self.config.is_wandb_enabled(),
        )
        self.optimizers = self.setup_optimizers()

        # set up viewer if enabled
        viewer_log_path = self.base_dir / self.config.viewer.relative_log_filename
        self.viewer_state, banner_messages = None, None

        if self.config.is_viewer_legacy_enabled() and self.local_rank == 0:
            datapath = self.config.data
            if datapath is None:
                datapath = self.base_dir
            self.viewer_state = ViewerLegacyState(
                self.config.viewer,
                log_filename=viewer_log_path,
                datapath=datapath,
                pipeline=self.pipeline,
                trainer=self,
                train_lock=self.train_lock,
            )
            banner_messages = [f"Legacy viewer at: {self.viewer_state.viewer_url}"]
        if self.config.is_viewer_enabled() and self.local_rank == 0:
            datapath = self.config.data
            if datapath is None:
                datapath = self.base_dir
            self.viewer_state = ViewerState(
                self.config.viewer,
                log_filename=viewer_log_path,
                datapath=datapath,
                pipeline=self.pipeline,
                trainer=self,
                train_lock=self.train_lock,
                share=self.config.viewer.make_share_url,
            )
            banner_messages = self.viewer_state.viewer_info
        self._check_viewer_warnings()

        self._load_checkpoint()

        self.callbacks = self.pipeline.get_training_callbacks(
            TrainingCallbackAttributes(
                optimizers=self.optimizers, grad_scaler=self.grad_scaler, pipeline=self.pipeline, trainer=self
            )
        )
        self.callbacks.append(
            TrainingCallback(
                where_to_run=[TrainingCallbackLocation.BEFORE_TRAIN_ITERATION],
                func=self._start_edit_timer,
            )
        )
        self.callbacks.append(
            TrainingCallback(
                where_to_run=[TrainingCallbackLocation.AFTER_TRAIN],
                func=self._write_edit_time,
            )
        )
        # Before the image export below, so the peaks are those of the editing itself.
        self.callbacks.append(
            TrainingCallback(
                where_to_run=[TrainingCallbackLocation.AFTER_TRAIN],
                func=self._write_gpu_memory_report,
            )
        )
        # save images after training.
        self.callbacks.append(
            TrainingCallback(
                where_to_run=[TrainingCallbackLocation.AFTER_TRAIN],
                func=self.pipeline.get_average_eval_image_metrics,
                kwargs={"output_path": self.base_dir / "eval_outputs"},
            )
        )

        # set up writers/profilers if enabled
        writer_log_path = self.base_dir / self.config.logging.relative_log_dir
        writer.setup_event_writer(
            self.config.is_wandb_enabled(),
            self.config.is_tensorboard_enabled(),
            self.config.is_comet_enabled(),
            log_dir=writer_log_path,
            experiment_name=self.config.experiment_name,
            project_name=self.config.project_name,
        )
        self._write_wandb_run_metadata()
        writer.setup_local_writer(
            self.config.logging, max_iter=self.config.max_num_iterations, banner_messages=banner_messages
        )
        writer.put_config(name="config", config_dict=dataclasses.asdict(self.config), step=0)
        profiler.setup_profiler(self.config.logging, writer_log_path)
