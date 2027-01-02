#!/usr/bin/env python3
"""Run the experiments of the IEEE Access revision on a shared multi-GPU server.

    python scripts/revision_queue.py plan                      # list every run
    python scripts/revision_queue.py run --gpus 1,2,3,4        # start or resume
    python scripts/revision_queue.py run --gpus 1,2 --groups psi,mask --repeats 3
    python scripts/revision_queue.py status                    # progress, key metrics
    touch outputs/_queue/STOP                                  # launch nothing more

Every run goes through scripts/edit.sh with the final configuration and only the
overrides listed in VARIANTS. The queue

  - starts a run only on a GPU with enough free memory that nobody is using,
  - tries again later when a run is out of memory,
  - keeps what is finished: relaunching it continues where it stopped,
  - leaves the active runs alone when it is itself interrupted (Ctrl+C); the next
    launch finds them again.

Do not edit nerfstudio/ or scripts/ while it is active: new runs would use the
edited code. Standard library only.
"""

import argparse
import fcntl
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

REPO = Path(__file__).resolve().parent.parent
OUTPUTS = REPO / "outputs"
QUEUE_DIR = OUTPUTS / "_queue"
STATE_FILE = QUEUE_DIR / "state.json"
STOP_FILE = QUEUE_DIR / "STOP"

ITERATIONS = 3000
SEED = 42  # the seed of every run outside the "seeds" group
NEW_SEEDS = (43, 44)
MAX_ERRORS = 2  # attempts of one run that end in an error other than out of memory
MAX_OOM = 10
OOM_PAUSE_MINUTES = 15  # a GPU is left alone this long after an out-of-memory error
LAUNCH_GAP_MINUTES = 10  # between two of our launches on one GPU
MIN_DISK_GB = 20

# name: (scene, source prompt, instruction, reconstruction, image downscale), as
# recorded in the config.yml of the existing runs. The downscale must be that of
# the reconstruction.
EDITS = {
    "cake": ("cake", "a red velvet cake", "Make it chocolate cake",
             "outputs/cake/nerfacto/2026-09-18_010448/nerfstudio_models/", 4),
    "fangzhou": ("fangzhou", "a photo of a face", "Put a knight's helmet on him",
                 "outputs/fangzhou/nerfacto/2026-05-29_233209/nerfstudio_models/", 1),
    "clown": ("person", "a photo of a person", "Turn him into a clown",
              "outputs/person/nerfacto/2026-04-24_051553/nerfstudio_models/", 1),
    "st": ("person", "a photo of a person", "Turn him into a Storm Trooper",
           "outputs/person/nerfacto/2026-04-24_051553/nerfstudio_models/", 1),
    "elf": ("face", "a photo of a face", "Turn him into the Tolkien Elf",
            "outputs/face/nerfacto/2026-04-24_051505/nerfstudio_models/", 2),
    "skull": ("face", "a photo of a face", "Turn his face into a skull",
              "outputs/face/nerfacto/2026-04-24_051505/nerfstudio_models/", 2),
    "yuseungBatman": ("yuseung", "a photo of a man", "Turn him into a Batman",
                      "outputs/yuseung/nerfacto/2026-05-29_232646/nerfstudio_models/", 1),
    "yuseungJoker": ("yuseung", "a photo of a man", "Turn him into a Joker",
                     "outputs/yuseung/nerfacto/2026-05-29_232646/nerfstudio_models/", 1),
    # The existing runs have this curly apostrophe, which changes the tokens.
    "yuseungSM": ("yuseung", "a photo of a man", "Turn him into a Marvel\u2019s Spider-Man",
                  "outputs/yuseung/nerfacto/2026-05-29_232646/nerfstudio_models/", 1),
    "sunglass": ("person", "a photo of a person", "Wear him a sunglass",
                 "outputs/person/nerfacto/2026-04-24_051553/nerfstudio_models/", 1),
    "bear": ("bear", "a photo of a bear statue", "Turn the bear statue into a panda",
             "outputs/bear/nerfacto/2026-04-24_051507/nerfstudio_models/", 2),
    "bearSkull": ("bear", "a photo of a bear statue", "Turn the bear statue into a skull bear",
                  "outputs/bear/nerfacto/2026-04-24_051507/nerfstudio_models/", 2),
}
# The groups below run on all twelve edits, every other group on these four only.
ABLATION_EDITS = ("cake", "fangzhou", "clown", "st")
ALL_EDITS_GROUPS = ("baseline", "mask", "reduced")

# Overrides of method_config.py, which holds the final 3D configuration.
PART1 = {"mask-voxel-cache-enabled": False}
BASELINE = {
    **PART1,
    "dc.source-blend-localization-enabled": False,
    "dc.cross-attention-mask-enabled": False,
    "dc.outside-mask-anchor-weight": 0.0,
    "dc.outside-mask-anchor-edit-release": False,
    "dc.latent-mean-anchor-weight": 0.0,
    "dc.eta-tag": 1.0,
    "dc.stg-scale": 0.0,
}
# Part 1 reduced to the source blend with S, the anchor on S_src, and STG. The
# agreement floor and the anchor release need the attention mask, so they go with it.
REDUCED = {
    **PART1,
    "dc.eta-tag": 1.0,
    "dc.cross-attention-mask-enabled": False,
    "dc.outside-mask-anchor-edit-release": False,
    "dc.latent-mean-anchor-weight": 0.0,
    "dc.edit-strength-adaptation-enabled": False,
}

# (group, variant, overrides), in order of priority.
VARIANTS = [
    # The three published configurations with this code: checks that it lands
    # within the spread of the existing runs, and gives their time and memory.
    ("reference", "dc", BASELINE),
    ("reference", "ours2d", PART1),
    ("reference", "ours3d", {}),
    # DreamCatalyst with psi = 0.15: a second baseline, so it runs on all twelve edits.
    ("baseline", "psi0.15", {**BASELINE, "dc.psi": 0.15}),
    # The rest of the preservation-weight sweep (0.075 is "dc").
    ("psi", "psi0.25", {**BASELINE, "dc.psi": 0.25}),
    ("psi", "psi0.325", {**BASELINE, "dc.psi": 0.325}),
    # DreamCatalyst + target-instruction mask on the DDS delta.
    ("mask", "dcmask", {**BASELINE, "dc.source-blend-localization-enabled": True}),
    ("reduced", "reduced", REDUCED),
    # The reduced Part 1 without one of its three components.
    ("reduced_parts", "reducedNoBlend", {**REDUCED, "dc.source-blend-localization-enabled": False}),
    ("reduced_parts", "reducedNoAnchor", {**REDUCED, "dc.outside-mask-anchor-weight": 0.0}),
    ("reduced_parts", "reducedNoSTG", {**REDUCED, "dc.stg-scale": 0.0}),
    # What controls the anchor of the reduced Part 1? The edit mask S in place of S_src, then no mask:
    # one weight everywhere, 0.26 (the average of our anchor) and 0.15. The point 0.075 is reducedNoAnchor.
    ("anchor", "reducedAnchorEditMask", {**REDUCED, "dc.outside-mask-anchor-edit-mask-only": True}),
    ("anchor", "reducedUniform0.26", {**REDUCED, "dc.psi": 0.26, "dc.outside-mask-anchor-weight": 0.0}),
    ("anchor", "reducedUniform0.15", {**REDUCED, "dc.psi": 0.15, "dc.outside-mask-anchor-weight": 0.0}),
    # The schedules, on the reduced Part 1: TAG added back as in Part 1 (eta goes from
    # 1.19 to 1.11), TAG constant and about twice as strong, and STG constant with the
    # same average over training as its bump (0.4 * 3.0).
    ("schedules", "reducedTAG", {**REDUCED, "dc.eta-tag": 1.2}),
    ("schedules", "reducedTAGflat1.3", {**REDUCED, "dc.eta-tag": 1.3, "dc.tag-schedule-enabled": False}),
    ("schedules", "reducedSTGflat1.2", {**REDUCED, "dc.stg-scale": 1.2, "dc.stg-schedule-enabled": False}),
    # Part 1 without one component.
    ("components", "noTAG", {**PART1, "dc.eta-tag": 1.0}),
    ("components", "noSTG", {**PART1, "dc.stg-scale": 0.0}),
    ("components", "noBlend", {**PART1, "dc.source-blend-localization-enabled": False}),
    # The anchor release needs the attention mask: compare with the fixed-anchor runs.
    ("components", "noAttn", {**PART1, "dc.cross-attention-mask-enabled": False,
                              "dc.outside-mask-anchor-edit-release": False}),
    ("components", "noAnchor", {**PART1, "dc.outside-mask-anchor-weight": 0.0}),
    ("components", "noLatentMean", {**PART1, "dc.latent-mean-anchor-weight": 0.0}),
    # Part 1 with one design choice replaced by its alternative.
    ("mechanisms", "noFloor", {**PART1, "dc.agreement-floor-enabled": False}),
    ("mechanisms", "noStrength", {**PART1, "dc.edit-strength-adaptation-enabled": False}),
    ("mechanisms", "maskAmplified", {**PART1, "dc.self-mask-source": "amplified"}),
    ("mechanisms", "maskDelta", {**PART1, "dc.self-mask-source": "delta"}),
    ("mechanisms", "anchorEditMask", {**PART1, "dc.outside-mask-anchor-edit-mask-only": True}),
    # Part 2 with a less conservative cache.
    ("cache", "blend0.5", {"mask-voxel-cache-max-blend": 0.5}),
    ("cache", "blend1.0", {"mask-voxel-cache-max-blend": 1.0}),
    ("cache", "noGate", {"dc.cache-gate-enabled": False}),
]
# The group "seeds": the main comparison again with NEW_SEEDS, one seed after the other.
# These runs are called rev_<edit>_<variant>_s<seed>_r<n>.
SEED_VARIANTS = {
    "dc": tuple(EDITS),
    "psi0.15": tuple(EDITS),
    "reduced": tuple(EDITS),
    "reducedNoSTG": ABLATION_EDITS,
}
GROUPS = [*dict.fromkeys(group for group, _, _ in VARIANTS), "seeds"]


def make_job(group, edit, variant, overrides, repeat, seed=SEED):
    suffix = "" if seed == SEED else f"_s{seed}"
    return {
        "name": f"rev_{edit}_{variant}{suffix}_r{repeat}",
        "group": group,
        "edit": edit,
        "seed": seed,
        "args": " ".join(f"--pipeline.{key} {value}" for key, value in overrides.items()),
    }


def build_jobs(groups, repeats):
    """All runs in launch order: the groups on all twelve edits with all their repetitions,
    then every other variant once, then their second repetitions..., then the other seeds."""
    jobs = []
    for repeat in range(1, repeats + 1):
        for group, variant, overrides in VARIANTS:
            # Three runs of each reference configuration exist already.
            if group not in groups or (group == "reference" and repeat > 1):
                continue
            for edit in EDITS if group in ALL_EDITS_GROUPS else ABLATION_EDITS:
                jobs.append(make_job(group, edit, variant, overrides, repeat))
    jobs.sort(key=lambda job: job["group"] not in ALL_EDITS_GROUPS)  # stable: keeps the order above
    if "seeds" in groups:
        overrides_of = {variant: overrides for _, variant, overrides in VARIANTS}
        jobs += [
            make_job("seeds", edit, variant, overrides_of[variant], repeat, seed)
            for repeat in range(1, repeats + 1)
            for seed in NEW_SEEDS
            for variant, edits in SEED_VARIANTS.items()
            for edit in edits
        ]
    return jobs


# ----------------------------------------------------------------------
# State of a run, read from its output folder
# ----------------------------------------------------------------------

def run_dirs(name):
    return sorted((OUTPUTS / name / "dc").glob("*/config.yml"))


def finished_dir(name):
    """The run folder with metrics, or None."""
    for config in reversed(run_dirs(name)):
        if (config.parent / "metrics.json").exists():
            return config.parent
    return None


def unevaluated_dir(name):
    """A run folder whose edit finished but whose evaluation did not, or None."""
    for config in reversed(run_dirs(name)):
        if (config.parent / "edit_time.json").exists():
            return config.parent
    return None


def read_json(path, default):
    try:
        return json.loads(path.read_text())
    except (OSError, ValueError):
        return default


def save_state(state):
    temporary = STATE_FILE.with_suffix(".tmp")
    temporary.write_text(json.dumps(state, indent=2))
    temporary.replace(STATE_FILE)


def is_alive(name, pid):
    """Whether ``pid`` still is this run (a pid can be reused after a restart)."""
    try:
        if Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()[0] == "Z":
            return False
        return f"RUN_NAME={name}".encode() in Path(f"/proc/{pid}/environ").read_bytes().split(b"\0")
    except (OSError, IndexError):
        return False


# ----------------------------------------------------------------------
# GPUs
# ----------------------------------------------------------------------

def query_gpus():
    """{index: (used GB, total GB, highest utilization of three samples)}"""
    gpus = {}
    for sample in range(3):
        if sample:
            time.sleep(2)
        output = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=index,memory.used,memory.total,utilization.gpu",
             "--format=csv,noheader,nounits"], text=True)
        for line in output.strip().splitlines():
            index, used, total, utilization = (int(value) for value in line.split(","))
            previous = gpus.get(index, (0, 0, 0))[2]
            gpus[index] = (used / 1024, total / 1024, max(previous, utilization))
    return gpus


# ----------------------------------------------------------------------
# Queue
# ----------------------------------------------------------------------

def log(message):
    line = f"[{time.strftime('%m-%d %H:%M')}] {message}"
    print(line, flush=True)
    with open(QUEUE_DIR / "queue.log", "a") as file:
        file.write(line + "\n")


def check_setup(jobs):
    """Stop early on what would make every run fail or use the wrong code."""
    problems = []
    if shutil.which("ns-train") is None:
        problems.append("ns-train not found: activate the conda environment first")
    # Import from another folder, so that only the installed packages are found.
    imported = subprocess.run(
        ["python", "-c", "import dc.dc, dc_nerf.dc_config as c; print('FILES', dc.dc.__file__, c.__file__, sep='|')"],
        cwd=QUEUE_DIR, capture_output=True, text=True)
    files = [line.split("|")[1:] for line in imported.stdout.splitlines() if line.startswith("FILES|")]
    if not files:
        problems.append(f"the project does not import:\n{imported.stderr[-2000:]}")
    elif any(REPO not in Path(path).resolve().parents for path in files[0]):
        problems.append(f"python uses another copy of the code, not {REPO}: {files[0]}")
    changed = subprocess.run(
        ["git", "status", "--porcelain", "--untracked-files=no", "--", "nerfstudio", "scripts"],
        cwd=REPO, capture_output=True, text=True).stdout.strip()
    if changed:
        problems.append(f"uncommitted changes in the code:\n{changed}")
    for edit in sorted({job["edit"] for job in jobs}):
        scene, _, _, load_dir, _ = EDITS[edit]
        for path in (REPO / load_dir, REPO / "data" / f"{scene}_processed" / "transforms.json"):
            if not path.exists():
                problems.append(f"missing: {path}")
    if problems:
        raise SystemExit("Cannot start:\n- " + "\n- ".join(problems))


def launch(job, gpu, attempt):
    name = job["name"]
    scene, src_prompt, tgt_prompt, load_dir, downscale = EDITS[job["edit"]]
    to_evaluate = unevaluated_dir(name)
    if to_evaluate is not None:
        command = ["python", "scripts/evaluate.py", "eval", "--config", str(to_evaluate / "config.yml"),
                   "--src-prompt", src_prompt, "--tgt-prompt", tgt_prompt,
                   "--output-dir", str(to_evaluate), "--log-wandb",
                   "--wandb-dir", str(OUTPUTS / name / "dc" / "wandb")]
    else:
        command = ["bash", "scripts/edit.sh", scene, src_prompt, tgt_prompt, load_dir,
                   str(ITERATIONS), "nerf", str(downscale)]
    environment = {
        **os.environ,
        "CUDA_DEVICE_ORDER": "PCI_BUS_ID",  # the numbering of nvidia-smi
        "CUDA_VISIBLE_DEVICES": str(gpu),
        "RUN_NAME": name,
        "SEED": str(job["seed"]),
        "EXTRA_ARGS": job["args"],
    }
    log_path = QUEUE_DIR / "logs" / f"{name}.{attempt}.log"
    with open(log_path, "w") as file:
        process = subprocess.Popen(command, cwd=REPO, env=environment, stdin=subprocess.DEVNULL,
                                   stdout=file, stderr=subprocess.STDOUT, start_new_session=True)
    log(f"GPU {gpu}: started {name}" + (" (evaluation only)" if to_evaluate else ""))
    return process, log_path


def run_queue(jobs, gpus, need_gb, per_gpu, poll_seconds):
    (QUEUE_DIR / "logs").mkdir(parents=True, exist_ok=True)
    lock = open(QUEUE_DIR / "lock", "w")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        raise SystemExit("Another queue is active (see outputs/_queue/queue.log)")
    check_setup(jobs)
    STOP_FILE.unlink(missing_ok=True)

    state = read_json(STATE_FILE, {})
    # A relaunch is a new chance for runs that failed.
    for entry in state.values():
        entry["errors"] = entry["oom"] = 0
    active = {}  # name: gpu
    processes = {}  # keeps our children, so that they are reaped
    for name, entry in state.items():
        if entry.get("pid") and is_alive(name, entry["pid"]):
            active[name] = entry["gpu"]
            log(f"GPU {entry['gpu']}: {name} is still active")
    paused_until = {}
    last_launch = {}
    errors_in_a_row = 0

    while True:
        # Runs that ended.
        for name in list(active):
            if name in processes:
                processes[name].poll()
            entry = state[name]
            if is_alive(name, entry["pid"]):
                continue
            gpu = active.pop(name)
            entry["pid"] = None
            if finished_dir(name) is not None:
                errors_in_a_row = 0
                log(f"GPU {gpu}: finished {name}")
            elif "out of memory" in Path(entry["log"]).read_text(errors="replace"):
                entry["oom"] += 1
                paused_until[gpu] = time.time() + 60 * OOM_PAUSE_MINUTES
                log(f"GPU {gpu}: {name} ran out of memory, it will be tried again")
            else:
                entry["errors"] += 1
                errors_in_a_row += 1
                log(f"GPU {gpu}: {name} FAILED, see {entry['log']}")
            save_state(state)

        pending = [
            job for job in jobs
            if job["name"] not in active and finished_dir(job["name"]) is None
            and state.get(job["name"], {}).get("errors", 0) < MAX_ERRORS
            and state.get(job["name"], {}).get("oom", 0) < MAX_OOM
        ]
        stopping = STOP_FILE.exists() or errors_in_a_row >= 3
        if not active and (not pending or stopping):
            break

        if pending and not stopping:
            try:
                snapshot = query_gpus()
            except (subprocess.CalledProcessError, ValueError) as error:
                log(f"nvidia-smi failed, trying again: {error}")
                time.sleep(poll_seconds)
                continue
            with open(QUEUE_DIR / "gpu_usage.csv", "a") as file:
                for gpu in gpus:
                    used, _, utilization = snapshot[gpu]
                    ours = "+".join(name for name, g in active.items() if g == gpu)
                    file.write(f"{time.strftime('%Y-%m-%d %H:%M:%S')},{gpu},{used:.1f},{utilization},{ours}\n")
            for gpu in gpus:
                if not pending:
                    break
                used, total, utilization = snapshot[gpu]
                ours = sum(1 for g in active.values() if g == gpu)
                if (
                    ours >= per_gpu
                    or total - used < need_gb
                    or (ours == 0 and utilization >= 50)  # somebody else is computing here
                    or time.time() < paused_until.get(gpu, 0)
                    or (ours > 0 and time.time() - last_launch.get(gpu, 0) < 60 * LAUNCH_GAP_MINUTES)
                ):
                    continue
                if shutil.disk_usage(OUTPUTS).free / 1024**3 < MIN_DISK_GB:
                    log(f"Less than {MIN_DISK_GB} GB of free disk: not starting new runs")
                    break
                job = pending.pop(0)
                entry = state.setdefault(job["name"], {"attempts": 0, "errors": 0, "oom": 0})
                entry["attempts"] += 1
                process, log_path = launch(job, gpu, entry["attempts"])
                entry.update(pid=process.pid, gpu=gpu, log=str(log_path))
                processes[job["name"]] = process
                active[job["name"]] = gpu
                last_launch[gpu] = time.time()
                save_state(state)
        time.sleep(poll_seconds)

    if errors_in_a_row >= 3:
        log("Stopped: three runs failed in a row, so the cause is probably not the run itself")
    done = sum(finished_dir(job["name"]) is not None for job in jobs)
    log(f"Queue ended: {done} of {len(jobs)} runs finished")


# ----------------------------------------------------------------------
# Reports
# ----------------------------------------------------------------------

def print_status(jobs):
    state = read_json(STATE_FILE, {})
    print(f"{'run':<36}{'state':<14}{'GPU GB':>8}{'s/iter':>8}{'CLIP-dir-local':>16}{'Bg LPIPS':>10}{'SSIM':>8}")
    counts = {}
    for job in jobs:
        name = job["name"]
        entry = state.get(name, {})
        folder = finished_dir(name)
        values = [""] * 5
        kind = "waiting"
        if entry.get("pid") and is_alive(name, entry["pid"]):
            kind, status = "active", f"on GPU {entry['gpu']}"
        elif folder is not None:
            kind = status = "finished"
            metrics = read_json(folder / "metrics.json", {}).get("metrics", {})
            memory = read_json(folder / "gpu_memory.json", {}).get("cuda:0", {}).get("peak_allocated_gb", "")
            seconds = read_json(folder / "edit_time.json", {}).get("seconds_per_iteration", "")
            values = [memory, f"{seconds:.2f}" if seconds else ""]
            for key in ("CLIP_direction_local", "Background_LPIPS", "SSIM"):
                mean = metrics.get(key, {}).get("mean")
                values.append("" if mean is None else f"{mean:.3f}")
        elif entry.get("errors") or entry.get("oom"):
            kind, status = "failed at least once", f"{entry['errors']} err, {entry['oom']} OOM"
        else:
            status = "waiting"
        counts[kind] = counts.get(kind, 0) + 1
        print(f"{name:<36}{status:<14}{values[0]:>8}{values[1]:>8}{values[2]:>16}{values[3]:>10}{values[4]:>8}")
    print(", ".join(f"{count} {kind}" for kind, count in counts.items()))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=["plan", "run", "status"])
    parser.add_argument("--gpus", help="GPUs the queue may use, numbered as in nvidia-smi: 1,2,3")
    parser.add_argument("--groups", default=",".join(GROUPS), help=f"default: {','.join(GROUPS)}")
    parser.add_argument("--repeats", type=int, default=1, help="repetitions of each new variant (default 1)")
    parser.add_argument("--need-gb", type=float, default=55.0,
                        help="free GPU memory required to start a run (default 55)")
    parser.add_argument("--per-gpu", type=int, default=1, help="runs at the same time on one GPU (default 1)")
    parser.add_argument("--poll-seconds", type=int, default=60)
    args = parser.parse_args()

    groups = args.groups.split(",")
    unknown = set(groups) - set(GROUPS)
    if unknown:
        parser.error(f"unknown groups: {sorted(unknown)}")
    jobs = build_jobs(groups, args.repeats)

    if args.command == "plan":
        for job in jobs:
            print(f"{job['group']:<14}{job['name']:<36}seed {job['seed']}  {job['args']}")
        print(f"{len(jobs)} runs")
    elif args.command == "status":
        print_status(jobs)
    else:
        if not args.gpus:
            parser.error("run needs --gpus")
        gpus = [int(gpu) for gpu in args.gpus.split(",")]
        missing = set(gpus) - set(query_gpus())
        if missing:
            parser.error(f"no such GPU: {sorted(missing)}")
        try:
            run_queue(jobs, gpus, args.need_gb, args.per_gpu, args.poll_seconds)
        except KeyboardInterrupt:
            print("\nQueue interrupted. Active runs continue; launch it again to resume.")


if __name__ == "__main__":
    main()
