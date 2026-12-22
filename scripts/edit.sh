#!/usr/bin/env bash
set -euo pipefail

# Usage:
#   bash scripts/edit.sh <scene> <src_prompt> <tgt_prompt> <load_dir> [max_iters] [rep] [downscale]
#
# Runtime knobs kept here:
#   RUN_NAME, PROJECT_NAME, VIS_MODE, EVAL_AFTER_EDIT, EVAL_DEVICE, CUDA_VISIBLE_DEVICES, SEED
#   DC_DEVICE  device of the diffusion model (default cuda:0, the NeRF's own GPU).
#              DC_DEVICE=cuda:1 splits one run over two GPUs: NeRF on the first
#              visible one, diffusion model on the second.
#   EXTRA_ARGS extra ns-train options, separated by spaces, that override
#              method_config.py for this run only, e.g.
#              EXTRA_ARGS="--pipeline.dc.psi 0.15"
#
# Method knobs live in:
#   nerfstudio/dc/method_config.py

SCENE="${1:?Usage: $0 <scene> <src_prompt> <tgt_prompt> <load_dir> [max_iters] [rep] [downscale]}"
SRC_PROMPT="${2:?Missing src_prompt}"
TGT_PROMPT="${3:?Missing tgt_prompt}"
LOAD_DIR="${4:?Missing load_dir (path to init model nerfstudio_models/)}"
MAX_ITERS="${5:-3000}"
REP="${6:-nerf}"        # splat | nerf
DOWN_SCALE="${7:-1}"

DATA_DIR="data/${SCENE}_processed"
VIS_MODE="${VIS_MODE:-wandb}"
PROJECT_NAME="${PROJECT_NAME:-dreamcatalyst-pfc}"
EXPERIMENT_NAME="${RUN_NAME:-${SCENE}_dc_edit}"
EVAL_AFTER_EDIT="${EVAL_AFTER_EDIT:-1}"
EVAL_DEVICE="${EVAL_DEVICE:-cuda}"
SEED="${SEED:-42}"
DC_DEVICE="${DC_DEVICE:-cuda:0}"
read -r -a EXTRA_ARGS <<< "${EXTRA_ARGS:-}"
RUN_DIR=""
TRAIN_LOG=""

case "${REP}" in
    splat|3dgs|gaussian)
        METHOD="dc_splat"
        NUM_GPUS=1
        DM_CONFIG="dc-splat-data-manager-config"
        ;;
    nerf|nerfacto)
        METHOD="dc"
        NUM_GPUS=1
        DM_CONFIG="dc-data-manager-config"
        ;;
    *)
        echo "ERROR: Unknown representation '${REP}'. Use 'splat' or 'nerf'."
        exit 1
        ;;
esac

if [ "${DC_DEVICE}" != "cuda:0" ]; then
    NUM_GPUS=2
fi

BASE_OUTPUT_DIR="outputs/${EXPERIMENT_NAME}/${METHOD}"
TRAIN_WANDB_DIR=""
if [ "${VIS_MODE}" = "wandb" ]; then
    TRAIN_WANDB_DIR="${WANDB_DIR:-${BASE_OUTPUT_DIR}/wandb}"
    mkdir -p "${TRAIN_WANDB_DIR}"
fi

extract_run_dir_from_train_log() {
    local log_path="$1"
    local config_path=""

    if [ ! -f "${log_path}" ]; then
        return 0
    fi

    config_path="$(grep -oE 'outputs/[^[:space:]]+/config\.yml' "${log_path}" | tail -n 1 || true)"
    if [ -z "${config_path}" ]; then
        return 0
    fi

    dirname "${config_path}"
}

print_voxel_config() {
    python - <<'PY'
import importlib.util
from pathlib import Path

path = Path("nerfstudio/dc/method_config.py")
spec = importlib.util.spec_from_file_location("method_config", path)
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)

voxel = module.VOXEL_CACHE_PARAMS
dc = module.DC_CUSTOM_PARAMS
enabled = 1 if voxel.get("mask_voxel_cache_enabled") else 0
ca_enabled = 1 if dc.get("cross_attention_mask_enabled") else 0
localization = (
    dc.get("source_blend_localization_enabled")
    or dc.get("outside_mask_anchor_weight", 0.0) > 0
    or ca_enabled
)
branch = "\u251c\u2500"
last = "\u2514\u2500"
arrow = "\u2192"

print(f" TAG / STG: eta={dc['eta_tag']} (adaptive, target only), stg={dc['stg_scale']}")
print(f" Localize:  {1 if localization else 0}")
if localization:
    print(
        f"   {branch} S:          target instruction, "
        f"per-view EMA memory={dc['gradient_mask_ema_memory_visits']} visits"
    )
    print(
        f"   {branch} S_src:      t_ratio={dc['localization_source_timestep_ratio']}, "
        f"samples={dc['localization_source_num_samples']}, seed={dc['localization_source_seed']}"
    )
    print(f"   {branch} A (CA):     {ca_enabled} (layers={dc['cross_attention_mask_layers']})")
    print(f"   {branch} M:          max(S*A, min(S, S_src)), source blend={int(dc['source_blend_localization_enabled'])}")
    anchor_mask = "max(S_src, M_internal)" if dc.get("outside_mask_anchor_edit_release", False) else "S_src"
    print(f"   {last} anchors:    outside {anchor_mask} w={dc['outside_mask_anchor_weight']}, latent mean={dc['latent_mean_anchor_weight']}")
print(f" Voxel 3D:  {enabled}")
if enabled:
    print(f"   {branch} res:        {voxel['mask_voxel_cache_resolution']}")
    factor = voxel["mask_voxel_cache_ema_beta_camera_factor"]
    print(f"   {branch} ema:        auto 1-1/({factor}*Ncam)")
    print(
        f"   {branch} bbox:       observed "
        f"(q={voxel['mask_voxel_cache_bbox_observe_quantile']}, "
        f"infl={voxel['mask_voxel_cache_bbox_inflation']})"
    )
    print(f"   {branch} acc thr:    {voxel['mask_voxel_cache_accumulation_threshold']}")
    obs = (
        f"ceil(Ncam*{voxel['mask_voxel_cache_observation_fraction']}) "
        f"[{voxel['mask_voxel_cache_min_observations_floor']},"
        f"{voxel['mask_voxel_cache_min_observations_cap']}]"
    )
    print(
        f"   {branch} trust:      "
        f"obs>={obs}, "
        f"var<={voxel['mask_voxel_cache_max_variance']} "
        f"[EW(a={voxel['mask_voxel_cache_variance_decay']}), trilinear]"
    )
    print(
        f"   {branch} blend:      "
        f"{voxel['mask_voxel_cache_max_blend']} "
        f"(warmup {voxel['mask_voxel_cache_warmup_start']}{arrow}"
        f"{voxel['mask_voxel_cache_warmup_end']})"
    )
    print(f"   {branch} ang gate:   on (linear, scene-relative)")
    print(f"   {branch} mass gate:  threshold={voxel['mask_voxel_cache_mass_threshold']}")
    print(f"   {last} cache gate: max(A, S) * A (positive-only fusion)")
PY
}

run_training() {
    if [ -n "${TRAIN_WANDB_DIR}" ]; then
        env WANDB_DIR="${TRAIN_WANDB_DIR}" "${CMD[@]}"
    else
        "${CMD[@]}"
    fi
}

if [ -z "${CUDA_VISIBLE_DEVICES:-}" ]; then
    echo "[edit.sh] Selecting ${NUM_GPUS} best available GPU(s)..."
    GPU_IDS=$(python scripts/pick_gpu.py "${NUM_GPUS}" 2>/dev/null | tail -1 || echo "0")
    export CUDA_VISIBLE_DEVICES="${GPU_IDS}"
fi

echo "============================================"
echo " Editing:   ${METHOD}"
echo " Scene:     ${SCENE}"
echo " Data:      ${DATA_DIR}"
echo " Iters:     ${MAX_ITERS}"
echo " Seed:      ${SEED}"
echo " Downscale: ${DOWN_SCALE}"
echo " Src:       ${SRC_PROMPT}"
echo " Tgt:       ${TGT_PROMPT}"
echo " Load from: ${LOAD_DIR}"
echo " GPUs:      ${CUDA_VISIBLE_DEVICES} (diffusion model on ${DC_DEVICE})"
print_voxel_config
if [ "${#EXTRA_ARGS[@]}" -gt 0 ]; then
    echo " Overrides of the values above: ${EXTRA_ARGS[*]}"
fi
echo "============================================"

if [ ! -f "${DATA_DIR}/transforms.json" ]; then
    echo "ERROR: ${DATA_DIR}/transforms.json not found."
    echo "Run: bash scripts/process_data.sh ${SCENE}"
    exit 1
fi

if [ ! -d "${LOAD_DIR}" ]; then
    echo "ERROR: ${LOAD_DIR} not found."
    echo "Train first: bash scripts/train.sh ${SCENE} 30000"
    exit 1
fi

CMD=(ns-train "${METHOD}" \
    --machine.seed "${SEED}" \
    --max-num-iterations "${MAX_ITERS}" \
    --mixed-precision False \
    --vis "${VIS_MODE}" \
    --project-name "${PROJECT_NAME}" \
    --experiment-name "${EXPERIMENT_NAME}" \
    --data "${DATA_DIR}" \
    --load-dir "${LOAD_DIR}" \
    --pipeline.dc.src-prompt "${SRC_PROMPT}" \
    --pipeline.dc.tgt-prompt "${TGT_PROMPT}" \
    --pipeline.dc.max-iteration "${MAX_ITERS}" \
    --pipeline.dc.guidance-scale 7.5 \
    --pipeline.dc-device "${DC_DEVICE}" \
    --pipeline.dc.sd-pretrained-model-or-path timbrooks/instruct-pix2pix \
    "${EXTRA_ARGS[@]}" \
    pipeline.datamanager:"${DM_CONFIG}" \
    --pipeline.datamanager.dataparser.downscale-factor "${DOWN_SCALE}")

TRAIN_LOG="$(mktemp -t edit-train-XXXXXX.log)"
echo "[edit.sh] Capturing training log to ${TRAIN_LOG}"

run_training 2>&1 | tee "${TRAIN_LOG}"

RUN_DIR="$(extract_run_dir_from_train_log "${TRAIN_LOG}")"
if [ -n "${RUN_DIR}" ]; then
    echo "[edit.sh] Resolved run directory: ${RUN_DIR}"
fi

if [ "${EVAL_AFTER_EDIT}" = "1" ]; then
    echo ""
    echo "============================================"
    echo " Running evaluation..."
    echo "============================================"

    if [ -z "${RUN_DIR}" ] || [ ! -f "${RUN_DIR}/config.yml" ]; then
        echo "WARNING: Could not locate the new experiment directory for evaluation."
        echo "         Expected under: ${BASE_OUTPUT_DIR}/<timestamp>/config.yml"
        echo "         Training log: ${TRAIN_LOG}"
    else
        EVAL_CMD=(python scripts/evaluate.py eval \
            --config "${RUN_DIR}/config.yml" \
            --src-prompt "${SRC_PROMPT}" \
            --tgt-prompt "${TGT_PROMPT}" \
            --output-dir "${RUN_DIR}" \
            --device "${EVAL_DEVICE}")

        if [ "${VIS_MODE}" = "wandb" ]; then
            EVAL_CMD+=(--log-wandb)
            if [ -n "${TRAIN_WANDB_DIR}" ]; then
                EVAL_CMD+=(--wandb-dir "${TRAIN_WANDB_DIR}")
            fi
        fi

        if env -u WANDB_MODE "${EVAL_CMD[@]}"; then
            echo " Metrics saved to: ${RUN_DIR}/metrics.json."
        else
            echo "WARNING: Evaluation failed, but the edit run completed successfully."
            echo "         You can retry manually with:"
            printf '         bash scripts/evaluate.sh %q %q %q %q\n' \
                "${RUN_DIR}/config.yml" \
                "${SRC_PROMPT}" \
                "${TGT_PROMPT}" \
                "${RUN_DIR}"
        fi
    fi
fi

echo ""
echo "============================================"
echo " Editing complete!"
if [ -n "${RUN_DIR}" ]; then
    echo " Outputs in: ${RUN_DIR}"
else
    echo " Outputs in: ${BASE_OUTPUT_DIR}/<timestamp>/"
fi
echo "============================================"
