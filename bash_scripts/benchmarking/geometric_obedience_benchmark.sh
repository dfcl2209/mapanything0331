#!/bin/bash

set -euo pipefail

SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
PROJECT_ROOT=$(cd "${SCRIPT_DIR}/../.." && pwd)

pretrained=${1:-${PRETRAINED:-}}
if [ -z "${pretrained}" ]; then
    echo "Usage: bash $0 <checkpoint_path>"
    exit 1
fi

cd "${PROJECT_ROOT}"

# This script is dedicated to the v12 calib-depth-unet obedience benchmark.
# Do not inherit stale environment values from previous benchmark shells.
MODEL_KEY=${MODEL_KEY:-mapanything_gd_fm_v12_calib_depth_unet}
DATASET_NAME=${DATASET_NAME:-benchmark_518_eth3d}
NUM_VIEWS=${NUM_VIEWS:-4}
BATCH_SIZE=${BATCH_SIZE:-28}
NUM_WORKERS=${NUM_WORKERS:-12}
AMP=${AMP:-1}
AMP_DTYPE=${AMP_DTYPE:-bf16}
MAX_BATCHES=${MAX_BATCHES:-}

SELECTED_COMBINATIONS=${SELECTED_COMBINATIONS:-${SELECTED_PROTOCOLS:-"images_only,calib,depth,calib_depth"}}
CALIBRATION_ANGULAR_NOISE_DEG_SCALES=${CALIBRATION_ANGULAR_NOISE_DEG_SCALES:-${CALIBRATION_NOISE_SCALES:-"0.0,1.0,3.0,5.0,8.0,10.0"}}
DEPTH_NOISE_SCALES=${DEPTH_NOISE_SCALES:-"0.05,0.10,0.20,0.30,0.40,0.50"}
POSE_SWEEP_MODE=${POSE_SWEEP_MODE:-paired}
POSE_ROTATION_DEG_SCALES=${POSE_ROTATION_DEG_SCALES-"1.0,3.0,5.0"}
POSE_TRANSLATION_REL_SCALES=${POSE_TRANSLATION_REL_SCALES-"0.01,0.03,0.05"}
KEEP_REFERENCE_VIEW_CLEAN=${KEEP_REFERENCE_VIEW_CLEAN:-true}
POSE_RESPONSE_ROTATION_REFERENCE_DEG=${POSE_RESPONSE_ROTATION_REFERENCE_DEG:-5.0}
POSE_RESPONSE_TRANSLATION_REFERENCE_REL=${POSE_RESPONSE_TRANSLATION_REFERENCE_REL:-0.05}
REPROJECTION_CONSISTENCY_MAX_POINTS=${REPROJECTION_CONSISTENCY_MAX_POINTS:-2048}
REPROJECTION_CONSISTENCY_OVERLAP_RADIUS_REL=${REPROJECTION_CONSISTENCY_OVERLAP_RADIUS_REL:-0.05}

# CPT (Conflict Preference Test) requires an extra full data pass.
# Set RUN_CPT=0 to skip it when you only need ICE/GTA/CRS/MS numbers quickly.
RUN_CPT=${RUN_CPT:-1}

if [ -n "${PYTHON_BIN:-}" ]; then
    PYTHON_ENTRY=${PYTHON_BIN}
elif [ -x "/root/miniconda3/envs/map/bin/python" ]; then
    PYTHON_ENTRY="/root/miniconda3/envs/map/bin/python"
else
    PYTHON_ENTRY="python3"
fi

ckpt_parent_name=$(basename "$(dirname "${pretrained}")")
ckpt_file_name=$(basename "${pretrained}")
ckpt_file_stem="${ckpt_file_name%.*}"
ckpt_tag="${ckpt_parent_name}/${ckpt_file_stem}"

RUN_ROOT=$(realpath -m "${ROOT_OUT_DIR:-${PROJECT_ROOT}/../experiments/mapanything/benchmarking/geometric_obedience/${ckpt_tag}/dense_${NUM_VIEWS}_view}")

to_hydra_list() {
    local raw_value=$1
    if [ -z "${raw_value}" ]; then
        echo "[]"
    else
        echo "[${raw_value}]"
    fi
}

cmd=(
    "${PYTHON_ENTRY}"
    benchmarking/obedience/benchmark.py
    machine=local
    dataset=${DATASET_NAME}
    dataset.num_workers=${NUM_WORKERS}
    dataset.num_views=${NUM_VIEWS}
    batch_size=${BATCH_SIZE}
    amp=${AMP}
    amp_dtype=${AMP_DTYPE}
    model=${MODEL_KEY}
    model.pretrained="${pretrained}"
    model.encoder.uses_torch_hub=false
    selected_combinations="$(to_hydra_list "${SELECTED_COMBINATIONS}")"
    calibration_angular_noise_deg_scales="$(to_hydra_list "${CALIBRATION_ANGULAR_NOISE_DEG_SCALES}")"
    depth_noise_scales="$(to_hydra_list "${DEPTH_NOISE_SCALES}")"
    pose_sweep_mode="${POSE_SWEEP_MODE}"
    pose_rotation_deg_scales="$(to_hydra_list "${POSE_ROTATION_DEG_SCALES}")"
    pose_translation_rel_scales="$(to_hydra_list "${POSE_TRANSLATION_REL_SCALES}")"
    pose_response_rotation_reference_deg=${POSE_RESPONSE_ROTATION_REFERENCE_DEG}
    pose_response_translation_reference_rel=${POSE_RESPONSE_TRANSLATION_REFERENCE_REL}
    keep_reference_view_clean=${KEEP_REFERENCE_VIEW_CLEAN}
    reprojection_consistency_max_points=${REPROJECTION_CONSISTENCY_MAX_POINTS}
    reprojection_consistency_overlap_radius_rel=${REPROJECTION_CONSISTENCY_OVERLAP_RADIUS_REL}
    run_cpt=${RUN_CPT}
    hydra.run.dir="${RUN_ROOT}"
)

if [ -n "${MAX_BATCHES}" ]; then
    cmd+=(max_batches=${MAX_BATCHES})
fi

echo "Run root: ${RUN_ROOT}"
echo "MODEL_KEY: ${MODEL_KEY}"
echo "DATASET_NAME: ${DATASET_NAME}"
echo "NUM_VIEWS: ${NUM_VIEWS}"
echo "BATCH_SIZE: ${BATCH_SIZE}"
echo "SELECTED_COMBINATIONS: ${SELECTED_COMBINATIONS}"
echo "CALIBRATION_ANGULAR_NOISE_DEG_SCALES: ${CALIBRATION_ANGULAR_NOISE_DEG_SCALES}"
echo "DEPTH_NOISE_SCALES: ${DEPTH_NOISE_SCALES}"
echo "RUN_CPT:  ${RUN_CPT}"
CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-7} "${cmd[@]}"
