#!/bin/bash

SCENE_PATH=$1
OUTPUT_DIR=${2:-}
VARIANT=${VARIANT:-undistorted}
INPUT_MODE=${INPUT_MODE:-image_intrinsics_pose}
MODEL_LOADER=${MODEL_LOADER:-hf}
HF_MODEL_NAME=${HF_MODEL_NAME:-facebook/map-anything}
MODEL_CONFIG_NAME=${MODEL_CONFIG_NAME:-}
CHECKPOINT_PATH=${CHECKPOINT_PATH:-}
MACHINE=${MACHINE:-local}
EXTRA_ARGS=${EXTRA_ARGS:-}

if [ -z "${SCENE_PATH}" ]; then
    echo "Usage: bash $0 <eth3d_scene_dir> [output_dir]"
    exit 1
fi

export HYDRA_FULL_ERROR=1
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0}

CMD=(
    python3 scripts/demo_inference_on_eth3d.py
    --scene_path "${SCENE_PATH}" \
    --input_mode "${INPUT_MODE}" \
    --model_loader "${MODEL_LOADER}" \
    --hf_model_name "${HF_MODEL_NAME}" \
    --machine "${MACHINE}" \
    --variant "${VARIANT}" \
    --viz \
    --save_depth_outputs
)

if [ -n "${OUTPUT_DIR}" ]; then
    CMD+=(--output_directory "${OUTPUT_DIR}")
fi

if [ -n "${MODEL_CONFIG_NAME}" ]; then
    CMD+=(--model_config_name "${MODEL_CONFIG_NAME}")
fi

if [ -n "${CHECKPOINT_PATH}" ]; then
    CMD+=(--checkpoint_path "${CHECKPOINT_PATH}")
fi

if [ -n "${EXTRA_ARGS}" ]; then
    # shellcheck disable=SC2206
    CMD+=(${EXTRA_ARGS})
fi

"${CMD[@]}"
