#!/bin/bash

COLMAP_PATH=$1
OUTPUT_DIR=${2:-./outputs/gd_fm_v1_colmap_demo}

if [ -z "${COLMAP_PATH}" ]; then
    echo "Usage: bash $0 <colmap_scene_dir> [output_dir]"
    exit 1
fi

export HYDRA_FULL_ERROR=1
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0}

python3 scripts/demo_inference_on_colmap_outputs.py \
    --colmap_path "${COLMAP_PATH}" \
    --output_directory "${OUTPUT_DIR}" \
    --save_colmap \
    --ext .bin
