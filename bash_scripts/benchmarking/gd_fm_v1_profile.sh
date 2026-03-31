#!/bin/bash

PRETRAINED=$1
OUTPUT_DIR=${2:-./outputs/gd_fm_v1_profile}

if [ -z "${PRETRAINED}" ]; then
    echo "Usage: bash $0 <checkpoint_path> [output_dir]"
    exit 1
fi

export HYDRA_FULL_ERROR=1
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0}

python3 scripts/profile_memory_runtime.py \
    --output_dir "${OUTPUT_DIR}" \
    --mapanything_checkpoint "${PRETRAINED}" \
    --num_views 2 4 8 16 \
    --warmup_runs 2 \
    --timed_runs 5 \
    --profile_v1
