#!/bin/bash

PRETRAINED=$1

if [ -z "${PRETRAINED}" ]; then
    echo "Usage: bash $0 <checkpoint_path>"
    exit 1
fi

export HYDRA_FULL_ERROR=1
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0}

CKPT_NAME=$(basename "$(dirname "${PRETRAINED}")")

batch_sizes_and_views=(
    "10 2 benchmark_518_eth3d"
    "10 4 benchmark_518_eth3d"
    "10 8 benchmark_518_eth3d"
    "5 16 benchmark_518_eth3d"
)

for combo in "${batch_sizes_and_views[@]}"; do
    read -r batch_size num_views dataset <<< "$combo"
    python3 \
        benchmarking/dense_n_view/benchmark.py \
        machine=local \
        dataset=$dataset \
        dataset.num_workers=12 \
        dataset.num_views=$num_views \
        batch_size=$batch_size \
        model=mapanything_gd_fm_v1 \
        model/task=aug_training \
        model.pretrained="${PRETRAINED}" \
        model.encoder.uses_torch_hub=false \
        hydra.run.dir='${root_experiments_dir}/mapanything/benchmarking/gd_fm_v1/'"${CKPT_NAME}"'/dense_'"${num_views}"'_view'
done
