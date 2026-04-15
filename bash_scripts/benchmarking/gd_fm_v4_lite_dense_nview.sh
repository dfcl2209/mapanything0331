#!/bin/bash

PRETRAINED=${1:-${PRETRAINED:-}}

if [ -z "${PRETRAINED}" ]; then
    echo "Usage: bash $0 <checkpoint_path>"
    exit 1
fi

export HYDRA_FULL_ERROR=1
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0}

MODEL_KEY=${MODEL_KEY:-mapanything_gd_fm_v4_lite}
MODEL_TASK=${MODEL_TASK:-aug_training}
BENCHMARK_PROTOCOL=${BENCHMARK_PROTOCOL:-task_config}
NUM_WORKERS=${NUM_WORKERS:-12}
RUN_TAG=${RUN_TAG:-${MODEL_TASK}_${BENCHMARK_PROTOCOL}}
EXTRA_ARGS=${EXTRA_ARGS:-}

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
        dataset.num_workers=${NUM_WORKERS} \
        dataset.num_views=$num_views \
        batch_size=$batch_size \
        model=${MODEL_KEY} \
        model/task=${MODEL_TASK} \
        model.pretrained="${PRETRAINED}" \
        model.encoder.uses_torch_hub=false \
        benchmark_protocol=${BENCHMARK_PROTOCOL} \
        hydra.run.dir='${root_experiments_dir}/mapanything/benchmarking/gd_fm_v4_lite/'"${CKPT_NAME}"'/'"${RUN_TAG}"'/dense_'"${num_views}"'_view' \
        ${EXTRA_ARGS}
done
