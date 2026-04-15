#!/bin/bash
export HYDRA_FULL_ERROR=1
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0}

pretrained=${1:-${PRETRAINED:-}}
if [ -z "${pretrained}" ]; then
    echo "Usage: bash $0 <checkpoint_path>"
    exit 1
fi

MODEL_KEY=${MODEL_KEY:-mapanything_gd_fm_v10_depthmidinject_lowmem}
MODEL_TASK=${MODEL_TASK:-full_geometry_eval}
BENCHMARK_PROTOCOL=${BENCHMARK_PROTOCOL:-task_config}
NUM_WORKERS=${NUM_WORKERS:-12}
RUN_TAG=${RUN_TAG:-${MODEL_TASK}_${BENCHMARK_PROTOCOL}}
EXTRA_ARGS=${EXTRA_ARGS:-}

ckpt_parent_name=$(basename "$(dirname "${pretrained}")")
ckpt_file_name=$(basename "${pretrained}")
ckpt_file_stem="${ckpt_file_name%.*}"
ckpt_tag="${ckpt_parent_name}/${ckpt_file_stem}"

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
        model.pretrained="${pretrained}" \
        model.encoder.uses_torch_hub=false \
        benchmark_protocol=${BENCHMARK_PROTOCOL} \
        hydra.run.dir='${root_experiments_dir}/mapanything/benchmarking/generative_dense_v10/'"${ckpt_tag}"'/'"${RUN_TAG}"'/dense_'"${num_views}"'_view' \
        ${EXTRA_ARGS}
done
