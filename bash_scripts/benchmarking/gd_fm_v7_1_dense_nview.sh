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

MODEL_KEY=${MODEL_KEY:-mapanything_gd_fm_v7_1}
MODEL_TASK=${MODEL_TASK:-full_geometry_eval}
DATASET_NAME=${DATASET_NAME:-benchmark_518_eth3d}
AMP=${AMP:-1}
AMP_DTYPE=${AMP_DTYPE:-bf16}
GPU_IDS_RAW=${GPU_IDS:-${CUDA_VISIBLE_DEVICES:-0}}
DRY_RUN=${DRY_RUN:-0}

GPU_IDS_RAW=${GPU_IDS_RAW//,/ }
read -r -a GPU_IDS <<< "${GPU_IDS_RAW}"
if [ ${#GPU_IDS[@]} -eq 0 ]; then
    GPU_IDS=(0)
fi
MAX_PARALLEL=${#GPU_IDS[@]}

if [ -z "${NUM_WORKERS+x}" ]; then
    if [ "${MAX_PARALLEL}" -gt 1 ]; then
        NUM_WORKERS=4
    else
        NUM_WORKERS=12
    fi
fi

ckpt_parent_name=$(basename "$(dirname "${pretrained}")")
ckpt_file_name=$(basename "${pretrained}")
ckpt_file_stem="${ckpt_file_name%.*}"
ckpt_tag="${ckpt_parent_name}/${ckpt_file_stem}"

protocols=(
    "image_intrinsics_pose task_config"
    "image_intrinsics force_calib_only"
    "image_only images_only"
)

batch_sizes_and_views=(
    "10 2"
    "10 4"
    "10 8"
    "5 16"
)

launch_job() {
    local gpu_id=$1
    local run_tag=$2
    local benchmark_protocol=$3
    local batch_size=$4
    local num_views=$5

    local output_dir='${root_experiments_dir}/mapanything/benchmarking/generative_dense_v7_1/'"${ckpt_tag}"'/'"${run_tag}"'/dense_'"${num_views}"'_view'

    echo "[launch] gpu=${gpu_id} tag=${run_tag} views=${num_views} batch=${batch_size}"

    if [ "${DRY_RUN}" = "1" ]; then
        return 0
    fi

    CUDA_VISIBLE_DEVICES=${gpu_id} \
    python3 \
        benchmarking/dense_n_view/benchmark.py \
        machine=local \
        dataset=${DATASET_NAME} \
        dataset.num_workers=${NUM_WORKERS} \
        dataset.num_views=${num_views} \
        batch_size=${batch_size} \
        amp=${AMP} \
        amp_dtype=${AMP_DTYPE} \
        model=${MODEL_KEY} \
        model/task=${MODEL_TASK} \
        model.pretrained="${pretrained}" \
        model.encoder.uses_torch_hub=false \
        benchmark_protocol=${benchmark_protocol} \
        hydra.run.dir="${output_dir}"
}

running_jobs=0
job_index=0

for protocol_combo in "${protocols[@]}"; do
    read -r run_tag benchmark_protocol <<< "${protocol_combo}"
    for batch_view_combo in "${batch_sizes_and_views[@]}"; do
        read -r batch_size num_views <<< "${batch_view_combo}"
        gpu_id=${GPU_IDS[$((job_index % MAX_PARALLEL))]}

        launch_job "${gpu_id}" "${run_tag}" "${benchmark_protocol}" "${batch_size}" "${num_views}" &

        running_jobs=$((running_jobs + 1))
        job_index=$((job_index + 1))

        if [ "${running_jobs}" -ge "${MAX_PARALLEL}" ]; then
            wait -n
            running_jobs=$((running_jobs - 1))
        fi
    done
done

wait

echo "All benchmark jobs finished."


# cd /xs-train-nas/jxs/LC/mapanything0331

# GPU_IDS=0,1,2,3 \
# bash bash_scripts/benchmarking/gd_fm_v7_1_dense_nview.sh \
#   /xs-train-nas/jxs/LC/experiments/mapanything/flow_matching_head_fullgeom_dev/mapa_gd_fm_v7_1_bmvs_10k500val_20ipg_6g_nw12_20260404_141035/checkpoint-best.pth
