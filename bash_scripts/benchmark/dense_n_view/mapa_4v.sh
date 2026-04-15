#!/bin/bash
export HYDRA_FULL_ERROR=1

DEFAULT_PRETRAINED='/xs-train-nas/jxs/LC/experiments/mapanything/baseline_dev/mapa_vitb_curri_4v_bmvs_10k500val_32ipg_4g_nw12_20260411_111739/checkpoint-best.pth'
PRETRAINED=${1:-${PRETRAINED:-${DEFAULT_PRETRAINED}}}

MODEL_KEY=${MODEL_KEY:-mapanything_vitb_8layers_baseline}
NUM_WORKERS=${NUM_WORKERS:-12}
EXTRA_ARGS=${EXTRA_ARGS:-}

GPU_LIST=(${GPUS:-1 2 3})

ALL_TASKS=(
    "images_only"
    "intrinsic_only"
    "depth_only"
    "intrinsic+depth"
    "intrinsic+pose"
    "posed_only"
    "intrinsic+pose+depth"
)

SELECTED_TASK=${2:-}
SELECTED_GPU=${3:-}

PRETRAINED_PATH_FOR_TAG=${PRETRAINED/\$\{root_experiments_dir\}/placeholder}
ckpt_parent_name=$(basename "$(dirname "${PRETRAINED_PATH_FOR_TAG}")")
ckpt_file_name=$(basename "${PRETRAINED_PATH_FOR_TAG}")
ckpt_file_stem="${ckpt_file_name%.*}"
ckpt_tag="${ckpt_parent_name}/${ckpt_file_stem}"

batch_sizes_and_views=(
    # "10 2 benchmark_518_eth3d"
    "10 4 benchmark_518_eth3d"
    # "10 8 benchmark_518_eth3d"
    # "5 16 benchmark_518_eth3d"
)

run_task() {
    local gpu_id=$1
    local model_task=$2
    [[ -n "$SELECTED_GPU" ]] && gpu_id=$SELECTED_GPU

    echo "====== Launching task: $model_task on GPU $gpu_id ======"

    for combo in "${batch_sizes_and_views[@]}"; do
        read -r batch_size num_views dataset <<< "$combo"
        echo "  Running $dataset | batch_size=$batch_size | num_views=$num_views | task=$model_task"

        CUDA_VISIBLE_DEVICES=$gpu_id python3 \
            benchmarking/dense_n_view/benchmark.py \
            machine=local \
            dataset=$dataset \
            dataset.num_workers=${NUM_WORKERS} \
            dataset.num_views=$num_views \
            batch_size=$batch_size \
            model=${MODEL_KEY} \
            model/task=${model_task} \
            model.encoder.uses_torch_hub=false \
            model.pretrained="${PRETRAINED}" \
            benchmark_protocol=${BENCHMARK_PROTOCOL:-task_config} \
            hydra.run.dir='${root_experiments_dir}/mapanything/benchmarking/basemodel_obey_test/dense_'"${num_views}"'_view/'"${ckpt_tag}"'/'"${model_task}" \
            ${EXTRA_ARGS}

        echo "  Finished $dataset | num_views=$num_views | task=$model_task"
    done
}

if [[ ${#GPU_LIST[@]} -eq 0 && -z "$SELECTED_GPU" ]]; then
    echo "No GPUs configured. Set GPUS or pass a selected GPU."
    exit 1
fi

concurrency_limit=${#GPU_LIST[@]}
if [[ -n "$SELECTED_GPU" ]]; then
    concurrency_limit=1
fi

task_index=0
for model_task in "${ALL_TASKS[@]}"; do

    if [[ -n "$SELECTED_TASK" && "$model_task" != "$SELECTED_TASK" ]]; then
        continue
    fi

    gpu_id=${GPU_LIST[$((task_index % ${#GPU_LIST[@]}))]}
    ((task_index += 1))

    while [[ $(jobs -pr | wc -l) -ge $concurrency_limit ]]; do
        wait -n
    done

    run_task "$gpu_id" "$model_task" &
done

wait
echo "====== All tasks completed ======"

# 一键启动全部七个 task；如果 GPU 不足，脚本会自动排队复用 GPU
# bash run.sh

# 指定 GPU 组
# GPUS="4 5 6 7" bash /xs-train-nas/jxs/LC/mapanything/bash_scripts/benchmark/dense_n_view/mapa_4v.sh

# 只启动某一个 task（用默认分配的 GPU）
# bash run.sh "" images_only
# bash run.sh "" posed_only

# 只启动某一个 task，并指定 GPU
# bash /xs-train-nas/jxs/LC/mapanything/bash_scripts/benchmark/dense_n_view/mapa_4v.sh "" intrinsic+pose 0

# 指定 checkpoint + 单个 task + 指定 GPU
# bash run.sh /path/to/checkpoint.pth intrinsic+depth 6

# intrinsic+pose+depth
