# export HYDRA_FULL_ERROR=1
# export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-4}

# pretrained='/xs-train-nas/jxs/LC/experiments/mapanything/flow_matching_head_v12_calib_depth_unet/mapa_gd_fm_v12_calib_depth_unet_bmvs_10k500val_30ipg_6g_nw12_20260407_140059/checkpoint-best.pth'

# model_task="posed_only"
# # images_only
# # intrinsic_only
# # depth_only
# # intrinsic+depth
# # intrinsic+pose 
# # posed_only

# # Define the batch sizes and number of views to loop over
# batch_sizes_and_views=(
#     "10 2 benchmark_518_eth3d"
#     "10 4 benchmark_518_eth3d"
#     "10 8 benchmark_518_eth3d"
#     "5 16 benchmark_518_eth3d"
# )

# # Loop through each combination
# for combo in "${batch_sizes_and_views[@]}"; do
#     read -r batch_size num_views dataset <<< "$combo"

#     echo "Running $dataset with batch_size=$batch_size and num_views=$num_views"

#     python3 \
#         benchmarking/dense_n_view/benchmark.py \
#         machine=local \
#         dataset=$dataset \
#         dataset.num_workers=12 \
#         dataset.num_views=$num_views \
#         batch_size=$batch_size \
#         model=mapanything_gd_fm_v12_calib_depth_unet \
#         model/task=${model_task} \
#         model.encoder.uses_torch_hub=false \
#         model.pretrained="${pretrained}" \
#         hydra.run.dir='${root_experiments_dir}/mapanything/benchmarking/generative_dense_v12/dense_'"${num_views}"'_view/'"${model_task}"

#     echo "Finished running $dataset with batch_size=$batch_size and num_views=$num_views"
# done

#!/bin/bash
export HYDRA_FULL_ERROR=1

# DEFAULT_PRETRAINED='/xs-train-nas/jxs/LC/experiments/mapanything/flow_matching_head_v12_calib_depth_unet/mapa_gd_fm_v12_calib_depth_unet_bmvs_10k500val_30ipg_6g_nw12_20260407_140059/checkpoint-best.pth'
DEFAULT_PRETRAINED='/xs-train-nas/jxs/LC/experiments/mapanything/flow_matching_head_v12_calib_depth_unet_4gpu/mapa_gd_fm_v12_calib_depth_unet_bmvs_10k500val_30ipg_4g_nw12_20260412_043223/checkpoint-best.pth'
PRETRAINED=${1:-${PRETRAINED:-${DEFAULT_PRETRAINED}}}

MODEL_KEY=${MODEL_KEY:-mapanything_gd_fm_v12_calib_depth_unet}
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
SELECTED_TASKS=${SELECTED_TASKS:-}

PRETRAINED_PATH_FOR_TAG=${PRETRAINED/\$\{root_experiments_dir\}/placeholder}
if [[ -z "${PRETRAINED}" ]]; then
    echo "PRETRAINED is empty. Pass a checkpoint path explicitly or set DEFAULT_PRETRAINED correctly."
    exit 1
fi

if [[ "${PRETRAINED}" != *'${root_experiments_dir}'* && ! -f "${PRETRAINED}" ]]; then
    echo "Checkpoint not found: ${PRETRAINED}"
    exit 1
fi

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
            hydra.run.dir='${root_experiments_dir}/mapanything/benchmarking/generative_dense_v12_4gpu_obey/dense_'"${num_views}"'_view/'"${ckpt_tag}"'/'"${model_task}" \
            ${EXTRA_ARGS}

        echo "  Finished $dataset | num_views=$num_views | task=$model_task"
    done
}

task_is_in_selected_tasks() {
    local model_task=$1
    local normalized_selected_tasks

    [[ -z "$SELECTED_TASKS" ]] && return 0

    normalized_selected_tasks=$(printf '%s\n' "$SELECTED_TASKS" | tr ',\n' '  ')
    for selected_task in $normalized_selected_tasks; do
        if [[ "$selected_task" == "$model_task" ]]; then
            return 0
        fi
    done

    return 1
}

if [[ -n "$SELECTED_GPU" ]]; then
    GPU_LIST=("$SELECTED_GPU")
fi

if [[ ${#GPU_LIST[@]} -eq 0 ]]; then
    echo "No GPUs specified. Set GPUS or SELECTED_GPU before running."
    exit 1
fi

TASK_QUEUE=()
for model_task in "${ALL_TASKS[@]}"; do
    if [[ -n "$SELECTED_TASK" && "$model_task" != "$SELECTED_TASK" ]]; then
        continue
    fi

    if ! task_is_in_selected_tasks "$model_task"; then
        continue
    fi

    TASK_QUEUE+=("$model_task")
done

if [[ ${#TASK_QUEUE[@]} -eq 0 ]]; then
    echo "No tasks selected. Check SELECTED_TASK=${SELECTED_TASK}"
    exit 1
fi

TASK_BUCKETS=()
for ((i = 0; i < ${#GPU_LIST[@]}; i++)); do
    TASK_BUCKETS[i]=""
done

for ((i = 0; i < ${#TASK_QUEUE[@]}; i++)); do
    bucket_index=$((i % ${#GPU_LIST[@]}))
    TASK_BUCKETS[bucket_index]+="${TASK_QUEUE[i]}"$'\n'
done

echo "====== Task scheduling ======"
for ((i = 0; i < ${#GPU_LIST[@]}; i++)); do
    gpu_id=${GPU_LIST[i]}
    bucket=${TASK_BUCKETS[i]}
    if [[ -z "${bucket//[$'\n\r\t ']}" ]]; then
        echo "GPU $gpu_id: no assigned tasks"
        continue
    fi

    echo "GPU $gpu_id tasks:"
    while IFS= read -r model_task; do
        [[ -z "$model_task" ]] && continue
        echo "  - $model_task"
    done <<< "$bucket"
done

for ((i = 0; i < ${#GPU_LIST[@]}; i++)); do
    gpu_id=${GPU_LIST[i]}
    bucket=${TASK_BUCKETS[i]}
    [[ -z "${bucket//[$'\n\r\t ']}" ]] && continue

    (
        while IFS= read -r model_task; do
            [[ -z "$model_task" ]] && continue
            run_task "$gpu_id" "$model_task"
        done <<< "$bucket"
    ) &
done

wait
echo "====== All tasks completed ======"

# 一键启动全部六个 task，分别跑在 GPU 2~7
# bash run.sh

# 指定 GPU 组
# GPUS="0 1 2 3" bash /xs-train-nas/jxs/LC/mapanything/bash_scripts/benchmark/dense_n_view/mapa_gd_fm_v12_4v.sh

# 只启动某一个 task（用默认分配的 GPU）
# bash run.sh "" images_only
# bash run.sh "" posed_only

# 一次启动多个指定 task；如果 GPU 不足，脚本会自动排队复用 GPU
# GPUS="1 2 3" SELECTED_TASKS="intrinsic+depth intrinsic+pose posed_only intrinsic+pose+depth" \
#   bash /xs-train-nas/jxs/LC/mapanything/bash_scripts/benchmark/dense_n_view/mapa_gd_fm_v12.sh

# 只启动某一个 task，并指定 GPU
# bash /xs-train-nas/jxs/LC/mapanything/bash_scripts/benchmark/dense_n_view/mapa_gd_fm_v12.sh "" intrinsic+pose 3

# 指定 checkpoint + 单个 task + 指定 GPU
# bash run.sh /path/to/checkpoint.pth intrinsic+depth 6

# intrinsic+pose+depth

# GPUS="1 2 3" \
# SELECTED_TASKS="intrinsic+depth intrinsic+pose posed_only intrinsic+pose+depth" \
# bash /xs-train-nas/jxs/LC/mapanything/bash_scripts/benchmark/dense_n_view/mapa_gd_fm_v12.sh

# GPUS="1 2 3" bash /xs-train-nas/jxs/LC/mapanything/bash_scripts/benchmark/dense_n_view/mapa_gd_fm_v12.sh
