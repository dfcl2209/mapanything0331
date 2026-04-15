# #!/bin/bash

# # Copyright (c) Meta Platforms, Inc. and affiliates.
# #
# # This source code is licensed under the Apache License, Version 2.0
# # found in the LICENSE file in the root directory of this source tree.

# export HYDRA_FULL_ERROR=1
# export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-7}

# pretrained='/xs-train-nas/jxs/LC/experiments/mapanything/flow_matching_head_v13_cfg/mapa_gd_fm_v13_cfg_bmvs_10k500val_30ipg_6g_nw12_20260408_025249/checkpoint-best.pth'

# # Define the batch sizes and number of views to loop over
# batch_sizes_and_views=(
#     "10 2 benchmark_518_eth3d"
#     "10 4 benchmark_518_eth3d"
#     "10 8 benchmark_518_eth3d"
#     "5 16 benchmark_518_eth3d"
# )

# # Loop through each combination
# for combo in "${batch_sizes_and_views[@]}"; do
#     # Split the string into batch_size and num_views
#     read -r batch_size num_views dataset <<< "$combo"

#     echo "Running $dataset with batch_size=$batch_size and num_views=$num_views"

#     python3 \
#         benchmarking/dense_n_view/benchmark.py \
#         machine=local \
#         dataset=$dataset \
#         dataset.num_workers=12 \
#         dataset.num_views=$num_views \
#         batch_size=$batch_size \
#         model=mapanything_gd_fm_v13_cfg \
#         model/task=images_only \
#         model.encoder.uses_torch_hub=false \
#         model.pretrained="${pretrained}" \
#         hydra.run.dir='${root_experiments_dir}/mapanything/benchmarking/generative_dense_v13/dense_'"${num_views}"'_view/mapa_gd_fm_v13'

#     echo "Finished running $dataset with batch_size=$batch_size and num_views=$num_views"
# done


#!/bin/bash
export HYDRA_FULL_ERROR=1

DEFAULT_PRETRAINED='/xs-train-nas/jxs/LC/experiments/mapanything/flow_matching_head_v13_cfg/mapa_gd_fm_v13_cfg_bmvs_10k500val_30ipg_6g_nw12_20260408_025249/checkpoint-best.pth'

PRETRAINED=${1:-${PRETRAINED:-${DEFAULT_PRETRAINED}}}

MODEL_KEY=${MODEL_KEY:-mapanything_gd_fm_v13_cfg}
NUM_WORKERS=${NUM_WORKERS:-12}
EXTRA_ARGS=${EXTRA_ARGS:-}

GPU_LIST=(${GPUS:-2 3 4 5 6 7 1 })

ALL_TASKS=(
    "${GPU_LIST[0]} images_only"
    "${GPU_LIST[1]} intrinsic_only"
    "${GPU_LIST[2]} depth_only"
    "${GPU_LIST[3]} intrinsic+depth"
    "${GPU_LIST[4]} intrinsic+pose"
    "${GPU_LIST[5]} posed_only"
    "${GPU_LIST[6]} intrinsic+pose+depth"
)

SELECTED_TASK=${2:-}
SELECTED_GPU=${3:-}

PRETRAINED_PATH_FOR_TAG=${PRETRAINED/\$\{root_experiments_dir\}/placeholder}
ckpt_parent_name=$(basename "$(dirname "${PRETRAINED_PATH_FOR_TAG}")")
ckpt_file_name=$(basename "${PRETRAINED_PATH_FOR_TAG}")
ckpt_file_stem="${ckpt_file_name%.*}"
ckpt_tag="${ckpt_parent_name}/${ckpt_file_stem}"

batch_sizes_and_views=(
    "10 2 benchmark_518_eth3d"
    "10 4 benchmark_518_eth3d"
    "10 8 benchmark_518_eth3d"
    "5 16 benchmark_518_eth3d"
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
            hydra.run.dir='${root_experiments_dir}/mapanything/benchmarking/generative_dense_v13/dense_'"${num_views}"'_view/'"${ckpt_tag}"'/'"${model_task}" \
            ${EXTRA_ARGS}

        echo "  Finished $dataset | num_views=$num_views | task=$model_task"
    done
}

for entry in "${ALL_TASKS[@]}"; do
    read -r gpu_id model_task <<< "$entry"

    if [[ -n "$SELECTED_TASK" && "$model_task" != "$SELECTED_TASK" ]]; then
        continue
    fi

    run_task "$gpu_id" "$model_task" &
done

wait
echo "====== All tasks completed ======"

# 一键启动全部六个 task，分别跑在 GPU 2~7
# bash run.sh

# 指定 GPU 组
# GPUS="2 3 4 5 6 7" bash /xs-train-nas/jxs/LC/mapanything0331/bash_scripts/benchmark/dense_n_view/mapa_gd_fm_v13.sh

# 只启动某一个 task（用默认分配的 GPU）
# bash run.sh "" images_only
# bash run.sh "" posed_only
# bash /xs-train-nas/jxs/LC/mapanything0331/bash_scripts/benchmark/dense_n_view/mapa_gd_fm_v13.sh "" intrinsic+pose+depth 1
# 只启动某一个 task，并指定 GPU
# bash run.sh "" images_only 3

# 指定 checkpoint + 单个 task + 指定 GPU
# bash run.sh /path/to/checkpoint.pth intrinsic+depth 6