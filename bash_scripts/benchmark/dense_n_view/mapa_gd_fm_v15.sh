#!/bin/bash
export HYDRA_FULL_ERROR=1

set -euo pipefail

DEFAULT_PRETRAINED='/xs-train-nas/jxs/LC/experiments/mapanything/flow_matching_head_v15_depthdense_cfg/mapa_gd_fm_v15_depthdense_cfg_bmvs_10k500val_26ipg_4g_nw12_20260410_074509/checkpoint-best.pth'

PRETRAINED=${1:-${PRETRAINED:-${DEFAULT_PRETRAINED}}}

MODEL_KEY=${MODEL_KEY:-mapanything_gd_fm_v15_depthdense_cfg}
NUM_WORKERS=${NUM_WORKERS:-12}
BENCHMARK_PROTOCOL=${BENCHMARK_PROTOCOL:-task_config}
EXTRA_ARGS=${EXTRA_ARGS:-}
RESULT_ROOT_NAME=${RESULT_ROOT_NAME:-generative_dense_v15_cfg}

GPU_LIST_RAW=${GPUS:-"2 3 4 5 6 7 1"}
read -r -a GPU_LIST <<< "${GPU_LIST_RAW}"
if [ ${#GPU_LIST[@]} -eq 0 ]; then
    GPU_LIST=(0)
fi
MAX_PARALLEL=${#GPU_LIST[@]}

ALL_TASKS=(
    "images_only"
    "intrinsic_only"
    "depth_only"
    "intrinsic+depth"
    "intrinsic+pose"
    "posed_only"
    "intrinsic+pose+depth"
)

# Task-aware default CFG inference sweep tables.
# Format: "<ray_scale>:<depth_scale>"
DEFAULT_SCALE_TABLE_IMAGES_ONLY=(
    "1.0:1.0"
)
DEFAULT_SCALE_TABLE_RAY_ONLY=(
    "1.0:1.0"
    "1.1:1.0"
    "1.2:1.0"
    "1.3:1.0"
    "1.5:1.0"
)
DEFAULT_SCALE_TABLE_DEPTH_ONLY=(
    "1.0:1.0"
    "1.0:1.1"
    "1.0:1.2"
    "1.0:1.3"
    "1.0:1.5"
)
DEFAULT_SCALE_TABLE_RAY_DEPTH=(
    "1.0:1.0"
    "1.1:1.0"
    "1.2:1.0"
    "1.3:1.0"
    "1.0:1.1"
    "1.1:1.1"
    "1.2:1.1"
    "1.3:1.1"
)

SELECTED_TASK=${2:-${SELECTED_TASK:-}}
ARG3=${3:-}
ARG4=${4:-}

SELECTED_SCALE_TAG=${SELECTED_SCALE_TAG:-}
SELECTED_GPU=${SELECTED_GPU:-}
SELECTED_TASKS=${SELECTED_TASKS:-}
SELECTED_NUM_VIEWS=${SELECTED_NUM_VIEWS:-${NUM_VIEWS:-}}
SELECTED_INFERENCE_STEPS=${SELECTED_INFERENCE_STEPS:-${INFERENCE_STEPS:-}}

# Backward-compatible shortcut:
#   bash mapa_gd_fm_v14.sh <ckpt> <task> <gpu>
if [[ -n "${ARG3}" && "${ARG3}" =~ ^[0-9]+$ && -z "${ARG4}" ]]; then
    SELECTED_GPU=${ARG3}
else
    SELECTED_SCALE_TAG=${ARG3:-${SELECTED_SCALE_TAG}}
    SELECTED_GPU=${ARG4:-${SELECTED_GPU}}
fi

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

format_scale_tag() {
    local value=$1
    echo "${value}" | tr '.-' 'pm'
}

build_scale_dir_name() {
    local ray_scale=$1
    local depth_scale=$2
    if [[ "${ray_scale}" == "${depth_scale}" ]]; then
        echo "cfg_scale_$(format_scale_tag "${ray_scale}")"
        return 0
    fi
    echo "cfg_scales__ray_$(format_scale_tag "${ray_scale}")__depth_$(format_scale_tag "${depth_scale}")"
}

scale_matches_filter() {
    local ray_scale=$1
    local depth_scale=$2
    local filter=$3

    if [[ -z "${filter}" ]]; then
        return 0
    fi

    local scale_dir
    scale_dir=$(build_scale_dir_name "${ray_scale}" "${depth_scale}")
    local pair_csv="${ray_scale},${depth_scale}"
    local pair_kv="ray=${ray_scale},depth=${depth_scale}"

    if [[ "${filter}" == "${scale_dir}" || "${filter}" == "${pair_csv}" || "${filter}" == "${pair_kv}" ]]; then
        return 0
    fi
    return 1
}

task_is_in_selected_tasks() {
    local model_task=$1
    local normalized_selected_tasks

    [[ -z "${SELECTED_TASKS}" ]] && return 0

    normalized_selected_tasks=$(printf '%s\n' "${SELECTED_TASKS}" | tr ',\n' '  ')
    for selected_task in ${normalized_selected_tasks}; do
        if [[ "${selected_task}" == "${model_task}" ]]; then
            return 0
        fi
    done

    return 1
}

load_scale_specs_for_task() {
    local model_task=$1

    CFG_SCALE_TABLE_SPECS=()
    if [[ -n "${CFG_SCALE_TABLE_SPECS_RAW:-}" ]]; then
        IFS=';' read -r -a CFG_SCALE_TABLE_SPECS <<< "${CFG_SCALE_TABLE_SPECS_RAW}"
        return 0
    fi

    case "${model_task}" in
        images_only|posed_only)
            CFG_SCALE_TABLE_SPECS=("${DEFAULT_SCALE_TABLE_IMAGES_ONLY[@]}")
            ;;
        intrinsic_only|intrinsic+pose)
            CFG_SCALE_TABLE_SPECS=("${DEFAULT_SCALE_TABLE_RAY_ONLY[@]}")
            ;;
        depth_only)
            CFG_SCALE_TABLE_SPECS=("${DEFAULT_SCALE_TABLE_DEPTH_ONLY[@]}")
            ;;
        intrinsic+depth|intrinsic+pose+depth)
            CFG_SCALE_TABLE_SPECS=("${DEFAULT_SCALE_TABLE_RAY_DEPTH[@]}")
            ;;
        *)
            echo "Unknown model task: ${model_task}"
            exit 1
            ;;
    esac

    if [ ${#CFG_SCALE_TABLE_SPECS[@]} -eq 0 ]; then
        echo "CFG_SCALE_TABLE_SPECS is empty for task ${model_task}."
        exit 1
    fi
}

run_spec() {
    local gpu_id=$1
    local model_task=$2
    local ray_scale=$3
    local depth_scale=$4

    if [[ -n "${SELECTED_GPU}" ]]; then
        gpu_id=${SELECTED_GPU}
    fi

    local scale_dir
    scale_dir=$(build_scale_dir_name "${ray_scale}" "${depth_scale}")
    local result_dir="${scale_dir}"
    if [[ -n "${SELECTED_INFERENCE_STEPS}" ]]; then
        result_dir="${result_dir}__steps_${SELECTED_INFERENCE_STEPS}"
    fi

    echo "====== Launching task=${model_task} scale=${scale_dir} steps=${SELECTED_INFERENCE_STEPS:-default} on GPU ${gpu_id} ======"

    for combo in "${batch_sizes_and_views[@]}"; do
        read -r batch_size num_views dataset <<< "${combo}"
        if [[ -n "${SELECTED_NUM_VIEWS}" && "${num_views}" != "${SELECTED_NUM_VIEWS}" ]]; then
            continue
        fi
        echo "  Running ${dataset} | batch_size=${batch_size} | num_views=${num_views} | task=${model_task} | ray=${ray_scale} | depth=${depth_scale} | steps=${SELECTED_INFERENCE_STEPS:-default}"

        CUDA_VISIBLE_DEVICES=${gpu_id} python3 \
            benchmarking/dense_n_view/benchmark.py \
            machine=local \
            dataset=${dataset} \
            dataset.num_workers=${NUM_WORKERS} \
            dataset.num_views=${num_views} \
            batch_size=${batch_size} \
            model=${MODEL_KEY} \
            model/task=${model_task} \
            model.encoder.uses_torch_hub=false \
            model.pretrained="${PRETRAINED}" \
            benchmark_protocol=${BENCHMARK_PROTOCOL} \
            model.pred_head.cfg_config.cfg_inference_enabled=true \
            model.pred_head.cfg_config.ray_guidance_scale=${ray_scale} \
            model.pred_head.cfg_config.depth_guidance_scale=${depth_scale} \
            ${SELECTED_INFERENCE_STEPS:+model.pred_head.scheduler.num_inference_steps=${SELECTED_INFERENCE_STEPS}} \
            hydra.run.dir='${root_experiments_dir}/mapanything/benchmarking/'"${RESULT_ROOT_NAME}"'/dense_'"${num_views}"'_view/'"${ckpt_tag}"'/'"${model_task}"'/'"${result_dir}" \
            ${EXTRA_ARGS}

        echo "  Finished ${dataset} | num_views=${num_views} | task=${model_task} | scale=${scale_dir} | steps=${SELECTED_INFERENCE_STEPS:-default}"
    done
}

echo "PRETRAINED=${PRETRAINED}"
echo "MODEL_KEY=${MODEL_KEY}"
echo "BENCHMARK_PROTOCOL=${BENCHMARK_PROTOCOL}"
echo "NUM_WORKERS=${NUM_WORKERS}"
echo "GPU_LIST=${GPU_LIST[*]}"
echo "SELECTED_TASK=${SELECTED_TASK:-<all>}"
echo "SELECTED_TASKS=${SELECTED_TASKS:-<all>}"
echo "SELECTED_SCALE_TAG=${SELECTED_SCALE_TAG:-<all>}"
echo "SELECTED_GPU=${SELECTED_GPU:-<auto>}"
echo "SELECTED_NUM_VIEWS=${SELECTED_NUM_VIEWS:-<all>}"
echo "SELECTED_INFERENCE_STEPS=${SELECTED_INFERENCE_STEPS:-<default>}"
echo "Task-aware CFG sweep is enabled."
if [[ -n "${CFG_SCALE_TABLE_SPECS_RAW:-}" ]]; then
    echo "Using override CFG_SCALE_TABLE_SPECS_RAW=${CFG_SCALE_TABLE_SPECS_RAW}"
else
    echo "Default task-specific sweep tables:"
    echo "  images_only / posed_only -> ${DEFAULT_SCALE_TABLE_IMAGES_ONLY[*]}"
    echo "  intrinsic_only / intrinsic+pose -> ${DEFAULT_SCALE_TABLE_RAY_ONLY[*]}"
    echo "  depth_only -> ${DEFAULT_SCALE_TABLE_DEPTH_ONLY[*]}"
    echo "  intrinsic+depth / intrinsic+pose+depth -> ${DEFAULT_SCALE_TABLE_RAY_DEPTH[*]}"
fi

job_index=0
running_jobs=0

for model_task in "${ALL_TASKS[@]}"; do
    if [[ -n "${SELECTED_TASK}" && "${model_task}" != "${SELECTED_TASK}" ]]; then
        continue
    fi

    if ! task_is_in_selected_tasks "${model_task}"; then
        continue
    fi

    load_scale_specs_for_task "${model_task}"
    echo "Scale table for task=${model_task}:"
    for spec in "${CFG_SCALE_TABLE_SPECS[@]}"; do
        IFS=':' read -r ray_scale depth_scale <<< "${spec}"
        echo "  - ray=${ray_scale} depth=${depth_scale} -> $(build_scale_dir_name "${ray_scale}" "${depth_scale}")"
    done

    for spec in "${CFG_SCALE_TABLE_SPECS[@]}"; do
        IFS=':' read -r ray_scale depth_scale <<< "${spec}"
        if ! scale_matches_filter "${ray_scale}" "${depth_scale}" "${SELECTED_SCALE_TAG}"; then
            continue
        fi

        gpu_id=${GPU_LIST[$((job_index % MAX_PARALLEL))]}
        run_spec "${gpu_id}" "${model_task}" "${ray_scale}" "${depth_scale}" &

        running_jobs=$((running_jobs + 1))
        job_index=$((job_index + 1))

        if [ "${running_jobs}" -ge "${MAX_PARALLEL}" ]; then
            wait -n
            running_jobs=$((running_jobs - 1))
        fi
    done
done

wait
echo "====== All v15 dense_n_view CFG sweep tasks completed ======"

# Examples:
# GPUS="2 3 4 5 6 7 1" bash /xs-train-nas/jxs/LC/mapanything0331/bash_scripts/benchmark/dense_n_view/mapa_gd_fm_v14.sh
# bash /xs-train-nas/jxs/LC/mapanything0331/bash_scripts/benchmark/dense_n_view/mapa_gd_fm_v14.sh "" intrinsic+pose+depth
# bash /xs-train-nas/jxs/LC/mapanything0331/bash_scripts/benchmark/dense_n_view/mapa_gd_fm_v14.sh "" intrinsic+pose+depth cfg_scales__ray_2p0__depth_1p5
# bash /xs-train-nas/jxs/LC/mapanything0331/bash_scripts/benchmark/dense_n_view/mapa_gd_fm_v14.sh "" intrinsic+pose+depth 6
# CFG_SCALE_TABLE_SPECS_RAW="1.0:1.0;1.5:1.0;2.0:1.5" \
# bash /xs-train-nas/jxs/LC/mapanything0331/bash_scripts/benchmark/dense_n_view/mapa_gd_fm_v14.sh

# GPUS="7 6 5 4" \
# SELECTED_NUM_VIEWS=4 \
# SELECTED_INFERENCE_STEPS=1 \
# bash /xs-train-nas/jxs/LC/mapanything0331/bash_scripts/benchmark/dense_n_view/mapa_gd_fm_v15.sh

# SELECTED_NUM_VIEWS=4 bash /xs-train-nas/jxs/LC/mapanything0331/bash_scripts/benchmark/dense_n_view/mapa_gd_fm_v14.sh

# SELECTED_NUM_VIEWS=4 \
# SELECTED_INFERENCE_STEPS=2 \
# bash /xs-train-nas/jxs/LC/mapanything0331/bash_scripts/benchmark/dense_n_view/mapa_gd_fm_v14.sh

# bash /xs-train-nas/jxs/LC/mapanything0331/bash_scripts/benchmark/dense_n_view/mapa_gd_fm_v14.sh "" intrinsic+pose+depth cfg_scale_1p0 7

# SELECTED_NUM_VIEWS=4 \
# SELECTED_INFERENCE_STEPS=1 \
# bash /xs-train-nas/jxs/LC/mapanything0331/bash_scripts/benchmark/dense_n_view/mapa_gd_fm_v15.sh "" intrinsic+pose  7

# Run all 7 tasks on GPUs 1,2,3 for 4-view benchmark; jobs are queued automatically per available GPU.
# GPUS="1 2 3" \
# SELECTED_NUM_VIEWS=4 \
# bash /xs-train-nas/jxs/LC/mapanything/bash_scripts/benchmark/dense_n_view/mapa_gd_fm_v15.sh

# Run a selected subset of tasks on GPUs 1,2,3 for 4-view benchmark.
# GPUS="1 2 3" \
# SELECTED_NUM_VIEWS=4 \
# SELECTED_TASKS="intrinsic+depth intrinsic+pose posed_only intrinsic+pose+depth" \
# bash /xs-train-nas/jxs/LC/mapanything/bash_scripts/benchmark/dense_n_view/mapa_gd_fm_v15.sh
