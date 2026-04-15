#!/bin/bash

set -euo pipefail

SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
PROJECT_ROOT=$(cd "${SCRIPT_DIR}/../.." && pwd)

PRETRAINED=${1:-${PRETRAINED:-}}
if [ -z "${PRETRAINED}" ]; then
    echo "Usage: bash $0 <checkpoint-best.pth>"
    exit 1
fi

cd "${PROJECT_ROOT}"

MODEL_KEY=${MODEL_KEY:-mapanything_gd_fm_v13_cfg}
MODEL_TASK=${MODEL_TASK:-aug_training}
DATASET_NAME=${DATASET_NAME:-bmvs_518_many_ar_10k_500val}
BENCHMARK_PROTOCOL=${BENCHMARK_PROTOCOL:-task_config}
NUM_VIEWS=${NUM_VIEWS:-4}
NUM_WORKERS=${NUM_WORKERS:-12}
BATCH_SIZE=${BATCH_SIZE:-10}
AMP=${AMP:-1}
AMP_DTYPE=${AMP_DTYPE:-bf16}
DRY_RUN=${DRY_RUN:-0}

CFG_GUIDANCE_HEADS_RAW=${CFG_GUIDANCE_HEADS:-${CFG_GUIDANCE_SCALE_KEYS:-"ray depth"}}
CFG_GUIDANCE_HEADS_RAW=${CFG_GUIDANCE_HEADS_RAW//,/ }
read -r -a CFG_GUIDANCE_HEADS <<< "${CFG_GUIDANCE_HEADS_RAW}"
if [ ${#CFG_GUIDANCE_HEADS[@]} -eq 0 ]; then
    echo "CFG_GUIDANCE_HEADS must contain at least one head name."
    exit 1
fi

CFG_SWEEP_MODE=${CFG_SWEEP_MODE:-shared}
CFG_SCALES_RAW=${CFG_SCALES:-"1.0 1.5 2.0 3.0"}
read -r -a CFG_SCALES <<< "${CFG_SCALES_RAW}"
CFG_SWEEP_SPECS_RAW=${CFG_SWEEP_SPECS:-}
CFG_SWEEP_SPECS_RAW=${CFG_SWEEP_SPECS_RAW//;/ }

GPU_IDS_RAW=${GPU_IDS:-${CUDA_VISIBLE_DEVICES:-0}}
GPU_IDS_RAW=${GPU_IDS_RAW//,/ }
read -r -a GPU_IDS <<< "${GPU_IDS_RAW}"
if [ ${#GPU_IDS[@]} -eq 0 ]; then
    GPU_IDS=(0)
fi
MAX_PARALLEL=${#GPU_IDS[@]}

ckpt_parent_name=$(basename "$(dirname "${PRETRAINED}")")
ckpt_file_name=$(basename "${PRETRAINED}")
ckpt_file_stem="${ckpt_file_name%.*}"
ckpt_tag="${ckpt_parent_name}/${ckpt_file_stem}"

RUN_ROOT=${RUN_ROOT:-/xs-train-nas/jxs/LC/experiments/mapanything/benchmarking/generative_dense_v14_val_scale_sweep/${ckpt_tag}}
mkdir -p "${RUN_ROOT}"

format_scale_tag() {
    local value=$1
    echo "${value}" | tr '.-' 'pm'
}

upper_env_name() {
    local key=$1
    local upper_key=${key^^}
    echo "${upper_key//-/_}"
}

build_shared_spec() {
    local shared_scale=$1
    local parts=()
    local head_key
    for head_key in "${CFG_GUIDANCE_HEADS[@]}"; do
        parts+=("${head_key}=${shared_scale}")
    done
    local joined
    local old_ifs=${IFS}
    IFS=,
    joined="${parts[*]}"
    IFS=${old_ifs}
    echo "${joined}"
}

build_output_dir_name() {
    local scale_spec=$1
    local scale_pairs=()
    read -r -a scale_pairs <<< "$(echo "${scale_spec}" | tr ',' ' ')"

    if [ ${#scale_pairs[@]} -eq 0 ]; then
        echo "cfg_scales"
        return 0
    fi

    if [ "${CFG_SWEEP_MODE}" = "shared" ] \
        && [ ${#CFG_GUIDANCE_HEADS[@]} -eq 2 ] \
        && [ "${CFG_GUIDANCE_HEADS[0]}" = "ray" ] \
        && [ "${CFG_GUIDANCE_HEADS[1]}" = "depth" ]; then
        local ray_scale=${scale_pairs[0]#*=}
        local depth_scale=${scale_pairs[1]#*=}
        if [ "${ray_scale}" = "${depth_scale}" ]; then
            echo "cfg_scale_$(format_scale_tag "${ray_scale}")"
            return 0
        fi
    fi

    local dir_name="cfg_scales"
    local scale_pair head_key head_scale scale_tag
    for scale_pair in "${scale_pairs[@]}"; do
        head_key=${scale_pair%%=*}
        head_scale=${scale_pair#*=}
        scale_tag=$(format_scale_tag "${head_scale}")
        dir_name="${dir_name}__${head_key}_${scale_tag}"
    done

    echo "${dir_name}"
}

CFG_SCALE_SPECS=()

append_cartesian_specs() {
    local head_index=$1
    local prefix=$2

    if [ "${head_index}" -ge "${#CFG_GUIDANCE_HEADS[@]}" ]; then
        CFG_SCALE_SPECS+=("${prefix#,}")
        return 0
    fi

    local head_key=${CFG_GUIDANCE_HEADS[$head_index]}
    local env_key
    env_key=$(upper_env_name "${head_key}")
    local env_var_name="${env_key}_CFG_SCALES"
    local scales_raw=${!env_var_name:-}
    if [ -z "${scales_raw}" ]; then
        echo "Missing ${env_var_name} for CFG_SWEEP_MODE=cartesian."
        exit 1
    fi

    local head_scales=()
    read -r -a head_scales <<< "${scales_raw}"
    if [ ${#head_scales[@]} -eq 0 ]; then
        echo "${env_var_name} must contain at least one scale."
        exit 1
    fi

    local scale
    for scale in "${head_scales[@]}"; do
        append_cartesian_specs \
            $((head_index + 1)) \
            "${prefix},${head_key}=${scale}"
    done
}

build_scale_specs() {
    case "${CFG_SWEEP_MODE}" in
        shared)
            if [ ${#CFG_SCALES[@]} -eq 0 ]; then
                echo "CFG_SCALES must contain at least one scale for CFG_SWEEP_MODE=shared."
                exit 1
            fi
            local shared_scale
            for shared_scale in "${CFG_SCALES[@]}"; do
                CFG_SCALE_SPECS+=("$(build_shared_spec "${shared_scale}")")
            done
            ;;
        cartesian)
            append_cartesian_specs 0 ""
            ;;
        explicit)
            if [ -z "${CFG_SWEEP_SPECS_RAW}" ]; then
                echo "CFG_SWEEP_SPECS must be provided for CFG_SWEEP_MODE=explicit."
                exit 1
            fi
            read -r -a CFG_SCALE_SPECS <<< "${CFG_SWEEP_SPECS_RAW}"
            ;;
        *)
            echo "Unsupported CFG_SWEEP_MODE=${CFG_SWEEP_MODE}. Use shared, cartesian, or explicit."
            exit 1
            ;;
    esac
}

launch_job() {
    local gpu_id=$1
    local scale_spec=$2

    local scale_pairs=()
    read -r -a scale_pairs <<< "$(echo "${scale_spec}" | tr ',' ' ')"
    local output_dir="${RUN_ROOT}/$(build_output_dir_name "${scale_spec}")"

    local scale_summary=()
    local hydra_args=(
        machine=local
        dataset=${DATASET_NAME}
        dataset.num_workers=${NUM_WORKERS}
        dataset.num_views=${NUM_VIEWS}
        batch_size=${BATCH_SIZE}
        amp=${AMP}
        amp_dtype=${AMP_DTYPE}
        model=${MODEL_KEY}
        model/task=${MODEL_TASK}
        model.encoder.uses_torch_hub=false
        model.pretrained="${PRETRAINED}"
        benchmark_protocol=${BENCHMARK_PROTOCOL}
        model.pred_head.cfg_config.cfg_inference_enabled=true
        hydra.run.dir="${output_dir}"
    )

    local scale_pair head_key head_scale
    for scale_pair in "${scale_pairs[@]}"; do
        head_key=${scale_pair%%=*}
        head_scale=${scale_pair#*=}
        scale_summary+=("${head_key}=${head_scale}")
        hydra_args+=("model.pred_head.cfg_config.${head_key}_guidance_scale=${head_scale}")
    done

    echo "[launch] gpu=${gpu_id} output_dir=${output_dir} ${scale_summary[*]}"

    if [ "${DRY_RUN}" = "1" ]; then
        return 0
    fi

    CUDA_VISIBLE_DEVICES=${gpu_id} \
    python3 \
        benchmarking/dense_n_view/benchmark.py \
        "${hydra_args[@]}"
}

build_scale_specs

echo "CFG_SWEEP_MODE=${CFG_SWEEP_MODE}"
echo "CFG_GUIDANCE_HEADS=${CFG_GUIDANCE_HEADS[*]}"
echo "num_cfg_specs=${#CFG_SCALE_SPECS[@]}"

running_jobs=0
job_index=0

for cfg_scale_spec in "${CFG_SCALE_SPECS[@]}"; do
    gpu_id=${GPU_IDS[$((job_index % MAX_PARALLEL))]}

    launch_job "${gpu_id}" "${cfg_scale_spec}" &

    running_jobs=$((running_jobs + 1))
    job_index=$((job_index + 1))

    if [ "${running_jobs}" -ge "${MAX_PARALLEL}" ]; then
        wait -n
        running_jobs=$((running_jobs - 1))
    fi
done

wait

echo "All v14 cfg-scale sweep jobs finished."
echo "Results root: ${RUN_ROOT}"
