#!/bin/bash
# Geometric Condition Obedience Benchmark
# Runs CCT / CST / NRT / CPT across all configured input combinations.
#
# Usage:
#   bash bash_scripts/benchmark/dense_n_view/mapa_4v_obedience.sh [CKPT_PATH]
#
# Environment overrides:
#   NUM_WORKERS      data-loader workers (default: 12)
#   EXTRA_ARGS       additional hydra overrides, e.g.:
#                      EXTRA_ARGS="combinations=[{name:calib,model_kwargs:{use_calibration:true,...},perturb_conditions:[calibration]}]"
#                    or to restrict to a subset of combinations, pass the override directly.

export HYDRA_FULL_ERROR=1
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0}

DEFAULT_PRETRAINED='${root_experiments_dir}/mapanything/baseline/mapa_vitb_curri_4v_bmvs_32ipg_4g_nw12_20260329_150509/checkpoint-best.pth'
PRETRAINED=${1:-${PRETRAINED:-${DEFAULT_PRETRAINED}}}

MODEL_KEY=${MODEL_KEY:-mapanything_vitb_8layers_baseline}
MODEL_TASK=${MODEL_TASK:-aug_training}
NUM_WORKERS=${NUM_WORKERS:-12}
RUN_TAG=${RUN_TAG:-obedience_all_combos}
EXTRA_ARGS=${EXTRA_ARGS:-}

ckpt_name=$(basename $(dirname "${PRETRAINED/\$\{root_experiments_dir\}/placeholder}"))

batch_sizes_and_views=(
    "10 2 benchmark_518_eth3d"
    "10 4 benchmark_518_eth3d"
    "10 8 benchmark_518_eth3d"
    "5 16 benchmark_518_eth3d"
)

for combo in "${batch_sizes_and_views[@]}"; do
    read -r batch_size num_views dataset <<< "$combo"
    echo "Running obedience benchmark: $dataset  views=$num_views  batch=$batch_size"
    python3 \
        benchmarking/obedience/benchmark.py \
        machine=local \
        dataset=$dataset \
        dataset.num_workers=${NUM_WORKERS} \
        dataset.num_views=$num_views \
        batch_size=$batch_size \
        model=${MODEL_KEY} \
        model/task=${MODEL_TASK} \
        model.encoder.uses_torch_hub=false \
        model.pretrained="${PRETRAINED}" \
        hydra.run.dir='${root_experiments_dir}/mapanything/benchmarking/obedience/'"${num_views}"'_view/'"${ckpt_name}"'/'"${RUN_TAG}" \
        ${EXTRA_ARGS}
    echo "Finished: $dataset  views=$num_views"
done
