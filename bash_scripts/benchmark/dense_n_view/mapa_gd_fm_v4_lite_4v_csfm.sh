#!/bin/bash
export HYDRA_FULL_ERROR=1

SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)

export MODEL_KEY=${MODEL_KEY:-mapanything_gd_fm_v4_lite}
export MODEL_TASK=${MODEL_TASK:-calibrated_sfm}
export BENCHMARK_PROTOCOL=${BENCHMARK_PROTOCOL:-task_config}
export RUN_TAG=${RUN_TAG:-calibrated_sfm_clean}

bash "${SCRIPT_DIR}/mapa_gd_fm_v4_lite_4v.sh" "$@"
