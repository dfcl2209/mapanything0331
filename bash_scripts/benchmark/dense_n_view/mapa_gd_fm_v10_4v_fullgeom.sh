#!/bin/bash
export HYDRA_FULL_ERROR=1

SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)

export MODEL_KEY=${MODEL_KEY:-mapanything_gd_fm_v10_depthmidinject_lowmem}
export MODEL_TASK=${MODEL_TASK:-full_geometry_eval}
export BENCHMARK_PROTOCOL=${BENCHMARK_PROTOCOL:-task_config}
export RUN_TAG=${RUN_TAG:-full_geometry_eval}

bash "${SCRIPT_DIR}/mapa_gd_fm_v10_4v.sh" "$@"
