#!/bin/bash
export HYDRA_FULL_ERROR=1

SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)

export MODEL_KEY=${MODEL_KEY:-mapanything_vitb_8layers_baseline}
export MODEL_TASK=${MODEL_TASK:-full_geometry_eval}
export BENCHMARK_PROTOCOL=${BENCHMARK_PROTOCOL:-task_config}
export RUN_TAG=${RUN_TAG:-full_geometry_eval}

if [ $# -gt 0 ]; then
    bash "${SCRIPT_DIR}/mapa_4v.sh" "$1"
else
    bash "${SCRIPT_DIR}/mapa_4v.sh"
fi
