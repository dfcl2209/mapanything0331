#!/bin/bash
export HYDRA_FULL_ERROR=1

SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)

CALIB_PERTURB_SCALE=${CALIB_PERTURB_SCALE:-0.05}
SCALE_TAG=${CALIB_PERTURB_SCALE//./p}
USER_EXTRA_ARGS=${EXTRA_ARGS:-}

export MODEL_KEY=${MODEL_KEY:-mapanything_vitb_8layers_baseline}
export MODEL_TASK=${MODEL_TASK:-calibrated_sfm}
export BENCHMARK_PROTOCOL=${BENCHMARK_PROTOCOL:-task_config}
export RUN_TAG=${RUN_TAG:-calibrated_sfm_wrongcalib_${SCALE_TAG}}
export EXTRA_ARGS="perturb_calibration=true calibration_perturb_scale=${CALIB_PERTURB_SCALE} perturb_pose=false ${USER_EXTRA_ARGS}"

if [ $# -gt 0 ]; then
    bash "${SCRIPT_DIR}/mapa_4v.sh" "$1"
else
    bash "${SCRIPT_DIR}/mapa_4v.sh"
fi
