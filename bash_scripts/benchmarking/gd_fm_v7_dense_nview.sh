#!/bin/bash

set -euo pipefail

SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
PROJECT_ROOT=$(cd "${SCRIPT_DIR}/../.." && pwd)

pretrained=${1:-${PRETRAINED:-}}
if [ -z "${pretrained}" ]; then
    echo "Usage: bash $0 <checkpoint_path>"
    exit 1
fi

cd "${PROJECT_ROOT}"

# Under `model/task=full_geometry_eval`, `task_config` is already the
# deterministic `image + intrinsics + extrinsics` setting:
# overall_prob=1, dropout_prob=0, ray_dirs_prob=1, cam_prob=1.
CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0} \
MODEL_TASK=full_geometry_eval \
BENCHMARK_PROTOCOL=task_config \
RUN_TAG=image_intrinsics_pose \
bash bash_scripts/benchmark/dense_n_view/mapa_gd_fm_v7_4v.sh "${pretrained}"

CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0} \
MODEL_TASK=full_geometry_eval \
BENCHMARK_PROTOCOL=force_calib_only \
RUN_TAG=image_intrinsics \
bash bash_scripts/benchmark/dense_n_view/mapa_gd_fm_v7_4v.sh "${pretrained}"

CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0} \
MODEL_TASK=full_geometry_eval \
BENCHMARK_PROTOCOL=images_only \
RUN_TAG=image_only \
bash bash_scripts/benchmark/dense_n_view/mapa_gd_fm_v7_4v.sh "${pretrained}"
