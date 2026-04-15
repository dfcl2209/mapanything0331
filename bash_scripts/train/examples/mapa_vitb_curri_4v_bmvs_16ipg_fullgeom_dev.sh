#!/bin/bash

set -euo pipefail

NUM_GPUS=${1:-}
RUN_DIR_ARG=${2:-}

if [ -z "${NUM_GPUS}" ]; then
    echo "Usage: bash $0 <num_gpus> [run_dir]"
    echo "Example (new run): bash $0 6"
    echo "Example (resume):  bash $0 6 /path/to/existing_run_dir"
    exit 1
fi

NUM_WORKERS=${NUM_WORKERS:-12}
IMG_PER_GPU=${IMG_PER_GPU:-32}
RUN_DIR=${RUN_DIR:-${RUN_DIR_ARG}}

export HYDRA_FULL_ERROR=1
export PYTORCH_CUDA_ALLOC_CONF=${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}

if [ -n "${RUN_DIR}" ]; then
    OUTPUT_DIR=${RUN_DIR}
    mkdir -p "${OUTPUT_DIR}"

    RESUME_OVERRIDE=()
    if [ -f "${OUTPUT_DIR}/checkpoint-last.pth" ]; then
        echo "Resuming training from: ${OUTPUT_DIR}/checkpoint-last.pth"
        RESUME_OVERRIDE+=(train_params.resume=true)
    else
        echo "Starting a fresh run at: ${OUTPUT_DIR}"
    fi
else
    TIMESTAMP=$(date +%Y%m%d_%H%M%S)
    OUTPUT_DIR='${root_experiments_dir}/mapanything/baseline_fullgeom_dev/mapa_vitb_curri_4v_bmvs_10k500val_'"${IMG_PER_GPU}"'ipg_'"${NUM_GPUS}"'g_nw'"${NUM_WORKERS}"'_'"${TIMESTAMP}"
    RESUME_OVERRIDE=()
    echo "Starting a fresh run at: ${OUTPUT_DIR}"
fi

echo "Output dir: ${OUTPUT_DIR}"

torchrun --nproc_per_node "${NUM_GPUS}" \
    scripts/train.py \
    machine=local \
    dataset=bmvs_518_many_ar_10k_500val \
    dataset.num_workers="${NUM_WORKERS}" \
    dataset.num_views=4 \
    loss=overall_loss_highpm_plus_rel_pose \
    model=mapanything_vitb_8layers_baseline \
    model/task=full_geometry_train \
    model.encoder.uses_torch_hub=false \
    train_params=lower_encoder_lr \
    train_params.epochs=50 \
    train_params.warmup_epochs=5 \
    train_params.keep_freq=200 \
    train_params.light_keep_freq=5 \
    train_params.light_keep_start_epoch=35 \
    train_params.max_num_of_imgs_per_gpu="${IMG_PER_GPU}" \
    hydra.run.dir="${OUTPUT_DIR}" \
    "${RESUME_OVERRIDE[@]}"

# CUDA_VISIBLE_DEVICES=1,2,3,4 bash /xs-train-nas/jxs/LC/mapanything0331/bash_scripts/train/examples/mapa_vitb_curri_4v_bmvs_16ipg_fullgeom_dev.sh 4
