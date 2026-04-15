#!/bin/bash

set -euo pipefail

NUM_GPUS=${1:-}
RUN_DIR_ARG=${2:-}

if [ -z "${NUM_GPUS}" ]; then
    echo "Usage: bash $0 <num_gpus> [run_dir]"
    echo "Example (new run): bash $0 8"
    echo "Example (resume):  bash $0 8 /path/to/existing_run_dir"
    exit 1
fi

NUM_WORKERS=${NUM_WORKERS:-12}
IMG_PER_GPU=${IMG_PER_GPU:-30}
EPOCHS=${EPOCHS:-50}
WARMUP_EPOCHS=${WARMUP_EPOCHS:-5}
KEEP_FREQ=${KEEP_FREQ:-200}
LIGHT_KEEP_FREQ=${LIGHT_KEEP_FREQ:-5}
LIGHT_KEEP_START_EPOCH=${LIGHT_KEEP_START_EPOCH:-35}
MASTER_PORT=${MASTER_PORT:-29500}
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
    OUTPUT_DIR='${root_experiments_dir}/mapanything/flow_matching_head_v12_calib_depth_unet_4gpu/mapa_gd_fm_v12_calib_depth_unet_bmvs_10k500val_'"${IMG_PER_GPU}"'ipg_'"${NUM_GPUS}"'g_nw'"${NUM_WORKERS}"'_'"${TIMESTAMP}"
    RESUME_OVERRIDE=()
    echo "Starting a fresh run at: ${OUTPUT_DIR}"
fi

echo "Output dir: ${OUTPUT_DIR}"

torchrun --master_port "${MASTER_PORT}" --nproc_per_node "${NUM_GPUS}" \
    scripts/train.py \
    machine=local \
    dataset=bmvs_518_many_ar_10k_500val \
    dataset.num_workers="${NUM_WORKERS}" \
    dataset.num_views=4 \
    loss=fm_dense_v12_calib_depth_unet \
    model=mapanything_gd_fm_v12_calib_depth_unet \
    model/task=aug_training \
    model.encoder.uses_torch_hub=false \
    model.info_sharing.module_args.gradient_checkpointing=false \
    model.pred_head.gradient_checkpointing=true \
    train_params=lower_encoder_lr \
    train_params.epochs="${EPOCHS}" \
    train_params.warmup_epochs="${WARMUP_EPOCHS}" \
    train_params.keep_freq="${KEEP_FREQ}" \
    train_params.light_keep_freq="${LIGHT_KEEP_FREQ}" \
    train_params.light_keep_start_epoch="${LIGHT_KEEP_START_EPOCH}" \
    train_params.max_num_of_imgs_per_gpu="${IMG_PER_GPU}" \
    hydra.run.dir="${OUTPUT_DIR}" \
    "${RESUME_OVERRIDE[@]}"

# Example:
# MASTER_PORT=29612 CUDA_VISIBLE_DEVICES=0,1,2,3 bash \
# /xs-train-nas/jxs/LC/mapanything/bash_scripts/train/examples/mapa_gd_fm_v12_calib_depth_unet_bmvs_4v_aug_dev.sh 4 \
# /xs-train-nas/jxs/LC/experiments/mapanything/flow_matching_head_v12_calib_depth_unet_4gpu/mapa_gd_fm_v12_calib_depth_unet_bmvs_10k500val_30ipg_4g_nw12_20260412_043223
#
# CUDA_VISIBLE_DEVICES=0,1,2,3 bash \
# /xs-train-nas/jxs/LC/mapanything/bash_scripts/train/examples/mapa_gd_fm_v12_calib_depth_unet_bmvs_4v_aug_dev.sh 4
