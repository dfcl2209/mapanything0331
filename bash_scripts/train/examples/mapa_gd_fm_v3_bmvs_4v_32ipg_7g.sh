#!/bin/bash

NUM_GPUS=$1

if [ -z "${NUM_GPUS}" ]; then
    echo "Usage: bash $0 <num_gpus>"
    exit 1
fi

NUM_WORKERS=${NUM_WORKERS:-12}
IMG_PER_GPU=${IMG_PER_GPU:-32}
EPOCHS=${EPOCHS:-35}
WARMUP_EPOCHS=${WARMUP_EPOCHS:-5}
COND_DROP_PROB=${COND_DROP_PROB:-0.1}

export HYDRA_FULL_ERROR=1
export PYTORCH_CUDA_ALLOC_CONF=${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}

TIMESTAMP=$(date +%Y%m%d_%H%M%S)
COND_DROP_TAG=${COND_DROP_PROB//./p}

torchrun --nproc_per_node ${NUM_GPUS} \
    scripts/train.py \
    machine=local \
    dataset=bmvs_518_many_ar_48ipg_8g \
    dataset.num_workers=${NUM_WORKERS} \
    dataset.num_views=4 \
    loss=fm_dense_v2 \
    model=mapanything_gd_fm_v2 \
    model/task=aug_training \
    model.encoder.uses_torch_hub=false \
    model.info_sharing.module_args.gradient_checkpointing=false \
    model.pred_head.gradient_checkpointing=true \
    model.pred_head.cond.cfg.only_drop_when_condition_missing=false \
    model.pred_head.cond.cfg.train_condition_dropout_prob=${COND_DROP_PROB} \
    train_params=lower_encoder_lr \
    train_params.epochs=${EPOCHS} \
    train_params.warmup_epochs=${WARMUP_EPOCHS} \
    train_params.keep_freq=200 \
    train_params.max_num_of_imgs_per_gpu=${IMG_PER_GPU} \
    hydra.run.dir='${root_experiments_dir}/mapanything/flow_matching_head/gd_fm_v3_bmvs_4v_'"${IMG_PER_GPU}"'ipg_'"${NUM_GPUS}"'g_nw'"${NUM_WORKERS}"'_cdrop'"${COND_DROP_TAG}"'_'"${TIMESTAMP}"
