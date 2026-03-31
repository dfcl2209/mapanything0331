#!/bin/bash

NUM_GPUS=$1

if [ -z "${NUM_GPUS}" ]; then
    echo "Usage: bash $0 <num_gpus>"
    exit 1
fi

export HYDRA_FULL_ERROR=1

torchrun --nproc_per_node ${NUM_GPUS} \
    scripts/train.py \
    machine=local \
    dataset=bmvs_518_many_ar_48ipg_8g \
    dataset.num_workers=12 \
    dataset.num_views=4 \
    loss=fm_dense_v1_cfg_ablation \
    model=mapanything_gd_fm_v1 \
    model/task=aug_training \
    model.encoder=dinov2_base \
    model.encoder.uses_torch_hub=false \
    model.pred_head.cond.cfg.only_drop_when_condition_missing=false \
    model.pred_head.cond.cfg.train_condition_dropout_prob=0.1 \
    train_params=lower_encoder_lr \
    train_params.epochs=100 \
    train_params.warmup_epochs=10 \
    train_params.keep_freq=200 \
    train_params.max_num_of_imgs_per_gpu=16 \
    hydra.run.dir='${root_experiments_dir}/mapanything/training_examples/gd_fm_v1_bmvs_4v_16ipg_7g_cfg_'$(date +%Y%m%d_%H%M%S)
