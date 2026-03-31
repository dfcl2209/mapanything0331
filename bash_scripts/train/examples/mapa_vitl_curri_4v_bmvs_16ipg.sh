#!/bin/bash

NUM_GPUS=$1
NUM_WORKERS=12
IMG_PER_GPU=16

export HYDRA_FULL_ERROR=1

torchrun --nproc_per_node ${NUM_GPUS} \
    scripts/train.py \
    machine=local \
    dataset=bmvs_518_many_ar_48ipg_8g \
    dataset.num_workers=${NUM_WORKERS} \
    dataset.num_views=4 \
    loss=overall_loss_highpm_plus_rel_pose \
    model=mapanything_vitl_8layers_baseline \
    model/task=aug_training \
    model.encoder.uses_torch_hub=false \
    model.encoder.gradient_checkpointing=true \
    train_params=lower_encoder_lr \
    train_params.epochs=100 \
    train_params.warmup_epochs=10 \
    train_params.keep_freq=200 \
    train_params.max_num_of_imgs_per_gpu=${IMG_PER_GPU} \
    hydra.run.dir="${root_experiments_dir}/mapanything/baseline/mapa_vitl_curri_4v_bmvs_${IMG_PER_GPU}ipg_${NUM_GPUS}g_nw${NUM_WORKERS}_$(date +%Y%m%d_%H%M%S)"