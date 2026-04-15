#!/bin/bash

NUM_GPUS=$1
NUM_WORKERS=12
IMG_PER_GPU=32

export HYDRA_FULL_ERROR=1

TIMESTAMP=$(date +%Y%m%d_%H%M%S)

torchrun --nproc_per_node ${NUM_GPUS}  --master_port 29611 \
    scripts/train.py \
    machine=local \
    dataset=bmvs_518_many_ar_10k_500val \
    dataset.num_workers=${NUM_WORKERS} \
    dataset.num_views=4 \
    loss=overall_loss_highpm_plus_rel_pose \
    model=mapanything_vitb_8layers_baseline \
    model/task=aug_training \
    model.encoder.uses_torch_hub=false \
    train_params=lower_encoder_lr \
    train_params.epochs=35 \
    train_params.warmup_epochs=5 \
    train_params.keep_freq=200 \
    train_params.max_num_of_imgs_per_gpu=${IMG_PER_GPU} \
    hydra.run.dir='${root_experiments_dir}/mapanything/baseline_dev/mapa_vitb_curri_4v_bmvs_10k500val_'"${IMG_PER_GPU}"'ipg_'"${NUM_GPUS}"'g_nw'"${NUM_WORKERS}"'_'"${TIMESTAMP}"

# CUDA_VISIBLE_DEVICES=4,5,6,7 bash /xs-train-nas/jxs/LC/mapanything/bash_scripts/train/examples/mapa_vitb_curri_4v_bmvs_16ipg_dev.sh 4
