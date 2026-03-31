#!/bin/bash
export HYDRA_FULL_ERROR=1
export CUDA_VISIBLE_DEVICES=0

pretrained='${root_experiments_dir}/mapanything/baseline/mapa_vitb_curri_4v_bmvs_32ipg_4g_nw12_20260329_150509/checkpoint-best.pth'
ckpt_name=$(basename $(dirname "${pretrained/\$\{root_experiments_dir\}/placeholder}"))

batch_sizes_and_views=(
    "10 2 benchmark_518_eth3d"
    "10 4 benchmark_518_eth3d"
    "10 8 benchmark_518_eth3d"
    "5 16 benchmark_518_eth3d"
)

for combo in "${batch_sizes_and_views[@]}"; do
    read -r batch_size num_views dataset <<< "$combo"
    echo "Running $dataset with batch_size=$batch_size and num_views=$num_views"
    python3 \
        benchmarking/dense_n_view/benchmark.py \
        machine=local \
        dataset=$dataset \
        dataset.num_workers=12 \
        dataset.num_views=$num_views \
        batch_size=$batch_size \
        model=mapanything_vitb_8layers_baseline \
        model/task=aug_training \
        model.encoder.uses_torch_hub=false \
        model.pretrained="${pretrained}" \
        hydra.run.dir='${root_experiments_dir}/mapanything/benchmarking/dense_'"${num_views}"'_view/'"${ckpt_name}"
    echo "Finished $dataset with batch_size=$batch_size and num_views=$num_views"
done