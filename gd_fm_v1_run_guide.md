# GD FM V1 运行说明

## 1. 环境准备

在服务器上先完成依赖安装，再执行训练或 benchmark：

```bash
pip install -e .
```

如果你是首次在新环境运行，至少要确保下面这些包能导入成功：

```bash
python -c "import hydra, einops, torch; import mapanything.models"
```

## 2. 训练

主训练脚本：

```bash
bash bash_scripts/train/examples/mapa_gd_fm_v1_bmvs_4v_16ipg_7g.sh 7
```

CFG ablation 训练脚本：

```bash
bash bash_scripts/train/examples/mapa_gd_fm_v1_bmvs_4v_16ipg_7g_cfg_ablation.sh 7
```

兼容脚本：

```bash
bash bash_scripts/train/examples/mapa_gd_fm_v1_bmvs_4v_16ipg.sh 7
```

主训练脚本当前固定的关键参数：

- `dataset=bmvs_518_many_ar_48ipg_8g`
- `dataset.num_views=4`
- `loss=fm_dense_v1`
- `model=mapanything_gd_fm_v1`
- `model/task=aug_training`
- `model.encoder=dinov2_base`
- `train_params.epochs=100`
- `train_params.warmup_epochs=10`
- `train_params.max_num_of_imgs_per_gpu=16`

最常需要调整的参数：

- GPU 数量：脚本第一个参数，例如 `7`
- 单卡图片数：改 `train_params.max_num_of_imgs_per_gpu`
- 视角数：改 `dataset.num_views`
- 数据集：改 `dataset=...`
- 训练时长：改 `train_params.epochs` 和 `train_params.warmup_epochs`
- 线程数：改 `dataset.num_workers`

推荐调整规则：

- 显存不够时，优先把 `train_params.max_num_of_imgs_per_gpu` 从 `16` 降到 `12 / 8 / 4`
- 数据吞吐不够时，再调 `dataset.num_workers`
- 想做 CFG dropout ablation，不要改主脚本，直接跑 `loss=fm_dense_v1_cfg_ablation`
- 想做 inference step ablation，改 `configs/model/pred_head/scheduler/flow_matching.yaml` 里的 `num_inference_steps`

## 3. Dense Benchmark

主 benchmark 脚本：

```bash
bash bash_scripts/benchmarking/gd_fm_v1_dense_nview.sh /path/to/checkpoint-best.pth
```

兼容 benchmark 脚本：

```bash
bash bash_scripts/benchmark/dense_n_view/mapa_gd_fm_v1_4v.sh /path/to/checkpoint-best.pth
```

这个脚本会默认跑：

- `2 views, batch_size=10`
- `4 views, batch_size=10`
- `8 views, batch_size=10`
- `16 views, batch_size=5`

最常需要调整的参数：

- checkpoint：脚本第一个参数
- 测试视角数：改脚本里的 `batch_sizes_and_views`
- benchmark 数据集：改每行里的 `benchmark_518_eth3d`
- dataloader 线程：改 `dataset.num_workers`

如果 8-view 或 16-view benchmark OOM，先把对应 `batch_size` 再降一档。

## 4. Profiling

显存和速度 profiling：

```bash
bash bash_scripts/benchmarking/gd_fm_v1_profile.sh /path/to/checkpoint-best.pth ./outputs/gd_fm_v1_profile
```

默认 profile `2 4 8 16` 视角，并同时带上 `--profile_v1` 做对比。

最常需要调整的参数：

- 输出目录：第二个参数
- 视角列表：改脚本里的 `--num_views`
- 是否对比旧版：删掉或保留 `--profile_v1`

## 5. COLMAP Demo

如果你要检查“images + intrinsics + poses”这条链路，可以直接跑：

```bash
bash bash_scripts/benchmarking/gd_fm_v1_colmap_demo.sh /path/to/colmap_scene ./outputs/gd_fm_v1_colmap_demo
```

输入目录必须包含：

- `images/`
- `sparse/`

默认会调用 `scripts/demo_inference_on_colmap_outputs.py`，并导出 COLMAP 格式结果。
这个 demo 脚本默认走 HuggingFace 模型加载，不读取你本地训练出来的 `.pth` checkpoint。

## 6. 这版实现里你最可能需要改的地方

如果你上服务器后想做实验，优先改这些：

1. `configs/model/pred_head/scheduler/flow_matching.yaml`
   当前主线是 `num_inference_steps: 1`，做 2-step 或 4-step ablation 就改这里。
2. `configs/model/pred_head/cond/cfg/cfg_hard_condition_v1.yaml`
   主线默认 `train_condition_dropout_prob: 0.0`，ablation 再改。
3. `configs/loss/fm_dense_v1.yaml`
   如果要调 generative aux loss 权重，改 `0.1 * GenerativeDenseAuxLoss()`
4. `bash_scripts/train/examples/mapa_gd_fm_v1_bmvs_4v_16ipg_7g.sh`
   如果服务器卡数、单卡显存、worker 数不同，优先改这个脚本。

## 7. 静态检查结论

最后一轮已经对齐并修过的关键点：

- dense raw 输出仍然保持 `(B*V, 6, H, W)`
- `pose_head` 和 `scale_head` 仍是原逻辑
- calibration condition 优先级仍是 `ray_directions > intrinsics > null`
- 默认不做随机 condition dropout
- `ignore_calibration_inputs=True` 会真的切到 null-condition
- `memory_efficient_inference` 已恢复，并修掉了跨 view 切片时的条件 batch bug
- 新 loss 已进入 `mapanything.train.losses` 命名空间
- `v1.md` 要求的主训练脚本、cfg ablation 脚本、dense benchmark/profile/colmap demo 脚本都已补齐
