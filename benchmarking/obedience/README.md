# Geometric Obedience Benchmark

This benchmark is a reusable evaluation entry for geometric-condition obedience.
It is designed to answer four questions from `testbenchmork.md`:

- Condition Sensitivity Test: if geometry changes, does the output change?
- Condition Consistency Test: does the output match the provided condition?
- Conflict Preference Test: when image evidence and condition conflict, which side wins?
- Noise Robustness Test: how do accuracy and obedience evolve as condition noise grows?

## Supported protocols

The benchmark can deterministically switch geometric inputs on and off per run.

- `task_config` (run with the model's loaded task probabilities; useful as a reference to the legacy benchmark, but less strict than deterministic protocols)
- `image_only`
- `image_intrinsics`
- `image_pose`
- `image_depth`
- `image_intrinsics_pose`
- `image_intrinsics_depth`
- `image_pose_depth`
- `image_intrinsics_pose_depth`

Convenience aliases are also supported:

- `image_calibration`, `image_ray` -> `image_intrinsics`
- `image_extrinsics` -> `image_pose`
- `image_intrinsics_extrinsics`, `image_ray_pose` -> `image_intrinsics_pose`
- `image_ray_depth` -> `image_intrinsics_depth`
- `image_extrinsics_depth` -> `image_pose_depth`
- `image_full_geometry`, `image_ray_pose_depth` -> `image_intrinsics_pose_depth`

## Scenario types

For every selected protocol, the benchmark writes:

- `clean`: no perturbation
- `*_perturb_*`: noise / sensitivity / robustness sweeps
- `*_conflict_cross_sample_cycle`: explicit image-vs-condition conflict

`cross_sample_cycle` keeps images fixed and rolls the selected condition across samples in the batch.
This creates a strong mismatch between visual evidence and the provided geometry.
For stability, use `BATCH_SIZE > 2`.

## Main metrics

- `accuracy.*`: original reconstruction metrics
- `cce.*`: Condition Consistency Error
- `input_shift.*`: how much the condition was changed
- `output_shift.*`: how much the prediction moved relative to the clean output
- `crs.*`: Condition Response Score = `output_shift / input_shift`
- `reprojection_consistency.depth`: predicted depth + input geometry
- `reprojection_consistency.intrinsics`: GT depth + predicted rays + GT pose
- `reprojection_consistency.pose`: GT depth + GT rays + predicted pose
- `reprojection_consistency.all`: predicted depth + predicted rays + predicted pose
- `follow.*`: bounded follow score derived from `input_shift` and `CCE`
- `preference.*_gap`: `accuracy_error - cce_error`
- `preference.*_condition_score`: normalized condition preference score
- `preference.*_margin_norm`: centered preference score in `[-1, 1]`
- `preference.*_condition_win`: win-rate style indicator, `1` means closer to condition than to GT
- `monotonicity.average_ms`: Monotonicity Score over the perturbation sweep
- `response_linearity.average.pearson_r / slope`: how linearly output shift tracks input shift

If a perturbation sweep has fewer than 2 valid points, `MS`, `pearson_r`, and `slope`
are reported as `null` instead of a fake perfect score.

For pose, the primary obedience scalar is `pose_composite`, which combines
rotation error (`pose_rel_rot_deg_mean`) and translation displacement
(`pose_trans_l2_mean`). The component metrics are also written out for inspection.

## Outputs

Run root contains:

- `manifest.json`
- `overall_summary.json`
- `overall_summary.md`
- one subdirectory per protocol

Each protocol directory contains:

- `protocol_summary.json`
- `protocol_summary.md`
- one subdirectory per scenario

Each scenario directory contains:

- `<dataset>_per_scene_results.json`
- `<dataset>_avg_across_all_scenes.json`
- `per_dataset_results.json`

## Launcher

Use:

```bash
bash bash_scripts/benchmarking/geometric_obedience_benchmark.sh /path/to/checkpoint-best.pth
```

Common environment variables:

- `MODEL_KEY`
- `DATASET_NAME`
- `NUM_VIEWS`
- `BATCH_SIZE`
- `NUM_WORKERS`
- `MAX_BATCHES`
- `SELECTED_PROTOCOLS`
- `CONFLICT_MODES`
- `CALIBRATION_NOISE_SCALES`
- `DEPTH_NOISE_SCALES`
- `POSE_SWEEP_MODE`
- `POSE_ROTATION_DEG_SCALES`
- `POSE_TRANSLATION_REL_SCALES`
- `KEEP_REFERENCE_VIEW_CLEAN`
- `REPROJECTION_CONSISTENCY_MAX_POINTS`
- `REPROJECTION_CONSISTENCY_OVERLAP_RADIUS_REL`

`POSE_SWEEP_MODE` supports:

- `paired`
- `cartesian`
- `rotation_only`
- `translation_only`
