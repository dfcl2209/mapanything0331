# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the Apache License, Version 2.0
# found in the LICENSE file in the root directory of this source tree.

"""
Geometric Condition Obedience Benchmark  (v3)

Tests whether the model truly *obeys* each active geometric condition rather than
merely using it as a soft hint.

Supported condition types
-------------------------
  calibration  – local camera-ray geometry  (batch field: ray_directions_cam)
  depth        – depth along ray            (batch field: depth_along_ray)
  lidar        – same model interface as depth, different data source
  pose         – relative extrinsics        (batch fields: camera_pose_quats,
                                             camera_pose_trans)

Supported input combinations (configured via YAML)
---------------------------------------------------
  images_only, calib, pose, depth, calib+pose, calib+depth, calib+pose+depth,
  calib+lidar, calib+pose+lidar, etc.  — any combination is valid.

Four test dimensions
--------------------
  CCT  Condition Consistency Test  – ICE + GTA at GT conditions (level 0)
  CST  Condition Sensitivity Test  – CRS: does output change with condition?
  NRT  Noise Robustness Test       – per-level ICE + GTA degradation curves
  CPT  Conflict Preference Test    – EXPLICIT cross-scene conflict injection

Metrics (v3, clarified)
-----------------------
  ICE   Input-Consistency Error
          dist(pred_output,  perturbed_input_condition)
          → at σ=0 equals GTA; at σ>0 measures "did the model follow what it was given?"
          Lower = model is more obedient to its input.

  GTA   GT-Accuracy
          dist(pred_output,  ground_truth)
          → always measures reconstruction quality against real world.
          Lower = better reconstruction.

  At σ>0 these two necessarily diverge:
    obedient model  → ICE↓  (follows wrong condition),  GTA↑  (accuracy drops)
    image-biased    → ICE↑  (ignores condition),        GTA stable

  CRS   Condition Response Score  = Δoutput / Δcondition  (~1.0 = perfect obey)
  MS    Monotonicity Score        = fraction samples with monotonic response

Expected affected outputs per condition (used for CPT + side-effect detection)
-------------------------------------------------------------------------------
  See _CONDITION_AFFECTED_OUTPUTS / _CONDITION_UNAFFECTED_OUTPUTS below.
"""

import json
import logging
import sys
from pathlib import Path

import hydra
import numpy as np
import torch
import torch.backends.cudnn as cudnn
import torch.nn.functional as F
from omegaconf import DictConfig, OmegaConf

from mapanything.datasets import get_test_data_loader
from mapanything.models import init_model
from mapanything.utils.geometry import (
    convert_ray_dirs_depth_along_ray_pose_trans_quats_to_pointmap,
    geotrf,
    inv,
    normalize_multiple_pointclouds,
    quaternion_to_rotation_matrix,
    transform_pose_using_quats_and_trans_2_to_1,
)
from mapanything.utils.metrics import (
    calculate_auc_np,
    evaluate_ate,
    l2_distance_of_unit_ray_directions_to_angular_error,
    m_rel_ae,
    se3_to_relative_pose_error,
    thresh_inliers,
)
from mapanything.utils.misc import StreamToLogger

log = logging.getLogger(__name__)


# ─── Condition-type registry ──────────────────────────────────────────────────

_CONDITION_BATCH_FIELDS = {
    "calibration": ["ray_directions_cam"],
    "depth":       ["depth_along_ray"],
    "lidar":       ["depth_along_ray"],
    "pose":        ["camera_pose_quats", "camera_pose_trans"],
}

# Which metric key is the primary ICE proxy for each condition type.
# At σ=0 this is identical to GTA; at σ>0 it measures "pred vs perturbed input".
_CONDITION_ICE_METRIC = {
    "calibration": "ray_ice_deg",
    "depth":       "depth_ice_rel",
    "lidar":       "depth_ice_rel",
    "pose":        "pose_ice_se3",
}

# Which metric key is the GTA proxy for each condition type.
# Always compared against ground-truth values, independent of perturbation.
_CONDITION_GTA_METRIC = {
    "calibration": "ray_gta_deg",
    "depth":       "depth_gta_rel",
    "lidar":       "depth_gta_rel",
    "pose":        "pose_gta_se3",
}

# ─── CHANGE 3: Expected affected outputs table ────────────────────────────────
#
# For each condition type, we document:
#   "direct"     – outputs that SHOULD respond to this condition (ICE/CRS measured here)
#   "indirect"   – outputs that may shift as a side effect (informational)
#   "unaffected" – outputs that SHOULD NOT shift (side-effect alarm if they do)
#
# This table drives:
#   1. Which output-change function is used for CRS (always "direct" outputs)
#   2. Which metrics are reported as "side_effect_change" in results
#      (non-zero in "unaffected" outputs is a red flag)
#   3. How CPT result is interpreted (only "direct" outputs matter for preference)
#
_CONDITION_AFFECTED_OUTPUTS = {
    "calibration": {
        "direct":     ["ray_directions"],       # angle of each pixel ray
        "indirect":   ["depth_along_ray"],      # scale shifts when rays rotate
        "unaffected": ["relative_pose"],        # camera extrinsics should not move
    },
    "depth": {
        "direct":     ["depth_along_ray"],      # per-pixel depth magnitude
        "indirect":   ["pointmap"],             # 3-D scale shifts with depth
        "unaffected": ["ray_directions"],       # pixel rays should not move
    },
    "lidar": {
        "direct":     ["depth_along_ray"],
        "indirect":   ["pointmap"],
        "unaffected": ["ray_directions"],
    },
    "pose": {
        "direct":     ["relative_pose"],        # camera-to-camera extrinsics
        "indirect":   ["pointmap"],             # global alignment shifts
        "unaffected": ["depth_along_ray"],      # per-frame depth should not move
    },
}

_COMBINATION_NAME_ALIASES = {
    "task_config": "task_config",
    "image_only": "images_only",
    "images_only": "images_only",
    "image_intrinsics": "calib",
    "image_calibration": "calib",
    "calibration": "calib",
    "calib": "calib",
    "image_pose": "pose",
    "pose": "pose",
    "image_depth": "depth",
    "depth": "depth",
    "image_intrinsics_pose": "calib_pose",
    "image_calibration_pose": "calib_pose",
    "calib_pose": "calib_pose",
    "image_intrinsics_depth": "calib_depth",
    "image_calibration_depth": "calib_depth",
    "calib_depth": "calib_depth",
    "image_pose_depth": "pose_depth",
    "pose_depth": "pose_depth",
    "image_intrinsics_pose_depth": "calib_pose_depth",
    "image_calibration_pose_depth": "calib_pose_depth",
    "calib_pose_depth": "calib_pose_depth",
}

_COMBINATION_TO_PROTOCOL_NAME = {
    "task_config": "task_config",
    "images_only": "image_only",
    "calib": "image_intrinsics",
    "pose": "image_pose",
    "depth": "image_depth",
    "calib_pose": "image_intrinsics_pose",
    "calib_depth": "image_intrinsics_depth",
    "pose_depth": "image_pose_depth",
    "calib_pose_depth": "image_intrinsics_pose_depth",
    "calib_lidar": "image_intrinsics_depth",
    "calib_pose_lidar": "image_intrinsics_pose_depth",
}

_CONDITION_TO_SCENARIO_PREFIX = {
    "calibration": "calibration",
    "depth": "depth",
    "lidar": "depth",
    "pose": "pose",
}


def _normalize_float_list(values, default_values):
    raw_values = default_values if values is None else list(values)
    normalized = [float(v) for v in raw_values]
    if 0.0 not in normalized:
        normalized.insert(0, 0.0)
    return normalized


def _canonicalize_combination_name(name: str) -> str:
    return _COMBINATION_NAME_ALIASES.get(name, name)


def _protocol_name_from_combo(combo_name: str) -> str:
    canonical = _canonicalize_combination_name(combo_name)
    return _COMBINATION_TO_PROTOCOL_NAME.get(canonical, canonical)


def _safe_nanmean(values):
    if not values:
        return float("nan")
    arr = np.asarray(values, dtype=np.float64)
    if arr.size == 0 or np.all(np.isnan(arr)):
        return float("nan")
    return float(np.nanmean(arr))


def _mean_dict_from_scene_results(scene_results: dict) -> dict:
    aggregated = {}
    for metrics_list in scene_results.values():
        for metrics in metrics_list:
            for key, value in metrics.items():
                aggregated.setdefault(key, []).append(value)
    return {key: _safe_nanmean(values) for key, values in aggregated.items()}


def _mean_dict_across_datasets(dataset_to_metrics: dict) -> dict:
    aggregated = {}
    for metrics in dataset_to_metrics.values():
        for key, value in metrics.items():
            aggregated.setdefault(key, []).append(value)
    return {key: _safe_nanmean(values) for key, values in aggregated.items()}


def _make_markdown_summary(title: str, summary: dict) -> str:
    lines = [f"# {title}", ""]
    if not summary:
        lines.append("_No data._")
        return "\n".join(lines) + "\n"
    for section, payload in summary.items():
        lines.append(f"## {section}")
        lines.append("")
        if isinstance(payload, dict):
            for key, value in payload.items():
                if isinstance(value, float):
                    if np.isnan(value):
                        rendered = "null"
                    else:
                        rendered = f"{value:.6f}"
                else:
                    rendered = json.dumps(value, ensure_ascii=True)
                lines.append(f"- `{key}`: {rendered}")
        else:
            lines.append(f"- {payload}")
        lines.append("")
    return "\n".join(lines).rstrip() + "\n"


def _compute_follow_score(cce_value: float, input_shift: float) -> float:
    if input_shift <= 1e-6 or np.isnan(cce_value) or np.isnan(input_shift):
        return float("nan")
    return float(np.clip(1.0 - (cce_value / max(input_shift, 1e-6)), 0.0, 1.0))


def _compute_preference_metrics(cce_value: float, accuracy_error: float) -> dict:
    if np.isnan(cce_value) or np.isnan(accuracy_error):
        return {
            "preference.primary_gap": float("nan"),
            "preference.primary_condition_score": float("nan"),
            "preference.primary_margin_norm": float("nan"),
            "preference.primary_condition_win": float("nan"),
        }
    denom = cce_value + accuracy_error
    if denom <= 1e-8:
        condition_score = 0.5
        margin_norm = 0.0
    else:
        condition_score = accuracy_error / denom
        margin_norm = (accuracy_error - cce_value) / denom
    return {
        "preference.primary_gap": float(accuracy_error - cce_value),
        "preference.primary_condition_score": float(condition_score),
        "preference.primary_margin_norm": float(np.clip(margin_norm, -1.0, 1.0)),
        "preference.primary_condition_win": float(cce_value < accuracy_error),
    }


def _compute_response_linearity(per_sample_changes: dict, level_specs: list) -> dict:
    spec_sort_map = {spec["label"]: spec["sort_value"] for spec in level_specs}
    level_keys = sorted(
        per_sample_changes.keys(),
        key=lambda key: spec_sort_map.get(key, float("inf")),
    )
    input_shifts, output_shifts = [], []
    for key in level_keys:
        for output_shift, input_shift in per_sample_changes[key]:
            if input_shift > 1e-6 and not (np.isnan(output_shift) or np.isnan(input_shift)):
                input_shifts.append(float(input_shift))
                output_shifts.append(float(output_shift))

    if len(input_shifts) < 2:
        return {
            "response_linearity.average.pearson_r": None,
            "response_linearity.average.slope": None,
        }

    x = np.asarray(input_shifts, dtype=np.float64)
    y = np.asarray(output_shifts, dtype=np.float64)
    if np.allclose(x.std(), 0.0) or np.allclose(y.std(), 0.0):
        pearson_r = float("nan")
    else:
        pearson_r = float(np.corrcoef(x, y)[0, 1])
    slope = float(np.polyfit(x, y, deg=1)[0])
    return {
        "response_linearity.average.pearson_r": pearson_r,
        "response_linearity.average.slope": slope,
    }


def _build_accuracy_metrics(metrics: dict) -> dict:
    accuracy = {}
    for key, value in metrics.items():
        if key.startswith(("ray_ice_", "depth_ice_", "pose_ice_", "ray_gta_", "depth_gta_", "pose_gta_")):
            continue
        if key.startswith("rc_"):
            continue
        if key in {"input_shift.primary", "output_shift.primary", "crs.primary", "follow.primary"}:
            continue
        accuracy[f"accuracy.{key}"] = value
    return accuracy


def _build_cce_metrics(metrics: dict, condition_type: str) -> dict:
    if condition_type == "calibration":
        return {
            "cce.primary": metrics.get("ray_ice_deg", float("nan")),
            "cce.ray_deg": metrics.get("ray_ice_deg", float("nan")),
        }
    if condition_type in ("depth", "lidar"):
        return {
            "cce.primary": metrics.get("depth_ice_rel", float("nan")),
            "cce.depth_rel": metrics.get("depth_ice_rel", float("nan")),
        }
    if condition_type == "pose":
        return {
            "cce.primary": metrics.get("pose_ice_se3", float("nan")),
            "cce.pose_composite": metrics.get("pose_ice_se3", float("nan")),
            "cce.pose_ate_rmse": metrics.get("pose_ice_ate", float("nan")),
            "cce.pose_rel_rot_deg": metrics.get("pose_ice_rpe_rot_deg", float("nan")),
            "cce.pose_trans_l2": metrics.get("pose_ice_rel_trans", float("nan")),
        }
    return {"cce.primary": float("nan")}


def _build_primary_accuracy_metric(metrics: dict, condition_type: str) -> dict:
    if condition_type == "calibration":
        return {"accuracy.primary": metrics.get("ray_gta_deg", float("nan"))}
    if condition_type in ("depth", "lidar"):
        return {"accuracy.primary": metrics.get("depth_gta_rel", float("nan"))}
    if condition_type == "pose":
        return {"accuracy.primary": metrics.get("pose_gta_se3", float("nan"))}
    return {"accuracy.primary": float("nan")}


def _build_rc_metrics(metrics: dict) -> dict:
    rc = {}
    for key, value in metrics.items():
        if key.startswith("rc_"):
            rc[f"reprojection_consistency.{key[3:]}"] = value
    return rc


def _build_obedience_scalar_metrics(metrics: dict) -> dict:
    out = {}
    for key in ("input_shift.primary", "output_shift.primary", "crs.primary", "follow.primary"):
        if key in metrics:
            out[key] = metrics[key]
    return out


def _build_scenario_average_metrics(metrics: dict, condition_type: str | None) -> dict:
    average_metrics = dict(_build_accuracy_metrics(metrics))
    average_metrics.update(_build_rc_metrics(metrics))
    if condition_type is not None:
        average_metrics.update(_build_primary_accuracy_metric(metrics, condition_type))
        average_metrics.update(_build_cce_metrics(metrics, condition_type))
    average_metrics.update(_build_obedience_scalar_metrics(metrics))
    return average_metrics


def _store_protocol_scenario_results(
    protocol_outputs: dict,
    protocol_name: str,
    scenario_name: str,
    dataset_name: str,
    per_scene_results: dict,
    avg_metrics: dict,
):
    protocol_entry = protocol_outputs.setdefault(
        protocol_name,
        {"scenarios": {}, "datasets": set(), "protocol_metrics": {}},
    )
    protocol_entry["datasets"].add(dataset_name)
    scenario_entry = protocol_entry["scenarios"].setdefault(
        scenario_name,
        {"per_scene_results": {}, "avg_by_dataset": {}},
    )
    scenario_entry["per_scene_results"][dataset_name] = per_scene_results
    scenario_entry["avg_by_dataset"][dataset_name] = avg_metrics


def _store_protocol_metric_summary(
    protocol_outputs: dict,
    protocol_name: str,
    dataset_name: str,
    condition_name: str,
    metrics: dict,
):
    protocol_entry = protocol_outputs.setdefault(
        protocol_name,
        {"scenarios": {}, "datasets": set(), "protocol_metrics": {}},
    )
    protocol_entry["datasets"].add(dataset_name)
    dataset_metrics = protocol_entry["protocol_metrics"].setdefault(dataset_name, {})
    dataset_metrics[condition_name] = metrics


def _write_protocol_artifacts(output_root: Path, protocol_outputs: dict):
    manifest = {"protocols": {}}
    overall_summary = {}

    for protocol_name, protocol_entry in protocol_outputs.items():
        protocol_dir = output_root / protocol_name
        protocol_dir.mkdir(parents=True, exist_ok=True)

        protocol_summary = {}
        manifest["protocols"][protocol_name] = {
            "datasets": sorted(protocol_entry["datasets"]),
            "scenarios": sorted(protocol_entry["scenarios"].keys()),
        }

        for scenario_name, scenario_entry in protocol_entry["scenarios"].items():
            scenario_dir = protocol_dir / scenario_name
            scenario_dir.mkdir(parents=True, exist_ok=True)

            per_dataset_results = dict(scenario_entry["avg_by_dataset"])
            per_dataset_results["Average"] = _mean_dict_across_datasets(scenario_entry["avg_by_dataset"])

            for dataset_name, per_scene_results in scenario_entry["per_scene_results"].items():
                with open(scenario_dir / f"{dataset_name}_per_scene_results.json", "w") as f:
                    json.dump(per_scene_results, f, indent=4)
                with open(scenario_dir / f"{dataset_name}_avg_across_all_scenes.json", "w") as f:
                    json.dump(scenario_entry["avg_by_dataset"][dataset_name], f, indent=4)

            with open(scenario_dir / "per_dataset_results.json", "w") as f:
                json.dump(per_dataset_results, f, indent=4)

            scenario_summary = {
                "datasets": scenario_entry["avg_by_dataset"],
                "average": per_dataset_results["Average"],
            }
            protocol_summary[scenario_name] = scenario_summary
            overall_summary[f"{protocol_name}/{scenario_name}"] = per_dataset_results["Average"]

        if protocol_entry.get("protocol_metrics"):
            protocol_summary["sweep_metrics"] = {}
            all_condition_metrics = {}
            for dataset_name, dataset_metrics in protocol_entry["protocol_metrics"].items():
                protocol_summary["sweep_metrics"][dataset_name] = dataset_metrics
                for condition_name, metrics in dataset_metrics.items():
                    merged = all_condition_metrics.setdefault(condition_name, {})
                    for key, value in metrics.items():
                        merged.setdefault(key, []).append(value)
            protocol_summary["sweep_metrics"]["Average"] = {
                condition_name: {key: _safe_nanmean(values) for key, values in metrics.items()}
                for condition_name, metrics in all_condition_metrics.items()
            }

        with open(protocol_dir / "protocol_summary.json", "w") as f:
            json.dump(protocol_summary, f, indent=4)
        with open(protocol_dir / "protocol_summary.md", "w") as f:
            f.write(_make_markdown_summary(f"Protocol Summary: {protocol_name}", protocol_summary))

    with open(output_root / "manifest.json", "w") as f:
        json.dump(manifest, f, indent=4)
    with open(output_root / "overall_summary.json", "w") as f:
        json.dump(overall_summary, f, indent=4)
    with open(output_root / "overall_summary.md", "w") as f:
        f.write(_make_markdown_summary("Overall Summary", overall_summary))

def _parse_dataset_specs(raw_dataset_text):
    dataset_specs = []
    for dataset_spec in raw_dataset_text.split("+"):
        dataset_spec = dataset_spec.strip()
        if not dataset_spec:
            continue
        dataset_name = dataset_spec.split("(", 1)[0].strip() or dataset_spec
        dataset_specs.append((dataset_name, dataset_spec))
    if not dataset_specs:
        raise ValueError("dataset.test_dataset did not contain any valid dataset specs.")
    return dataset_specs


def _condition_available_in_batch(batch, condition_type: str) -> bool:
    if condition_type == "calibration":
        return any("ray_directions_cam" in view for view in batch)
    if condition_type in ("depth", "lidar"):
        return any(
            ("depth_along_ray" in view) or ("pts3d_cam" in view)
            for view in batch
        )
    if condition_type == "pose":
        return any(
            "camera_pose_quats" in view and "camera_pose_trans" in view
            for view in batch
        )
    raise ValueError(f"Unknown condition_type: {condition_type}")


def _quaternion_angle_deg(quat_a: torch.Tensor, quat_b: torch.Tensor) -> torch.Tensor:
    quat_a = quat_a / quat_a.norm(dim=-1, keepdim=True).clamp(min=1e-8)
    quat_b = quat_b / quat_b.norm(dim=-1, keepdim=True).clamp(min=1e-8)
    dot = (quat_a * quat_b).sum(dim=-1).abs().clamp(max=1.0)
    return torch.rad2deg(2.0 * torch.acos(dot))


def _quaternion_multiply(quat_a: torch.Tensor, quat_b: torch.Tensor) -> torch.Tensor:
    ax, ay, az, aw = quat_a.unbind(dim=-1)
    bx, by, bz, bw = quat_b.unbind(dim=-1)
    x = aw * bx + ax * bw + ay * bz - az * by
    y = aw * by - ax * bz + ay * bw + az * bx
    z = aw * bz + ax * by - ay * bx + az * bw
    w = aw * bw - ax * bx - ay * by - az * bz
    return torch.stack([x, y, z, w], dim=-1)


def _sample_quaternion_delta(
    shape_prefix: tuple[int, ...],
    rotation_std_deg: float,
    device: torch.device,
    dtype: torch.dtype,
) -> torch.Tensor:
    if rotation_std_deg <= 0:
        delta = torch.zeros(*shape_prefix, 4, device=device, dtype=dtype)
        delta[..., 3] = 1.0
        return delta
    axes = torch.randn(*shape_prefix, 3, device=device, dtype=dtype)
    axes = axes / axes.norm(dim=-1, keepdim=True).clamp(min=1e-8)
    angle_rad = (
        torch.randn(*shape_prefix, 1, device=device, dtype=dtype)
        * torch.tensor(rotation_std_deg * torch.pi / 180.0, device=device, dtype=dtype)
    )
    half_angle = 0.5 * angle_rad
    return torch.cat([axes * torch.sin(half_angle), torch.cos(half_angle)], dim=-1)


def _estimate_pose_translation_reference(batch) -> torch.Tensor:
    if len(batch) <= 1:
        return batch[0]["camera_pose_trans"].new_ones(batch[0]["camera_pose_trans"].shape[0])
    ref_trans = batch[0]["camera_pose_trans"]
    deltas = [
        torch.norm(view["camera_pose_trans"] - ref_trans, dim=-1)
        for view in batch[1:]
        if "camera_pose_trans" in view
    ]
    if not deltas:
        return ref_trans.new_ones(ref_trans.shape[0])
    return torch.stack(deltas, dim=0).mean(dim=0).clamp(min=1e-6)


def _build_relative_pose_from_inputs(batch):
    rel_quats, rel_trans = [], []
    for view_idx, view in enumerate(batch):
        if view_idx == 0:
            B = view["camera_pose_quats"].shape[0]
            dtype, device = view["camera_pose_quats"].dtype, view["camera_pose_quats"].device
            rel_quats.append(
                torch.tensor([0, 0, 0, 1], dtype=dtype, device=device).unsqueeze(0).repeat(B, 1)
            )
            rel_trans.append(torch.zeros(B, 3, dtype=dtype, device=device))
            continue
        q_rel, t_rel = transform_pose_using_quats_and_trans_2_to_1(
            batch[0]["camera_pose_quats"], batch[0]["camera_pose_trans"],
            view["camera_pose_quats"], view["camera_pose_trans"],
        )
        rel_quats.append(q_rel)
        rel_trans.append(t_rel)
    return rel_quats, rel_trans


def _build_relative_pose_from_predictions(preds):
    rel_quats, rel_trans = [], []
    for view_idx, pred in enumerate(preds):
        if view_idx == 0:
            B = pred["cam_quats"].shape[0]
            dtype, device = pred["cam_quats"].dtype, pred["cam_quats"].device
            rel_quats.append(
                torch.tensor([0, 0, 0, 1], dtype=dtype, device=device).unsqueeze(0).repeat(B, 1)
            )
            rel_trans.append(torch.zeros(B, 3, dtype=dtype, device=device))
            continue
        q_rel, t_rel = transform_pose_using_quats_and_trans_2_to_1(
            preds[0]["cam_quats"], preds[0]["cam_trans"],
            pred["cam_quats"], pred["cam_trans"],
        )
        rel_quats.append(q_rel)
        rel_trans.append(t_rel)
    return rel_quats, rel_trans


def _combine_pose_response(
    rotation_deg: torch.Tensor,
    translation_rel: torch.Tensor,
    rotation_ref_deg: float,
    translation_ref_rel: float,
) -> torch.Tensor:
    rot_term = rotation_deg / max(float(rotation_ref_deg), 1e-6)
    trans_term = translation_rel / max(float(translation_ref_rel), 1e-6)
    return 0.5 * (rot_term + trans_term)


def _build_condition_level_specs(args, condition_type: str):
    if condition_type == "calibration":
        noise_scales = _normalize_float_list(
            getattr(args, "calibration_angular_noise_deg_scales", None),
            getattr(args, "perturbation_levels", [0.0, 1.0, 3.0, 5.0]),
        )
        return [
            {"label": f"{v:.2f}", "sort_value": float(v), "angular_noise_deg": float(v)}
            for v in noise_scales
        ]

    if condition_type in ("depth", "lidar"):
        noise_scales = _normalize_float_list(
            getattr(args, "depth_noise_scales", None),
            getattr(args, "perturbation_levels", [0.0, 0.05, 0.10, 0.20]),
        )
        return [
            {"label": f"{v:.3f}", "sort_value": float(v), "noise_scale": float(v)}
            for v in noise_scales
        ]

    if condition_type == "pose":
        rot_scales = _normalize_float_list(
            getattr(args, "pose_rotation_deg_scales", None), [0.0, 1.0, 3.0, 5.0]
        )
        trans_scales = _normalize_float_list(
            getattr(args, "pose_translation_rel_scales", None), [0.0, 0.01, 0.03, 0.05]
        )
        sweep_mode = getattr(args, "pose_sweep_mode", "paired")
        if sweep_mode == "cartesian":
            sweep_mode = "grid"
        elif sweep_mode == "rotation_only":
            trans_scales = [0.0 for _ in rot_scales]
            sweep_mode = "paired"
        elif sweep_mode == "translation_only":
            rot_scales = [0.0 for _ in trans_scales]
            sweep_mode = "paired"
        if sweep_mode not in {"paired", "grid"}:
            raise ValueError(
                "pose_sweep_mode must be one of ['paired', 'grid', 'cartesian', "
                "'rotation_only', 'translation_only']."
            )
        iterable = (
            zip(rot_scales, trans_scales)
            if sweep_mode == "paired"
            else [(r, t) for r in rot_scales for t in trans_scales]
        )
        if sweep_mode == "paired" and len(rot_scales) != len(trans_scales):
            raise ValueError(
                "Paired pose sweep requires equal-length rotation and translation scale lists."
            )
        return [
            {
                "label": f"rot{r:.2f}_trans{t:.3f}",
                "sort_value": max(float(r), float(t)),
                "rotation_deg": float(r),
                "translation_rel": float(t),
            }
            for r, t in iterable
        ]

    raise ValueError(f"Unknown condition_type: {condition_type}")


# ─── Batch helpers ────────────────────────────────────────────────────────────


def _ensure_depth_along_ray(view: dict) -> None:
    if "depth_along_ray" not in view and "pts3d_cam" in view:
        view["depth_along_ray"] = torch.norm(view["pts3d_cam"], dim=-1, keepdim=True)


def create_perturbed_batch(batch, condition_type, level_spec, keep_reference_view_clean=False):
    """Shallow-copy the batch and perturb only the specified condition's fields."""
    perturbed = []
    pose_translation_reference = (
        _estimate_pose_translation_reference(batch) if condition_type == "pose" else None
    )
    for view_idx, view in enumerate(batch):
        pv = dict(view)
        perturb_this_view = not (keep_reference_view_clean and view_idx == 0)

        if condition_type == "calibration" and perturb_this_view:
            noise_deg = float(level_spec.get("angular_noise_deg", 0.0))
            if "ray_directions_cam" in pv and noise_deg > 0:
                ray_dirs = pv["ray_directions_cam"]
                tangent = torch.randn_like(ray_dirs)
                tangent = tangent - (tangent * ray_dirs).sum(dim=-1, keepdim=True) * ray_dirs
                tangent = tangent / tangent.norm(dim=-1, keepdim=True).clamp(min=1e-8)
                angle_rad = (
                    torch.randn(*ray_dirs.shape[:-1], 1, device=ray_dirs.device, dtype=ray_dirs.dtype)
                    * torch.tensor(noise_deg * torch.pi / 180.0, device=ray_dirs.device, dtype=ray_dirs.dtype)
                )
                pv["ray_directions_cam"] = F.normalize(
                    torch.cos(angle_rad) * ray_dirs + torch.sin(angle_rad) * tangent, dim=-1
                )

        elif condition_type in ("depth", "lidar") and perturb_this_view:
            _ensure_depth_along_ray(pv)
            noise_scale = float(level_spec.get("noise_scale", 0.0))
            if "depth_along_ray" in pv and noise_scale > 0:
                noise = torch.randn_like(pv["depth_along_ray"]) * noise_scale
                pv["depth_along_ray"] = (pv["depth_along_ray"] * (1.0 + noise)).clamp(min=1e-4)

        elif condition_type == "pose" and perturb_this_view:
            rotation_deg = float(level_spec.get("rotation_deg", 0.0))
            translation_rel = float(level_spec.get("translation_rel", 0.0))
            if "camera_pose_quats" in pv and rotation_deg > 0:
                delta_quat = _sample_quaternion_delta(
                    shape_prefix=tuple(pv["camera_pose_quats"].shape[:-1]),
                    rotation_std_deg=rotation_deg,
                    device=pv["camera_pose_quats"].device,
                    dtype=pv["camera_pose_quats"].dtype,
                )
                pv["camera_pose_quats"] = _quaternion_multiply(delta_quat, pv["camera_pose_quats"])
                pv["camera_pose_quats"] = (
                    pv["camera_pose_quats"]
                    / pv["camera_pose_quats"].norm(dim=-1, keepdim=True).clamp(min=1e-8)
                )
            if "camera_pose_trans" in pv and translation_rel > 0 and pose_translation_reference is not None:
                translation_sigma = (
                    pose_translation_reference[:, None] * translation_rel
                ).to(device=pv["camera_pose_trans"].device, dtype=pv["camera_pose_trans"].dtype)
                pv["camera_pose_trans"] = (
                    pv["camera_pose_trans"]
                    + torch.randn_like(pv["camera_pose_trans"]) * translation_sigma
                )
        perturbed.append(pv)
    return perturbed


# ─── CHANGE 2: Explicit conflict batch construction ───────────────────────────
#
# Instead of inferring conflict preference from high-σ random perturbations,
# we construct a batch where the geometric condition comes from a DIFFERENT
# scene.  This creates a semantically unambiguous conflict:
#   - image  → encodes scene A geometry
#   - condition → encodes scene B geometry (structurally incompatible)
#
# Decision rule per sample:
#   ICE < GTA  →  model followed the (wrong) condition   (condition-faithful)
#   ICE > GTA  →  model ignored the condition            (image-faithful)
#
# image_preference_score = fraction of samples where ICE > GTA.
# 1.0 = always ignores conditions, 0.0 = always blindly obeys.

def create_conflict_batch(batch_images, batch_conditions, condition_type: str):
    """Build a conflict batch: images from batch_images, conditions from batch_conditions.

    Both batches must have the same number of views and the same batch size.
    Only the condition-relevant fields are transplanted; all other fields
    (pts3d, valid_mask, camera_pose for GT evaluation, …) come from batch_images.

    Args:
        batch_images:     the "host" batch — provides images and GT for metric eval
        batch_conditions: the "donor" batch — provides the conflicting condition

    Returns:
        conflict_batch: list of view dicts
    """
    assert len(batch_images) == len(batch_conditions), (
        "create_conflict_batch: both batches must have the same number of views"
    )

    host_bs = batch_images[0]["img"].shape[0]
    donor_bs = batch_conditions[0]["img"].shape[0]
    shared_bs = min(host_bs, donor_bs)

    conflict = []
    for view_img, view_cond in zip(batch_images, batch_conditions):
        # Start from the host image batch and trim every tensor field to the
        # shared batch size so tail batches remain valid during CPT.
        cv = {}
        for k, v in view_img.items():
            if torch.is_tensor(v) and v.shape[:1] == (host_bs,):
                cv[k] = v[:shared_bs]
            else:
                cv[k] = v

        if condition_type == "calibration":
            # Transplant ray directions from donor
            if "ray_directions_cam" in view_cond:
                donor_rays = view_cond["ray_directions_cam"][:shared_bs]
                host_rays = view_img["ray_directions_cam"]
                # Resize donor to host spatial shape if needed (they come from different scenes)
                if donor_rays.shape != host_rays[:shared_bs].shape:
                    H, W = host_rays.shape[1], host_rays.shape[2]
                    # [B, H, W, 3] → [B, 3, H, W] → resize → [B, H, W, 3]
                    d = donor_rays.permute(0, 3, 1, 2).float()
                    d = F.interpolate(d, size=(H, W), mode="bilinear", align_corners=False)
                    d = d.permute(0, 2, 3, 1).to(dtype=host_rays.dtype)
                    donor_rays = F.normalize(d, dim=-1)
                cv["ray_directions_cam"] = donor_rays

        elif condition_type in ("depth", "lidar"):
            # Transplant depth from donor
            _ensure_depth_along_ray(dict(view_cond))  # non-destructive check
            if "depth_along_ray" in view_cond:
                donor_depth = view_cond["depth_along_ray"][:shared_bs]
                host_depth = view_img.get("depth_along_ray")
                if host_depth is not None and donor_depth.shape != host_depth[:shared_bs].shape:
                    H, W = host_depth.shape[1], host_depth.shape[2]
                    d = donor_depth.permute(0, 3, 1, 2).float()
                    d = F.interpolate(d, size=(H, W), mode="bilinear", align_corners=False)
                    donor_depth = d.permute(0, 2, 3, 1).to(dtype=donor_depth.dtype).clamp(min=1e-4)
                cv["depth_along_ray"] = donor_depth

        elif condition_type == "pose":
            # Transplant camera pose from donor
            if "camera_pose_quats" in view_cond:
                cv["camera_pose_quats"] = view_cond["camera_pose_quats"][:shared_bs]
            if "camera_pose_trans" in view_cond:
                cv["camera_pose_trans"] = view_cond["camera_pose_trans"][:shared_bs]
            if "camera_pose" in view_cond:
                cv["camera_pose"] = view_cond["camera_pose"][:shared_bs]

        conflict.append(cv)
    return conflict


def _trim_batch_to_size(batch, target_bs: int):
    trimmed = []
    for view in batch:
        tv = {}
        for k, v in view.items():
            if torch.is_tensor(v) and v.shape[:1] == (view["img"].shape[0],):
                tv[k] = v[:target_bs]
            else:
                tv[k] = v
        trimmed.append(tv)
    return trimmed


# ─── Condition-change measurement ────────────────────────────────────────────


def compute_condition_change_calibration(batch_gt, batch_perturbed):
    n_views = len(batch_gt)
    B = batch_gt[0]["ray_directions_cam"].shape[0]
    per_sample = np.zeros(B)
    for b in range(B):
        view_vals = []
        for i in range(n_views):
            r0 = batch_gt[i]["ray_directions_cam"][b]
            rk = batch_perturbed[i]["ray_directions_cam"][b]
            l2 = torch.norm(r0 - rk, dim=-1)
            view_vals.append(
                l2_distance_of_unit_ray_directions_to_angular_error(l2).mean().item()
            )
        per_sample[b] = float(np.mean(view_vals))
    return per_sample


def compute_condition_change_depth(batch_gt, batch_perturbed):
    n_views = len(batch_gt)
    _ensure_depth_along_ray(batch_gt[0])
    B = batch_gt[0]["depth_along_ray"].shape[0]
    per_sample = np.zeros(B)
    for b in range(B):
        view_vals = []
        for i in range(n_views):
            _ensure_depth_along_ray(batch_gt[i])
            _ensure_depth_along_ray(batch_perturbed[i])
            if "depth_along_ray" not in batch_gt[i]:
                continue
            d0 = batch_gt[i]["depth_along_ray"][b, ..., 0]
            dk = batch_perturbed[i]["depth_along_ray"][b, ..., 0]
            valid = d0 > 1e-4
            if valid.sum() > 0:
                rel = (dk[valid] - d0[valid]).abs() / d0[valid].clamp(min=1e-8)
                view_vals.append(rel.mean().item())
        per_sample[b] = float(np.mean(view_vals)) if view_vals else 0.0
    return per_sample


def compute_condition_change_pose(batch_gt, batch_perturbed,
                                   pose_rotation_reference_deg, pose_translation_reference_rel):
    if len(batch_gt) <= 1:
        return np.zeros(batch_gt[0]["camera_pose_quats"].shape[0], dtype=np.float32)
    gt_rel_quats, gt_rel_trans = _build_relative_pose_from_inputs(batch_gt)
    pert_rel_quats, pert_rel_trans = _build_relative_pose_from_inputs(batch_perturbed)
    translation_reference = _estimate_pose_translation_reference(batch_gt)
    pose_deltas = []
    for view_idx in range(1, len(batch_gt)):
        rot_deg = _quaternion_angle_deg(gt_rel_quats[view_idx], pert_rel_quats[view_idx])
        trans_rel = (
            torch.norm(gt_rel_trans[view_idx] - pert_rel_trans[view_idx], dim=-1)
            / translation_reference
        )
        pose_deltas.append(_combine_pose_response(
            rot_deg, trans_rel, pose_rotation_reference_deg, pose_translation_reference_rel
        ))
    if not pose_deltas:
        return np.zeros(batch_gt[0]["camera_pose_quats"].shape[0], dtype=np.float32)
    return torch.stack(pose_deltas, dim=0).mean(dim=0).cpu().numpy()


def get_condition_change_fn(condition_type, pose_rotation_reference_deg,
                             pose_translation_reference_rel):
    if condition_type == "calibration":
        return compute_condition_change_calibration
    if condition_type in ("depth", "lidar"):
        return compute_condition_change_depth
    if condition_type == "pose":
        return lambda bg, bp: compute_condition_change_pose(
            bg, bp, pose_rotation_reference_deg, pose_translation_reference_rel
        )
    raise ValueError(f"Unknown condition_type: {condition_type}")


# ─── Output-change measurement ────────────────────────────────────────────────


def compute_output_change_rays(preds_0, preds_k):
    n_views = len(preds_0)
    B = preds_0[0]["ray_directions"].shape[0]
    per_sample = np.zeros(B)
    for b in range(B):
        view_vals = []
        for i in range(n_views):
            r0 = preds_0[i]["ray_directions"][b]
            rk = preds_k[i]["ray_directions"][b]
            l2 = torch.norm(r0 - rk, dim=-1)
            view_vals.append(
                l2_distance_of_unit_ray_directions_to_angular_error(l2).mean().item()
            )
        per_sample[b] = float(np.mean(view_vals))
    return per_sample


def compute_output_change_depth(preds_0, preds_k, valid_masks):
    n_views = len(preds_0)
    B = valid_masks[0].shape[0]
    per_sample = np.zeros(B)
    for b in range(B):
        view_vals = []
        for i in range(n_views):
            mask = valid_masks[i][b]
            d0 = preds_0[i]["depth_along_ray"][b, ..., 0][mask].detach().cpu()
            dk = preds_k[i]["depth_along_ray"][b, ..., 0][mask].detach().cpu()
            if d0.shape[0] > 0:
                valid_depth = d0.abs() > 1e-4
                if valid_depth.sum() > 0:
                    rel = (dk[valid_depth] - d0[valid_depth]).abs() / d0[valid_depth].abs().clamp(min=1e-8)
                    view_vals.append(rel.mean().item())
        per_sample[b] = float(np.mean(view_vals)) if view_vals else 0.0
    return per_sample


def compute_output_change_pose(preds_0, preds_k, batch_gt,
                                pose_rotation_reference_deg, pose_translation_reference_rel):
    if len(preds_0) <= 1:
        return np.zeros(preds_0[0]["cam_trans"].shape[0], dtype=np.float32)
    pred0_rel_quats, pred0_rel_trans = _build_relative_pose_from_predictions(preds_0)
    predk_rel_quats, predk_rel_trans = _build_relative_pose_from_predictions(preds_k)
    translation_reference = _estimate_pose_translation_reference(batch_gt)
    pose_deltas = []
    for view_idx in range(1, len(preds_0)):
        rot_deg = _quaternion_angle_deg(pred0_rel_quats[view_idx], predk_rel_quats[view_idx])
        trans_rel = (
            torch.norm(pred0_rel_trans[view_idx] - predk_rel_trans[view_idx], dim=-1)
            / translation_reference
        )
        pose_deltas.append(_combine_pose_response(
            rot_deg, trans_rel, pose_rotation_reference_deg, pose_translation_reference_rel
        ))
    if not pose_deltas:
        return np.zeros(preds_0[0]["cam_trans"].shape[0], dtype=np.float32)
    return torch.stack(pose_deltas, dim=0).mean(dim=0).detach().cpu().numpy()


def get_output_change_fn(condition_type, pose_rotation_reference_deg,
                          pose_translation_reference_rel):
    if condition_type == "calibration":
        return lambda p0, pk, batch_gt, vm: compute_output_change_rays(p0, pk)
    if condition_type in ("depth", "lidar"):
        return lambda p0, pk, batch_gt, vm: compute_output_change_depth(p0, pk, vm)
    if condition_type == "pose":
        return lambda p0, pk, batch_gt, vm: compute_output_change_pose(
            p0, pk, batch_gt, pose_rotation_reference_deg, pose_translation_reference_rel
        )
    raise ValueError(f"Unknown condition_type: {condition_type}")


# ─── Reprojection consistency ────────────────────────────────────────────────


def _get_pred_depth_along_ray(pred: dict) -> torch.Tensor | None:
    depth = pred.get("depth_along_ray")
    if depth is not None:
        return depth
    pts3d_cam = pred.get("pts3d_cam")
    if pts3d_cam is None:
        return None
    return torch.norm(pts3d_cam, dim=-1, keepdim=True)


def _subsample_points(points: torch.Tensor, max_points: int) -> torch.Tensor:
    if points.shape[0] <= max_points:
        return points
    idx = torch.linspace(
        0, points.shape[0] - 1, steps=max_points, device=points.device
    ).round().long()
    return points[idx]


def _estimate_scene_overlap_radius(
    batch_original,
    batch_idx: int,
    max_points: int,
    overlap_radius_rel: float,
) -> float:
    gt_points = []
    per_view_budget = max(64, max_points // max(len(batch_original), 1))
    for view in batch_original:
        if "pts3d" not in view:
            continue
        points = view["pts3d"][batch_idx][view["valid_mask"][batch_idx]]
        if points.numel() == 0:
            continue
        finite = torch.isfinite(points).all(dim=-1)
        points = points[finite]
        if points.numel() == 0:
            continue
        gt_points.append(_subsample_points(points, per_view_budget))
    if not gt_points:
        return float("nan")
    stacked = torch.cat(gt_points, dim=0)
    bbox_min = stacked.min(dim=0).values
    bbox_max = stacked.max(dim=0).values
    scene_diag = torch.norm(bbox_max - bbox_min).item()
    return max(scene_diag * overlap_radius_rel, 1e-6)


def _extract_valid_points(
    pointmap: torch.Tensor,
    valid_mask: torch.Tensor,
    batch_idx: int,
    max_points: int,
) -> torch.Tensor | None:
    points = pointmap[batch_idx]
    mask = valid_mask[batch_idx]
    points = points[mask]
    if points.numel() == 0:
        return None
    finite = torch.isfinite(points).all(dim=-1)
    points = points[finite]
    if points.numel() == 0:
        return None
    return _subsample_points(points, max_points)


def _symmetric_overlap_chamfer_distance(
    points_a: torch.Tensor,
    points_b: torch.Tensor,
    overlap_radius: float,
) -> float:
    if points_a is None or points_b is None:
        return float("nan")
    if points_a.shape[0] == 0 or points_b.shape[0] == 0:
        return float("nan")
    distances = torch.cdist(points_a.unsqueeze(0), points_b.unsqueeze(0)).squeeze(0)
    mins_a = distances.min(dim=1).values
    mins_b = distances.min(dim=0).values

    overlap_a = mins_a <= overlap_radius
    overlap_b = mins_b <= overlap_radius
    if overlap_a.sum() == 0 or overlap_b.sum() == 0:
        return float("nan")

    chamfer = 0.5 * (mins_a[overlap_a].mean() + mins_b[overlap_b].mean())
    return float(chamfer.item())


def _compute_pointcloud_rc_for_sample(
    pointmaps: list[torch.Tensor | None],
    valid_masks: list[torch.Tensor],
    batch_idx: int,
    max_points: int,
    overlap_radius: float,
) -> float:
    if len(pointmaps) <= 1:
        return float("nan")
    pairwise = []
    for i in range(len(pointmaps)):
        if pointmaps[i] is None:
            continue
        pts_i = _extract_valid_points(pointmaps[i], valid_masks[i], batch_idx, max_points)
        if pts_i is None:
            continue
        for j in range(i + 1, len(pointmaps)):
            if pointmaps[j] is None:
                continue
            pts_j = _extract_valid_points(pointmaps[j], valid_masks[j], batch_idx, max_points)
            if pts_j is None:
                continue
            pairwise.append(_symmetric_overlap_chamfer_distance(pts_i, pts_j, overlap_radius))
    return _safe_nanmean(pairwise)


def compute_reprojection_consistency_metrics(
    batch_original,
    condition_batch,
    preds,
    max_points: int,
    overlap_radius_rel: float,
) -> list[dict]:
    n_views = len(preds)
    if n_views == 0:
        return []

    batch_size = preds[0]["pts3d"].shape[0]
    original_valid_masks = [view["valid_mask"] for view in batch_original]
    condition_valid_masks = [view["valid_mask"] for view in condition_batch]

    rc_depth_pointmaps = []
    rc_intrinsics_pointmaps = []
    rc_pose_pointmaps = []
    rc_all_pointmaps = []

    for view_idx in range(n_views):
        pred = preds[view_idx]
        pred_depth = _get_pred_depth_along_ray(pred)
        pred_rays = pred.get("ray_directions")
        pred_trans = pred.get("cam_trans")
        pred_quats = pred.get("cam_quats")

        condition_view = condition_batch[view_idx]
        if pred_depth is not None and "ray_directions_cam" in condition_view:
            rc_depth_pointmaps.append(
                convert_ray_dirs_depth_along_ray_pose_trans_quats_to_pointmap(
                    condition_view["ray_directions_cam"],
                    pred_depth,
                    condition_view["camera_pose_trans"],
                    condition_view["camera_pose_quats"],
                )
            )
        else:
            rc_depth_pointmaps.append(None)

        _ensure_depth_along_ray(batch_original[view_idx])
        if (
            "depth_along_ray" in batch_original[view_idx]
            and pred_rays is not None
            and "camera_pose_trans" in batch_original[view_idx]
            and "camera_pose_quats" in batch_original[view_idx]
        ):
            rc_intrinsics_pointmaps.append(
                convert_ray_dirs_depth_along_ray_pose_trans_quats_to_pointmap(
                    pred_rays,
                    batch_original[view_idx]["depth_along_ray"],
                    batch_original[view_idx]["camera_pose_trans"],
                    batch_original[view_idx]["camera_pose_quats"],
                )
            )
        else:
            rc_intrinsics_pointmaps.append(None)

        if (
            "depth_along_ray" in batch_original[view_idx]
            and "ray_directions_cam" in batch_original[view_idx]
            and pred_trans is not None
            and pred_quats is not None
        ):
            rc_pose_pointmaps.append(
                convert_ray_dirs_depth_along_ray_pose_trans_quats_to_pointmap(
                    batch_original[view_idx]["ray_directions_cam"],
                    batch_original[view_idx]["depth_along_ray"],
                    pred_trans,
                    pred_quats,
                )
            )
        else:
            rc_pose_pointmaps.append(None)

        if pred_depth is not None and pred_rays is not None and pred_trans is not None and pred_quats is not None:
            rc_all_pointmaps.append(
                convert_ray_dirs_depth_along_ray_pose_trans_quats_to_pointmap(
                    pred_rays,
                    pred_depth,
                    pred_trans,
                    pred_quats,
                )
            )
        else:
            rc_all_pointmaps.append(None)

    rc_metrics = []
    for batch_idx in range(batch_size):
        overlap_radius = _estimate_scene_overlap_radius(
            batch_original=batch_original,
            batch_idx=batch_idx,
            max_points=max_points,
            overlap_radius_rel=overlap_radius_rel,
        )
        rc_metrics.append(
            {
                "rc_depth": _compute_pointcloud_rc_for_sample(
                    rc_depth_pointmaps, condition_valid_masks, batch_idx, max_points, overlap_radius
                ),
                "rc_intrinsics": _compute_pointcloud_rc_for_sample(
                    rc_intrinsics_pointmaps, original_valid_masks, batch_idx, max_points, overlap_radius
                ),
                "rc_pose": _compute_pointcloud_rc_for_sample(
                    rc_pose_pointmaps, original_valid_masks, batch_idx, max_points, overlap_radius
                ),
                "rc_all": _compute_pointcloud_rc_for_sample(
                    rc_all_pointmaps, original_valid_masks, batch_idx, max_points, overlap_radius
                ),
            }
        )
    return rc_metrics


# ─── Standard metric computation ──────────────────────────────────────────────


def get_all_info_for_metric_computation(batch, preds, norm_mode="avg_dis"):
    """Normalised quantities for standard metric evaluation.

    Returns (gt_info, pr_info, valid_masks_cpu).

    CHANGE 1 NOTE:
    This function is now called in TWO modes per perturbed level:
      (A) get_all_info_for_metric_computation(perturbed_batch, preds_k)
          → gt_info contains PERTURBED conditions  → used for ICE computation
      (B) get_all_info_for_metric_computation(original_batch, preds_k)
          → gt_info contains ORIGINAL GT values    → used for GTA computation
    The distinction is made at the call site (_run_one_condition_sweep).
    """
    n_views = len(batch)
    batch_size = batch[0]["camera_pose"].shape[0]

    in_camera0 = inv(batch[0]["camera_pose"])
    no_norm_gt_pts, no_norm_gt_pts3d_cam = [], []
    no_norm_gt_pose_trans, valid_masks, gt_ray_directions, gt_pose_quats = [], [], [], []

    pred_camera0 = torch.eye(4, device=preds[0]["cam_quats"].device).unsqueeze(0).repeat(batch_size, 1, 1)
    pred_camera0[..., :3, :3] = quaternion_to_rotation_matrix(preds[0]["cam_quats"].clone())
    pred_camera0[..., :3, 3] = preds[0]["cam_trans"].clone()
    pred_in_camera0 = inv(pred_camera0)

    no_norm_pr_pts, no_norm_pr_pts3d_cam = [], []
    no_norm_pr_pose_trans, pr_ray_directions, pr_pose_quats = [], [], []
    metric_pr_pts_to_compute_scale = []
    pr_depth_along_ray = []

    for i in range(n_views):
        no_norm_gt_pts.append(geotrf(in_camera0, batch[i]["pts3d"]))
        valid_masks.append(batch[i]["valid_mask"].clone())
        gt_ray_directions.append(batch[i]["ray_directions_cam"])
        no_norm_gt_pts3d_cam.append(batch[i]["pts3d_cam"])

        if i == 0:
            dtype = gt_ray_directions[0].dtype
            dev = gt_ray_directions[0].device
            gt_pose_quats.append(
                torch.tensor([0, 0, 0, 1], dtype=dtype, device=dev).unsqueeze(0).repeat(batch_size, 1)
            )
            no_norm_gt_pose_trans.append(torch.zeros(batch_size, 3, dtype=dtype, device=dev))
        else:
            q1, t1 = transform_pose_using_quats_and_trans_2_to_1(
                batch[0]["camera_pose_quats"], batch[0]["camera_pose_trans"],
                batch[i]["camera_pose_quats"], batch[i]["camera_pose_trans"],
            )
            gt_pose_quats.append(q1)
            no_norm_gt_pose_trans.append(t1)

        pr_q, pr_t = transform_pose_using_quats_and_trans_2_to_1(
            preds[0]["cam_quats"], preds[0]["cam_trans"],
            preds[i]["cam_quats"], preds[i]["cam_trans"],
        )
        pr_pts3d_v0 = geotrf(pred_in_camera0, preds[i]["pts3d"])

        if "metric_scaling_factor" in preds[i]:
            sf = preds[i]["metric_scaling_factor"].unsqueeze(-1).unsqueeze(-1)
            no_norm_pr_pts.append(pr_pts3d_v0 / sf)
            no_norm_pr_pts3d_cam.append(preds[i]["pts3d_cam"] / sf)
            no_norm_pr_pose_trans.append(pr_t / preds[i]["metric_scaling_factor"])
            metric_pr_pts_to_compute_scale.append(pr_pts3d_v0.detach() * sf)
        else:
            no_norm_pr_pts.append(pr_pts3d_v0)
            no_norm_pr_pts3d_cam.append(preds[i]["pts3d_cam"])
            no_norm_pr_pose_trans.append(pr_t)
            metric_pr_pts_to_compute_scale.append(pr_pts3d_v0.clone())

        pr_ray_directions.append(preds[i]["ray_directions"])
        pr_pose_quats.append(pr_q)
        pr_depth_along_ray.append(preds[i].get("depth_along_ray"))

    pr_norm_out = normalize_multiple_pointclouds(no_norm_pr_pts, valid_masks, norm_mode, ret_factor=True)
    pr_pts_norm, pr_norm_factor = pr_norm_out[:-1], pr_norm_out[-1]
    gt_norm_out = normalize_multiple_pointclouds(no_norm_gt_pts, valid_masks, norm_mode, ret_factor=True)
    gt_pts_norm, gt_norm_factor = gt_norm_out[:-1], gt_norm_out[-1]

    gt_pts = [gt_pts_norm[i].cpu() for i in range(n_views)]
    pr_pts = [pr_pts_norm[i].cpu() for i in range(n_views)]
    gt_pts3d_cam = [no_norm_gt_pts3d_cam[i] / gt_norm_factor for i in range(n_views)]
    pr_pts3d_cam = [no_norm_pr_pts3d_cam[i] / pr_norm_factor for i in range(n_views)]
    gt_pose_trans = [no_norm_gt_pose_trans[i] / gt_norm_factor[:, :, 0, 0] for i in range(n_views)]
    pr_pose_trans = [no_norm_pr_pose_trans[i] / pr_norm_factor[:, :, 0, 0] for i in range(n_views)]

    metric_scale_mask = batch[0]["is_metric_scale"]
    valid_gt_norm_mask = gt_norm_factor[:, 0, 0, 0] > 1e-8
    valid_metric_mask = metric_scale_mask & valid_gt_norm_mask

    if valid_metric_mask.any():
        mp_out = normalize_multiple_pointclouds(
            metric_pr_pts_to_compute_scale, valid_masks, norm_mode, ret_factor=True
        )
        gt_metric_nf = gt_norm_factor[valid_metric_mask].cpu()
        pr_metric_nf = mp_out[-1][valid_metric_mask].cpu()
    else:
        gt_metric_nf = pr_metric_nf = None

    gt_poses, pr_poses, gt_z_depths, pr_z_depths = [], [], [], []
    for i in range(n_views):
        def _make_pose(quats, trans):
            P = torch.eye(4, device=quats.device).unsqueeze(0).repeat(quats.shape[0], 1, 1)
            P[..., :3, :3] = quaternion_to_rotation_matrix(quats)
            P[..., :3, 3] = trans
            return P
        gt_poses.append(_make_pose(gt_pose_quats[i], gt_pose_trans[i]))
        pr_poses.append(_make_pose(pr_pose_quats[i], pr_pose_trans[i]))
        gt_z_depths.append(gt_pts3d_cam[i][..., 2:].cpu())
        pr_z_depths.append(pr_pts3d_cam[i][..., 2:].cpu())

    valid_masks_cpu = [m.cpu() for m in valid_masks]

    gt_depth_along_ray = []
    for i in range(n_views):
        _ensure_depth_along_ray(batch[i])
        gt_depth_along_ray.append(
            batch[i]["depth_along_ray"].cpu() if "depth_along_ray" in batch[i] else None
        )

    gt_info = dict(
        ray_directions=gt_ray_directions,
        z_depths=gt_z_depths,
        poses=gt_poses,
        pts3d=gt_pts,
        metric_scale=gt_metric_nf,
        depth_along_ray=gt_depth_along_ray,
    )
    pr_info = dict(
        ray_directions=pr_ray_directions,
        z_depths=pr_z_depths,
        poses=pr_poses,
        pts3d=pr_pts,
        metric_scale=pr_metric_nf,
        depth_along_ray=pr_depth_along_ray,
    )
    return gt_info, pr_info, valid_masks_cpu


def compute_standard_metrics_for_sample(batch_idx, n_views, gt_info, pr_info, valid_masks):
    """Compute per-sample metrics.

    When called with a PERTURBED gt_info → metric keys carry ICE semantics:
      ray_ice_deg / depth_ice_rel / pose_ice_se3  (pred vs perturbed input)

    When called with the ORIGINAL gt_info → metric keys carry GTA semantics:
      ray_gta_deg / depth_gta_rel / pose_gta_se3  (pred vs ground truth)

    The caller is responsible for renaming the relevant keys; this function
    always uses the same internal names and they are renamed in
    _compute_metrics_dual below.
    """
    pts_abs_rel_views, pts_inlier_views = [], []
    zdepth_abs_rel_views, zdepth_inlier_views = [], []
    ray_err_views, depth_cce_views = [], []
    gt_poses_set, pr_poses_set = [], []

    for vi in range(n_views):
        mask = valid_masks[vi][batch_idx].numpy()
        pts_abs_rel_views.append(m_rel_ae(
            gt=gt_info["pts3d"][vi][batch_idx].numpy(),
            pred=pr_info["pts3d"][vi][batch_idx].numpy(),
            mask=mask,
        ))
        pts_inlier_views.append(thresh_inliers(
            gt=gt_info["pts3d"][vi][batch_idx].numpy(),
            pred=pr_info["pts3d"][vi][batch_idx].numpy(),
            mask=mask, thresh=1.03,
        ))
        zdepth_abs_rel_views.append(m_rel_ae(
            gt=gt_info["z_depths"][vi][batch_idx].numpy(),
            pred=pr_info["z_depths"][vi][batch_idx].numpy(),
            mask=mask,
        ))
        zdepth_inlier_views.append(thresh_inliers(
            gt=gt_info["z_depths"][vi][batch_idx].numpy(),
            pred=pr_info["z_depths"][vi][batch_idx].numpy(),
            mask=mask, thresh=1.03,
        ))
        ray_l2 = torch.norm(
            gt_info["ray_directions"][vi][batch_idx] - pr_info["ray_directions"][vi][batch_idx],
            dim=-1,
        )
        ray_err_views.append(
            l2_distance_of_unit_ray_directions_to_angular_error(ray_l2).mean().item()
        )
        gt_d = gt_info["depth_along_ray"][vi]
        pr_d = pr_info["depth_along_ray"][vi]
        if gt_d is not None and pr_d is not None:
            gt_d_s = gt_d[batch_idx, ..., 0]
            pr_d_s = pr_d[batch_idx, ..., 0]
            gt_d_s = gt_d_s.cpu() if torch.is_tensor(gt_d_s) else gt_d_s
            pr_d_s = pr_d_s.cpu() if torch.is_tensor(pr_d_s) else pr_d_s
            depth_cce_views.append(m_rel_ae(
                gt=gt_d_s.unsqueeze(-1).numpy(),
                pred=pr_d_s.unsqueeze(-1).numpy(),
                mask=mask,
            ))
        gt_poses_set.append(gt_info["poses"][vi][batch_idx])
        pr_poses_set.append(pr_info["poses"][vi][batch_idx])

    pose_ate = evaluate_ate(gt_traj=gt_poses_set, est_traj=pr_poses_set)
    gt_stk = torch.stack(gt_poses_set)
    pr_stk = torch.stack(pr_poses_set)
    rr, tr = se3_to_relative_pose_error(pr_stk, gt_stk, n_views)
    auc5, _ = calculate_auc_np(rr.cpu().numpy(), tr.cpu().numpy(), max_threshold=5)

    rel_gt_trans, rel_pr_trans = [], []
    for i in range(n_views):
        for j in range(i + 1, n_views):
            gt_rel = inv(gt_stk[i].unsqueeze(0)).bmm(gt_stk[j].unsqueeze(0))[0]
            pr_rel = inv(pr_stk[i].unsqueeze(0)).bmm(pr_stk[j].unsqueeze(0))[0]
            rel_gt_trans.append(gt_rel[:3, 3])
            rel_pr_trans.append(pr_rel[:3, 3])
    if rel_gt_trans:
        rel_gt_trans = torch.stack(rel_gt_trans, dim=0)
        rel_pr_trans = torch.stack(rel_pr_trans, dim=0)
        pose_rel_trans_abs_rel = (
            torch.norm(rel_pr_trans - rel_gt_trans, dim=-1)
            / torch.norm(rel_gt_trans, dim=-1).clamp(min=1e-8)
        ).mean().item()
    else:
        pose_rel_trans_abs_rel = 0.0
    pose_rpe_rot_deg = rr.mean().item() if rr.numel() > 0 else 0.0

    out = dict(
        pointmaps_abs_rel=float(np.nanmean(pts_abs_rel_views)),
        pointmaps_inlier_103=float(np.nanmean(pts_inlier_views)),
        z_depth_abs_rel=float(np.nanmean(zdepth_abs_rel_views)),
        z_depth_inlier_103=float(np.nanmean(zdepth_inlier_views)),
        # NOTE: caller renames these keys to ice_* or gta_* depending on mode
        ray_cce_deg=float(np.nanmean(ray_err_views)),
        depth_cce_rel=float(np.nanmean(depth_cce_views)) if depth_cce_views else float("nan"),
        pose_ate_rmse=float(pose_ate),
        pose_rpe_rot_deg=float(pose_rpe_rot_deg),
        pose_rel_trans_abs_rel=float(pose_rel_trans_abs_rel),
        pose_auc_5=float(auc5 * 100.0),
    )
    if gt_info["metric_scale"] is not None and batch_idx < gt_info["metric_scale"].shape[0]:
        gt_ms = gt_info["metric_scale"][batch_idx].item()
        pr_ms = pr_info["metric_scale"][batch_idx].item()
        if abs(gt_ms) > 1e-8:
            out["metric_scale_abs_rel"] = float(abs(pr_ms - gt_ms) / gt_ms)
    return out


# ─── CHANGE 1: Dual-mode metric computation (ICE + GTA) ──────────────────────
#
# At every perturbed level we run inference ONCE (preds_k) but evaluate TWICE:
#   Pass A: get_all_info(perturbed_batch,  preds_k) → ICE  (pred vs what we gave it)
#   Pass B: get_all_info(original_batch,   preds_k) → GTA  (pred vs ground truth)
#
# This cleanly separates "obedience to input" from "reconstruction accuracy".

_ICE_RENAME_MAP = {
    "ray_cce_deg": "ray_ice_deg",
    "depth_cce_rel": "depth_ice_rel",
    "pose_ate_rmse": "pose_ice_ate",
    "pose_rpe_rot_deg": "pose_ice_rpe_rot_deg",
    "pose_rel_trans_abs_rel": "pose_ice_rel_trans",
}

_GTA_RENAME_MAP = {
    "ray_cce_deg": "ray_gta_deg",
    "depth_cce_rel": "depth_gta_rel",
    "pose_ate_rmse": "pose_gta_ate",
    "pose_rpe_rot_deg": "pose_gta_rpe_rot_deg",
    "pose_rel_trans_abs_rel": "pose_gta_rel_trans",
}


def _rename_metric_dict(metrics: dict, rename_map: dict) -> dict:
    return {rename_map.get(key, key): value for key, value in metrics.items()}


def _RENAME_ICE(m: dict) -> dict:
    """Rename the raw cce keys to ice_* to mark them as Input-Consistency Error."""
    return _rename_metric_dict(m, _ICE_RENAME_MAP)


def _RENAME_GTA(m: dict) -> dict:
    """Rename the raw cce keys to gta_* to mark them as GT-Accuracy."""
    return _rename_metric_dict(m, _GTA_RENAME_MAP)


def _compute_metrics_dual(
    batch_original,
    perturbed_batch,
    preds_k,
    n_views,
    batch_size,
    pose_rotation_reference_deg: float,
    pose_translation_reference_rel: float,
):
    """Compute ICE and GTA metrics for all samples in a batch.

    Returns:
        ice_list: [dict per sample]  — ICE metrics (pred vs perturbed input)
        gta_list: [dict per sample]  — GTA metrics (pred vs original GT)
    """
    # ICE: evaluate against perturbed conditions
    gt_info_ice, pr_info, vm = get_all_info_for_metric_computation(perturbed_batch, preds_k)
    # GTA: evaluate against original conditions (reuse pr_info, different gt_info)
    gt_info_gta, _, _ = get_all_info_for_metric_computation(batch_original, preds_k)

    ice_list, gta_list = [], []
    for bi in range(batch_size):
        ice_raw = compute_standard_metrics_for_sample(bi, n_views, gt_info_ice, pr_info, vm)
        gta_raw = compute_standard_metrics_for_sample(bi, n_views, gt_info_gta, pr_info, vm)
        ice_metrics = _RENAME_ICE(ice_raw)
        gta_metrics = _RENAME_GTA(gta_raw)
        if (
            "pose_ice_rpe_rot_deg" in ice_metrics
            and "pose_ice_rel_trans" in ice_metrics
            and not (np.isnan(ice_metrics["pose_ice_rpe_rot_deg"]) or np.isnan(ice_metrics["pose_ice_rel_trans"]))
        ):
            ice_metrics["pose_ice_se3"] = float(
                0.5 * (
                    ice_metrics["pose_ice_rpe_rot_deg"] / max(pose_rotation_reference_deg, 1e-6)
                    + ice_metrics["pose_ice_rel_trans"] / max(pose_translation_reference_rel, 1e-6)
                )
            )
        if (
            "pose_gta_rpe_rot_deg" in gta_metrics
            and "pose_gta_rel_trans" in gta_metrics
            and not (np.isnan(gta_metrics["pose_gta_rpe_rot_deg"]) or np.isnan(gta_metrics["pose_gta_rel_trans"]))
        ):
            gta_metrics["pose_gta_se3"] = float(
                0.5 * (
                    gta_metrics["pose_gta_rpe_rot_deg"] / max(pose_rotation_reference_deg, 1e-6)
                    + gta_metrics["pose_gta_rel_trans"] / max(pose_translation_reference_rel, 1e-6)
                )
            )
        ice_list.append(ice_metrics)
        gta_list.append(gta_metrics)
    return ice_list, gta_list, vm


# ─── Model configuration ──────────────────────────────────────────────────────


def configure_model(model, model_kwargs: dict):
    if model_kwargs.get("use_model_task_config", False):
        if hasattr(model, "_restore_original_geometric_input_config"):
            model._restore_original_geometric_input_config()
        elif hasattr(model, "_original_geometric_config") and hasattr(model, "geometric_input_config"):
            model.geometric_input_config.update(model._original_geometric_config)
        return

    if not hasattr(model, "_configure_geometric_input_config"):
        raise ValueError("Model does not support _configure_geometric_input_config.")
    defaults = dict(
        use_calibration=False, use_depth=False, use_pose=False,
        use_depth_scale=False, use_pose_scale=False,
    )
    defaults.update(model_kwargs)
    model._configure_geometric_input_config(**defaults)


def _resolve_selected_combinations(args, combinations):
    requested = list(getattr(args, "selected_combinations", []))
    if not requested:
        return combinations
    requested = {_canonicalize_combination_name(n) for n in requested}
    filtered = [c for c in combinations if _canonicalize_combination_name(c["name"]) in requested]
    if not filtered:
        raise ValueError("selected_combinations did not match any configured combination names.")
    return filtered


# ─── CRS / MS aggregation ─────────────────────────────────────────────────────


def aggregate_crs_ms(per_sample_changes: dict, level_specs: list) -> dict:
    spec_sort_map = {spec["label"]: spec["sort_value"] for spec in level_specs}
    level_keys = sorted(
        per_sample_changes.keys(),
        key=lambda k: spec_sort_map.get(k, float("inf")),
    )
    if not level_keys:
        return dict(crs=float("nan"), ms=float("nan"), crs_per_level={})

    crs_vals_all = []
    crs_per_level = {}
    for k in level_keys:
        ratios = [oc / cc for oc, cc in per_sample_changes[k] if cc > 1e-6]
        if ratios:
            crs_per_level[k] = float(np.mean(ratios))
            crs_vals_all.extend(ratios)
    crs = float(np.mean(crs_vals_all)) if crs_vals_all else float("nan")

    n_samples = len(per_sample_changes[level_keys[0]]) if level_keys else 0
    if n_samples == 0 or len(level_keys) < 2:
        ms = float("nan")
    else:
        ms_pass = sum(
            all(
                per_sample_changes[level_keys[j]][s][0]
                <= per_sample_changes[level_keys[j + 1]][s][0]
                for j in range(len(level_keys) - 1)
            )
            for s in range(n_samples)
        )
        ms = ms_pass / n_samples

    return dict(crs=crs, ms=ms, crs_per_level={str(k): v for k, v in crs_per_level.items()})


# ─── CHANGE 2: Explicit conflict preference test ──────────────────────────────
#
# Previously: inferred from high-σ random perturbations (ambiguous).
# Now: inject a cross-scene condition (unambiguous semantic conflict),
#      then compare ICE vs GTA per sample.
#
#   ICE  = dist(pred,  conflicting_condition)   — did model follow the fake condition?
#   GTA  = dist(pred,  ground_truth)            — did model follow the image?
#
#   image_preference_score = fraction(ICE > GTA)
#     → 1.0 means model always ignored the condition and trusted the image
#     → 0.0 means model always obeyed the condition even when it was wrong
#
# The "conflict buffer" is a rotating queue of recent batches.  When a new
# batch arrives, the previous batch's conditions serve as the "donor".

def run_conflict_preference_test(
    model,
    data_loader,
    condition_type: str,
    amp: bool,
    amp_dtype,
    device: torch.device,
    max_batches: int | None,
    pose_rotation_reference_deg: float,
    pose_translation_reference_rel: float,
    rc_max_points: int,
    rc_overlap_radius_rel: float,
) -> dict:
    """Run explicit conflict preference test.

    For each batch:
      1. Keep a rolling "donor" batch (previous batch's conditions).
      2. Build conflict_batch: images from current, conditions from donor.
      3. Run model on conflict_batch → preds_conflict.
      4. Compute ICE  = dist(pred_conflict, donor_condition)   [input-consistency]
         Compute GTA  = dist(pred_conflict, host_gt)           [accuracy vs real world]
      5. image_preference per sample = (ICE > GTA).

    Returns aggregated dict with image_preference_score and per-sample details.
    """
    if condition_type not in _CONDITION_ICE_METRIC:
        return dict(
            image_preference_score=float("nan"),
            note=f"Condition type '{condition_type}' not supported for CPT.",
        )

    ice_key = _CONDITION_ICE_METRIC[condition_type]   # e.g. "ray_ice_deg"
    gta_key = _CONDITION_GTA_METRIC[condition_type]   # e.g. "ray_gta_deg"

    ice_values, gta_values = [], []
    per_scene_results = {}
    donor_batch = None
    skipped_initial_donor_batch = False

    for batch_idx_loader, batch in enumerate(data_loader):
        if max_batches is not None and batch_idx_loader >= max_batches:
            break
        batch = transfer_batch_to_device(batch, device)
        for view in batch:
            _ensure_depth_along_ray(view)

        if not _condition_available_in_batch(batch, condition_type):
            continue
        if condition_type == "pose" and len(batch) <= 1:
            log.warning("CPT: skipping single-view batch %d for pose condition.", batch_idx_loader)
            continue

        if donor_batch is None:
            # First batch: store as donor and move on — we need two batches
            donor_batch = batch
            if not skipped_initial_donor_batch:
                log.warning(
                    "CPT: batch %d is used only as donor; evaluation starts from the next eligible batch. "
                    "Single-batch datasets will produce no CPT result.",
                    batch_idx_loader,
                )
                skipped_initial_donor_batch = True
            continue

        # Build conflict batch: images from `batch`, conditions from `donor_batch`
        try:
            conflict_batch = create_conflict_batch(batch, donor_batch, condition_type)
        except Exception as e:
            log.warning("CPT: create_conflict_batch failed (batch %d): %s", batch_idx_loader, e)
            donor_batch = batch
            continue

        conflict_batch = transfer_batch_to_device(conflict_batch, device)

        # Tail batches can be smaller than the rolling donor batch.
        # Keep the host GT batch aligned with the constructed conflict batch.
        shared_bs = conflict_batch[0]["img"].shape[0]
        host_batch = batch if batch[0]["img"].shape[0] == shared_bs else _trim_batch_to_size(batch, shared_bs)

        with torch.autocast(device.type, enabled=amp, dtype=amp_dtype):
            preds_conflict = model(conflict_batch)

        n_views = len(host_batch)
        batch_size = host_batch[0]["img"].shape[0]

        # ICE: how well does pred follow the DONOR (conflicting) condition?
        gt_info_ice, pr_info, vm = get_all_info_for_metric_computation(conflict_batch, preds_conflict)
        # GTA: how well does pred match the HOST ground truth?
        gt_info_gta, _, _ = get_all_info_for_metric_computation(host_batch, preds_conflict)

        rc_metrics = compute_reprojection_consistency_metrics(
            batch_original=host_batch,
            condition_batch=conflict_batch,
            preds=preds_conflict,
            max_points=rc_max_points,
            overlap_radius_rel=rc_overlap_radius_rel,
        )

        for bi in range(batch_size):
            scene = host_batch[0]["label"][bi]
            ice_raw = compute_standard_metrics_for_sample(bi, n_views, gt_info_ice, pr_info, vm)
            gta_raw = compute_standard_metrics_for_sample(bi, n_views, gt_info_gta, pr_info, vm)
            ice_m = _RENAME_ICE(ice_raw)
            gta_m = _RENAME_GTA(gta_raw)
            # 手动合成 pose_ice_se3 / pose_gta_se3
            if condition_type == "pose":
                for m, rot_k, trans_k, out_k in [
                    (ice_m, "pose_ice_rpe_rot_deg", "pose_ice_rel_trans", "pose_ice_se3"),
                    (gta_m, "pose_gta_rpe_rot_deg", "pose_gta_rel_trans", "pose_gta_se3"),
                ]:
                    rot_v = m.get(rot_k, float("nan"))
                    trans_v = m.get(trans_k, float("nan"))
                    if not (np.isnan(rot_v) or np.isnan(trans_v)):
                        m[out_k] = 0.5 * (
                            rot_v / max(pose_rotation_reference_deg, 1e-6)
                            + trans_v / max(pose_translation_reference_rel, 1e-6)
                        )
            ice_val = ice_m.get(ice_key, float("nan"))
            gta_val = gta_m.get(gta_key, float("nan"))
            if not (np.isnan(ice_val) or np.isnan(gta_val)):
                ice_values.append(ice_val)
                gta_values.append(gta_val)
                sample_metrics = {
                    **_build_accuracy_metrics(gta_m),
                    **_build_primary_accuracy_metric(gta_m, condition_type),
                    **_build_rc_metrics(rc_metrics[bi]),
                    **_build_cce_metrics(ice_m, condition_type),
                    **_compute_preference_metrics(ice_val, gta_val),
                }
                per_scene_results.setdefault(scene, []).append(sample_metrics)

        # Rotate donor
        donor_batch = batch

    if not ice_values:
        log.warning(
            "CPT: no valid conflict samples were collected. The dataset may have fewer than two eligible batches "
            "for condition '%s'.",
            condition_type,
        )
        return dict(
            image_preference_score=float("nan"),
            note="CPT: no valid samples collected (check condition availability).",
            per_scene_results={},
            per_scene_avg={},
        )

    ice_arr = np.array(ice_values)
    gta_arr = np.array(gta_values)

    # image_preference: fraction of samples where model was closer to GT than to donor condition
    image_preference_score = float(np.mean(ice_arr > gta_arr))

    # Degree of preference: how much larger is ICE vs GTA on average?
    mean_ice = float(np.mean(ice_arr))
    mean_gta = float(np.mean(gta_arr))

    if image_preference_score > 0.6:
        note = (
            f"[{condition_type}] PREFERS IMAGE: model output closer to host GT than to donor "
            f"condition in {image_preference_score*100:.1f}% of samples "
            f"(mean ICE={mean_ice:.4f}, mean GTA={mean_gta:.4f})."
        )
    elif image_preference_score < 0.4:
        note = (
            f"[{condition_type}] OBEYS CONDITION: model output closer to conflicting donor "
            f"condition in {(1-image_preference_score)*100:.1f}% of samples "
            f"(mean ICE={mean_ice:.4f}, mean GTA={mean_gta:.4f})."
        )
    else:
        note = (
            f"[{condition_type}] MIXED preference "
            f"(image_pref={image_preference_score:.3f}, "
            f"mean ICE={mean_ice:.4f}, mean GTA={mean_gta:.4f})."
        )

    return dict(
        image_preference_score=image_preference_score,
        mean_ice=mean_ice,
        mean_gta=mean_gta,
        n_samples=len(ice_values),
        note=note,
        per_scene_results=per_scene_results,
        per_scene_avg={scene: _mean_dict_from_scene_results({scene: metrics})
                       for scene, metrics in per_scene_results.items()},
        avg_metrics=_mean_dict_from_scene_results(per_scene_results),
    )


# ─── Dataset + device helpers ─────────────────────────────────────────────────

_IGNORE_KEYS = {
    "depthmap", "dataset", "label", "instance",
    "idx", "true_shape", "rng", "data_norm_type",
}


def build_dataset(dataset_str, batch_size, num_workers):
    print(f"Building data loader: {dataset_str}")
    loader = get_test_data_loader(
        dataset_str, batch_size=batch_size, num_workers=num_workers,
        pin_mem=True, shuffle=False, drop_last=False,
    )
    print(f"  → {len(loader)} batches")
    return loader


def transfer_batch_to_device(batch, device):
    for view in batch:
        for k in list(view.keys()):
            if k not in _IGNORE_KEYS and torch.is_tensor(view[k]):
                view[k] = view[k].to(device, non_blocking=True)
    return batch


# ─── Per-combination obedience test ───────────────────────────────────────────


def _run_one_condition_sweep(
    model, data_loader, condition_type: str,
    level_specs: list, amp: bool, amp_dtype,
    scenes: list, device: torch.device,
    max_batches: int | None,
    pose_rotation_reference_deg: float,
    pose_translation_reference_rel: float,
    keep_reference_view_clean: bool,
    rc_max_points: int,
    rc_overlap_radius_rel: float,
):
    """Run the sensitivity sweep for a single condition type.

    CHANGE 1: At every perturbed level we now collect BOTH:
      - ICE metrics  (pred vs perturbed input condition)
      - GTA metrics  (pred vs original ground truth)
    stored under separate keys in per_level_scene_results.

    per_level_scene_results structure:
      {level_label: {scene: [merged_metric_dict, …]}}
    where merged_metric_dict contains both ice_* and gta_* keys.
    """
    per_level_scene_results = {
        level["label"]: {sc: [] for sc in scenes}
        for level in level_specs
    }
    per_sample_changes = {level["label"]: [] for level in level_specs[1:]}

    condition_change_fn = get_condition_change_fn(
        condition_type, pose_rotation_reference_deg, pose_translation_reference_rel
    )
    output_change_fn = get_output_change_fn(
        condition_type, pose_rotation_reference_deg, pose_translation_reference_rel
    )

    for batch_idx_loader, batch in enumerate(data_loader):
        if max_batches is not None and batch_idx_loader >= max_batches:
            break
        batch = transfer_batch_to_device(batch, device)
        n_views = len(batch)
        batch_size = batch[0]["img"].shape[0]
        valid_masks = [batch[i]["valid_mask"] for i in range(n_views)]

        for view in batch:
            _ensure_depth_along_ray(view)

        if not _condition_available_in_batch(batch, condition_type):
            raise ValueError(
                f"Condition '{condition_type}' is unavailable in the loaded batch."
            )
        if condition_type == "pose" and n_views <= 1:
            log.warning(
                "Skipping batch %d: pose condition requires n_views > 1 but got %d.",
                batch_idx_loader, n_views,
            )
            continue

        # ── Level 0: GT conditions ────────────────────────────────────────────
        with torch.autocast(device.type, enabled=amp, dtype=amp_dtype):
            preds_0 = model(batch)

        # At level 0, ICE == GTA (no perturbation), so one pass suffices.
        # We store results under both ice_* and gta_* by aliasing.
        gt_info_0, pr_info_0, vm_0 = get_all_info_for_metric_computation(batch, preds_0)
        rc_metrics_0 = compute_reprojection_consistency_metrics(
            batch_original=batch,
            condition_batch=batch,
            preds=preds_0,
            max_points=rc_max_points,
            overlap_radius_rel=rc_overlap_radius_rel,
        )
        lbl0 = level_specs[0]["label"]
        for bi in range(batch_size):
            scene = batch[0]["label"][bi]
            raw = compute_standard_metrics_for_sample(bi, n_views, gt_info_0, pr_info_0, vm_0)
            # At σ=0, ICE = GTA — store under both names
            merged = {**_RENAME_ICE(raw), **_RENAME_GTA(raw)}
            # Also keep the shared accuracy metrics (pointmaps, z_depth, etc.)
            merged.update({k: v for k, v in raw.items()
                           if k not in ("ray_cce_deg", "depth_cce_rel",
                                        "pose_ate_rmse", "pose_rpe_rot_deg",
                                        "pose_rel_trans_abs_rel")})
            merged.update({
                "input_shift.primary": 0.0,
                "output_shift.primary": 0.0,
                "crs.primary": float("nan"),
                "follow.primary": float("nan"),
            })
            merged.update(rc_metrics_0[bi])
            per_level_scene_results[lbl0][scene].append(merged)

        # ── Levels 1..K: perturbed conditions ─────────────────────────────────
        for level_spec in level_specs[1:]:
            perturbed_batch = create_perturbed_batch(
                batch=batch,
                condition_type=condition_type,
                level_spec=level_spec,
                keep_reference_view_clean=keep_reference_view_clean,
            )

            with torch.autocast(device.type, enabled=amp, dtype=amp_dtype):
                preds_k = model(perturbed_batch)

            # CHANGE 1: dual evaluation
            ice_list, gta_list, vm_k = _compute_metrics_dual(
                batch_original=batch,
                perturbed_batch=perturbed_batch,
                preds_k=preds_k,
                n_views=n_views,
                batch_size=batch_size,
                pose_rotation_reference_deg=pose_rotation_reference_deg,
                pose_translation_reference_rel=pose_translation_reference_rel,
            )
            rc_metrics = compute_reprojection_consistency_metrics(
                batch_original=batch,
                condition_batch=perturbed_batch,
                preds=preds_k,
                max_points=rc_max_points,
                overlap_radius_rel=rc_overlap_radius_rel,
            )

            lblk = level_spec["label"]
            for bi in range(batch_size):
                scene = batch[0]["label"][bi]
                # Merge ice + gta into one dict for this sample/level
                merged = {**ice_list[bi], **gta_list[bi], **rc_metrics[bi]}
                per_level_scene_results[lblk][scene].append(merged)

            # Per-sample output / condition changes for CRS / MS
            oc = output_change_fn(preds_0, preds_k, batch, valid_masks)
            cc = condition_change_fn(batch, perturbed_batch)
            for bi in range(batch_size):
                cce_primary = (
                    ice_list[bi].get("ray_ice_deg", float("nan"))
                    if condition_type == "calibration"
                    else ice_list[bi].get("depth_ice_rel", float("nan"))
                    if condition_type in ("depth", "lidar")
                    else ice_list[bi].get("pose_ice_se3", float("nan"))
                )
                crs_value = float(oc[bi] / cc[bi]) if cc[bi] > 1e-6 else float("nan")
                follow_value = _compute_follow_score(cce_primary, float(cc[bi]))
                per_level_scene_results[lblk][batch[0]["label"][bi]][-1].update({
                    "input_shift.primary": float(cc[bi]),
                    "output_shift.primary": float(oc[bi]),
                    "crs.primary": crs_value,
                    "follow.primary": follow_value,
                })
                per_sample_changes[lblk].append((float(oc[bi]), float(cc[bi])))

    return per_level_scene_results, per_sample_changes


def _aggregate_condition_results(
    per_level_scene_results, per_sample_changes,
    level_specs, condition_type,
    pose_rotation_reference_deg: float,
    pose_translation_reference_rel: float,
):
    """Aggregate per-level scene results into a condition-level summary.

    CHANGE 1: per_level_avg now contains both ice_* and gta_* keys.
    CHANGE 3: side_effect_change computed using _CONDITION_AFFECTED_OUTPUTS.
    """
    per_level_avg = {}
    for lbl, scene_results in per_level_scene_results.items():
        all_vals: dict = {}
        for sc_metrics in scene_results.values():
            for m_dict in sc_metrics:
                for k, v in m_dict.items():
                    all_vals.setdefault(k, []).append(v)
        per_level_avg[lbl] = {k: float(np.nanmean(v)) for k, v in all_vals.items()}

        if condition_type == "pose":
            # Build composite pose ICE (se3) and GTA (se3)
            for prefix, rot_key, trans_key, out_key in [
                ("ice", "pose_ice_rpe_rot_deg", "pose_ice_rel_trans", "pose_ice_se3"),
                ("gta", "pose_gta_rpe_rot_deg", "pose_gta_rel_trans", "pose_gta_se3"),
            ]:
                rot_v = per_level_avg[lbl].get(rot_key, float("nan"))
                trans_v = per_level_avg[lbl].get(trans_key, float("nan"))
                if not (np.isnan(rot_v) or np.isnan(trans_v)):
                    per_level_avg[lbl][out_key] = float(
                        0.5 * (
                            rot_v / max(float(pose_rotation_reference_deg), 1e-6)
                            + trans_v / max(float(pose_translation_reference_rel), 1e-6)
                        )
                    )

    obedience = aggregate_crs_ms(per_sample_changes, level_specs)
    response_linearity = _compute_response_linearity(per_sample_changes, level_specs)

    lbl0 = level_specs[0]["label"]
    ice_metric_key = _CONDITION_ICE_METRIC.get(condition_type, "ray_ice_deg")
    gta_metric_key = _CONDITION_GTA_METRIC.get(condition_type, "ray_gta_deg")

    ice_at_gt = per_level_avg.get(lbl0, {}).get(ice_metric_key, float("nan"))
    gta_at_gt = per_level_avg.get(lbl0, {}).get(gta_metric_key, float("nan"))

    ice_curve = {
        lbl: per_level_avg[lbl].get(ice_metric_key, float("nan"))
        for lbl in [l["label"] for l in level_specs]
        if lbl in per_level_avg
    }
    gta_curve = {
        lbl: per_level_avg[lbl].get(gta_metric_key, float("nan"))
        for lbl in [l["label"] for l in level_specs]
        if lbl in per_level_avg
    }
    rc_metric_keys = ("rc_depth", "rc_intrinsics", "rc_pose", "rc_all")
    rc_at_gt = {
        key: per_level_avg.get(lbl0, {}).get(key, float("nan"))
        for key in rc_metric_keys
    }
    rc_curves = {
        key: {
            lbl: per_level_avg[lbl].get(key, float("nan"))
            for lbl in [l["label"] for l in level_specs]
            if lbl in per_level_avg
        }
        for key in rc_metric_keys
    }

    # CHANGE 3: side-effect detection using _CONDITION_AFFECTED_OUTPUTS
    # For each "unaffected" output, compute how much it changed across levels.
    # Large values here = the condition perturbation is leaking into outputs it shouldn't touch.
    affected_spec = _CONDITION_AFFECTED_OUTPUTS.get(condition_type, {})
    unaffected_outputs = affected_spec.get("unaffected", [])
    side_effect_change = {}
    for out_name in unaffected_outputs:
        # Map symbolic name → metric key in per_level_avg
        metric_key = {
            "ray_directions": "ray_gta_deg",
            "depth_along_ray": "depth_gta_rel",
            "relative_pose": "pose_gta_se3",
            "pointmap": "pointmaps_abs_rel",
        }.get(out_name)
        if metric_key is None:
            continue
        baseline_val = per_level_avg.get(lbl0, {}).get(metric_key, float("nan"))
        max_val = max(
            (per_level_avg.get(l["label"], {}).get(metric_key, float("nan"))
             for l in level_specs[1:]),
            default=float("nan"),
        )
        if not (np.isnan(baseline_val) or np.isnan(max_val)):
            side_effect_change[out_name] = float(max_val - baseline_val)

    return dict(
        condition_type=condition_type,
        # ── CHANGE 1: now reports ICE and GTA separately ──
        ice_metric=ice_metric_key,
        gta_metric=gta_metric_key,
        ice_at_gt_conditions=ice_at_gt,   # CCT (input-consistency at σ=0)
        gta_at_gt_conditions=gta_at_gt,   # CCT (accuracy at σ=0, same value as ice at σ=0)
        ice_curve=ice_curve,              # NRT: ICE across σ levels
        gta_curve=gta_curve,              # NRT: GTA across σ levels (should degrade if obedient)
        reprojection_consistency_at_gt=rc_at_gt,
        reprojection_consistency_curve=rc_curves,
        # ── CST ──
        condition_response_score=obedience["crs"],
        crs_per_level=obedience["crs_per_level"],
        monotonicity_score=obedience["ms"],
        response_linearity=response_linearity,
        # ── Full per-level data ──
        per_level_metrics=per_level_avg,
        # ── CHANGE 3: side-effect alarms ──
        side_effect_change=side_effect_change,
        affected_outputs=affected_spec,   # documentation: direct / indirect / unaffected
    )


# ─── Main benchmark ───────────────────────────────────────────────────────────


@torch.no_grad()
def benchmark(args):
    print("Output Directory:", args.output_dir)
    Path(args.output_dir).mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    cudnn.benchmark = not args.disable_cudnn_benchmark

    if args.amp:
        if args.amp_dtype == "fp16":
            amp_dtype = torch.float16
        elif args.amp_dtype == "bf16":
            amp_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        else:
            amp_dtype = torch.float32
    else:
        amp_dtype = torch.float32

    combinations = list(getattr(args, "combinations", []))
    if not combinations:
        raise ValueError("No 'combinations' found in config.")
    combinations = _resolve_selected_combinations(args, combinations)
    print(f"{len(combinations)} input combination(s) to test.")

    pose_rotation_reference_deg = float(getattr(args, "pose_response_rotation_reference_deg", 5.0))
    pose_translation_reference_rel = float(getattr(args, "pose_response_translation_reference_rel", 0.05))
    keep_reference_view_clean = bool(getattr(args, "keep_reference_view_clean", True))
    max_batches = getattr(args, "max_batches", None)
    rc_max_points = int(getattr(args, "reprojection_consistency_max_points", 2048))
    rc_overlap_radius_rel = float(
        getattr(args, "reprojection_consistency_overlap_radius_rel", 0.05)
    )

    data_loaders = {
        dataset_name: build_dataset(dataset_spec, args.batch_size, args.dataset.num_workers)
        for dataset_name, dataset_spec in _parse_dataset_specs(args.dataset.test_dataset)
    }

    model = init_model(args.model.model_str, args.model.model_config, torch_hub_force_reload=False)
    model.to(device)

    if args.model.pretrained:
        print("Loading pretrained:", args.model.pretrained)
        ckpt = torch.load(args.model.pretrained, map_location=device, weights_only=False)
        print(model.load_state_dict(ckpt["model"], strict=False))
        del ckpt

    if getattr(args, "force_model_eval", True):
        model.eval()
    if hasattr(model, "geometric_input_config") and not hasattr(model, "_original_geometric_config"):
        model._original_geometric_config = dict(model.geometric_input_config)

    benchmark_metadata = {
        "benchmark_name": "geometric_condition_obedience_v3",
        "design_notes": {
            "ICE": "Input-Consistency Error: dist(pred, perturbed_input). Lower = more obedient to given input.",
            "GTA": "GT-Accuracy: dist(pred, ground_truth). Lower = better reconstruction.",
            "divergence_interpretation": (
                "At sigma>0, ICE and GTA diverge. "
                "Obedient model: ICE stays low, GTA rises. "
                "Image-biased model: ICE rises, GTA stays flat."
            ),
            "CPT": (
                "Explicit conflict test: cross-scene condition injection. "
                "image_preference_score = fraction(ICE > GTA) under conflict. "
                "1.0 = always ignores conditions, 0.0 = always obeys conditions."
            ),
            "side_effect_change": (
                "How much 'unaffected' outputs changed under condition perturbation. "
                "Non-zero = condition perturbation leaked into outputs it shouldn't touch."
            ),
        },
        "affected_outputs_table": _CONDITION_AFFECTED_OUTPUTS,
        "selected_combinations": [combo["name"] for combo in combinations],
        "selected_protocols": [_protocol_name_from_combo(combo["name"]) for combo in combinations],
        "pose_response_rotation_reference_deg": pose_rotation_reference_deg,
        "pose_response_translation_reference_rel": pose_translation_reference_rel,
        "keep_reference_view_clean": keep_reference_view_clean,
        "max_batches": max_batches,
        "run_cpt": bool(getattr(args, "run_cpt", True)),
        "reprojection_consistency_max_points": rc_max_points,
        "reprojection_consistency_overlap_radius_rel": rc_overlap_radius_rel,
    }
    with open(Path(args.output_dir) / "benchmark_metadata.json", "w") as f:
        json.dump(benchmark_metadata, f, indent=4)

    all_results = {}
    protocol_outputs = {}
    run_cpt = bool(getattr(args, "run_cpt", True))

    for ds_name, data_loader in data_loaders.items():
        print(f"\n{'='*64}\nDataset: {ds_name}\n{'='*64}")
        data_loader.dataset.set_epoch(0)
        scenes = data_loader.dataset.dataset.scenes
        ds_output_dir = Path(args.output_dir) / ds_name
        ds_output_dir.mkdir(parents=True, exist_ok=True)

        ds_results = {}

        for combo in combinations:
            combo_name = combo["name"]
            protocol_name = _protocol_name_from_combo(combo_name)
            model_kwargs = dict(combo.get("model_kwargs", {}))
            perturb_conditions = list(combo.get("perturb_conditions", []))

            print(f"\n  Combination: [{combo_name}]")
            print(f"    model_kwargs: {model_kwargs}")
            print(f"    perturb_conditions: {perturb_conditions}")

            configure_model(model, model_kwargs)
            combo_results = dict(combo_name=combo_name, model_kwargs=model_kwargs)

            if not perturb_conditions:
                # images_only or reference run
                per_level_scene = {"baseline": {sc: [] for sc in scenes}}
                for batch_idx_loader, batch in enumerate(data_loader):
                    if max_batches is not None and batch_idx_loader >= max_batches:
                        break
                    batch = transfer_batch_to_device(batch, device)
                    for view in batch:
                        _ensure_depth_along_ray(view)
                    n_views = len(batch)
                    batch_size = batch[0]["img"].shape[0]
                    with torch.autocast(device.type, enabled=bool(args.amp), dtype=amp_dtype):
                        preds = model(batch)
                    gt_info, pr_info, vm = get_all_info_for_metric_computation(batch, preds)
                    rc_metrics = compute_reprojection_consistency_metrics(
                        batch_original=batch,
                        condition_batch=batch,
                        preds=preds,
                        max_points=rc_max_points,
                        overlap_radius_rel=rc_overlap_radius_rel,
                    )
                    for bi in range(batch_size):
                        scene = batch[0]["label"][bi]
                        m = compute_standard_metrics_for_sample(bi, n_views, gt_info, pr_info, vm)
                        m.update(rc_metrics[bi])
                        per_level_scene["baseline"][scene].append(m)
                data_loader.dataset.set_epoch(0)
                all_vals: dict = {}
                for sc_metrics in per_level_scene["baseline"].values():
                    for m_dict in sc_metrics:
                        for k, v in m_dict.items():
                            all_vals.setdefault(k, []).append(v)
                combo_results["baseline_metrics"] = {k: float(np.nanmean(v)) for k, v in all_vals.items()}
                clean_avg = _build_scenario_average_metrics(combo_results["baseline_metrics"], condition_type=None)
                _store_protocol_scenario_results(
                    protocol_outputs=protocol_outputs,
                    protocol_name=protocol_name,
                    scenario_name="clean",
                    dataset_name=ds_name,
                    per_scene_results=per_level_scene["baseline"],
                    avg_metrics=clean_avg,
                )
                ds_results[combo_name] = combo_results
                continue

            for cond_name in perturb_conditions:
                print(f"    → [Sensitivity sweep] condition: [{cond_name}] ...")
                data_loader.dataset.set_epoch(0)
                level_specs = _build_condition_level_specs(args, cond_name)

                per_level_scene, per_sample_changes = _run_one_condition_sweep(
                    model=model,
                    data_loader=data_loader,
                    condition_type=cond_name,
                    level_specs=level_specs,
                    amp=bool(args.amp),
                    amp_dtype=amp_dtype,
                    scenes=scenes,
                    device=device,
                    max_batches=max_batches,
                    pose_rotation_reference_deg=pose_rotation_reference_deg,
                    pose_translation_reference_rel=pose_translation_reference_rel,
                    keep_reference_view_clean=keep_reference_view_clean,
                    rc_max_points=rc_max_points,
                    rc_overlap_radius_rel=rc_overlap_radius_rel,
                )

                cond_summary = _aggregate_condition_results(
                    per_level_scene, per_sample_changes,
                    level_specs, cond_name,
                    pose_rotation_reference_deg=pose_rotation_reference_deg,
                    pose_translation_reference_rel=pose_translation_reference_rel,
                )
                combo_results[f"obedience_{cond_name}"] = cond_summary
                _store_protocol_metric_summary(
                    protocol_outputs=protocol_outputs,
                    protocol_name=protocol_name,
                    dataset_name=ds_name,
                    condition_name=cond_name,
                    metrics={
                        "cce.clean": cond_summary["ice_at_gt_conditions"],
                        "accuracy.clean": cond_summary["gta_at_gt_conditions"],
                        "reprojection_consistency.depth.clean": cond_summary["reprojection_consistency_at_gt"]["rc_depth"],
                        "reprojection_consistency.intrinsics.clean": cond_summary["reprojection_consistency_at_gt"]["rc_intrinsics"],
                        "reprojection_consistency.pose.clean": cond_summary["reprojection_consistency_at_gt"]["rc_pose"],
                        "reprojection_consistency.all.clean": cond_summary["reprojection_consistency_at_gt"]["rc_all"],
                        "crs.average": cond_summary["condition_response_score"],
                        "monotonicity.average_ms": cond_summary["monotonicity_score"],
                        **cond_summary["response_linearity"],
                    },
                )

                for level_spec in level_specs:
                    level_label = level_spec["label"]
                    scenario_name = (
                        "clean"
                        if level_spec["sort_value"] == 0.0
                        else f"{_CONDITION_TO_SCENARIO_PREFIX.get(cond_name, cond_name)}_perturb_{level_label}"
                    )
                    scenario_avg = _build_scenario_average_metrics(
                        cond_summary["per_level_metrics"][level_label],
                        condition_type=cond_name,
                    )
                    _store_protocol_scenario_results(
                        protocol_outputs=protocol_outputs,
                        protocol_name=protocol_name,
                        scenario_name=scenario_name,
                        dataset_name=ds_name,
                        per_scene_results=per_level_scene[level_label],
                        avg_metrics=scenario_avg,
                    )

                print(f"      ICE (σ=0):  {cond_summary['ice_at_gt_conditions']:.4f}")
                print(f"      GTA (σ=0):  {cond_summary['gta_at_gt_conditions']:.4f}")
                print(f"      CRS:        {cond_summary['condition_response_score']:.4f}")
                print(f"      MS:         {cond_summary['monotonicity_score']:.3f}")
                print(
                    "      RC clean:   "
                    f"depth={cond_summary['reprojection_consistency_at_gt']['rc_depth']:.4f}  "
                    f"intrinsics={cond_summary['reprojection_consistency_at_gt']['rc_intrinsics']:.4f}  "
                    f"pose={cond_summary['reprojection_consistency_at_gt']['rc_pose']:.4f}  "
                    f"all={cond_summary['reprojection_consistency_at_gt']['rc_all']:.4f}"
                )
                print(f"      ICE curve:  { {k: f'{v:.3f}' for k, v in cond_summary['ice_curve'].items()} }")
                print(f"      GTA curve:  { {k: f'{v:.3f}' for k, v in cond_summary['gta_curve'].items()} }")
                if cond_summary["side_effect_change"]:
                    print(f"      Side-effect Δ: {cond_summary['side_effect_change']}")

                # ── CHANGE 2: Run explicit CPT (separate data pass) ───────────
                if run_cpt:
                    print(f"    → [Conflict preference test] condition: [{cond_name}] ...")
                    data_loader.dataset.set_epoch(0)
                    cpt_result = run_conflict_preference_test(
                        model=model,
                        data_loader=data_loader,
                        condition_type=cond_name,
                        amp=bool(args.amp),
                        amp_dtype=amp_dtype,
                        device=device,
                        max_batches=max_batches,
                        pose_rotation_reference_deg=pose_rotation_reference_deg,
                        pose_translation_reference_rel=pose_translation_reference_rel,
                        rc_max_points=rc_max_points,
                        rc_overlap_radius_rel=rc_overlap_radius_rel,
                    )
                    cond_summary["conflict_preference"] = cpt_result
                    print(f"      CPT: {cpt_result['note']}")
                    preference_metrics = _compute_preference_metrics(
                        cpt_result.get("mean_ice", float("nan")),
                        cpt_result.get("mean_gta", float("nan")),
                    )
                    _store_protocol_scenario_results(
                        protocol_outputs=protocol_outputs,
                        protocol_name=protocol_name,
                        scenario_name=f"{_CONDITION_TO_SCENARIO_PREFIX.get(cond_name, cond_name)}_conflict_cross_sample_cycle",
                        dataset_name=ds_name,
                        per_scene_results=cpt_result.get("per_scene_results", {}),
                        avg_metrics={
                            **{
                                k: v
                                for k, v in cpt_result.get("avg_metrics", {}).items()
                                if k.startswith("reprojection_consistency.")
                            },
                            **preference_metrics,
                            "preference.primary_condition_win": 1.0 - cpt_result.get("image_preference_score", float("nan")) if not np.isnan(cpt_result.get("image_preference_score", float("nan"))) else float("nan"),
                            "cce.primary": cpt_result.get("mean_ice", float("nan")),
                            "accuracy.primary": cpt_result.get("mean_gta", float("nan")),
                        },
                    )
                else:
                    cond_summary["conflict_preference"] = {"skipped": True, "note": "run_cpt=false"}

                cond_dir = Path(args.output_dir) / ds_name / combo_name / cond_name
                cond_dir.mkdir(parents=True, exist_ok=True)
                with open(cond_dir / "per_level_per_scene.json", "w") as f:
                    json.dump(per_level_scene, f, indent=4)

            ds_results[combo_name] = combo_results
            combo_dir = Path(args.output_dir) / ds_name / combo_name
            combo_dir.mkdir(parents=True, exist_ok=True)
            with open(combo_dir / "summary.json", "w") as f:
                json.dump(combo_results, f, indent=4)

        all_results[ds_name] = ds_results
        with open(ds_output_dir / "all_combinations.json", "w") as f:
            json.dump(ds_results, f, indent=4)

    # ── Cross-dataset average summary ─────────────────────────────────────────
    print(f"\n{'='*64}\nCross-dataset averages:")
    avg_summary = {}
    for combo in combinations:
        combo_name = combo["name"]
        for cond_name in combo.get("perturb_conditions", []):
            metrics_to_avg = ["ice_at_gt_conditions", "gta_at_gt_conditions",
                              "condition_response_score", "monotonicity_score"]
            key = f"{combo_name}/{cond_name}"
            avg_summary[key] = {}
            for metric in metrics_to_avg:
                vals = [
                    ds_r.get(combo_name, {}).get(f"obedience_{cond_name}", {}).get(metric)
                    for ds_r in all_results.values()
                ]
                vals = [v for v in vals if v is not None and not np.isnan(v)]
                avg_summary[key][metric] = float(np.mean(vals)) if vals else float("nan")
            # CPT image preference
            img_pref_vals = [
                ds_r.get(combo_name, {})
                    .get(f"obedience_{cond_name}", {})
                    .get("conflict_preference", {})
                    .get("image_preference_score")
                for ds_r in all_results.values()
            ]
            img_pref_vals = [v for v in img_pref_vals if v is not None and not np.isnan(v)]
            avg_summary[key]["image_preference_score"] = (
                float(np.mean(img_pref_vals)) if img_pref_vals else float("nan")
            )
            print(
                f"  [{key}]  "
                f"ICE0={avg_summary[key]['ice_at_gt_conditions']:.4f}  "
                f"GTA0={avg_summary[key]['gta_at_gt_conditions']:.4f}  "
                f"CRS={avg_summary[key]['condition_response_score']:.4f}  "
                f"MS={avg_summary[key]['monotonicity_score']:.3f}  "
                f"IMG_PREF={avg_summary[key]['image_preference_score']:.3f}"
            )

    with open(Path(args.output_dir) / "avg_summary.json", "w") as f:
        json.dump(avg_summary, f, indent=4)

    _write_protocol_artifacts(Path(args.output_dir), protocol_outputs)

    print("\nObedience benchmarking done.")


# ─── Hydra entry point ────────────────────────────────────────────────────────


@hydra.main(
    version_base=None,
    config_path="../../configs",
    config_name="obedience_benchmark",
)
def execute_benchmarking(cfg: DictConfig):
    cfg = OmegaConf.create(OmegaConf.to_container(cfg, resolve=False))
    sys.stdout = StreamToLogger(log, logging.INFO)
    sys.stderr = StreamToLogger(log, logging.ERROR)
    benchmark(cfg)


if __name__ == "__main__":
    execute_benchmarking()  # noqa
