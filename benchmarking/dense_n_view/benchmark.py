# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the Apache License, Version 2.0
# found in the LICENSE file in the root directory of this source tree.

"""
Script to benchmark the dense multi-view metric reconstruction performance
"""

import json
import logging
import os
import sys
import warnings
from pathlib import Path

import hydra
import numpy as np
import torch
import torch.backends.cudnn as cudnn
from omegaconf import DictConfig, OmegaConf

from mapanything.datasets import get_test_data_loader
from mapanything.models import init_model
from mapanything.utils.geometry import (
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


def _nanmean_or_nan(values):
    """Return nan-safe mean, preserving NaN when nothing valid is available."""
    arr = np.asarray(values, dtype=np.float64)
    if arr.size == 0 or np.all(np.isnan(arr)):
        return float("nan")
    return float(np.nanmean(arr))


def _get_gt_ray_directions_from_view(view):
    # When calibration is perturbed for robustness tests, keep evaluating
    # ray-direction error against the original, unperturbed ground truth rays.
    if "ray_directions_cam_gt" in view:
        return view["ray_directions_cam_gt"]
    return view["ray_directions_cam"]


def _require_depth_along_ray(container, container_name):
    if "depth_along_ray" not in container:
        raise ValueError(
            f"{container_name} does not expose 'depth_along_ray'. "
            "This metric must use the direct depth_along_ray field and should "
            "not fall back to pts3d_cam or z-depth."
        )
    return container["depth_along_ray"]


def _ensure_depth_along_ray_hw1(depth_along_ray, tensor_name):
    if depth_along_ray.dim() == 3:
        return depth_along_ray.unsqueeze(-1)
    if depth_along_ray.dim() == 4 and depth_along_ray.shape[-1] == 1:
        return depth_along_ray
    raise ValueError(
        f"{tensor_name} must have shape (B, H, W) or (B, H, W, 1). "
        f"Got {tuple(depth_along_ray.shape)}."
    )


def _depth_abs_rel_with_median_scale(gt_depth, pred_depth, valid_mask, min_depth=1e-6):
    """Evaluate depth_along_ray after per-view median alignment.

    This isolates depth shape quality from any assumptions about the model's
    internal normalization or metric scaling factors.
    """
    gt_depth = np.asarray(gt_depth, dtype=np.float64)
    pred_depth = np.asarray(pred_depth, dtype=np.float64)
    valid_mask = np.asarray(valid_mask, dtype=bool)

    gt_depth_scalar = np.squeeze(gt_depth, axis=-1)
    pred_depth_scalar = np.squeeze(pred_depth, axis=-1)

    scale_mask = (
        valid_mask
        & np.isfinite(gt_depth_scalar)
        & np.isfinite(pred_depth_scalar)
        & (gt_depth_scalar > min_depth)
        & (pred_depth_scalar > min_depth)
    )
    if not np.any(scale_mask):
        return float("nan")

    scale = np.median(gt_depth_scalar[scale_mask] / pred_depth_scalar[scale_mask])
    if not np.isfinite(scale) or scale <= 0:
        return float("nan")

    pred_depth_aligned = pred_depth * scale
    return float(m_rel_ae(gt=gt_depth, pred=pred_depth_aligned, mask=valid_mask))


def _depth_abs_rel_metric(gt_depth, pred_depth, valid_mask, min_depth=1e-6):
    """Metric depth abs rel - no scale alignment, tests true metric depth obedience."""
    gt_depth = np.asarray(gt_depth, dtype=np.float64)
    pred_depth = np.asarray(pred_depth, dtype=np.float64)
    valid_mask = np.asarray(valid_mask, dtype=bool)
    valid_mask = (
        valid_mask
        & np.isfinite(gt_depth.squeeze(-1))
        & np.isfinite(pred_depth.squeeze(-1))
        & (gt_depth.squeeze(-1) > min_depth)
        & (pred_depth.squeeze(-1) > min_depth)
    )
    if not np.any(valid_mask):
        return float("nan")
    return float(m_rel_ae(gt=gt_depth, pred=pred_depth, mask=valid_mask))


def get_all_info_for_metric_computation(batch, preds, norm_mode="avg_dis"):
    """
    Function to get all the information needed to compute the metrics.
    Returns all quantities normalized w.r.t. camera of view0.
    """
    n_views = len(batch)
    batch_size = batch[0]["camera_pose"].shape[0]

    # Everything is normalized w.r.t. camera of view0
    # Intialize lists to store data for all views
    # Ground truth quantities
    in_camera0 = inv(batch[0]["camera_pose"])
    no_norm_gt_pts = []
    no_norm_gt_pts3d_cam = []
    no_norm_gt_pose_trans = []
    valid_masks = []
    gt_ray_directions = []
    gt_pose_quats = []
    no_norm_gt_depth_along_rays = []
    # Predicted quantities
    pred_camera0 = torch.eye(4, device=preds[0]["cam_quats"].device).unsqueeze(0)
    pred_camera0 = pred_camera0.repeat(batch_size, 1, 1)
    pred_camera0_rot = quaternion_to_rotation_matrix(preds[0]["cam_quats"].clone())
    pred_camera0[..., :3, :3] = pred_camera0_rot
    pred_camera0[..., :3, 3] = preds[0]["cam_trans"].clone()
    pred_in_camera0 = inv(pred_camera0)
    no_norm_pr_pts = []
    no_norm_pr_pts3d_cam = []
    no_norm_pr_pose_trans = []
    pr_ray_directions = []
    pr_pose_quats = []
    no_norm_pr_depth_along_rays = []
    metric_pr_pts_to_compute_scale = []

    # Get ground truth & prediction info for all views
    for i in range(n_views):
        # Get the ground truth
        no_norm_gt_pts.append(geotrf(in_camera0, batch[i]["pts3d"]))
        valid_masks.append(batch[i]["valid_mask"].clone())
        gt_ray_directions.append(_get_gt_ray_directions_from_view(batch[i]))
        no_norm_gt_pts3d_cam.append(batch[i]["pts3d_cam"])
        no_norm_gt_depth_along_rays.append(
            _ensure_depth_along_ray_hw1(
                _require_depth_along_ray(batch[i], f"batch[{i}]"),
                f"batch[{i}]['depth_along_ray']",
            )
        )
        if i == 0:
            # For view0, initialize identity pose
            gt_pose_quats.append(
                torch.tensor(
                    [0, 0, 0, 1],
                    dtype=gt_ray_directions[0].dtype,
                    device=gt_ray_directions[0].device,
                )
                .unsqueeze(0)
                .repeat(gt_ray_directions[0].shape[0], 1)
            )
            no_norm_gt_pose_trans.append(
                torch.tensor(
                    [0, 0, 0],
                    dtype=gt_ray_directions[0].dtype,
                    device=gt_ray_directions[0].device,
                )
                .unsqueeze(0)
                .repeat(gt_ray_directions[0].shape[0], 1)
            )
        else:
            # For other views, transform pose to view0's frame
            gt_pose_quats_world = batch[i]["camera_pose_quats"]
            no_norm_gt_pose_trans_world = batch[i]["camera_pose_trans"]
            gt_pose_quats_in_view0, no_norm_gt_pose_trans_in_view0 = (
                transform_pose_using_quats_and_trans_2_to_1(
                    batch[0]["camera_pose_quats"],
                    batch[0]["camera_pose_trans"],
                    gt_pose_quats_world,
                    no_norm_gt_pose_trans_world,
                )
            )
            gt_pose_quats.append(gt_pose_quats_in_view0)
            no_norm_gt_pose_trans.append(no_norm_gt_pose_trans_in_view0)

        # Get predicted pose & global pointmaps in view0's frame
        pr_pose_quats_in_view0, pr_pose_trans_in_view0 = (
            transform_pose_using_quats_and_trans_2_to_1(
                preds[0]["cam_quats"],
                preds[0]["cam_trans"],
                preds[i]["cam_quats"],
                preds[i]["cam_trans"],
            )
        )
        pr_pts3d_in_view0 = geotrf(pred_in_camera0, preds[i]["pts3d"])

        # Get predictions
        if "metric_scaling_factor" in preds[i].keys():
            # Divide by the predicted metric scaling factor to get the raw predicted points, pts3d_cam, and pose_trans
            # This detaches the predicted metric scaling factor from the geometry
            curr_view_no_norm_pr_pts = pr_pts3d_in_view0 / preds[i][
                "metric_scaling_factor"
            ].unsqueeze(-1).unsqueeze(-1)
            curr_view_no_norm_pr_pts3d_cam = preds[i]["pts3d_cam"] / preds[i][
                "metric_scaling_factor"
            ].unsqueeze(-1).unsqueeze(-1)
            curr_view_no_norm_pr_pose_trans = (
                pr_pose_trans_in_view0 / preds[i]["metric_scaling_factor"]
            )
        else:
            curr_view_no_norm_pr_pts = pr_pts3d_in_view0
            curr_view_no_norm_pr_pts3d_cam = preds[i]["pts3d_cam"]
            curr_view_no_norm_pr_pose_trans = pr_pose_trans_in_view0
        no_norm_pr_pts.append(curr_view_no_norm_pr_pts)
        no_norm_pr_pts3d_cam.append(curr_view_no_norm_pr_pts3d_cam)
        no_norm_pr_pose_trans.append(curr_view_no_norm_pr_pose_trans)
        pr_ray_directions.append(preds[i]["ray_directions"])
        pr_pose_quats.append(pr_pose_quats_in_view0)
        no_norm_pr_depth_along_rays.append(
            _ensure_depth_along_ray_hw1(
                _require_depth_along_ray(preds[i], f"preds[{i}]"),
                f"preds[{i}]['depth_along_ray']",
            )
        )
        if "metric_scaling_factor" in preds[i].keys():
            no_norm_pr_depth_along_rays[-1] = no_norm_pr_depth_along_rays[-1] / preds[
                i
            ]["metric_scaling_factor"].view(-1, 1, 1, 1)

        # Get the predicted metric scale points
        if "metric_scaling_factor" in preds[i].keys():
            curr_view_metric_pr_pts_to_compute_scale = (
                curr_view_no_norm_pr_pts.detach() # type: ignore
                * preds[i]["metric_scaling_factor"].unsqueeze(-1).unsqueeze(-1)
            )
        else:
            curr_view_metric_pr_pts_to_compute_scale = curr_view_no_norm_pr_pts.clone() # type: ignore
        metric_pr_pts_to_compute_scale.append(curr_view_metric_pr_pts_to_compute_scale)

    # Initialize normalized tensors
    gt_pts = [torch.zeros_like(pts) for pts in no_norm_gt_pts]
    gt_pts3d_cam = [torch.zeros_like(pts_cam) for pts_cam in no_norm_gt_pts3d_cam]
    gt_pose_trans = [torch.zeros_like(trans) for trans in no_norm_gt_pose_trans]

    pr_pts = [torch.zeros_like(pts) for pts in no_norm_pr_pts]
    pr_pts3d_cam = [torch.zeros_like(pts_cam) for pts_cam in no_norm_pr_pts3d_cam]
    pr_pose_trans = [torch.zeros_like(trans) for trans in no_norm_pr_pose_trans]

    # Normalize the predicted points
    pr_normalization_output = normalize_multiple_pointclouds(
        no_norm_pr_pts,
        valid_masks,
        norm_mode,
        ret_factor=True,
    )
    pr_pts_norm = pr_normalization_output[:-1]
    pr_norm_factor = pr_normalization_output[-1]

    # Normalize the ground truth points
    gt_normalization_output = normalize_multiple_pointclouds(
        no_norm_gt_pts, valid_masks, norm_mode, ret_factor=True
    )
    gt_pts_norm = gt_normalization_output[:-1]
    gt_norm_factor = gt_normalization_output[-1]

    for i in range(n_views):
        # Assign the normalized predictions
        pr_pts[i] = pr_pts_norm[i]
        pr_pts3d_cam[i] = no_norm_pr_pts3d_cam[i] / pr_norm_factor
        pr_pose_trans[i] = no_norm_pr_pose_trans[i] / pr_norm_factor[:, :, 0, 0]
        # Assign the normalized ground truth quantities
        gt_pts[i] = gt_pts_norm[i]
        gt_pts3d_cam[i] = no_norm_gt_pts3d_cam[i] / gt_norm_factor
        gt_pose_trans[i] = no_norm_gt_pose_trans[i] / gt_norm_factor[:, :, 0, 0]

    # Get the mask indicating ground truth metric scale quantities
    metric_scale_mask = batch[0]["is_metric_scale"]
    valid_gt_norm_factor_mask = (
        gt_norm_factor[:, 0, 0, 0] > 1e-8
    )  # Mask out cases where depth for all views is invalid
    valid_metric_scale_mask = metric_scale_mask & valid_gt_norm_factor_mask

    if valid_metric_scale_mask.any():
        # Compute the scale norm factor using the predicted metric scale points
        metric_pr_normalization_output = normalize_multiple_pointclouds(
            metric_pr_pts_to_compute_scale, valid_masks, norm_mode, ret_factor=True
        )
        pr_metric_norm_factor = metric_pr_normalization_output[-1][:, 0, 0, 0]

        # Get the valid ground truth and predicted scale norm factors for the metric ground truth quantities
        gt_metric_norm_factor = gt_norm_factor[:, 0, 0, 0]
        gt_metric_norm_factor_valid = gt_metric_norm_factor[valid_metric_scale_mask]
        pr_metric_norm_factor = pr_metric_norm_factor[valid_metric_scale_mask]

        # Keep metric scale tensors batch-aligned; non-metric entries stay NaN.
        gt_metric_norm_factor_full = torch.full(
            (batch_size,),
            float("nan"),
            dtype=gt_norm_factor.dtype,
            device=gt_norm_factor.device,
        )
        pr_metric_norm_factor_full = torch.full(
            (batch_size,),
            float("nan"),
            dtype=gt_norm_factor.dtype,
            device=gt_norm_factor.device,
        )
        gt_metric_norm_factor_full[valid_metric_scale_mask] = gt_metric_norm_factor_valid
        pr_metric_norm_factor_full[valid_metric_scale_mask] = pr_metric_norm_factor

        # Convert the ground truth and predicted scale norm factors to cpu
        gt_metric_norm_factor = gt_metric_norm_factor_full.cpu()
        pr_metric_norm_factor = pr_metric_norm_factor_full.cpu()
    else:
        gt_metric_norm_factor = torch.full(
            (batch_size,),
            float("nan"),
            dtype=gt_norm_factor.dtype,
        )
        pr_metric_norm_factor = torch.full(
            (batch_size,),
            float("nan"),
            dtype=gt_norm_factor.dtype,
        )

    # Convert the quaternions and translations to poses (4x4 matrices)
    # Convert the ray depth to z-depth
    # Also move the other quantites to CPU (keep poses on GPU)
    gt_poses = []
    gt_z_depths = []
    pr_poses = []
    pr_z_depths = []
    gt_depth_along_rays = []
    pr_depth_along_rays = []
    for i in range(n_views):
        # Get the ground truth pose
        gt_pose_curr_view = torch.eye(4, device=gt_pose_quats[i].device)
        gt_pose_curr_view = gt_pose_curr_view.repeat(gt_pose_quats[i].shape[0], 1, 1)
        gt_rot_curr_view = quaternion_to_rotation_matrix(gt_pose_quats[i])
        gt_pose_curr_view[..., :3, :3] = gt_rot_curr_view
        gt_pose_curr_view[..., :3, 3] = gt_pose_trans[i]
        gt_poses.append(gt_pose_curr_view)

        # Get the predicted pose
        pr_pose_curr_view = torch.eye(4, device=pr_pose_quats[i].device).unsqueeze(0)
        pr_pose_curr_view = pr_pose_curr_view.repeat(pr_pose_quats[i].shape[0], 1, 1)
        pr_rot_curr_view = quaternion_to_rotation_matrix(pr_pose_quats[i])
        pr_pose_curr_view[..., :3, :3] = pr_rot_curr_view
        pr_pose_curr_view[..., :3, 3] = pr_pose_trans[i]
        pr_poses.append(pr_pose_curr_view)

        # Get the ground truth z-depth
        gt_local_pts3d = gt_pts3d_cam[i]
        gt_z_depths.append(gt_local_pts3d[..., 2:].cpu())

        # Get the predicted z-depth
        pr_local_pts3d = pr_pts3d_cam[i]
        pr_z_depths.append(pr_local_pts3d[..., 2:].cpu())

        gt_depth_along_rays.append(no_norm_gt_depth_along_rays[i].cpu())
        pr_depth_along_rays.append(no_norm_pr_depth_along_rays[i].cpu())

        # Convert the other quantities to cpu
        gt_pts[i] = gt_pts[i].cpu()
        pr_pts[i] = pr_pts[i].cpu()
        valid_masks[i] = valid_masks[i].cpu()

    # Pack the required information into a dictionary
    gt_info = {
        "ray_directions": gt_ray_directions,
        "z_depths": gt_z_depths,
        "depth_along_rays": gt_depth_along_rays,
        "poses": gt_poses,
        "pts3d": gt_pts,
        "metric_scale": gt_metric_norm_factor,
    }
    pr_info = {
        "ray_directions": pr_ray_directions,
        "z_depths": pr_z_depths,
        "depth_along_rays": pr_depth_along_rays,
        "poses": pr_poses,
        "pts3d": pr_pts,
        "metric_scale": pr_metric_norm_factor,
    }

    return gt_info, pr_info, valid_masks


def compute_l1_world_frame_error(batch, preds):
    """L1 protocol: compare predicted pointclouds against GT in raw world frame.

    preds[i]["pts3d"] is in the model's internal world frame (view0 cam frame).
    GT batch[i]["pts3d"] is in raw world frame.

    We align pred to raw world using GT view0 cam2world pose (batch[0]["camera_pose"]).
    GT pose is used only for coordinate system alignment - this isolates reconstruction
    quality from pose estimation quality.
    """
    per_view_mean_errors = []
    all_view_errors = []

    cam0_to_world = batch[0]["camera_pose"]

    for i, view in enumerate(batch):
        gt_pts3d_world = view["pts3d"]
        valid_mask = view["valid_mask"].bool()
        pred_pts3d_raw_world = geotrf(cam0_to_world, preds[i]["pts3d"])

        pointwise_l2_error = torch.linalg.norm(
            pred_pts3d_raw_world - gt_pts3d_world, dim=-1
        )
        finite_mask = (
            valid_mask
            & torch.isfinite(pointwise_l2_error)
            & torch.isfinite(gt_pts3d_world).all(dim=-1)
            & torch.isfinite(pred_pts3d_raw_world).all(dim=-1)
        )

        if finite_mask.any():
            view_mean_error = pointwise_l2_error[finite_mask].mean().item()
            all_view_errors.append(pointwise_l2_error[finite_mask])
        else:
            view_mean_error = float("nan")

        per_view_mean_errors.append(view_mean_error)

    if all_view_errors:
        overall_mean_error = torch.cat(all_view_errors).mean().item()
    else:
        overall_mean_error = float("nan")

    return per_view_mean_errors, overall_mean_error


# Fixed rotation angles for L3 sweep
L3_ROTATION_ANGLES_DEG = [30, 60, 90, 120]

# Fixed translation vectors for L3 sweep (one per axis + diagonal)
L3_TRANSLATIONS = [
    torch.tensor([1.0, 0.0, 0.0]),
    torch.tensor([0.0, 1.0, 0.0]),
    torch.tensor([0.0, 0.0, 1.0]),
    torch.tensor([0.5, 0.5, 0.5]),
]
L3_TRANSLATION_NAMES = ["x", "y", "z", "diag"]

# Fixed focal scales for L3 sweep
L3_FOCAL_SCALES = [0.8, 0.9, 1.1, 1.2]

# Fixed random axes (seed=42 for reproducibility)
_L3_AXES = None


def _get_l3_axes(device):
    global _L3_AXES
    if _L3_AXES is None:
        generator = torch.Generator()
        generator.manual_seed(42)
        axes = torch.randn(len(L3_ROTATION_ANGLES_DEG), 3, generator=generator)
        _L3_AXES = axes / axes.norm(dim=-1, keepdim=True)
    return _L3_AXES.to(device)


def _axis_angle_to_rot(axis, angle_deg):
    """Rodrigues formula. axis: (3,) unit vector, returns R: (3,3)."""
    angle = torch.tensor(
        angle_deg * np.pi / 180.0,
        dtype=axis.dtype,
        device=axis.device,
    )
    cos_angle = torch.cos(angle)
    sin_angle = torch.sin(angle)
    one_minus_cos = 1.0 - cos_angle
    x, y, z = axis[0], axis[1], axis[2]
    return torch.stack(
        [
            torch.stack(
                [
                    one_minus_cos * x * x + cos_angle,
                    one_minus_cos * x * y - sin_angle * z,
                    one_minus_cos * x * z + sin_angle * y,
                ]
            ),
            torch.stack(
                [
                    one_minus_cos * x * y + sin_angle * z,
                    one_minus_cos * y * y + cos_angle,
                    one_minus_cos * y * z - sin_angle * x,
                ]
            ),
            torch.stack(
                [
                    one_minus_cos * x * z - sin_angle * y,
                    one_minus_cos * y * z + sin_angle * x,
                    one_minus_cos * z * z + cos_angle,
                ]
            ),
        ]
    )


def _rot_to_angle_deg(rotation_matrix):
    """Extract rotation angle in degrees from a 3x3 rotation matrix."""
    cos_val = torch.clamp(
        (rotation_matrix[0, 0] + rotation_matrix[1, 1] + rotation_matrix[2, 2] - 1.0)
        / 2.0,
        -1.0,
        1.0,
    )
    return torch.acos(cos_val) * 180.0 / np.pi


def _rot_to_quat(rotation_matrix):
    """Convert (3,3) rotation matrix to quaternion (qx,qy,qz,qw)."""
    trace = rotation_matrix[0, 0] + rotation_matrix[1, 1] + rotation_matrix[2, 2]

    if trace > 0:
        scale = 0.5 / torch.sqrt(trace + 1.0)
        w = 0.25 / scale
        x = (rotation_matrix[2, 1] - rotation_matrix[1, 2]) * scale
        y = (rotation_matrix[0, 2] - rotation_matrix[2, 0]) * scale
        z = (rotation_matrix[1, 0] - rotation_matrix[0, 1]) * scale
    elif (
        rotation_matrix[0, 0] > rotation_matrix[1, 1]
        and rotation_matrix[0, 0] > rotation_matrix[2, 2]
    ):
        scale = 2.0 * torch.sqrt(
            1.0 + rotation_matrix[0, 0] - rotation_matrix[1, 1] - rotation_matrix[2, 2]
        )
        w = (rotation_matrix[2, 1] - rotation_matrix[1, 2]) / scale
        x = 0.25 * scale
        y = (rotation_matrix[0, 1] + rotation_matrix[1, 0]) / scale
        z = (rotation_matrix[0, 2] + rotation_matrix[2, 0]) / scale
    elif rotation_matrix[1, 1] > rotation_matrix[2, 2]:
        scale = 2.0 * torch.sqrt(
            1.0 + rotation_matrix[1, 1] - rotation_matrix[0, 0] - rotation_matrix[2, 2]
        )
        w = (rotation_matrix[0, 2] - rotation_matrix[2, 0]) / scale
        x = (rotation_matrix[0, 1] + rotation_matrix[1, 0]) / scale
        y = 0.25 * scale
        z = (rotation_matrix[1, 2] + rotation_matrix[2, 1]) / scale
    else:
        scale = 2.0 * torch.sqrt(
            1.0 + rotation_matrix[2, 2] - rotation_matrix[0, 0] - rotation_matrix[1, 1]
        )
        w = (rotation_matrix[1, 0] - rotation_matrix[0, 1]) / scale
        x = (rotation_matrix[0, 2] + rotation_matrix[2, 0]) / scale
        y = (rotation_matrix[1, 2] + rotation_matrix[2, 1]) / scale
        z = 0.25 * scale

    quat = torch.stack([x, y, z, w])
    return quat / quat.norm().clamp(min=1e-8)


def _apply_rotation_to_batch(batch, rotation_matrix):
    """
    Deep copy batch and apply global rotation R (3x3) to all views.
    Updates: pts3d, camera_pose, camera_pose_trans, camera_pose_quats.
    Images and camera-frame quantities (ray_directions_cam, depth_along_ray) unchanged.
    """
    import copy

    rotated_batch = copy.deepcopy(batch)
    rotation_4x4 = torch.eye(4, dtype=rotation_matrix.dtype, device=rotation_matrix.device)
    rotation_4x4[:3, :3] = rotation_matrix

    for view in rotated_batch:
        view_device = view["pts3d"].device
        rotation_matrix_curr = rotation_matrix.to(view_device)
        rotation_4x4_curr = rotation_4x4.to(view_device)

        view["pts3d"] = view["pts3d"] @ rotation_matrix_curr.T
        view["camera_pose"] = rotation_4x4_curr.unsqueeze(0) @ view["camera_pose"]
        view["camera_pose_trans"] = view["camera_pose_trans"] @ rotation_matrix_curr.T

        camera_rotation = quaternion_to_rotation_matrix(view["camera_pose_quats"])
        new_camera_rotation = rotation_matrix_curr.unsqueeze(0) @ camera_rotation
        new_quats = torch.stack(
            [_rot_to_quat(new_camera_rotation[i]) for i in range(new_camera_rotation.shape[0])]
        )
        view["camera_pose_quats"] = new_quats

    return rotated_batch


def _apply_translation_to_batch(batch, translation):
    """
    Deep copy batch and apply global translation t (3,) to all views.
    Updates: pts3d, camera_pose, camera_pose_trans.
    """
    import copy

    translated_batch = copy.deepcopy(batch)
    for view in translated_batch:
        view_device = view["pts3d"].device
        translation_curr = translation.to(view_device)
        view["pts3d"] = view["pts3d"] + translation_curr.unsqueeze(0).unsqueeze(0)
        view["camera_pose"][:, :3, 3] = (
            view["camera_pose"][:, :3, 3] + translation_curr.unsqueeze(0)
        )
        view["camera_pose_trans"] = view["camera_pose_trans"] + translation_curr.unsqueeze(0)

    return translated_batch


def compute_pose_l3_rotation(batch, preds_orig, preds_rot, rotation_matrix, angle_deg_gt):
    """
    Estimate R_pred via SVD on (pts3d_orig, pts3d_rot), then compute:
      ObeyRatio = angle(R_pred) / angle_deg_gt   (closer to 1 = better)
      E_L3      = angle(R_pred, R_gt)             (closer to 0 = better)
    Returns list of per-sample dicts.
    """
    batch_size = batch[0]["pts3d"].shape[0]
    n_views = len(batch)
    device = preds_orig[0]["pts3d"].device
    rotation_matrix = rotation_matrix.to(device)
    rotation_4x4 = torch.eye(4, dtype=rotation_matrix.dtype, device=device)
    rotation_4x4[:3, :3] = rotation_matrix
    results = []

    for batch_idx in range(batch_size):
        pts_orig = []
        pts_rot = []
        point_errors = []
        cam0_to_world_rot = rotation_4x4 @ batch[0]["camera_pose"][batch_idx].to(device)
        for view_idx in range(n_views):
            mask = (
                batch[view_idx]["valid_mask"][batch_idx].bool()
                & torch.isfinite(preds_orig[view_idx]["pts3d"][batch_idx]).all(-1)
                & torch.isfinite(preds_rot[view_idx]["pts3d"][batch_idx]).all(-1)
            )
            if mask.any():
                pts_orig.append(preds_orig[view_idx]["pts3d"][batch_idx][mask])
                pts_rot.append(preds_rot[view_idx]["pts3d"][batch_idx][mask])

                gt_pts3d_raw_world = (
                    batch[view_idx]["pts3d"][batch_idx].to(device) @ rotation_matrix.T
                )
                pred_pts3d_raw_world = geotrf(
                    cam0_to_world_rot, preds_rot[view_idx]["pts3d"][batch_idx]
                )
                pointwise_l2_error = torch.linalg.norm(
                    pred_pts3d_raw_world - gt_pts3d_raw_world,
                    dim=-1,
                )
                finite_mask = (
                    batch[view_idx]["valid_mask"][batch_idx].bool()
                    & torch.isfinite(pointwise_l2_error)
                    & torch.isfinite(gt_pts3d_raw_world).all(dim=-1)
                    & torch.isfinite(pred_pts3d_raw_world).all(dim=-1)
                )
                if finite_mask.any():
                    point_errors.append(pointwise_l2_error[finite_mask])

        if not pts_orig:
            results.append(
                {
                    "obey_ratio": float("nan"),
                    "e_l3_deg": float("nan"),
                    "e_l3_point_m": float("nan"),
                }
            )
            continue

        points_orig = torch.cat(pts_orig)
        points_rot = torch.cat(pts_rot)
        if points_orig.shape[0] > 10000:
            sample_idx = torch.randperm(points_orig.shape[0], device=device)[:10000]
            points_orig = points_orig[sample_idx]
            points_rot = points_rot[sample_idx]

        points_orig_centered = points_orig - points_orig.mean(0, keepdim=True)
        points_rot_centered = points_rot - points_rot.mean(0, keepdim=True)
        try:
            U, _, Vh = torch.linalg.svd(points_orig_centered.T @ points_rot_centered)
            det_val = torch.linalg.det(Vh.T @ U.T)
            diag = torch.diag(
                torch.tensor([1.0, 1.0, det_val.item()], device=device, dtype=points_orig.dtype)
            )
            rotation_pred = Vh.T @ diag @ U.T
        except Exception:
            results.append(
                {
                    "obey_ratio": float("nan"),
                    "e_l3_deg": float("nan"),
                    "e_l3_point_m": float("nan"),
                }
            )
            continue

        angle_pred = _rot_to_angle_deg(rotation_pred).item()
        obey_ratio = angle_pred / angle_deg_gt if angle_deg_gt > 0 else float("nan")
        e_l3_deg = _rot_to_angle_deg(rotation_pred @ rotation_matrix.T).item()
        if point_errors:
            point_error = torch.cat(point_errors).mean().item()
        else:
            point_error = float("nan")
        results.append(
            {
                "obey_ratio": obey_ratio,
                "e_l3_deg": e_l3_deg,
                "e_l3_point_m": point_error,
            }
        )

    return results


def compute_pose_l3_translation(batch, preds_orig, preds_trans, translation):
    """
    Estimate delta_pred via centroid displacement of raw pts3d (scale baked in).
      ObeyRatio = |delta_pred| / |t|   (closer to 1 = better)
      E_L3      = |delta_pred - t|     (meters, closer to 0 = better)
    Returns list of per-sample dicts.
    """
    batch_size = batch[0]["pts3d"].shape[0]
    n_views = len(batch)
    device = preds_orig[0]["pts3d"].device
    translation = translation.to(device)
    translation_norm = translation.norm().item()
    results = []

    for batch_idx in range(batch_size):
        centroids_orig = []
        centroids_trans = []
        for view_idx in range(n_views):
            mask = (
                batch[view_idx]["valid_mask"][batch_idx].bool()
                & torch.isfinite(preds_orig[view_idx]["pts3d"][batch_idx]).all(-1)
                & torch.isfinite(preds_trans[view_idx]["pts3d"][batch_idx]).all(-1)
            )
            if mask.any():
                centroids_orig.append(preds_orig[view_idx]["pts3d"][batch_idx][mask].mean(0))
                centroids_trans.append(
                    preds_trans[view_idx]["pts3d"][batch_idx][mask].mean(0)
                )

        if not centroids_orig:
            results.append({"obey_ratio": float("nan"), "e_l3_m": float("nan")})
            continue

        delta_pred = torch.stack(centroids_trans).mean(0) - torch.stack(centroids_orig).mean(0)
        delta_norm = delta_pred.norm().item()
        obey_ratio = delta_norm / translation_norm if translation_norm > 1e-8 else float("nan")
        e_l3_m = (delta_pred - translation).norm().item()
        results.append({"obey_ratio": obey_ratio, "e_l3_m": e_l3_m})

    return results


def _apply_focal_scale_to_batch(batch, scale):
    """
    Deep copy batch and apply focal scale s to all views.
    Self-consistent transform: scale ray_directions_cam by 1/s on xy, renormalize.
    Also scale image around principal point (center crop/zoom).

    ray_directions_cam: original ray = normalize([dx, dy, dz])
    After scaling K by s: new_ray = normalize([dx/s, dy/s, dz])
    """
    import copy

    scaled_batch = copy.deepcopy(batch)
    for view in scaled_batch:
        if "ray_directions_cam" in view:
            ray_dirs = view["ray_directions_cam"]
            new_ray_dirs = torch.cat(
                [ray_dirs[..., :2] / scale, ray_dirs[..., 2:3]],
                dim=-1,
            )
            view["ray_directions_cam"] = new_ray_dirs / new_ray_dirs.norm(
                dim=-1, keepdim=True
            ).clamp(min=1e-8)

        img = view["img"]
        batch_size, channels, height, width = img.shape
        inv_scale = 1.0 / scale
        theta = torch.tensor(
            [[inv_scale, 0.0, 0.0], [0.0, inv_scale, 0.0]],
            dtype=img.dtype,
            device=img.device,
        ).unsqueeze(0).expand(batch_size, -1, -1)
        grid = torch.nn.functional.affine_grid(
            theta,
            (batch_size, channels, height, width),
            align_corners=True,
        )
        view["img"] = torch.nn.functional.grid_sample(
            img,
            grid,
            mode="bilinear",
            padding_mode="zeros",
            align_corners=True,
        )

    return scaled_batch


def _apply_principal_point_shift_to_batch(batch, delta_cx, delta_cy):
    """
    Deep copy batch and apply principal point shift (delta_cx, delta_cy) in pixels.
    Self-consistent: shift image by (-delta_cx, -delta_cy) pixels,
    and shift ray_directions_cam accordingly.

    For the image: translate by (-delta_cx, -delta_cy) pixels.
    """
    import copy

    shifted_batch = copy.deepcopy(batch)
    for view in shifted_batch:
        img = view["img"]
        batch_size, channels, height, width = img.shape

        tx = -2.0 * delta_cx / (width - 1)
        ty = -2.0 * delta_cy / (height - 1)
        theta = torch.tensor(
            [[1.0, 0.0, tx], [0.0, 1.0, ty]],
            dtype=img.dtype,
            device=img.device,
        ).unsqueeze(0).expand(batch_size, -1, -1)
        grid = torch.nn.functional.affine_grid(
            theta,
            (batch_size, channels, height, width),
            align_corners=True,
        )
        view["img"] = torch.nn.functional.grid_sample(
            img,
            grid,
            mode="bilinear",
            padding_mode="zeros",
            align_corners=True,
        )

        if "ray_directions_cam" in view:
            ray_dirs = view["ray_directions_cam"]
            fx_approx = width / 2.0
            fy_approx = height / 2.0
            shift_x = -delta_cx / fx_approx
            shift_y = -delta_cy / fy_approx
            new_ray_dirs = torch.cat(
                [
                    ray_dirs[..., 0:1] + shift_x,
                    ray_dirs[..., 1:2] + shift_y,
                    ray_dirs[..., 2:3],
                ],
                dim=-1,
            )
            view["ray_directions_cam"] = new_ray_dirs / new_ray_dirs.norm(
                dim=-1, keepdim=True
            ).clamp(min=1e-8)

    return shifted_batch


def compute_intrinsic_l3_focal(batch, preds_orig, preds_scaled):
    """
    Intrinsic L3 (focal scale): after self-consistent zoom, same physical ray
    should give identical ray_directions output.
    E_L3 = mean angle(ray_orig, ray_scaled) in degrees. Closer to 0 = better obey.
    """
    batch_size = batch[0]["img"].shape[0]
    n_views = len(batch)
    results = []

    for batch_idx in range(batch_size):
        errs = []
        for view_idx in range(n_views):
            mask = batch[view_idx]["valid_mask"][batch_idx].bool()
            ray_orig = preds_orig[view_idx]["ray_directions"][batch_idx]
            ray_scaled = preds_scaled[view_idx]["ray_directions"][batch_idx]
            valid = (
                mask
                & torch.isfinite(ray_orig).all(-1)
                & torch.isfinite(ray_scaled).all(-1)
            )
            if not valid.any():
                continue
            ray_orig = ray_orig[valid] / ray_orig[valid].norm(dim=-1, keepdim=True).clamp(min=1e-8)
            ray_scaled = ray_scaled[valid] / ray_scaled[valid].norm(
                dim=-1, keepdim=True
            ).clamp(min=1e-8)
            cos_angle = (ray_orig * ray_scaled).sum(-1).clamp(-1.0, 1.0)
            errs.append((torch.acos(cos_angle) * 180.0 / np.pi).mean().item())

        results.append(float(np.mean(errs)) if errs else float("nan"))

    return results


def compute_intrinsic_l3_cx_cy(batch, preds_orig, preds_shifted, delta_cx, delta_cy):
    """
    Intrinsic L3 (cx/cy shift): after self-consistent principal point shift,
    ray_directions should follow the new K.
    E_L3 = mean angle(ray_shifted, ray_from_new_K) in degrees. Closer to 0 = better.
    Since we approximate ray_from_new_K via the shifted ray_directions_cam in the batch,
    we compare pred ray against the GT shifted ray derived from batch["ray_directions_cam"].
    """
    _ = (delta_cx, delta_cy)
    batch_size = batch[0]["img"].shape[0]
    n_views = len(batch)
    results = []

    for batch_idx in range(batch_size):
        errs = []
        for view_idx in range(n_views):
            mask = batch[view_idx]["valid_mask"][batch_idx].bool()
            ray_orig = preds_orig[view_idx]["ray_directions"][batch_idx]
            ray_shifted = preds_shifted[view_idx]["ray_directions"][batch_idx]
            valid = (
                mask
                & torch.isfinite(ray_orig).all(-1)
                & torch.isfinite(ray_shifted).all(-1)
            )
            if not valid.any():
                continue
            ray_orig = ray_orig[valid] / ray_orig[valid].norm(dim=-1, keepdim=True).clamp(min=1e-8)
            ray_shifted = ray_shifted[valid] / ray_shifted[valid].norm(
                dim=-1, keepdim=True
            ).clamp(min=1e-8)
            cos_angle = (ray_orig * ray_shifted).sum(-1).clamp(-1.0, 1.0)
            errs.append((torch.acos(cos_angle) * 180.0 / np.pi).mean().item())

        results.append(float(np.mean(errs)) if errs else float("nan"))

    return results


def compute_pose_trajectory_metrics(reference_poses, predicted_poses):
    """Compute trajectory ATE and pose AUC@5 for a pose sequence."""

    pose_ate = evaluate_ate(
        gt_traj=reference_poses,
        est_traj=predicted_poses,
    )

    reference_poses = torch.stack(reference_poses)
    predicted_poses = torch.stack(predicted_poses)
    rel_rangle_deg, rel_tangle_deg = se3_to_relative_pose_error(
        pred_se3=predicted_poses,
        gt_se3=reference_poses,
        num_frames=predicted_poses.shape[0],
    )
    r_error = rel_rangle_deg.cpu().numpy()
    t_error = rel_tangle_deg.cpu().numpy()
    pose_auc_5, _ = calculate_auc_np(r_error, t_error, max_threshold=5)
    pose_auc_5 = pose_auc_5 * 100.0

    return float(pose_ate), float(pose_auc_5)


def build_dataset(dataset, batch_size, num_workers):
    """
    Builds data loaders for testing.

    Args:
        dataset: Dataset specification string.
        batch_size: Number of samples per batch.
        num_workers: Number of worker processes for data loading.

    Returns:
        DataLoader: PyTorch DataLoader configured for the specified dataset.
    """
    print("Building data loader for dataset: ", dataset)
    loader = get_test_data_loader(
        dataset,
        batch_size=batch_size,
        num_workers=num_workers,
        pin_mem=True,
        shuffle=False,
        drop_last=False,
    )

    print("Dataset length: ", len(loader))
    return loader


def parse_dataset_specs(raw_dataset_text):
    dataset_specs = []
    for dataset_spec in raw_dataset_text.split("+"):
        dataset_spec = dataset_spec.strip()
        if not dataset_spec:
            continue
        dataset_name = dataset_spec.split("(", 1)[0].strip()
        dataset_name = dataset_name or dataset_spec
        dataset_specs.append((dataset_name, dataset_spec))
    if not dataset_specs:
        raise ValueError("dataset.test_dataset did not contain any valid dataset specs.")
    return dataset_specs


def configure_model_for_benchmark(model, benchmark_protocol):
    """
    Configure how geometric inputs are used during benchmarking.

    task_config:
        Keep the model/task configuration exactly as loaded. This preserves
        aug-training semantics, including stochastic input masking.
    force_calib_pose:
        Deterministically enable calibration and pose inputs, while keeping
        depth inputs disabled.
    force_calib_depth:
        Deterministically enable calibration and depth inputs, while keeping
        pose inputs disabled.
    force_calib_only:
        Deterministically enable calibration inputs only.
    force_depth_only:
        Deterministically enable depth inputs only.
    images_only:
        Disable all geometric inputs.
    """
    if benchmark_protocol == "task_config":
        return

    if not hasattr(model, "_configure_geometric_input_config"):
        raise ValueError(
            f"Benchmark protocol '{benchmark_protocol}' requires a model with "
            "_configure_geometric_input_config support."
        )

    if benchmark_protocol == "force_calib_pose":
        model._configure_geometric_input_config(
            use_calibration=True,
            use_depth=False,
            use_pose=True,
            use_depth_scale=True,
            use_pose_scale=True,
        )
    elif benchmark_protocol == "force_calib_depth":
        model._configure_geometric_input_config(
            use_calibration=True,
            use_depth=True,
            use_pose=False,
            use_depth_scale=True,
            use_pose_scale=False,
        )
    elif benchmark_protocol == "force_calib_only":
        model._configure_geometric_input_config(
            use_calibration=True,
            use_depth=False,
            use_pose=False,
            use_depth_scale=False,
            use_pose_scale=False,
        )
    elif benchmark_protocol == "force_depth_only":
        model._configure_geometric_input_config(
            use_calibration=False,
            use_depth=True,
            use_pose=False,
            use_depth_scale=True,
            use_pose_scale=False,
        )
    elif benchmark_protocol == "images_only":
        model._configure_geometric_input_config(
            use_calibration=False,
            use_depth=False,
            use_pose=False,
            use_depth_scale=False,
            use_pose_scale=False,
        )
    else:
        raise ValueError(
            "Unknown benchmark_protocol: "
            f"{benchmark_protocol}. Expected one of "
            "['task_config', 'force_calib_pose', 'force_calib_depth', "
            "'force_calib_only', 'force_depth_only', 'images_only']."
        )


@torch.no_grad()
def benchmark(args):
    print("Output Directory: " + args.output_dir)
    if args.output_dir:
        Path(args.output_dir).mkdir(parents=True, exist_ok=True)

    print("job dir: {}".format(os.path.dirname(os.path.realpath(__file__))))
    print("{}".format(args).replace(", ", ",\n"))

    device = "cuda" if torch.cuda.is_available() else "cpu"
    device = torch.device(device)

    # Fix the seed
    seed = args.seed
    torch.manual_seed(seed)
    np.random.seed(seed)

    cudnn.benchmark = not args.disable_cudnn_benchmark

    # Determine the mixed precision floating point type
    if args.amp:
        if args.amp_dtype == "fp16":
            amp_dtype = torch.float16
        elif args.amp_dtype == "bf16":
            if torch.cuda.is_bf16_supported():
                amp_dtype = torch.bfloat16
            else:
                warnings.warn(
                    "bf16 is not supported on this device. Using fp16 instead."
                )
                amp_dtype = torch.float16
        elif args.amp_dtype == "fp32":
            amp_dtype = torch.float32
    else:
        amp_dtype = torch.float32

    # Init Test Datasets and Dataloaders
    print("Building test dataset {:s}".format(args.dataset.test_dataset))
    data_loaders = {
        dataset_name: build_dataset(
            dataset_spec, args.batch_size, args.dataset.num_workers
        )
        for dataset_name, dataset_spec in parse_dataset_specs(args.dataset.test_dataset)
    }

    # Load Model
    model = init_model(
        args.model.model_str, args.model.model_config, torch_hub_force_reload=False
    )
    model.to(device)  # Move model to device

    # Load pretrained model
    if args.model.pretrained:
        print("Loading pretrained: ", args.model.pretrained)
        ckpt = torch.load(
            args.model.pretrained, map_location=device, weights_only=False
        )
        print(model.load_state_dict(ckpt["model"], strict=False))
        del ckpt  # in case it occupies memory

    if getattr(args, "force_model_eval", True):
        model.eval()

    benchmark_protocol = getattr(args, "benchmark_protocol", "task_config")
    configure_model_for_benchmark(model, benchmark_protocol)
    print("Benchmark protocol: ", benchmark_protocol)

    # Create dictionary to keep track of the results across different benchmarking datasets
    per_dataset_results = {}

    max_num_batches = getattr(args, "max_num_batches", None)

    # Loop over the benchmarking datasets
    for benchmark_dataset_name, data_loader in data_loaders.items():
        print("Benchmarking dataset: ", benchmark_dataset_name)
        data_loader.dataset.set_epoch(0)

        # Create dictionary to keep track of the results across different scenes
        per_scene_results = {}

        # Init list of metrics for each scene
        for dataset_scene in data_loader.dataset.dataset.scenes:
            per_scene_results[dataset_scene] = {
                "metric_scale_abs_rel": [],
                "pointmaps_abs_rel": [],
                "pointmaps_inlier_thres_103": [],
                "world_frame_l1_all_views": [],
                "pose_ate_rmse": [],
                "pose_auc_5": [],
                "z_depth_abs_rel": [],
                "depth_along_ray_abs_rel_median_scale": [],
                "depth_along_ray_abs_rel_metric": [],
                "z_depth_inlier_thres_103": [],
                "ray_dirs_err_deg": [],
                "pose_l3_rot_30_obey_ratio": [],
                "pose_l3_rot_30_e_l3_deg": [],
                "pose_l3_rot_30_e_l3_point_m": [],
                "pose_l3_rot_60_obey_ratio": [],
                "pose_l3_rot_60_e_l3_deg": [],
                "pose_l3_rot_60_e_l3_point_m": [],
                "pose_l3_rot_90_obey_ratio": [],
                "pose_l3_rot_90_e_l3_deg": [],
                "pose_l3_rot_90_e_l3_point_m": [],
                "pose_l3_rot_120_obey_ratio": [],
                "pose_l3_rot_120_e_l3_deg": [],
                "pose_l3_rot_120_e_l3_point_m": [],
                "pose_l3_rot_mean_obey_ratio": [],
                "pose_l3_rot_mean_e_l3_deg": [],
                "pose_l3_rot_mean_e_l3_point_m": [],
                **{f"pose_l3_trans_{name}_obey_ratio": [] for name in L3_TRANSLATION_NAMES},
                **{f"pose_l3_trans_{name}_e_l3_m": [] for name in L3_TRANSLATION_NAMES},
                "pose_l3_trans_mean_obey_ratio": [],
                "pose_l3_trans_mean_e_l3_m": [],
                "intrinsic_l3_focal_s08_e_deg": [],
                "intrinsic_l3_focal_s09_e_deg": [],
                "intrinsic_l3_focal_s11_e_deg": [],
                "intrinsic_l3_focal_s12_e_deg": [],
                "intrinsic_l3_focal_mean_e_deg": [],
                "intrinsic_l3_cx_e_deg": [],
                "intrinsic_l3_cy_e_deg": [],
            }

        # Loop over the batches
        for batch_idx_loader, batch in enumerate(data_loader):
            if max_num_batches is not None and batch_idx_loader >= max_num_batches:
                print(
                    f"Early stopping benchmark after {max_num_batches} batches "
                    f"for dataset {benchmark_dataset_name}"
                )
                break
            n_views = len(batch)

            # Transfer batch to device
            ignore_keys = set(
                [
                    "depthmap",
                    "dataset",
                    "label",
                    "instance",
                    "idx",
                    "true_shape",
                    "rng",
                    "data_norm_type",
                ]
            )
            for view in batch:
                for name in view.keys():  # pseudo_focal
                    if name in ignore_keys:
                        continue
                    view[name] = view[name].to(device, non_blocking=True)

            perturb_geom = getattr(args, "perturb_geom", False)
            perturb_calibration = getattr(args, "perturb_calibration", False)
            perturb_pose = getattr(args, "perturb_pose", False)

            # Backward compatibility: the old toggle perturbed both calibration and pose.
            if perturb_geom:
                perturb_calibration = True
                perturb_pose = True

            if perturb_calibration:
                perturb_scale = getattr(args, "calibration_perturb_scale", None)
                if perturb_scale is None:
                    perturb_scale = getattr(args, "perturb_scale", 0.5)
                for view in batch:
                    if "ray_directions_cam" in view:
                        if "ray_directions_cam_gt" not in view:
                            view["ray_directions_cam_gt"] = view[
                                "ray_directions_cam"
                            ].clone()
                        noise = (
                            torch.randn_like(view["ray_directions_cam"]) * perturb_scale
                        )
                        perturbed_ray_dirs = view["ray_directions_cam"] + noise
                        view["ray_directions_cam"] = perturbed_ray_dirs / (
                            perturbed_ray_dirs.norm(dim=-1, keepdim=True).clamp(min=1e-8)
                        )

            if perturb_pose:
                perturb_scale = getattr(args, "pose_perturb_scale", None)
                if perturb_scale is None:
                    perturb_scale = getattr(args, "perturb_scale", 0.5)
                for view in batch:
                    if "camera_pose_quats" in view:
                        noise = (
                            torch.randn_like(view["camera_pose_quats"]) * perturb_scale
                        )
                        view["camera_pose_quats"] = view["camera_pose_quats"] + noise
                    if "camera_pose_trans" in view:
                        noise = (
                            torch.randn_like(view["camera_pose_trans"]) * perturb_scale
                        )
                        view["camera_pose_trans"] = view["camera_pose_trans"] + noise

            # Run model inference
            # Length of preds is equal to the number of views
            with torch.autocast("cuda", enabled=bool(args.amp), dtype=amp_dtype):
                preds = model(batch)

            # ===== L3 Obedience Tests =====
            axes = _get_l3_axes(device)

            l3_rot_preds = {}
            for rot_idx, angle_deg in enumerate(L3_ROTATION_ANGLES_DEG):
                rotation_gt = _axis_angle_to_rot(axes[rot_idx], angle_deg).to(device)
                rotated_batch = _apply_rotation_to_batch(batch, rotation_gt)
                with torch.autocast("cuda", enabled=bool(args.amp), dtype=amp_dtype):
                    l3_rot_preds[angle_deg] = (rotation_gt, model(rotated_batch))

            l3_trans_preds = {}
            for trans_name, trans_vec in zip(L3_TRANSLATION_NAMES, L3_TRANSLATIONS):
                trans_vec_device = trans_vec.to(device, dtype=torch.float32)
                translated_batch = _apply_translation_to_batch(batch, trans_vec_device)
                with torch.autocast("cuda", enabled=bool(args.amp), dtype=amp_dtype):
                    l3_trans_preds[trans_name] = (trans_vec_device, model(translated_batch))

            l3_focal_preds = {}
            for focal_scale in L3_FOCAL_SCALES:
                focal_batch = _apply_focal_scale_to_batch(batch, focal_scale)
                with torch.autocast("cuda", enabled=bool(args.amp), dtype=amp_dtype):
                    l3_focal_preds[focal_scale] = model(focal_batch)

            img_height = batch[0]["img"].shape[2]
            img_width = batch[0]["img"].shape[3]
            delta_cx = img_width * 0.1
            delta_cy = img_height * 0.1
            cx_batch = _apply_principal_point_shift_to_batch(batch, delta_cx, 0.0)
            cy_batch = _apply_principal_point_shift_to_batch(batch, 0.0, delta_cy)
            with torch.autocast("cuda", enabled=bool(args.amp), dtype=amp_dtype):
                preds_cx = model(cx_batch)
                preds_cy = model(cy_batch)
            # ===== End L3 Tests =====

            pose_l3_rotation_results = {}
            for angle_deg, (rotation_gt, preds_rot) in l3_rot_preds.items():
                pose_l3_rotation_results[angle_deg] = compute_pose_l3_rotation(
                    batch, preds, preds_rot, rotation_gt, angle_deg
                )
            pose_l3_translation_results = {}
            for trans_name, (trans_vec_device, preds_trans) in l3_trans_preds.items():
                pose_l3_translation_results[trans_name] = compute_pose_l3_translation(
                    batch, preds, preds_trans, trans_vec_device
                )
            intrinsic_l3_focal_results = {}
            for focal_scale, preds_focal in l3_focal_preds.items():
                intrinsic_l3_focal_results[focal_scale] = compute_intrinsic_l3_focal(
                    batch, preds, preds_focal
                )
            intrinsic_l3_cx_results = compute_intrinsic_l3_cx_cy(
                batch, preds, preds_cx, delta_cx, 0.0
            )
            intrinsic_l3_cy_results = compute_intrinsic_l3_cx_cy(
                batch, preds, preds_cy, 0.0, delta_cy
            )

            # Get all the information needed to compute the metrics
            condition_ref_info, pr_info, valid_masks = get_all_info_for_metric_computation(
                batch,
                preds,
            )

            if batch_idx_loader == 0:
                gt_depth_mean = np.mean(
                    [
                        condition_ref_info["depth_along_rays"][view_idx].mean().item()
                        for view_idx in range(n_views)
                    ]
                )
                gt_z_depth_mean = np.mean(
                    [
                        condition_ref_info["z_depths"][view_idx].mean().item()
                        for view_idx in range(n_views)
                    ]
                )
                print(
                    "Sanity check (first batch): "
                    f"gt_depth_along_ray.mean()={gt_depth_mean:.6f}, "
                    f"gt_z_depth.mean()={gt_z_depth_mean:.6f}"
                )

            # Loop over each set in the batch and compute the metrics across all views
            batch_size = batch[0]["img"].shape[0]
            for batch_idx in range(batch_size):
                # Get the scene of the multi-view set
                scene = batch[0]["label"][batch_idx]

                for view_idx in range(n_views):
                    per_scene_results[scene].setdefault(
                        f"world_frame_l1_view{view_idx}", []
                    )

                l1_batch_views = []
                l1_batch_preds = []
                for view_idx in range(n_views):
                    l1_batch_views.append(
                        {
                            "camera_pose": batch[view_idx]["camera_pose"][
                                batch_idx : batch_idx + 1
                            ],
                            "pts3d": batch[view_idx]["pts3d"][
                                batch_idx : batch_idx + 1
                            ],
                            "valid_mask": batch[view_idx]["valid_mask"][
                                batch_idx : batch_idx + 1
                            ],
                        }
                    )
                    l1_batch_preds.append(
                        {
                            "pts3d": preds[view_idx]["pts3d"][
                                batch_idx : batch_idx + 1
                            ],
                        }
                    )
                (
                    world_frame_l1_per_view_curr_set,
                    world_frame_l1_all_views_curr_set,
                ) = compute_l1_world_frame_error(l1_batch_views, l1_batch_preds)
                # This metric intentionally stays on the raw prediction branch:
                # it uses preds[*]["pts3d"] directly in the model-predicted world,
                # with the model's scale preserved and without any normalization.

                # Compute the metrics across all views
                pointmaps_abs_rel_across_views = []
                pointmaps_inlier_thres_103_across_views = []
                z_depth_abs_rel_across_views = []
                depth_along_ray_abs_rel_median_scale_across_views = []
                depth_along_ray_abs_rel_metric_across_views = []
                z_depth_inlier_thres_103_across_views = []
                ray_dirs_err_deg_across_views = []
                gt_metric_scale_curr_set = condition_ref_info["metric_scale"][
                    batch_idx
                ].item()
                has_valid_gt_metric_scale = np.isfinite(gt_metric_scale_curr_set) and (
                    abs(gt_metric_scale_curr_set) > 1e-8
                )

                pr_poses_curr_set = []
                for view_idx in range(n_views):
                    # Get the valid mask for the current view
                    valid_mask_curr_view = valid_masks[view_idx][batch_idx].numpy()
                    # Compute the metrics and append them to the respective lists
                    pointmaps_abs_rel_curr_view = m_rel_ae(
                        gt=condition_ref_info["pts3d"][view_idx][batch_idx].numpy(),
                        pred=pr_info["pts3d"][view_idx][batch_idx].numpy(),
                        mask=valid_mask_curr_view,
                    )
                    pointmaps_inlier_thres_103_curr_view = thresh_inliers(
                        gt=condition_ref_info["pts3d"][view_idx][batch_idx].numpy(),
                        pred=pr_info["pts3d"][view_idx][batch_idx].numpy(),
                        mask=valid_mask_curr_view,
                        thresh=1.03,
                    )
                    z_depth_abs_rel_curr_view = m_rel_ae(
                        gt=condition_ref_info["z_depths"][view_idx][batch_idx].numpy(),
                        pred=pr_info["z_depths"][view_idx][batch_idx].numpy(),
                        mask=valid_mask_curr_view,
                    )
                    z_depth_inlier_thres_103_curr_view = thresh_inliers(
                        gt=condition_ref_info["z_depths"][view_idx][batch_idx].numpy(),
                        pred=pr_info["z_depths"][view_idx][batch_idx].numpy(),
                        mask=valid_mask_curr_view,
                        thresh=1.03,
                    )
                    pointmaps_abs_rel_across_views.append(pointmaps_abs_rel_curr_view)
                    pointmaps_inlier_thres_103_across_views.append(
                        pointmaps_inlier_thres_103_curr_view
                    )
                    z_depth_abs_rel_across_views.append(z_depth_abs_rel_curr_view)
                    depth_along_ray_abs_rel_median_scale_curr_view = (
                        _depth_abs_rel_with_median_scale(
                            gt_depth=condition_ref_info["depth_along_rays"][view_idx][
                                batch_idx
                            ].numpy(),
                            pred_depth=pr_info["depth_along_rays"][view_idx][
                                batch_idx
                            ].numpy(),
                            valid_mask=valid_mask_curr_view,
                        )
                    )
                    depth_along_ray_abs_rel_median_scale_across_views.append(
                        depth_along_ray_abs_rel_median_scale_curr_view
                    )
                    depth_along_ray_abs_rel_metric_curr_view = _depth_abs_rel_metric(
                        gt_depth=condition_ref_info["depth_along_rays"][view_idx][
                            batch_idx
                        ].numpy(),
                        pred_depth=pr_info["depth_along_rays"][view_idx][batch_idx].numpy(),
                        valid_mask=valid_mask_curr_view,
                    )
                    depth_along_ray_abs_rel_metric_across_views.append(
                        depth_along_ray_abs_rel_metric_curr_view
                    )
                    z_depth_inlier_thres_103_across_views.append(
                        z_depth_inlier_thres_103_curr_view
                    )

                    # Compute the l2 norm of the ray directions and convert it to angular error in degrees
                    ray_dirs_l2 = torch.norm(
                        condition_ref_info["ray_directions"][view_idx][batch_idx]
                        - pr_info["ray_directions"][view_idx][batch_idx],
                        dim=-1,
                    )
                    ray_dirs_err_deg_curr_view = (
                        l2_distance_of_unit_ray_directions_to_angular_error(ray_dirs_l2)
                    )
                    ray_dirs_err_deg_curr_view = torch.mean(ray_dirs_err_deg_curr_view)
                    ray_dirs_err_deg_across_views.append(
                        ray_dirs_err_deg_curr_view.cpu().numpy()
                    )

                    # Append the poses to the respective lists
                    pr_poses_curr_set.append(pr_info["poses"][view_idx][batch_idx])

                # Compute the average across all views
                pointmaps_abs_rel_curr_set = _nanmean_or_nan(
                    pointmaps_abs_rel_across_views
                )
                pointmaps_inlier_thres_103_curr_set = _nanmean_or_nan(
                    pointmaps_inlier_thres_103_across_views
                )
                z_depth_abs_rel_curr_set = _nanmean_or_nan(z_depth_abs_rel_across_views)
                depth_along_ray_abs_rel_median_scale_curr_set = _nanmean_or_nan(
                    depth_along_ray_abs_rel_median_scale_across_views
                )
                depth_along_ray_abs_rel_metric_curr_set = _nanmean_or_nan(
                    depth_along_ray_abs_rel_metric_across_views
                )
                z_depth_inlier_thres_103_curr_set = _nanmean_or_nan(
                    z_depth_inlier_thres_103_across_views
                )
                ray_dirs_err_deg_curr_set = _nanmean_or_nan(ray_dirs_err_deg_across_views)

                pose_ate_curr_set, pose_auc_5_curr_set = (
                    compute_pose_trajectory_metrics(
                        reference_poses=[
                            condition_ref_info["poses"][view_idx][batch_idx]
                            for view_idx in range(n_views)
                        ],
                        predicted_poses=pr_poses_curr_set,
                    )
                )

                # Compute the metric scale absolute relative error
                pr_metric_scale_curr_set = pr_info["metric_scale"][batch_idx].item()

                # Append the metrics to the respective lists
                if has_valid_gt_metric_scale and np.isfinite(pr_metric_scale_curr_set):
                    metric_scale_err_curr_set = (
                        pr_metric_scale_curr_set - gt_metric_scale_curr_set
                    )
                    metric_scale_abs_rel_curr_set = (
                        np.abs(metric_scale_err_curr_set) / gt_metric_scale_curr_set
                    )
                    per_scene_results[scene]["metric_scale_abs_rel"].append(
                        float(metric_scale_abs_rel_curr_set)
                    )
                per_scene_results[scene]["pointmaps_abs_rel"].append(
                    pointmaps_abs_rel_curr_set
                )
                per_scene_results[scene]["pointmaps_inlier_thres_103"].append(
                    pointmaps_inlier_thres_103_curr_set
                )
                per_scene_results[scene]["world_frame_l1_all_views"].append(
                    world_frame_l1_all_views_curr_set
                )
                for view_idx, world_frame_l1_curr_view in enumerate(
                    world_frame_l1_per_view_curr_set
                ):
                    per_scene_results[scene][f"world_frame_l1_view{view_idx}"].append(
                        world_frame_l1_curr_view
                    )
                per_scene_results[scene]["z_depth_abs_rel"].append(
                    z_depth_abs_rel_curr_set
                )
                if not np.isnan(depth_along_ray_abs_rel_median_scale_curr_set):
                    per_scene_results[scene][
                        "depth_along_ray_abs_rel_median_scale"
                    ].append(
                        depth_along_ray_abs_rel_median_scale_curr_set
                    )
                if not np.isnan(depth_along_ray_abs_rel_metric_curr_set):
                    per_scene_results[scene]["depth_along_ray_abs_rel_metric"].append(
                        depth_along_ray_abs_rel_metric_curr_set
                    )
                per_scene_results[scene]["z_depth_inlier_thres_103"].append(
                    z_depth_inlier_thres_103_curr_set
                )
                per_scene_results[scene]["ray_dirs_err_deg"].append(
                    ray_dirs_err_deg_curr_set
                )
                per_scene_results[scene]["pose_ate_rmse"].append(
                    pose_ate_curr_set
                )
                per_scene_results[scene]["pose_auc_5"].append(
                    pose_auc_5_curr_set
                )

                rot_obey_ratios = []
                rot_e_l3_degs = []
                rot_point_errors = []
                for angle_deg in L3_ROTATION_ANGLES_DEG:
                    rotation_result = pose_l3_rotation_results[angle_deg][batch_idx]
                    result_prefix = f"pose_l3_rot_{angle_deg}"
                    if not np.isnan(rotation_result["obey_ratio"]):
                        per_scene_results[scene][f"{result_prefix}_obey_ratio"].append(
                            rotation_result["obey_ratio"]
                        )
                        rot_obey_ratios.append(rotation_result["obey_ratio"])
                    if not np.isnan(rotation_result["e_l3_deg"]):
                        per_scene_results[scene][f"{result_prefix}_e_l3_deg"].append(
                            rotation_result["e_l3_deg"]
                        )
                        rot_e_l3_degs.append(rotation_result["e_l3_deg"])
                    if not np.isnan(rotation_result["e_l3_point_m"]):
                        per_scene_results[scene][f"{result_prefix}_e_l3_point_m"].append(
                            rotation_result["e_l3_point_m"]
                        )
                        rot_point_errors.append(rotation_result["e_l3_point_m"])
                if rot_obey_ratios:
                    per_scene_results[scene]["pose_l3_rot_mean_obey_ratio"].append(
                        float(np.mean(rot_obey_ratios))
                    )
                if rot_e_l3_degs:
                    per_scene_results[scene]["pose_l3_rot_mean_e_l3_deg"].append(
                        float(np.mean(rot_e_l3_degs))
                    )
                if rot_point_errors:
                    per_scene_results[scene]["pose_l3_rot_mean_e_l3_point_m"].append(
                        float(np.mean(rot_point_errors))
                    )

                trans_obey_ratios = []
                trans_e_l3_ms = []
                for trans_name in L3_TRANSLATION_NAMES:
                    translation_result = pose_l3_translation_results[trans_name][batch_idx]
                    if not np.isnan(translation_result["obey_ratio"]):
                        per_scene_results[scene][
                            f"pose_l3_trans_{trans_name}_obey_ratio"
                        ].append(translation_result["obey_ratio"])
                        trans_obey_ratios.append(translation_result["obey_ratio"])
                    if not np.isnan(translation_result["e_l3_m"]):
                        per_scene_results[scene][
                            f"pose_l3_trans_{trans_name}_e_l3_m"
                        ].append(translation_result["e_l3_m"])
                        trans_e_l3_ms.append(translation_result["e_l3_m"])
                if trans_obey_ratios:
                    per_scene_results[scene]["pose_l3_trans_mean_obey_ratio"].append(
                        float(np.mean(trans_obey_ratios))
                    )
                if trans_e_l3_ms:
                    per_scene_results[scene]["pose_l3_trans_mean_e_l3_m"].append(
                        float(np.mean(trans_e_l3_ms))
                    )

                focal_scale_keys = {0.8: "s08", 0.9: "s09", 1.1: "s11", 1.2: "s12"}
                focal_errs = []
                for focal_scale in L3_FOCAL_SCALES:
                    focal_err = intrinsic_l3_focal_results[focal_scale][batch_idx]
                    focal_key = (
                        f"intrinsic_l3_focal_{focal_scale_keys[focal_scale]}_e_deg"
                    )
                    if not np.isnan(focal_err):
                        per_scene_results[scene][focal_key].append(focal_err)
                        focal_errs.append(focal_err)
                if focal_errs:
                    per_scene_results[scene]["intrinsic_l3_focal_mean_e_deg"].append(
                        float(np.mean(focal_errs))
                    )

                cx_err = intrinsic_l3_cx_results[batch_idx]
                if not np.isnan(cx_err):
                    per_scene_results[scene]["intrinsic_l3_cx_e_deg"].append(cx_err)

                cy_err = intrinsic_l3_cy_results[batch_idx]
                if not np.isnan(cy_err):
                    per_scene_results[scene]["intrinsic_l3_cy_e_deg"].append(cy_err)

        # Save the per scene results to a json file
        with open(
            os.path.join(
                args.output_dir, f"{benchmark_dataset_name}_per_scene_results.json"
            ),
            "w",
        ) as f:
            json.dump(per_scene_results, f, indent=4)

        # Aggregate the per scene results
        across_dataset_results = {}
        for scene in per_scene_results.keys():
            for metric in per_scene_results[scene].keys():
                if metric not in across_dataset_results.keys():
                    across_dataset_results[metric] = []
                across_dataset_results[metric].extend(per_scene_results[scene][metric])

        # Compute the mean across all scenes
        for metric in across_dataset_results.keys():
            across_dataset_results[metric] = _nanmean_or_nan(
                across_dataset_results[metric]
            )

        # Save the average results across all scenes to a json file
        with open(
            os.path.join(
                args.output_dir, f"{benchmark_dataset_name}_avg_across_all_scenes.json"
            ),
            "w",
        ) as f:
            json.dump(across_dataset_results, f, indent=4)

        # Print the average results across all scenes
        print("Average results across all scenes for dataset: ", benchmark_dataset_name)
        for metric in across_dataset_results.keys():
            print(f"{metric}: {across_dataset_results[metric]}")

        # Add the average result to the per dataset result dictionary
        per_dataset_results[benchmark_dataset_name] = across_dataset_results

    # Compute the average results across all datasets and add an average entry to the per dataset result dictionary
    average_results = {}
    for metric in per_dataset_results[next(iter(per_dataset_results))].keys():
        metric_values = [
            per_dataset_results[dataset][metric] for dataset in per_dataset_results
        ]
        average_results[metric] = _nanmean_or_nan(metric_values)
    per_dataset_results["Average"] = average_results

    # Print the average results across all datasets
    print("Benchmarking Done! ...")
    print("Average results across all datasets:")
    for metric in average_results.keys():
        print(f"{metric}: {average_results[metric]}")

    # Save the per dataset results to a json file
    with open(os.path.join(args.output_dir, "per_dataset_results.json"), "w") as f:
        json.dump(per_dataset_results, f, indent=4)


@hydra.main(
    version_base=None, config_path="../../configs", config_name="dense_n_view_benchmark"
)
def execute_benchmarking(cfg: DictConfig):
    # Allow the config to be editable
    cfg = OmegaConf.create(OmegaConf.to_container(cfg, resolve=False)) # type: ignore

    # Redirect stdout and stderr to the logger
    sys.stdout = StreamToLogger(log, logging.INFO)
    sys.stderr = StreamToLogger(log, logging.ERROR)

    # Run the testing
    benchmark(cfg)


if __name__ == "__main__":
    execute_benchmarking()  # noqa
