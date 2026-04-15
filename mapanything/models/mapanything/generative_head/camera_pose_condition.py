from dataclasses import dataclass
from typing import List

import torch
import torch.nn as nn

from mapanything.models.mapanything.generative_head.depth_intrinsics_condition import (
    _resolve_group_norm_groups,
)
from mapanything.utils.geometry import quaternion_to_rotation_matrix


@dataclass
class CameraPoseSummaryOutput:
    summary_vector: torch.Tensor
    calibration_cond_mask: torch.Tensor
    source_names: List[str]


def _pose_quats_trans_to_matrix(
    pose_quats: torch.Tensor,
    pose_trans: torch.Tensor,
    dtype: torch.dtype,
    device: torch.device,
) -> torch.Tensor:
    pose_quats = pose_quats.to(device=device, dtype=dtype)
    pose_trans = pose_trans.to(device=device, dtype=dtype)
    pose_quats = pose_quats / pose_quats.norm(dim=-1, keepdim=True).clamp(min=1e-8)
    rotation = quaternion_to_rotation_matrix(pose_quats)
    camera_pose = torch.eye(4, device=device, dtype=dtype).unsqueeze(0).repeat(
        pose_quats.shape[0], 1, 1
    )
    camera_pose[:, :3, :3] = rotation
    camera_pose[:, :3, 3] = pose_trans
    return camera_pose


def _has_sampled_pose_metadata(view: dict) -> bool:
    return any(
        key in view
        for key in [
            "sampled_pose_input_mask",
            "sampled_camera_pose_quats",
            "sampled_camera_pose_trans",
            "sampled_camera_poses",
        ]
    )


def _get_pose_input_mask(view: dict) -> torch.Tensor | None:
    if "sampled_pose_input_mask" in view:
        return view["sampled_pose_input_mask"]
    return None


def _get_camera_pose_from_view(
    view: dict,
    dtype: torch.dtype,
    device: torch.device,
) -> torch.Tensor | None:
    if _has_sampled_pose_metadata(view):
        if "sampled_camera_poses" in view:
            camera_pose = view["sampled_camera_poses"]
            if torch.is_tensor(camera_pose) and camera_pose.shape[-2:] == (4, 4):
                return camera_pose.to(device=device, dtype=dtype)
        if (
            "sampled_camera_pose_quats" in view
            and "sampled_camera_pose_trans" in view
        ):
            return _pose_quats_trans_to_matrix(
                pose_quats=view["sampled_camera_pose_quats"],
                pose_trans=view["sampled_camera_pose_trans"],
                dtype=dtype,
                device=device,
            )
        return None

    if "camera_poses" in view:
        camera_pose = view["camera_poses"]
        if isinstance(camera_pose, tuple) and len(camera_pose) == 2:
            pose_quats, pose_trans = camera_pose
            return _pose_quats_trans_to_matrix(
                pose_quats=pose_quats,
                pose_trans=pose_trans,
                dtype=dtype,
                device=device,
            )
        if torch.is_tensor(camera_pose) and camera_pose.shape[-2:] == (4, 4):
            return camera_pose.to(device=device, dtype=dtype)
    if "camera_pose_quats" in view and "camera_pose_trans" in view:
        return _pose_quats_trans_to_matrix(
            pose_quats=view["camera_pose_quats"],
            pose_trans=view["camera_pose_trans"],
            dtype=dtype,
            device=device,
        )
    return None


def _build_camera_pose_summary(camera_pose: torch.Tensor) -> torch.Tensor:
    rotation = camera_pose[:, :3, :3]
    translation = camera_pose[:, :3, 3]
    rot_flat = rotation.reshape(rotation.shape[0], -1)
    trans_norm = translation.norm(dim=-1, keepdim=True)
    trans_dir = translation / trans_norm.clamp(min=1e-8)
    trans_dir = torch.where(
        trans_norm > 1e-8,
        trans_dir,
        torch.zeros_like(trans_dir),
    )
    trans_log_norm = torch.log1p(trans_norm)
    return torch.cat([rot_flat, trans_dir, trans_log_norm], dim=1)


def build_camera_pose_summary_batch(
    views: List[dict],
    dtype: torch.dtype,
    device: torch.device,
) -> CameraPoseSummaryOutput:
    summary_vectors = []
    available_masks = []
    source_names = []

    for view in views:
        batch_size = view["img"].shape[0]
        pose_mask = _get_pose_input_mask(view)
        if pose_mask is not None:
            pose_mask = pose_mask.to(device=device).bool()

        camera_pose = _get_camera_pose_from_view(
            view=view,
            dtype=dtype,
            device=device,
        )
        if camera_pose is not None:
            source_names.append(
                "sampled_pose" if _has_sampled_pose_metadata(view) else "pose"
            )
            summary_vector = _build_camera_pose_summary(camera_pose)
            available_mask = torch.ones(batch_size, dtype=torch.bool, device=device)
        else:
            source_names.append("null")
            summary_vector = torch.zeros(batch_size, 13, dtype=dtype, device=device)
            available_mask = torch.zeros(batch_size, dtype=torch.bool, device=device)

        if pose_mask is not None:
            available_mask = available_mask & pose_mask
            summary_vector = summary_vector * available_mask[:, None].to(dtype)

        summary_vectors.append(summary_vector)
        available_masks.append(available_mask)

    return CameraPoseSummaryOutput(
        summary_vector=torch.cat(summary_vectors, dim=0),
        calibration_cond_mask=torch.cat(available_masks, dim=0),
        source_names=source_names,
    )


class CameraPoseConditionProjector(nn.Module):
    def __init__(
        self,
        summary_dim: int = 13,
        hidden_dim: int = 32,
        output_dim: int = 32,
        refine_spatial: bool = True,
    ):
        super().__init__()
        self.output_dim = output_dim
        self.refine_spatial = refine_spatial
        self.summary_mlp = nn.Sequential(
            nn.Linear(summary_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, output_dim),
        )
        self.null_condition = nn.Parameter(torch.zeros(1, output_dim))
        if self.refine_spatial:
            num_groups = _resolve_group_norm_groups(output_dim)
            self.refine = nn.Sequential(
                nn.Conv2d(output_dim + 1, output_dim, kernel_size=1),
                nn.GroupNorm(num_groups, output_dim),
                nn.SiLU(),
                nn.Conv2d(output_dim, output_dim, kernel_size=3, padding=1),
            )
        else:
            self.refine = None

    def forward(
        self,
        summary_vector: torch.Tensor,
        calibration_cond_mask: torch.Tensor,
        target_hw: tuple[int, int],
    ) -> torch.Tensor:
        encoded = self.summary_mlp(summary_vector)
        mask = calibration_cond_mask[:, None].to(encoded.dtype)
        encoded = encoded * mask + self.null_condition * (1 - mask)
        condition_map = encoded[:, :, None, None].expand(
            -1,
            -1,
            target_hw[0],
            target_hw[1],
        )
        if self.refine is None:
            return condition_map

        mask_map = calibration_cond_mask[:, None, None, None].to(condition_map.dtype)
        mask_map = mask_map.expand(-1, 1, target_hw[0], target_hw[1])
        return self.refine(torch.cat([condition_map, mask_map], dim=1))
