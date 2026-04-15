import math
from dataclasses import dataclass
from typing import List

import torch
import torch.nn as nn

from mapanything.utils.geometry import recover_pinhole_intrinsics_from_ray_directions


def _resolve_group_norm_groups(num_channels: int, max_groups: int = 8) -> int:
    for num_groups in range(min(max_groups, num_channels), 0, -1):
        if num_channels % num_groups == 0:
            return num_groups
    return 1


@dataclass
class IntrinsicsSummaryOutput:
    summary_vector: torch.Tensor
    calibration_cond_mask: torch.Tensor
    source_names: List[str]


def _has_sampled_calibration_metadata(view: dict) -> bool:
    return any(
        key in view
        for key in [
            "sampled_calibration_input_mask",
            "sampled_ray_input_mask",
            "sampled_ray_directions_cam",
            "sampled_ray_directions",
            "sampled_camera_intrinsics",
            "sampled_intrinsics",
        ]
    )


def _get_sampled_calibration_mask(view: dict) -> torch.Tensor | None:
    if "sampled_calibration_input_mask" in view:
        return view["sampled_calibration_input_mask"]
    if "sampled_ray_input_mask" in view:
        return view["sampled_ray_input_mask"]
    return None


def _get_intrinsics_from_view(view: dict) -> torch.Tensor | None:
    if _has_sampled_calibration_metadata(view):
        if "sampled_camera_intrinsics" in view:
            return view["sampled_camera_intrinsics"]
        if "sampled_intrinsics" in view:
            return view["sampled_intrinsics"]
        return None
    if "camera_intrinsics" in view:
        return view["camera_intrinsics"]
    if "intrinsics" in view:
        return view["intrinsics"]
    return None


def _get_ray_dirs_from_view(view: dict) -> torch.Tensor | None:
    if _has_sampled_calibration_metadata(view):
        if "sampled_ray_directions_cam" in view:
            return view["sampled_ray_directions_cam"]
        if "sampled_ray_directions" in view:
            return view["sampled_ray_directions"]
        return None
    if "ray_directions_cam" in view:
        return view["ray_directions_cam"]
    if "ray_directions" in view:
        return view["ray_directions"]
    return None


def _build_intrinsics_summary(
    intrinsics: torch.Tensor,
    height: int,
    width: int,
) -> torch.Tensor:
    fx = intrinsics[:, 0, 0]
    fy = intrinsics[:, 1, 1]
    cx = intrinsics[:, 0, 2]
    cy = intrinsics[:, 1, 2]

    width_tensor = torch.full_like(fx, float(max(width, 1)))
    height_tensor = torch.full_like(fy, float(max(height, 1)))

    fx_norm = fx / width_tensor
    fy_norm = fy / height_tensor
    cx_norm = cx / width_tensor
    cy_norm = cy / height_tensor

    fov_x = (
        2.0
        * torch.atan((width_tensor * 0.5) / fx.abs().clamp(min=1e-8))
        / math.pi
    )
    fov_y = (
        2.0
        * torch.atan((height_tensor * 0.5) / fy.abs().clamp(min=1e-8))
        / math.pi
    )
    aspect_ratio = width_tensor / height_tensor.clamp(min=1.0)

    return torch.stack(
        [fx_norm, fy_norm, cx_norm, cy_norm, fov_x, fov_y, aspect_ratio],
        dim=1,
    )


def build_intrinsics_summary_batch(
    views: List[dict],
    dtype: torch.dtype,
    device: torch.device,
) -> IntrinsicsSummaryOutput:
    summary_vectors = []
    available_masks = []
    source_names = []

    for view in views:
        batch_size, _, height, width = view["img"].shape
        intrinsics = _get_intrinsics_from_view(view)
        sampled_mask = _get_sampled_calibration_mask(view)
        if sampled_mask is not None:
            sampled_mask = sampled_mask.to(device=device).bool()
        if intrinsics is not None:
            source_names.append(
                "sampled_intrinsics"
                if _has_sampled_calibration_metadata(view)
                else "intrinsics"
            )
            intrinsics = intrinsics.to(device=device, dtype=dtype)
            summary_vector = _build_intrinsics_summary(
                intrinsics=intrinsics,
                height=height,
                width=width,
            )
            available_mask = torch.ones(batch_size, dtype=torch.bool, device=device)
        else:
            ray_directions = _get_ray_dirs_from_view(view)
            if ray_directions is not None:
                source_names.append(
                    "sampled_ray_directions"
                    if _has_sampled_calibration_metadata(view)
                    else "ray_directions"
                )
                recovered_intrinsics = recover_pinhole_intrinsics_from_ray_directions(
                    ray_directions.to(device=device, dtype=dtype)
                )
                summary_vector = _build_intrinsics_summary(
                    intrinsics=recovered_intrinsics,
                    height=height,
                    width=width,
                )
                available_mask = torch.ones(batch_size, dtype=torch.bool, device=device)
            else:
                source_names.append("null")
                summary_vector = torch.zeros(
                    batch_size,
                    7,
                    dtype=dtype,
                    device=device,
                )
                available_mask = torch.zeros(
                    batch_size,
                    dtype=torch.bool,
                    device=device,
                )

        if sampled_mask is not None:
            available_mask = available_mask & sampled_mask
            summary_vector = summary_vector * available_mask[:, None].to(dtype)

        summary_vectors.append(summary_vector)
        available_masks.append(available_mask)

    return IntrinsicsSummaryOutput(
        summary_vector=torch.cat(summary_vectors, dim=0),
        calibration_cond_mask=torch.cat(available_masks, dim=0),
        source_names=source_names,
    )


class DepthIntrinsicsConditionProjector(nn.Module):
    def __init__(
        self,
        summary_dim: int = 7,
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
