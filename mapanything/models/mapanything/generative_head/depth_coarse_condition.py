from __future__ import annotations

from dataclasses import dataclass
from typing import List

import torch

from mapanything.models.mapanything.generative_head.depth_intrinsics_condition import (
    _get_intrinsics_from_view,
    _get_ray_dirs_from_view,
)
from mapanything.utils.geometry import recover_pinhole_intrinsics_from_ray_directions


@dataclass
class CoarseCameraConditionOutput:
    condition_map: torch.Tensor
    calibration_cond_mask: torch.Tensor
    source_names: List[str]


def _build_coarse_camera_map(
    intrinsics: torch.Tensor,
    height: int,
    width: int,
    num_channels: int = 3,
) -> torch.Tensor:
    if num_channels not in {2, 3}:
        raise ValueError(
            f"Unsupported coarse camera map channels: {num_channels}. Expected 2 or 3."
        )

    device = intrinsics.device
    dtype = intrinsics.dtype
    batch_size = intrinsics.shape[0]

    ys = torch.arange(height, device=device, dtype=dtype) + 0.5
    xs = torch.arange(width, device=device, dtype=dtype) + 0.5
    grid_y, grid_x = torch.meshgrid(ys, xs, indexing="ij")
    grid_x = grid_x[None].expand(batch_size, -1, -1)
    grid_y = grid_y[None].expand(batch_size, -1, -1)

    fx = intrinsics[:, 0, 0][:, None, None].clamp(min=1e-8)
    fy = intrinsics[:, 1, 1][:, None, None].clamp(min=1e-8)
    cx = intrinsics[:, 0, 2][:, None, None]
    cy = intrinsics[:, 1, 2][:, None, None]

    x_cam = (grid_x - cx) / fx
    y_cam = (grid_y - cy) / fy

    channels = [x_cam, y_cam]
    if num_channels == 3:
        channels.append(x_cam.square() + y_cam.square())

    return torch.stack(channels, dim=1)


def build_coarse_camera_condition_batch(
    views: List[dict],
    dtype: torch.dtype,
    device: torch.device,
    num_channels: int = 3,
) -> CoarseCameraConditionOutput:
    condition_maps = []
    available_masks = []
    source_names = []

    for view in views:
        batch_size, _, height, width = view["img"].shape
        intrinsics = _get_intrinsics_from_view(view)
        if intrinsics is not None:
            source_names.append("intrinsics")
            intrinsics = intrinsics.to(device=device, dtype=dtype)
            condition_map = _build_coarse_camera_map(
                intrinsics=intrinsics,
                height=height,
                width=width,
                num_channels=num_channels,
            )
            available_mask = torch.ones(batch_size, dtype=torch.bool, device=device)
        else:
            ray_directions = _get_ray_dirs_from_view(view)
            if ray_directions is not None:
                source_names.append("ray_directions")
                recovered_intrinsics = recover_pinhole_intrinsics_from_ray_directions(
                    ray_directions.to(device=device, dtype=dtype)
                )
                condition_map = _build_coarse_camera_map(
                    intrinsics=recovered_intrinsics,
                    height=height,
                    width=width,
                    num_channels=num_channels,
                )
                available_mask = torch.ones(batch_size, dtype=torch.bool, device=device)
            else:
                source_names.append("null")
                condition_map = torch.zeros(
                    batch_size,
                    num_channels,
                    height,
                    width,
                    dtype=dtype,
                    device=device,
                )
                available_mask = torch.zeros(
                    batch_size,
                    dtype=torch.bool,
                    device=device,
                )

        condition_maps.append(condition_map)
        available_masks.append(available_mask)

    return CoarseCameraConditionOutput(
        condition_map=torch.cat(condition_maps, dim=0),
        calibration_cond_mask=torch.cat(available_masks, dim=0),
        source_names=source_names,
    )
