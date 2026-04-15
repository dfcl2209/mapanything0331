from dataclasses import dataclass
from typing import List

import torch
import torch.nn as nn

from mapanything.models.mapanything.generative_head.depth_intrinsics_condition import (
    _resolve_group_norm_groups,
)
from mapanything.utils.geometry import normalize_depth_using_non_zero_pixels


@dataclass
class DepthMapConditionOutput:
    depth_map: torch.Tensor
    valid_mask: torch.Tensor
    calibration_cond_mask: torch.Tensor
    source_names: List[str]


def _has_sampled_depth_metadata(view: dict) -> bool:
    return any(
        key in view
        for key in [
            "sampled_depth_input_mask",
            "sampled_depth_along_ray_condition",
            "sampled_depth_valid_mask",
        ]
    )


def _get_depth_input_mask(view: dict) -> torch.Tensor | None:
    if "sampled_depth_input_mask" in view:
        return view["sampled_depth_input_mask"]
    return None


def _get_depth_condition_from_view(view: dict) -> torch.Tensor | None:
    if _has_sampled_depth_metadata(view):
        if "sampled_depth_along_ray_condition" in view:
            return view["sampled_depth_along_ray_condition"]
        return None
    if "depth_along_ray" in view:
        return view["depth_along_ray"]
    return None


def _get_depth_valid_mask_from_view(view: dict, depth_map: torch.Tensor) -> torch.Tensor:
    if _has_sampled_depth_metadata(view) and "sampled_depth_valid_mask" in view:
        return view["sampled_depth_valid_mask"].to(device=depth_map.device).bool()
    if "valid_mask" in view:
        return view["valid_mask"].to(device=depth_map.device).bool()
    return depth_map[..., 0] > 0


def build_depth_map_condition_batch(
    views: List[dict],
    dtype: torch.dtype,
    device: torch.device,
) -> DepthMapConditionOutput:
    depth_maps = []
    valid_masks = []
    available_masks = []
    source_names = []

    for view in views:
        batch_size, _, height, width = view["img"].shape
        depth_map = _get_depth_condition_from_view(view)
        depth_mask = _get_depth_input_mask(view)
        if depth_mask is not None:
            depth_mask = depth_mask.to(device=device).bool()

        if depth_map is not None:
            source_names.append(
                "sampled_depth" if _has_sampled_depth_metadata(view) else "depth"
            )
            depth_map = depth_map.to(device=device, dtype=dtype)
            if not _has_sampled_depth_metadata(view):
                depth_map, _ = normalize_depth_using_non_zero_pixels(
                    depth_map,
                    return_norm_factor=True,
                )
            valid_mask = _get_depth_valid_mask_from_view(view, depth_map)
            available_mask = valid_mask.reshape(batch_size, -1).any(dim=1)
        else:
            source_names.append("null")
            depth_map = torch.zeros(batch_size, height, width, 1, dtype=dtype, device=device)
            valid_mask = torch.zeros(batch_size, height, width, dtype=torch.bool, device=device)
            available_mask = torch.zeros(batch_size, dtype=torch.bool, device=device)

        if depth_mask is not None:
            available_mask = available_mask & depth_mask
            valid_mask = valid_mask & depth_mask[:, None, None]
            depth_map = depth_map * valid_mask[:, :, :, None].to(dtype)

        depth_maps.append(depth_map.permute(0, 3, 1, 2).contiguous())
        valid_masks.append(valid_mask[:, None].to(dtype))
        available_masks.append(available_mask)

    return DepthMapConditionOutput(
        depth_map=torch.cat(depth_maps, dim=0),
        valid_mask=torch.cat(valid_masks, dim=0),
        calibration_cond_mask=torch.cat(available_masks, dim=0),
        source_names=source_names,
    )


class DepthMapConditionProjector(nn.Module):
    def __init__(
        self,
        hidden_dim: int = 32,
        output_dim: int = 32,
    ):
        super().__init__()
        num_groups = _resolve_group_norm_groups(output_dim)
        self.projector = nn.Sequential(
            nn.Conv2d(2, hidden_dim, kernel_size=3, padding=1),
            nn.GroupNorm(_resolve_group_norm_groups(hidden_dim), hidden_dim),
            nn.SiLU(),
            nn.Conv2d(hidden_dim, output_dim, kernel_size=3, padding=1),
            nn.GroupNorm(num_groups, output_dim),
            nn.SiLU(),
            nn.Conv2d(output_dim, output_dim, kernel_size=3, padding=1),
        )
        self.null_condition = nn.Parameter(torch.zeros(1, output_dim, 1, 1))

    def forward(
        self,
        depth_map: torch.Tensor,
        valid_mask: torch.Tensor,
        calibration_cond_mask: torch.Tensor,
        target_hw: tuple[int, int],
    ) -> torch.Tensor:
        if tuple(depth_map.shape[-2:]) != tuple(target_hw):
            depth_map = torch.nn.functional.interpolate(
                depth_map,
                size=target_hw,
                mode="bilinear",
                align_corners=False,
            )
        if tuple(valid_mask.shape[-2:]) != tuple(target_hw):
            valid_mask = torch.nn.functional.interpolate(
                valid_mask,
                size=target_hw,
                mode="nearest",
            )
        projected = self.projector(torch.cat([depth_map, valid_mask], dim=1))
        cond_mask = calibration_cond_mask[:, None, None, None].to(projected.dtype)
        return projected * cond_mask + self.null_condition * (1 - cond_mask)
