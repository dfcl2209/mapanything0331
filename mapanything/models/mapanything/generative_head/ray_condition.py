from dataclasses import dataclass
from typing import List

import torch

from mapanything.utils.geometry import get_rays_in_camera_frame


@dataclass
class RayConditionOutput:
    condition_map: torch.Tensor
    calibration_cond_mask: torch.Tensor
    source_names: List[str]


def _normalize_ray_directions(ray_directions: torch.Tensor) -> torch.Tensor:
    return ray_directions / ray_directions.norm(dim=-1, keepdim=True).clamp(min=1e-8)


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


def build_ray_condition_batch(
    views: List[dict],
    dtype: torch.dtype,
    device: torch.device,
    prefer_input_ray_directions: bool = True,
    build_ray_from_intrinsics_if_missing: bool = True,
    null_condition_strategy: str = "zeros",
) -> RayConditionOutput:
    condition_maps = []
    available_masks = []
    source_names = []

    for view in views:
        batch_size, _, height, width = view["img"].shape
        ray_directions = _get_ray_dirs_from_view(view)
        intrinsics = _get_intrinsics_from_view(view)
        sampled_mask = _get_sampled_calibration_mask(view)
        if sampled_mask is not None:
            sampled_mask = sampled_mask.to(device=device).bool()

        if prefer_input_ray_directions and ray_directions is not None:
            source_names.append(
                "sampled_ray_directions"
                if _has_sampled_calibration_metadata(view)
                else "ray_directions"
            )
            ray_condition = _normalize_ray_directions(ray_directions).permute(
                0, 3, 1, 2
            )
            available_mask = torch.ones(batch_size, dtype=torch.bool, device=device)
        else:
            if intrinsics is not None and build_ray_from_intrinsics_if_missing:
                source_names.append(
                    "sampled_intrinsics"
                    if _has_sampled_calibration_metadata(view)
                    else "intrinsics"
                )
                _, ray_directions = get_rays_in_camera_frame(
                    intrinsics=intrinsics,
                    height=height,
                    width=width,
                    normalize_to_unit_sphere=True,
                )
                ray_condition = ray_directions.permute(0, 3, 1, 2)
                available_mask = torch.ones(
                    batch_size, dtype=torch.bool, device=device
                )
            else:
                source_names.append("null")
                if null_condition_strategy != "zeros":
                    raise ValueError(
                        f"Unsupported null_condition_strategy: {null_condition_strategy}"
                    )
                ray_condition = torch.zeros(
                    batch_size, 3, height, width, dtype=dtype, device=device
                )
                available_mask = torch.zeros(
                    batch_size, dtype=torch.bool, device=device
                )

        if sampled_mask is not None:
            available_mask = available_mask & sampled_mask
            ray_condition = ray_condition * available_mask[:, None, None, None].to(
                dtype=dtype
            )

        condition_maps.append(ray_condition.to(device=device, dtype=dtype))
        available_masks.append(available_mask)

    return RayConditionOutput(
        condition_map=torch.cat(condition_maps, dim=0),
        calibration_cond_mask=torch.cat(available_masks, dim=0),
        source_names=source_names,
    )
