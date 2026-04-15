from dataclasses import dataclass
from typing import List, Optional, Tuple

import torch
import torch.nn.functional as F

from mapanything.utils.geometry import (
    get_rays_in_camera_frame,
    quaternion_to_rotation_matrix,
    transform_rays,
)


@dataclass
class PluckerConditionOutput:
    condition_map: torch.Tensor
    calibration_cond_mask: torch.Tensor
    source_names: List[str]
    patch_condition_map: Optional[torch.Tensor] = None
    patch_tokens: Optional[torch.Tensor] = None


def _normalize_directions(ray_directions: torch.Tensor) -> torch.Tensor:
    return ray_directions / ray_directions.norm(dim=-1, keepdim=True).clamp(min=1e-8)


def _normalize_moments(ray_moments: torch.Tensor) -> torch.Tensor:
    return ray_moments / ray_moments.norm(dim=-1, keepdim=True).clamp(min=1e-8)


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


def _get_sampled_calibration_mask(view: dict) -> torch.Tensor | None:
    if "sampled_calibration_input_mask" in view:
        return view["sampled_calibration_input_mask"]
    if "sampled_ray_input_mask" in view:
        return view["sampled_ray_input_mask"]
    return None


def _get_sampled_pose_mask(view: dict) -> torch.Tensor | None:
    if "sampled_pose_input_mask" in view:
        return view["sampled_pose_input_mask"]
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


def _pose_quats_trans_to_matrix(
    pose_quats: torch.Tensor,
    pose_trans: torch.Tensor,
    dtype: torch.dtype,
    device: torch.device,
) -> torch.Tensor:
    pose_quats = pose_quats.to(device=device, dtype=dtype)
    pose_trans = pose_trans.to(device=device, dtype=dtype)
    rotation = quaternion_to_rotation_matrix(pose_quats)
    camera_pose = torch.eye(4, device=device, dtype=dtype).unsqueeze(0).repeat(
        pose_quats.shape[0], 1, 1
    )
    camera_pose[:, :3, :3] = rotation
    camera_pose[:, :3, 3] = pose_trans
    return camera_pose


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


def build_world_space_plucker_map_from_camera_rays(
    ray_directions_cam: torch.Tensor,
    camera_pose: torch.Tensor,
    dtype: Optional[torch.dtype] = None,
    device: Optional[torch.device] = None,
    moment_rescale: float = 1.0,
) -> torch.Tensor:
    squeeze_batch_dim = False
    if ray_directions_cam.dim() == 3:
        ray_directions_cam = ray_directions_cam.unsqueeze(0)
        camera_pose = camera_pose.unsqueeze(0)
        squeeze_batch_dim = True

    if device is None:
        device = ray_directions_cam.device
    if dtype is None:
        dtype = ray_directions_cam.dtype

    ray_directions_cam = _normalize_directions(
        ray_directions_cam.to(device=device, dtype=dtype)
    )
    camera_pose = camera_pose.to(device=device, dtype=dtype)
    ray_origins_cam = torch.zeros_like(ray_directions_cam)
    ray_origins_world, ray_directions_world = transform_rays(
        ray_origins=ray_origins_cam,
        ray_directions=ray_directions_cam,
        transformation=camera_pose,
    )
    ray_directions_world = _normalize_directions(ray_directions_world)
    ray_moments_world = torch.cross(
        ray_origins_world,
        ray_directions_world,
        dim=-1,
    ) * moment_rescale
    ray_moments_world = _normalize_moments(ray_moments_world)
    plucker_map = torch.cat([ray_directions_world, ray_moments_world], dim=-1)

    if squeeze_batch_dim:
        plucker_map = plucker_map.squeeze(0)

    return plucker_map


def build_world_space_plucker_map_from_intrinsics_pose(
    intrinsics: torch.Tensor,
    camera_pose: torch.Tensor,
    image_hw: Tuple[int, int],
    dtype: Optional[torch.dtype] = None,
    device: Optional[torch.device] = None,
    moment_rescale: float = 1.0,
) -> torch.Tensor:
    if device is None:
        device = intrinsics.device
    if dtype is None:
        dtype = intrinsics.dtype

    ray_origins_cam, ray_directions_cam = get_rays_in_camera_frame(
        intrinsics=intrinsics.to(device=device, dtype=dtype),
        height=image_hw[0],
        width=image_hw[1],
        normalize_to_unit_sphere=True,
    )
    ray_origins_world, ray_directions_world = transform_rays(
        ray_origins=ray_origins_cam,
        ray_directions=ray_directions_cam,
        transformation=camera_pose.to(device=device, dtype=dtype),
    )
    ray_directions_world = _normalize_directions(ray_directions_world)
    ray_moments_world = torch.cross(
        ray_origins_world,
        ray_directions_world,
        dim=-1,
    ) * moment_rescale
    ray_moments_world = _normalize_moments(ray_moments_world)
    return torch.cat([ray_directions_world, ray_moments_world], dim=-1)


def plucker_to_tokens(
    condition_map: torch.Tensor,
    patch_hw: Optional[Tuple[int, int]] = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    if patch_hw is None:
        patch_map = condition_map
    else:
        patch_map = F.adaptive_avg_pool2d(condition_map, patch_hw)
    patch_tokens = patch_map.flatten(2).transpose(1, 2).contiguous()
    return patch_map, patch_tokens


def build_world_space_plucker_condition_map(
    views: List[dict],
    dtype: torch.dtype,
    device: torch.device,
    prefer_input_ray_directions: bool = True,
    build_ray_from_intrinsics_if_missing: bool = True,
    moment_rescale: float = 1.0,
    null_condition_strategy: str = "zeros",
    patch_hw: Optional[Tuple[int, int]] = None,
) -> PluckerConditionOutput:
    condition_maps = []
    available_masks = []
    source_names = []

    patch_condition_maps = []
    patch_condition_tokens = []

    for view in views:
        batch_size, _, height, width = view["img"].shape
        intrinsics = _get_intrinsics_from_view(view)
        ray_directions_cam = _get_ray_dirs_from_view(view)
        sampled_calibration_mask = _get_sampled_calibration_mask(view)
        sampled_pose_mask = _get_sampled_pose_mask(view)
        if sampled_calibration_mask is not None:
            sampled_calibration_mask = sampled_calibration_mask.to(device=device).bool()
        if sampled_pose_mask is not None:
            sampled_pose_mask = sampled_pose_mask.to(device=device).bool()
        camera_pose = _get_camera_pose_from_view(
            view=view,
            dtype=dtype,
            device=device,
        )

        plucker_condition = None
        source_name = "null"

        if camera_pose is not None and ray_directions_cam is not None and prefer_input_ray_directions:
            source_name = "ray_directions+pose"
            plucker_condition = build_world_space_plucker_map_from_camera_rays(
                ray_directions_cam=ray_directions_cam,
                camera_pose=camera_pose,
                dtype=dtype,
                device=device,
                moment_rescale=moment_rescale,
            )
        elif (
            camera_pose is not None
            and intrinsics is not None
            and build_ray_from_intrinsics_if_missing
        ):
            source_name = "intrinsics+pose"
            plucker_condition = build_world_space_plucker_map_from_intrinsics_pose(
                intrinsics=intrinsics.to(device=device, dtype=dtype),
                camera_pose=camera_pose,
                image_hw=(height, width),
                dtype=dtype,
                device=device,
                moment_rescale=moment_rescale,
            )

        if plucker_condition is not None:
            available_mask = torch.ones(batch_size, dtype=torch.bool, device=device)
            condition_map = plucker_condition.permute(0, 3, 1, 2).to(
                device=device,
                dtype=dtype,
            )
        else:
            if null_condition_strategy != "zeros":
                raise ValueError(
                    f"Unsupported null_condition_strategy: {null_condition_strategy}"
                )
            available_mask = torch.zeros(batch_size, dtype=torch.bool, device=device)
            condition_map = torch.zeros(
                batch_size,
                6,
                height,
                width,
                dtype=dtype,
                device=device,
            )

        if sampled_calibration_mask is not None:
            available_mask = available_mask & sampled_calibration_mask
        if sampled_pose_mask is not None:
            available_mask = available_mask & sampled_pose_mask
        condition_map = condition_map * available_mask[:, None, None, None].to(dtype)

        patch_map, patch_tokens = plucker_to_tokens(
            condition_map=condition_map,
            patch_hw=patch_hw,
        )

        condition_maps.append(condition_map)
        available_masks.append(available_mask)
        source_names.append(source_name)
        patch_condition_maps.append(patch_map)
        patch_condition_tokens.append(patch_tokens)

    return PluckerConditionOutput(
        condition_map=torch.cat(condition_maps, dim=0),
        calibration_cond_mask=torch.cat(available_masks, dim=0),
        source_names=source_names,
        patch_condition_map=torch.cat(patch_condition_maps, dim=0),
        patch_tokens=torch.cat(patch_condition_tokens, dim=0),
    )
