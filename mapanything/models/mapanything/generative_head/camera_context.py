import math
from dataclasses import dataclass
from typing import List

import torch
import torch.nn as nn
import torch.nn.functional as F

from mapanything.utils.geometry import recover_pinhole_intrinsics_from_ray_directions


@dataclass
class CameraContextOutput:
    context_vector: torch.Tensor
    calibration_cond_mask: torch.Tensor
    source_names: List[str]


def _get_intrinsics_from_view(view: dict) -> torch.Tensor | None:
    if "camera_intrinsics" in view:
        return view["camera_intrinsics"]
    if "intrinsics" in view:
        return view["intrinsics"]
    return None


def _get_ray_dirs_from_view(view: dict) -> torch.Tensor | None:
    if "ray_directions_cam" in view:
        return view["ray_directions_cam"]
    if "ray_directions" in view:
        return view["ray_directions"]
    return None


def _build_context_from_intrinsics(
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


def build_camera_context_batch(
    views: List[dict],
    dtype: torch.dtype,
    device: torch.device,
) -> CameraContextOutput:
    context_vectors = []
    available_masks = []
    source_names = []

    for view in views:
        batch_size, _, height, width = view["img"].shape
        intrinsics = _get_intrinsics_from_view(view)
        if intrinsics is not None:
            source_names.append("intrinsics")
            intrinsics = intrinsics.to(device=device, dtype=dtype)
            context_vector = _build_context_from_intrinsics(
                intrinsics=intrinsics,
                height=height,
                width=width,
            )
            available_mask = torch.ones(batch_size, dtype=torch.bool, device=device)
        else:
            ray_directions = _get_ray_dirs_from_view(view)
            if ray_directions is not None:
                source_names.append("ray_directions")
                recovered_intrinsics = recover_pinhole_intrinsics_from_ray_directions(
                    ray_directions.to(device=device, dtype=dtype)
                )
                context_vector = _build_context_from_intrinsics(
                    intrinsics=recovered_intrinsics,
                    height=height,
                    width=width,
                )
                available_mask = torch.ones(
                    batch_size,
                    dtype=torch.bool,
                    device=device,
                )
            else:
                source_names.append("null")
                context_vector = torch.zeros(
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

        context_vectors.append(context_vector)
        available_masks.append(available_mask)

    return CameraContextOutput(
        context_vector=torch.cat(context_vectors, dim=0),
        calibration_cond_mask=torch.cat(available_masks, dim=0),
        source_names=source_names,
    )


class CameraContextEncoder(nn.Module):
    def __init__(self, input_dim: int = 7, hidden_dim: int = 32):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.null_context = nn.Parameter(torch.zeros(1, hidden_dim))

    def forward(
        self,
        context_vector: torch.Tensor,
        calibration_cond_mask: torch.Tensor,
    ) -> torch.Tensor:
        encoded = self.mlp(context_vector)
        mask = calibration_cond_mask[:, None].to(encoded.dtype)
        return encoded * mask + self.null_context * (1 - mask)


class DepthLateConditionProjector(nn.Module):
    def __init__(
        self,
        camera_context_dim: int,
        condition_dim: int,
        use_predicted_ray_dirs: bool = True,
    ):
        super().__init__()
        self.use_predicted_ray_dirs = use_predicted_ray_dirs
        if self.use_predicted_ray_dirs:
            self.ray_projector = nn.Sequential(
                nn.Conv2d(3, condition_dim, kernel_size=3, padding=1),
                nn.GroupNorm(8, condition_dim),
                nn.SiLU(),
                nn.Conv2d(condition_dim, condition_dim, kernel_size=3, padding=1),
            )
        else:
            self.ray_projector = None
        self.camera_projector = nn.Sequential(
            nn.Linear(camera_context_dim, condition_dim),
            nn.SiLU(),
            nn.Linear(condition_dim, condition_dim),
        )
        fusion_input_dim = condition_dim * (2 if self.use_predicted_ray_dirs else 1) + 1
        self.fuser = nn.Sequential(
            nn.Conv2d(fusion_input_dim, condition_dim, kernel_size=1),
            nn.GroupNorm(8, condition_dim),
            nn.SiLU(),
            nn.Conv2d(condition_dim, condition_dim, kernel_size=3, padding=1),
        )

    def forward(
        self,
        camera_context_features: torch.Tensor,
        camera_context_mask: torch.Tensor,
        target_hw: tuple[int, int],
        predicted_ray_dirs: torch.Tensor | None = None,
        stopgrad_predicted_ray_dirs: bool = True,
    ) -> torch.Tensor:
        condition_inputs = []

        if self.use_predicted_ray_dirs:
            if predicted_ray_dirs is None:
                raise ValueError(
                    "predicted_ray_dirs must be provided when use_predicted_ray_dirs=True"
                )
            ray_dirs = (
                predicted_ray_dirs.detach()
                if stopgrad_predicted_ray_dirs
                else predicted_ray_dirs
            )
            if tuple(ray_dirs.shape[-2:]) != tuple(target_hw):
                ray_dirs = F.interpolate(
                    ray_dirs,
                    size=target_hw,
                    mode="bilinear",
                    align_corners=False,
                )
                ray_dirs = ray_dirs / ray_dirs.norm(dim=1, keepdim=True).clamp(min=1e-8)
            condition_inputs.append(self.ray_projector(ray_dirs))

        camera_context_map = self.camera_projector(camera_context_features)[
            :, :, None, None
        ]
        camera_context_map = camera_context_map.expand(-1, -1, target_hw[0], target_hw[1])
        condition_inputs.append(camera_context_map)

        camera_mask_map = camera_context_mask[:, None, None, None].to(
            camera_context_map.dtype
        )
        camera_mask_map = camera_mask_map.expand(-1, 1, target_hw[0], target_hw[1])
        condition_inputs.append(camera_mask_map)

        return self.fuser(torch.cat(condition_inputs, dim=1))
