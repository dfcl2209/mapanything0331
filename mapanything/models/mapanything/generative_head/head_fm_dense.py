from dataclasses import dataclass
from typing import Any
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from mapanything.models.mapanything.generative_head.cfg_utils import (
    ConditionDropConfig,
    resolve_condition_mask,
)
from mapanything.models.mapanything.generative_head.cond_projector import (
    GeometryConditionProjector,
)
from mapanything.models.mapanything.generative_head.cond_utils import resize_condition_map
from mapanything.models.mapanything.generative_head.dense_fuser import (
    DenseConditionFuser,
)
from mapanything.models.mapanything.generative_head.dit_blocks import (
    FlowMatchingResidualBlock,
    SinusoidalTimeEmbedding,
)
from mapanything.models.mapanything.generative_head.ray_condition import (
    build_ray_condition_batch,
)
from mapanything.models.mapanything.generative_head.scheduler_fm import (
    FlowMatchingEulerScheduler,
)


@dataclass
class GenerativeDenseHeadOutput:
    decoded_channels: torch.Tensor
    flow_matching_loss: Optional[torch.Tensor] = None
    calibration_cond_ratio: Optional[torch.Tensor] = None


class _DenseHeadTensorOutput:
    def __init__(self, decoded_channels: torch.Tensor):
        self.decoded_channels = decoded_channels


def _config_get(config: Any, key: str, default):
    if config is None:
        return default
    if isinstance(config, dict):
        return config.get(key, default)
    if hasattr(config, "get"):
        return config.get(key, default)
    return getattr(config, key, default)


def _config_to_dict(config: Any) -> dict:
    if config is None:
        return {}
    if isinstance(config, dict):
        return dict(config)
    if hasattr(config, "items"):
        return dict(config.items())
    return {}


class IntrinsicAwareFlowMatchingDenseHead(nn.Module):
    def __init__(
        self,
        feature_head: nn.Module,
        input_feature_dim: int,
        geometry_output_dim: int = 4,
        auxiliary_output_dim: int = 2,
        hidden_dim: int = 256,
        condition_input_dim: int = 3,
        condition_projector_dim: int = 128,
        num_flow_blocks: int = 4,
        time_embed_dim: int = 256,
        num_inference_steps: int = 4,
        scheduler_config: Optional[dict] = None,
        min_depth_value: float = 1e-8,
        use_random_latent_init: bool = True,
        condition_config: Optional[dict] = None,
    ):
        super().__init__()
        self.feature_head = feature_head
        self.geometry_output_dim = geometry_output_dim
        self.auxiliary_output_dim = auxiliary_output_dim
        self.min_depth_value = min_depth_value
        self.use_random_latent_init = use_random_latent_init
        cfg_config = _config_to_dict(_config_get(condition_config, "cfg", condition_config))
        self.condition_config = ConditionDropConfig(**cfg_config)
        self.prefer_input_ray_directions = _config_get(
            condition_config,
            "prefer_input_ray_directions",
            True,
        )
        self.build_ray_from_intrinsics_if_missing = _config_get(
            condition_config,
            "build_ray_from_intrinsics_if_missing",
            True,
        )
        self.null_condition_strategy = _config_get(
            condition_config,
            "null_condition_strategy",
            "zeros",
        )

        self.condition_projector = GeometryConditionProjector(
            input_dim=condition_input_dim,
            hidden_dim=condition_projector_dim,
        )
        self.dense_fuser = DenseConditionFuser(
            feature_dim=input_feature_dim,
            condition_dim=condition_projector_dim,
        )
        self.noisy_geometry_proj = nn.Conv2d(
            geometry_output_dim,
            hidden_dim,
            kernel_size=3,
            padding=1,
        )
        self.feature_proj = nn.Conv2d(input_feature_dim, hidden_dim, kernel_size=1)
        self.time_embedding = SinusoidalTimeEmbedding(time_embed_dim)
        self.flow_blocks = nn.ModuleList(
            [
                FlowMatchingResidualBlock(hidden_dim=hidden_dim, time_dim=time_embed_dim)
                for _ in range(num_flow_blocks)
            ]
        )
        self.vector_field_head = nn.Sequential(
            nn.GroupNorm(8, hidden_dim),
            nn.SiLU(),
            nn.Conv2d(hidden_dim, geometry_output_dim, kernel_size=3, padding=1),
        )
        self.confidence_mask_head = nn.Sequential(
            nn.Conv2d(input_feature_dim, hidden_dim, kernel_size=3, padding=1),
            nn.GroupNorm(8, hidden_dim),
            nn.SiLU(),
            nn.Conv2d(hidden_dim, auxiliary_output_dim, kernel_size=3, padding=1),
        )
        scheduler_kwargs = _config_to_dict(scheduler_config)
        scheduler_kwargs.setdefault("num_inference_steps", num_inference_steps)
        self.scheduler = FlowMatchingEulerScheduler(**scheduler_kwargs)

    def _extract_feature_map(self, feature_head_output) -> torch.Tensor:
        if torch.is_tensor(feature_head_output):
            return feature_head_output
        if hasattr(feature_head_output, "decoded_channels"):
            return feature_head_output.decoded_channels
        if hasattr(feature_head_output, "value"):
            return feature_head_output.value
        raise ValueError("Unsupported DPT feature head output type.")

    def _build_gt_geometry_target(
        self,
        views,
        target_hw: tuple[int, int],
        device: torch.device,
        dtype: torch.dtype,
    ) -> tuple[Optional[torch.Tensor], Optional[torch.Tensor]]:
        target_tensors = []
        channel_masks = []
        for view in views:
            if "ray_directions_cam" not in view or "depth_along_ray" not in view:
                return None, None

            ray_dirs = view["ray_directions_cam"].permute(0, 3, 1, 2).to(
                device=device,
                dtype=dtype,
            )
            ray_dirs = ray_dirs / ray_dirs.norm(dim=1, keepdim=True).clamp(min=1e-8)
            depth = view["depth_along_ray"].permute(0, 3, 1, 2).to(
                device=device,
                dtype=dtype,
            )
            depth_raw = torch.log(depth.clamp(min=self.min_depth_value))
            target = torch.cat([ray_dirs, depth_raw], dim=1)

            if "valid_mask" in view:
                valid_mask = view["valid_mask"][:, None].to(device=device)
            else:
                valid_mask = torch.ones_like(depth, dtype=torch.bool, device=device)

            ray_mask = torch.ones_like(ray_dirs, dtype=dtype, device=device)
            depth_mask = valid_mask.to(dtype)
            channel_mask = torch.cat([ray_mask, depth_mask], dim=1)

            target = resize_condition_map(target, target_hw)
            channel_mask = F.interpolate(
                channel_mask,
                size=target_hw,
                mode="nearest",
            )
            target[:, :3] = target[:, :3] / target[:, :3].norm(
                dim=1, keepdim=True
            ).clamp(min=1e-8)

            target_tensors.append(target)
            channel_masks.append(channel_mask)

        return torch.cat(target_tensors, dim=0), torch.cat(channel_masks, dim=0)

    def _predict_vector_field(
        self,
        fused_features: torch.Tensor,
        noisy_geometry: torch.Tensor,
        timesteps: torch.Tensor,
    ) -> torch.Tensor:
        hidden = self.feature_proj(fused_features) + self.noisy_geometry_proj(
            noisy_geometry
        )
        time_embedding = self.time_embedding(timesteps)
        for block in self.flow_blocks:
            hidden = block(hidden, time_embedding)
        return self.vector_field_head(hidden)

    def _sample_geometry(
        self,
        fused_features: torch.Tensor,
    ) -> torch.Tensor:
        batch_size = fused_features.shape[0]
        device = fused_features.device
        dtype = fused_features.dtype
        latent_shape = (
            batch_size,
            self.geometry_output_dim,
            fused_features.shape[-2],
            fused_features.shape[-1],
        )
        if self.use_random_latent_init:
            sample = torch.randn(latent_shape, device=device, dtype=dtype)
        else:
            sample = torch.zeros(latent_shape, device=device, dtype=dtype)

        timesteps = self.scheduler.get_timesteps(device=device, dtype=dtype)
        for step_idx in range(self.scheduler.num_inference_steps):
            t_start = timesteps[step_idx]
            t_end = timesteps[step_idx + 1]
            t_batch = torch.full(
                (batch_size,),
                float(t_start),
                device=device,
                dtype=dtype,
            )
            vector_field = self._predict_vector_field(fused_features, sample, t_batch)
            sample = self.scheduler.step(
                sample=sample,
                vector_field=vector_field,
                delta_t=(t_end - t_start),
            )

        sample[:, :3] = sample[:, :3] / sample[:, :3].norm(
            dim=1, keepdim=True
        ).clamp(min=1e-8)
        return sample

    def _compute_flow_matching_loss(
        self,
        fused_features: torch.Tensor,
        views,
    ) -> Optional[torch.Tensor]:
        target_hw = fused_features.shape[-2:]
        target_geometry, channel_mask = self._build_gt_geometry_target(
            views=views,
            target_hw=target_hw,
            device=fused_features.device,
            dtype=fused_features.dtype,
        )
        if target_geometry is None:
            return None

        noise = torch.randn_like(target_geometry)
        timesteps = torch.rand(
            target_geometry.shape[0],
            device=target_geometry.device,
            dtype=target_geometry.dtype,
        )
        xt = (
            (1.0 - timesteps[:, None, None, None]) * noise
            + timesteps[:, None, None, None] * target_geometry
        )
        target_vector_field = target_geometry - noise
        pred_vector_field = self._predict_vector_field(fused_features, xt, timesteps)

        squared_error = (pred_vector_field - target_vector_field).square()
        weighted_error = squared_error * channel_mask
        denom = channel_mask.sum().clamp(min=1.0)
        return weighted_error.sum() / denom

    def forward(self, prediction_head_input, views=None) -> GenerativeDenseHeadOutput:
        feature_head_output = self.feature_head(prediction_head_input)
        dense_features = self._extract_feature_map(feature_head_output)

        condition_output = build_ray_condition_batch(
            views=views,
            dtype=dense_features.dtype,
            device=dense_features.device,
            prefer_input_ray_directions=self.prefer_input_ray_directions,
            build_ray_from_intrinsics_if_missing=self.build_ray_from_intrinsics_if_missing,
            null_condition_strategy=self.null_condition_strategy,
        )
        calibration_cond_mask = resolve_condition_mask(
            condition_available=condition_output.calibration_cond_mask,
            cfg_config=self.condition_config,
            training=self.training,
        )
        condition_features = self.condition_projector(
            condition_map=condition_output.condition_map,
            calibration_cond_mask=calibration_cond_mask,
            target_hw=dense_features.shape[-2:],
        )
        fused_features = self.dense_fuser(
            dense_features=dense_features,
            condition_features=condition_features,
            calibration_cond_mask=calibration_cond_mask,
        )

        generated_geometry = self._sample_geometry(fused_features)
        auxiliary_channels = self.confidence_mask_head(fused_features)
        dense_raw_output = torch.cat([generated_geometry, auxiliary_channels], dim=1)

        fm_loss = None
        if views is not None and self.training:
            fm_loss = self._compute_flow_matching_loss(fused_features, views)

        return GenerativeDenseHeadOutput(
            decoded_channels=dense_raw_output,
            flow_matching_loss=fm_loss,
            calibration_cond_ratio=calibration_cond_mask.float().mean(),
        )
