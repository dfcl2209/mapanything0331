from dataclasses import dataclass
from typing import Any
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint as torch_checkpoint

from mapanything.models.mapanything.generative_head.cfg_utils import (
    ConditionDropConfig,
    resolve_condition_mask,
)
from mapanything.models.mapanything.generative_head.camera_context import (
    CameraContextEncoder,
    DepthLateConditionProjector,
    build_camera_context_batch,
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
from mapanything.models.mapanything.generative_head.training_timestep import (
    build_training_timestep_sampler,
)


@dataclass
class GenerativeDenseHeadOutput:
    decoded_channels: torch.Tensor
    flow_matching_loss: Optional[torch.Tensor] = None
    calibration_cond_ratio: Optional[torch.Tensor] = None
    ray_flow_matching_loss: Optional[torch.Tensor] = None
    depth_flow_matching_loss: Optional[torch.Tensor] = None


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
        train_latent_init_mode: Optional[str] = None,
        eval_latent_init_mode: Optional[str] = None,
        fixed_latent_seed: int = 3407,
        condition_config: Optional[dict] = None,
        gradient_checkpointing: bool = False,
        per_block_condition_injection: bool = False,
        renormalize_input_condition_map: bool = False,
        normalize_condition_features_for_modulation: bool = False,
    ):
        super().__init__()
        self.feature_head = feature_head
        self.geometry_output_dim = geometry_output_dim
        self.auxiliary_output_dim = auxiliary_output_dim
        self.min_depth_value = min_depth_value
        self.gradient_checkpointing = gradient_checkpointing
        self.per_block_condition_injection = per_block_condition_injection
        self.normalize_condition_features_for_modulation = (
            normalize_condition_features_for_modulation
        )
        default_latent_mode = "random" if use_random_latent_init else "zero"
        self.train_latent_init_mode = self._validate_latent_init_mode(
            train_latent_init_mode or default_latent_mode
        )
        self.eval_latent_init_mode = self._validate_latent_init_mode(
            eval_latent_init_mode or self.train_latent_init_mode
        )
        self.fixed_latent_seed = fixed_latent_seed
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
            renormalize_input_condition_map=renormalize_input_condition_map,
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
                FlowMatchingResidualBlock(
                    hidden_dim=hidden_dim,
                    time_dim=time_embed_dim,
                    condition_dim=(
                        condition_projector_dim
                        if per_block_condition_injection
                        else None
                    ),
                    normalize_condition_features=(
                        normalize_condition_features_for_modulation
                    ),
                )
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
        scheduler_kwargs["num_inference_steps"] = num_inference_steps
        self.scheduler = FlowMatchingEulerScheduler(**scheduler_kwargs)

    @staticmethod
    def _validate_latent_init_mode(mode: str) -> str:
        valid_modes = {"random", "zero", "fixed_random"}
        if mode not in valid_modes:
            raise ValueError(
                f"Unsupported latent init mode '{mode}'. Expected one of {sorted(valid_modes)}."
            )
        return mode

    def _extract_feature_map(self, feature_head_output) -> torch.Tensor:
        def _find_tensor(candidate) -> torch.Tensor | None:
            if candidate is None:
                return None
            if torch.is_tensor(candidate):
                return candidate
            if isinstance(candidate, (list, tuple)):
                # Prefer the last 4D tensor if multiple feature maps are returned.
                for item in reversed(candidate):
                    tensor = _find_tensor(item)
                    if tensor is not None and tensor.ndim == 4:
                        return tensor
                for item in reversed(candidate):
                    tensor = _find_tensor(item)
                    if tensor is not None:
                        return tensor
                return None
            if isinstance(candidate, dict):
                for key in [
                    "decoded_channels",
                    "decoded_features",
                    "feature_map",
                    "features",
                    "value",
                    "out",
                    "x",
                ]:
                    if key in candidate:
                        tensor = _find_tensor(candidate[key])
                        if tensor is not None:
                            return tensor
                for value in candidate.values():
                    tensor = _find_tensor(value)
                    if tensor is not None:
                        return tensor
                return None

            for attr in [
                "decoded_channels",
                "decoded_features",
                "feature_map",
                "features",
                "value",
                "out",
                "x",
            ]:
                if hasattr(candidate, attr):
                    tensor = _find_tensor(getattr(candidate, attr))
                    if tensor is not None:
                        return tensor

            if hasattr(candidate, "__dict__"):
                for value in candidate.__dict__.values():
                    tensor = _find_tensor(value)
                    if tensor is not None:
                        return tensor

            return None

        feature_map = _find_tensor(feature_head_output)
        if feature_map is None:
            raise ValueError(
                f"Unsupported DPT feature head output type: {type(feature_head_output)}"
            )
        return feature_map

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
            normalized_target_rays = target[:, :3] / target[:, :3].norm(
                dim=1, keepdim=True
            ).clamp(min=1e-8)
            target = torch.cat([normalized_target_rays, target[:, 3:]], dim=1)

            target_tensors.append(target)
            channel_masks.append(channel_mask)

        return torch.cat(target_tensors, dim=0), torch.cat(channel_masks, dim=0)

    def _predict_vector_field(
        self,
        fused_features: torch.Tensor,
        noisy_geometry: torch.Tensor,
        timesteps: torch.Tensor,
        condition_features: Optional[torch.Tensor] = None,
        calibration_cond_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        hidden = self.feature_proj(fused_features) + self.noisy_geometry_proj(
            noisy_geometry
        )
        time_embedding = self.time_embedding(timesteps)
        use_block_conditioning = (
            self.per_block_condition_injection
            and condition_features is not None
            and calibration_cond_mask is not None
        )
        for block in self.flow_blocks:
            if self.training and self.gradient_checkpointing:
                if use_block_conditioning:
                    hidden = torch_checkpoint(
                        block,
                        hidden,
                        time_embedding,
                        condition_features,
                        calibration_cond_mask,
                        use_reentrant=False,
                    )
                else:
                    hidden = torch_checkpoint(
                        block,
                        hidden,
                        time_embedding,
                        use_reentrant=False,
                    )
            else:
                if use_block_conditioning:
                    hidden = block(
                        hidden,
                        time_embedding,
                        condition_features=condition_features,
                        calibration_cond_mask=calibration_cond_mask,
                    )
                else:
                    hidden = block(hidden, time_embedding)
        return self.vector_field_head(hidden)

    def _resolve_latent_init_mode(self) -> str:
        return self.train_latent_init_mode if self.training else self.eval_latent_init_mode

    def _build_initial_geometry_latent(
        self,
        latent_shape: tuple[int, int, int, int],
        device: torch.device,
        dtype: torch.dtype,
    ) -> torch.Tensor:
        init_mode = self._resolve_latent_init_mode()
        if init_mode == "zero":
            return torch.zeros(latent_shape, device=device, dtype=dtype)
        if init_mode == "random":
            return torch.randn(latent_shape, device=device, dtype=dtype)

        generator = torch.Generator(device="cpu")
        generator.manual_seed(self.fixed_latent_seed)
        sample = torch.randn(
            latent_shape,
            generator=generator,
            dtype=torch.float32,
        )
        return sample.to(device=device, dtype=dtype)

    def _sample_geometry(
        self,
        fused_features: torch.Tensor,
        condition_features: Optional[torch.Tensor] = None,
        calibration_cond_mask: Optional[torch.Tensor] = None,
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
        sample = self._build_initial_geometry_latent(
            latent_shape=latent_shape,
            device=device,
            dtype=dtype,
        )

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
            vector_field = self._predict_vector_field(
                fused_features,
                sample,
                t_batch,
                condition_features=condition_features,
                calibration_cond_mask=calibration_cond_mask,
            )
            sample = self.scheduler.step(
                sample=sample,
                vector_field=vector_field,
                delta_t=(t_end - t_start),
            )

        normalized_sample_rays = sample[:, :3] / sample[:, :3].norm(
            dim=1, keepdim=True
        ).clamp(min=1e-8)
        return torch.cat([normalized_sample_rays, sample[:, 3:]], dim=1)

    def _compute_flow_matching_loss(
        self,
        fused_features: torch.Tensor,
        views,
        condition_features: Optional[torch.Tensor] = None,
        calibration_cond_mask: Optional[torch.Tensor] = None,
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
        pred_vector_field = self._predict_vector_field(
            fused_features,
            xt,
            timesteps,
            condition_features=condition_features,
            calibration_cond_mask=calibration_cond_mask,
        )

        squared_error = (pred_vector_field - target_vector_field).square()
        weighted_error = squared_error * channel_mask
        denom = channel_mask.sum().clamp(min=1.0)
        return weighted_error.sum() / denom

    def forward(self, prediction_head_input, views=None) -> GenerativeDenseHeadOutput:
        feature_head_output = self.feature_head(prediction_head_input)
        dense_features = self._extract_feature_map(feature_head_output)
        target_output_shape = getattr(
            prediction_head_input,
            "target_output_shape",
            None,
        )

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

        generated_geometry = self._sample_geometry(
            fused_features,
            condition_features=condition_features,
            calibration_cond_mask=calibration_cond_mask,
        )
        auxiliary_channels = self.confidence_mask_head(fused_features)
        dense_raw_output = torch.cat([generated_geometry, auxiliary_channels], dim=1)
        if (
            target_output_shape is not None
            and tuple(dense_raw_output.shape[-2:]) != tuple(target_output_shape)
        ):
            dense_raw_output = F.interpolate(
                dense_raw_output,
                size=target_output_shape,
                mode="bilinear",
                align_corners=False,
            )

        fm_loss = None
        if views is not None and self.training:
            fm_loss = self._compute_flow_matching_loss(
                fused_features,
                views,
                condition_features=condition_features,
                calibration_cond_mask=calibration_cond_mask,
            )

        return GenerativeDenseHeadOutput(
            decoded_channels=dense_raw_output,
            flow_matching_loss=fm_loss,
            calibration_cond_ratio=calibration_cond_mask.float().mean(),
        )


class FlowMatchingLatentBranch(nn.Module):
    def __init__(
        self,
        input_feature_dim: int,
        output_dim: int,
        hidden_dim: int = 128,
        num_flow_blocks: int = 2,
        time_embed_dim: int = 128,
        num_inference_steps: int = 1,
        scheduler_config: Optional[dict] = None,
        gradient_checkpointing: bool = False,
        condition_dim: int | None = None,
        condition_dim_by_block: Optional[dict[int, int]] = None,
        condition_injection_block_ids: Optional[list[int]] = None,
        normalize_condition_features: bool = False,
        use_random_latent_init: bool = True,
        train_latent_init_mode: Optional[str] = None,
        eval_latent_init_mode: Optional[str] = None,
        fixed_latent_seed: int = 3407,
        training_timestep_sampler_config: Optional[dict] = None,
    ):
        super().__init__()
        self.output_dim = output_dim
        self.gradient_checkpointing = gradient_checkpointing
        self.condition_dim_by_block = {
            int(block_idx): int(block_dim)
            for block_idx, block_dim in (condition_dim_by_block or {}).items()
        }
        self.condition_injection_block_ids = set(
            self.condition_dim_by_block.keys()
            if condition_injection_block_ids is None and len(self.condition_dim_by_block) > 0
            else (
                range(num_flow_blocks)
                if condition_injection_block_ids is None and condition_dim is not None
                else (condition_injection_block_ids or [])
            )
        )
        self.condition_injection_block_ids.update(self.condition_dim_by_block.keys())
        default_latent_mode = "random" if use_random_latent_init else "zero"
        self.train_latent_init_mode = IntrinsicAwareFlowMatchingDenseHead._validate_latent_init_mode(
            train_latent_init_mode or default_latent_mode
        )
        self.eval_latent_init_mode = IntrinsicAwareFlowMatchingDenseHead._validate_latent_init_mode(
            eval_latent_init_mode or self.train_latent_init_mode
        )
        self.fixed_latent_seed = fixed_latent_seed

        self.noisy_latent_proj = nn.Conv2d(
            output_dim,
            hidden_dim,
            kernel_size=3,
            padding=1,
        )
        self.feature_proj = nn.Conv2d(input_feature_dim, hidden_dim, kernel_size=1)
        self.time_embedding = SinusoidalTimeEmbedding(time_embed_dim)
        self.flow_blocks = nn.ModuleList(
            [
                FlowMatchingResidualBlock(
                    hidden_dim=hidden_dim,
                    time_dim=time_embed_dim,
                    condition_dim=(
                        self.condition_dim_by_block.get(block_idx, condition_dim)
                        if block_idx in self.condition_injection_block_ids
                        else None
                    ),
                    normalize_condition_features=normalize_condition_features,
                )
                for block_idx in range(num_flow_blocks)
            ]
        )
        self.vector_field_head = nn.Sequential(
            nn.GroupNorm(8, hidden_dim),
            nn.SiLU(),
            nn.Conv2d(hidden_dim, output_dim, kernel_size=3, padding=1),
        )
        scheduler_kwargs = _config_to_dict(scheduler_config)
        scheduler_kwargs["num_inference_steps"] = num_inference_steps
        self.scheduler = FlowMatchingEulerScheduler(**scheduler_kwargs)
        self.training_timestep_sampler = build_training_timestep_sampler(
            training_timestep_sampler_config
        )

    def _resolve_latent_init_mode(self) -> str:
        return self.train_latent_init_mode if self.training else self.eval_latent_init_mode

    def _build_initial_latent(
        self,
        latent_shape: tuple[int, int, int, int],
        device: torch.device,
        dtype: torch.dtype,
    ) -> torch.Tensor:
        init_mode = self._resolve_latent_init_mode()
        if init_mode == "zero":
            return torch.zeros(latent_shape, device=device, dtype=dtype)
        if init_mode == "random":
            return torch.randn(latent_shape, device=device, dtype=dtype)

        generator = torch.Generator(device="cpu")
        generator.manual_seed(self.fixed_latent_seed)
        sample = torch.randn(
            latent_shape,
            generator=generator,
            dtype=torch.float32,
        )
        return sample.to(device=device, dtype=dtype)

    def _predict_vector_field(
        self,
        features: torch.Tensor,
        noisy_latent: torch.Tensor,
        timesteps: torch.Tensor,
        condition_features: Optional[torch.Tensor] = None,
        condition_mask: Optional[torch.Tensor] = None,
        condition_features_by_block: Optional[dict[int, torch.Tensor]] = None,
        condition_masks_by_block: Optional[dict[int, torch.Tensor]] = None,
    ) -> torch.Tensor:
        hidden = self.feature_proj(features) + self.noisy_latent_proj(noisy_latent)
        time_embedding = self.time_embedding(timesteps)

        for block_idx, block in enumerate(self.flow_blocks):
            block_condition_features = None
            block_condition_mask = None
            if (
                condition_features_by_block is not None
                and block_idx in condition_features_by_block
            ):
                block_condition_features = condition_features_by_block[block_idx]
                if condition_masks_by_block is not None:
                    block_condition_mask = condition_masks_by_block.get(
                        block_idx, condition_mask
                    )
                else:
                    block_condition_mask = condition_mask
            elif (
                condition_features is not None
                and condition_mask is not None
                and block_idx in self.condition_injection_block_ids
            ):
                block_condition_features = condition_features
                block_condition_mask = condition_mask

            use_condition = (
                block_condition_features is not None
                and block_condition_mask is not None
            )
            if self.training and self.gradient_checkpointing:
                if use_condition:
                    hidden = torch_checkpoint(
                        block,
                        hidden,
                        time_embedding,
                        block_condition_features,
                        block_condition_mask,
                        use_reentrant=False,
                    )
                else:
                    hidden = torch_checkpoint(
                        block,
                        hidden,
                        time_embedding,
                        use_reentrant=False,
                    )
            else:
                if use_condition:
                    hidden = block(
                        hidden,
                        time_embedding,
                        condition_features=block_condition_features,
                        calibration_cond_mask=block_condition_mask,
                    )
                else:
                    hidden = block(hidden, time_embedding)

        return self.vector_field_head(hidden)

    def sample(
        self,
        features: torch.Tensor,
        condition_features: Optional[torch.Tensor] = None,
        condition_mask: Optional[torch.Tensor] = None,
        condition_features_by_block: Optional[dict[int, torch.Tensor]] = None,
        condition_masks_by_block: Optional[dict[int, torch.Tensor]] = None,
        output_normalizer=None,
    ) -> torch.Tensor:
        batch_size = features.shape[0]
        device = features.device
        dtype = features.dtype
        latent_shape = (
            batch_size,
            self.output_dim,
            features.shape[-2],
            features.shape[-1],
        )
        sample = self._build_initial_latent(
            latent_shape=latent_shape,
            device=device,
            dtype=dtype,
        )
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
            vector_field = self._predict_vector_field(
                features=features,
                noisy_latent=sample,
                timesteps=t_batch,
                condition_features=condition_features,
                condition_mask=condition_mask,
                condition_features_by_block=condition_features_by_block,
                condition_masks_by_block=condition_masks_by_block,
            )
            sample = self.scheduler.step(
                sample=sample,
                vector_field=vector_field,
                delta_t=(t_end - t_start),
            )
        return output_normalizer(sample) if output_normalizer is not None else sample

    def compute_flow_matching_loss(
        self,
        features: torch.Tensor,
        target: torch.Tensor,
        target_mask: Optional[torch.Tensor] = None,
        condition_features: Optional[torch.Tensor] = None,
        condition_mask: Optional[torch.Tensor] = None,
        condition_features_by_block: Optional[dict[int, torch.Tensor]] = None,
        condition_masks_by_block: Optional[dict[int, torch.Tensor]] = None,
    ) -> torch.Tensor:
        if target_mask is None:
            target_mask = torch.ones_like(target)
        noise = torch.randn_like(target)
        timesteps = self.training_timestep_sampler.sample(
            size=(target.shape[0],),
            device=target.device,
            dtype=target.dtype,
        )
        xt = (
            (1.0 - timesteps[:, None, None, None]) * noise
            + timesteps[:, None, None, None] * target
        )
        target_vector_field = target - noise
        pred_vector_field = self._predict_vector_field(
            features=features,
            noisy_latent=xt,
            timesteps=timesteps,
            condition_features=condition_features,
            condition_mask=condition_mask,
            condition_features_by_block=condition_features_by_block,
            condition_masks_by_block=condition_masks_by_block,
        )
        squared_error = (pred_vector_field - target_vector_field).square()
        weighted_error = squared_error * target_mask
        denom = target_mask.sum().clamp(min=1.0)
        return weighted_error.sum() / denom


class FactorizedIntrinsicAwareFlowMatchingDenseHead(nn.Module):
    def __init__(
        self,
        feature_head: nn.Module,
        ray_branch_config: Any,
        depth_branch_config: Any,
        auxiliary_output_dim: int = 2,
        condition_config: Optional[dict] = None,
        gradient_checkpointing: bool = False,
    ):
        super().__init__()
        self.feature_head = feature_head
        self.auxiliary_output_dim = auxiliary_output_dim
        self.gradient_checkpointing = gradient_checkpointing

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

        ray_input_feature_dim = _config_get(ray_branch_config, "input_feature_dim", None)
        ray_hidden_dim = _config_get(ray_branch_config, "hidden_dim", 128)
        ray_condition_input_dim = _config_get(
            ray_branch_config, "condition_input_dim", 3
        )
        ray_condition_projector_dim = _config_get(
            ray_branch_config, "condition_projector_dim", 64
        )
        ray_num_flow_blocks = _config_get(ray_branch_config, "num_flow_blocks", 2)
        ray_per_block_condition_injection = _config_get(
            ray_branch_config, "per_block_condition_injection", True
        )
        ray_scheduler_config = _config_get(ray_branch_config, "scheduler_config", None)
        self.ray_fm_loss_weight = _config_get(ray_branch_config, "fm_loss_weight", 1.0)

        self.ray_condition_projector = GeometryConditionProjector(
            input_dim=ray_condition_input_dim,
            hidden_dim=ray_condition_projector_dim,
            renormalize_input_condition_map=_config_get(
                ray_branch_config, "renormalize_input_condition_map", True
            ),
        )
        self.ray_dense_fuser = DenseConditionFuser(
            feature_dim=ray_input_feature_dim,
            condition_dim=ray_condition_projector_dim,
        )
        self.ray_branch = FlowMatchingLatentBranch(
            input_feature_dim=ray_input_feature_dim,
            output_dim=3,
            hidden_dim=ray_hidden_dim,
            num_flow_blocks=ray_num_flow_blocks,
            time_embed_dim=_config_get(ray_branch_config, "time_embed_dim", 128),
            num_inference_steps=_config_get(
                ray_branch_config, "num_inference_steps", 1
            ),
            scheduler_config=ray_scheduler_config,
            gradient_checkpointing=_config_get(
                ray_branch_config,
                "gradient_checkpointing",
                gradient_checkpointing,
            ),
            condition_dim=(
                ray_condition_projector_dim
                if ray_per_block_condition_injection
                else None
            ),
            condition_injection_block_ids=(
                list(range(ray_num_flow_blocks))
                if ray_per_block_condition_injection
                else []
            ),
            normalize_condition_features=_config_get(
                ray_branch_config,
                "normalize_condition_features_for_modulation",
                False,
            ),
            use_random_latent_init=_config_get(
                ray_branch_config, "use_random_latent_init", True
            ),
            train_latent_init_mode=_config_get(
                ray_branch_config, "train_latent_init_mode", None
            ),
            eval_latent_init_mode=_config_get(
                ray_branch_config, "eval_latent_init_mode", None
            ),
            fixed_latent_seed=_config_get(ray_branch_config, "fixed_latent_seed", 3407),
        )

        depth_input_feature_dim = _config_get(
            depth_branch_config, "input_feature_dim", None
        )
        depth_hidden_dim = _config_get(depth_branch_config, "hidden_dim", 128)
        depth_condition_dim = _config_get(
            depth_branch_config, "condition_projector_dim", depth_hidden_dim
        )
        self.min_depth_value = _config_get(
            depth_branch_config, "min_depth_value", 1e-8
        )
        self.depth_fm_loss_weight = _config_get(
            depth_branch_config, "fm_loss_weight", 1.0
        )
        self.use_predicted_ray_dirs = _config_get(
            depth_branch_config, "use_predicted_ray_dirs", True
        )
        self.stopgrad_predicted_ray_dirs = _config_get(
            depth_branch_config, "stopgrad_predicted_ray_dirs", True
        )
        self.inject_camera_context_at_input = _config_get(
            depth_branch_config, "inject_camera_context_at_input", False
        )
        self.inject_predicted_ray_at_input = _config_get(
            depth_branch_config, "inject_predicted_ray_at_input", False
        )
        self.depth_condition_injection_block_ids = list(
            _config_get(depth_branch_config, "condition_injection_block_ids", [])
        )
        camera_context_dim = _config_get(depth_branch_config, "camera_context_dim", 32)

        self.depth_camera_encoder = CameraContextEncoder(
            input_dim=7,
            hidden_dim=camera_context_dim,
        )
        self.depth_late_condition_projector = DepthLateConditionProjector(
            camera_context_dim=camera_context_dim,
            condition_dim=depth_condition_dim,
            use_predicted_ray_dirs=self.use_predicted_ray_dirs,
        )

        depth_input_extra_dim = 0
        if self.inject_camera_context_at_input:
            depth_input_extra_dim += camera_context_dim
        if self.inject_predicted_ray_at_input:
            depth_input_extra_dim += 3
        if depth_input_extra_dim > 0:
            self.depth_input_fuser = nn.Sequential(
                nn.Conv2d(
                    depth_input_feature_dim + depth_input_extra_dim,
                    depth_input_feature_dim,
                    kernel_size=1,
                ),
                nn.GroupNorm(8, depth_input_feature_dim),
                nn.SiLU(),
                nn.Conv2d(
                    depth_input_feature_dim,
                    depth_input_feature_dim,
                    kernel_size=3,
                    padding=1,
                ),
            )
        else:
            self.depth_input_fuser = None

        self.depth_branch = FlowMatchingLatentBranch(
            input_feature_dim=depth_input_feature_dim,
            output_dim=1,
            hidden_dim=depth_hidden_dim,
            num_flow_blocks=_config_get(depth_branch_config, "num_flow_blocks", 2),
            time_embed_dim=_config_get(depth_branch_config, "time_embed_dim", 128),
            num_inference_steps=_config_get(
                depth_branch_config, "num_inference_steps", 1
            ),
            scheduler_config=_config_get(depth_branch_config, "scheduler_config", None),
            gradient_checkpointing=_config_get(
                depth_branch_config,
                "gradient_checkpointing",
                gradient_checkpointing,
            ),
            condition_dim=(
                depth_condition_dim
                if len(self.depth_condition_injection_block_ids) > 0
                else None
            ),
            condition_injection_block_ids=self.depth_condition_injection_block_ids,
            normalize_condition_features=_config_get(
                depth_branch_config,
                "normalize_condition_features_for_modulation",
                True,
            ),
            use_random_latent_init=_config_get(
                depth_branch_config, "use_random_latent_init", True
            ),
            train_latent_init_mode=_config_get(
                depth_branch_config, "train_latent_init_mode", None
            ),
            eval_latent_init_mode=_config_get(
                depth_branch_config, "eval_latent_init_mode", None
            ),
            fixed_latent_seed=_config_get(depth_branch_config, "fixed_latent_seed", 3407),
        )
        self.confidence_mask_head = nn.Sequential(
            nn.Conv2d(ray_input_feature_dim, ray_hidden_dim, kernel_size=3, padding=1),
            nn.GroupNorm(8, ray_hidden_dim),
            nn.SiLU(),
            nn.Conv2d(ray_hidden_dim, auxiliary_output_dim, kernel_size=3, padding=1),
        )

    def _extract_feature_map(self, feature_head_output) -> torch.Tensor:
        return IntrinsicAwareFlowMatchingDenseHead._extract_feature_map(
            self,
            feature_head_output,
        )

    def _build_gt_targets(
        self,
        views,
        target_hw: tuple[int, int],
        device: torch.device,
        dtype: torch.dtype,
    ) -> tuple[
        Optional[torch.Tensor],
        Optional[torch.Tensor],
        Optional[torch.Tensor],
        Optional[torch.Tensor],
    ]:
        ray_targets = []
        ray_masks = []
        depth_targets = []
        depth_masks = []

        for view in views:
            if "ray_directions_cam" not in view or "depth_along_ray" not in view:
                return None, None, None, None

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

            if "valid_mask" in view:
                valid_mask = view["valid_mask"][:, None].to(device=device)
            else:
                valid_mask = torch.ones_like(depth, dtype=torch.bool, device=device)

            ray_target = resize_condition_map(ray_dirs, target_hw)
            ray_target = ray_target / ray_target.norm(dim=1, keepdim=True).clamp(
                min=1e-8
            )
            ray_mask = torch.ones_like(ray_target, dtype=dtype, device=device)

            depth_target = resize_condition_map(depth_raw, target_hw)
            depth_mask = F.interpolate(
                valid_mask.to(dtype),
                size=target_hw,
                mode="nearest",
            )

            ray_targets.append(ray_target)
            ray_masks.append(ray_mask)
            depth_targets.append(depth_target)
            depth_masks.append(depth_mask)

        return (
            torch.cat(ray_targets, dim=0),
            torch.cat(ray_masks, dim=0),
            torch.cat(depth_targets, dim=0),
            torch.cat(depth_masks, dim=0),
        )

    @staticmethod
    def _normalize_ray_dirs(sample: torch.Tensor) -> torch.Tensor:
        return sample / sample.norm(dim=1, keepdim=True).clamp(min=1e-8)

    def _build_depth_input_features(
        self,
        dense_features: torch.Tensor,
        camera_context_features: torch.Tensor,
        predicted_ray_dirs: torch.Tensor,
    ) -> torch.Tensor:
        if self.depth_input_fuser is None:
            return dense_features

        extra_features = []
        if self.inject_camera_context_at_input:
            camera_context_map = camera_context_features[:, :, None, None]
            camera_context_map = camera_context_map.expand(
                -1,
                -1,
                dense_features.shape[-2],
                dense_features.shape[-1],
            )
            extra_features.append(camera_context_map)
        if self.inject_predicted_ray_at_input:
            ray_dirs = (
                predicted_ray_dirs.detach()
                if self.stopgrad_predicted_ray_dirs
                else predicted_ray_dirs
            )
            if tuple(ray_dirs.shape[-2:]) != tuple(dense_features.shape[-2:]):
                ray_dirs = F.interpolate(
                    ray_dirs,
                    size=dense_features.shape[-2:],
                    mode="bilinear",
                    align_corners=False,
                )
                ray_dirs = self._normalize_ray_dirs(ray_dirs)
            extra_features.append(ray_dirs)

        fused_input = torch.cat([dense_features] + extra_features, dim=1)
        return dense_features + self.depth_input_fuser(fused_input)

    def forward(self, prediction_head_input, views=None) -> GenerativeDenseHeadOutput:
        feature_head_output = self.feature_head(prediction_head_input)
        dense_features = self._extract_feature_map(feature_head_output)
        target_output_shape = getattr(
            prediction_head_input,
            "target_output_shape",
            None,
        )

        ray_condition_output = build_ray_condition_batch(
            views=views,
            dtype=dense_features.dtype,
            device=dense_features.device,
            prefer_input_ray_directions=self.prefer_input_ray_directions,
            build_ray_from_intrinsics_if_missing=self.build_ray_from_intrinsics_if_missing,
            null_condition_strategy=self.null_condition_strategy,
        )
        ray_calibration_cond_mask = resolve_condition_mask(
            condition_available=ray_condition_output.calibration_cond_mask,
            cfg_config=self.condition_config,
            training=self.training,
        )
        ray_condition_features = self.ray_condition_projector(
            condition_map=ray_condition_output.condition_map,
            calibration_cond_mask=ray_calibration_cond_mask,
            target_hw=dense_features.shape[-2:],
        )
        ray_fused_features = self.ray_dense_fuser(
            dense_features=dense_features,
            condition_features=ray_condition_features,
            calibration_cond_mask=ray_calibration_cond_mask,
        )
        predicted_ray_dirs = self.ray_branch.sample(
            features=ray_fused_features,
            condition_features=ray_condition_features,
            condition_mask=ray_calibration_cond_mask,
            output_normalizer=self._normalize_ray_dirs,
        )

        camera_context_output = build_camera_context_batch(
            views=views,
            dtype=dense_features.dtype,
            device=dense_features.device,
        )
        camera_context_features = self.depth_camera_encoder(
            context_vector=camera_context_output.context_vector,
            calibration_cond_mask=camera_context_output.calibration_cond_mask,
        )
        depth_input_features = self._build_depth_input_features(
            dense_features=dense_features,
            camera_context_features=camera_context_features,
            predicted_ray_dirs=predicted_ray_dirs,
        )
        depth_condition_features = self.depth_late_condition_projector(
            camera_context_features=camera_context_features,
            camera_context_mask=camera_context_output.calibration_cond_mask,
            target_hw=depth_input_features.shape[-2:],
            predicted_ray_dirs=predicted_ray_dirs,
            stopgrad_predicted_ray_dirs=self.stopgrad_predicted_ray_dirs,
        )
        depth_condition_mask = (
            torch.ones(
                depth_condition_features.shape[0],
                dtype=torch.bool,
                device=depth_condition_features.device,
            )
            if self.use_predicted_ray_dirs
            else camera_context_output.calibration_cond_mask
        )
        predicted_depth_raw = self.depth_branch.sample(
            features=depth_input_features,
            condition_features=(
                depth_condition_features
                if len(self.depth_condition_injection_block_ids) > 0
                else None
            ),
            condition_mask=(
                depth_condition_mask
                if len(self.depth_condition_injection_block_ids) > 0
                else None
            ),
        )

        auxiliary_channels = self.confidence_mask_head(ray_fused_features)
        dense_raw_output = torch.cat(
            [predicted_ray_dirs, predicted_depth_raw, auxiliary_channels],
            dim=1,
        )
        if (
            target_output_shape is not None
            and tuple(dense_raw_output.shape[-2:]) != tuple(target_output_shape)
        ):
            dense_raw_output = F.interpolate(
                dense_raw_output,
                size=target_output_shape,
                mode="bilinear",
                align_corners=False,
            )

        ray_fm_loss = None
        depth_fm_loss = None
        total_fm_loss = None
        if views is not None and self.training:
            ray_target, ray_mask, depth_target, depth_mask = self._build_gt_targets(
                views=views,
                target_hw=dense_features.shape[-2:],
                device=dense_features.device,
                dtype=dense_features.dtype,
            )
            if ray_target is not None:
                ray_fm_loss = self.ray_branch.compute_flow_matching_loss(
                    features=ray_fused_features,
                    target=ray_target,
                    target_mask=ray_mask,
                    condition_features=ray_condition_features,
                    condition_mask=ray_calibration_cond_mask,
                )
                depth_fm_loss = self.depth_branch.compute_flow_matching_loss(
                    features=depth_input_features,
                    target=depth_target,
                    target_mask=depth_mask,
                    condition_features=(
                        depth_condition_features
                        if len(self.depth_condition_injection_block_ids) > 0
                        else None
                    ),
                    condition_mask=(
                        depth_condition_mask
                        if len(self.depth_condition_injection_block_ids) > 0
                        else None
                    ),
                )
                total_fm_loss = (
                    self.ray_fm_loss_weight * ray_fm_loss
                    + self.depth_fm_loss_weight * depth_fm_loss
                )

        return GenerativeDenseHeadOutput(
            decoded_channels=dense_raw_output,
            flow_matching_loss=total_fm_loss,
            calibration_cond_ratio=ray_calibration_cond_mask.float().mean(),
            ray_flow_matching_loss=ray_fm_loss,
            depth_flow_matching_loss=depth_fm_loss,
        )
