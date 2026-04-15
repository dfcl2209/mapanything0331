from __future__ import annotations

from typing import Optional, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint as torch_checkpoint

from mapanything.models.mapanything.generative_head.cond_utils import (
    resize_condition_map,
)
from mapanything.models.mapanything.generative_head.cfg_utils import (
    CFGGuidanceConfig,
)
from mapanything.models.mapanything.generative_head.depth_intrinsics_condition import (
    _resolve_group_norm_groups,
)
from mapanything.models.mapanything.generative_head.dit_blocks import (
    FlowMatchingResidualBlock,
    SinusoidalTimeEmbedding,
)
from mapanything.models.mapanything.generative_head.scheduler_fm import (
    FlowMatchingEulerScheduler,
)
from mapanything.models.mapanything.generative_head.training_timestep import (
    build_training_timestep_sampler,
)


def _as_tuple(values: Sequence[int] | int | None, default: tuple[int, ...]) -> tuple[int, ...]:
    if values is None:
        return default
    if isinstance(values, int):
        return (int(values),)
    return tuple(int(v) for v in values)


class _StageResBlock(nn.Module):
    def __init__(
        self,
        hidden_dim: int,
        time_dim: int,
        condition_dim: int,
        gradient_checkpointing: bool = False,
        normalize_condition_features: bool = False,
    ):
        super().__init__()
        self.gradient_checkpointing = gradient_checkpointing
        self.block = FlowMatchingResidualBlock(
            hidden_dim=hidden_dim,
            time_dim=time_dim,
            condition_dim=condition_dim if condition_dim > 0 else None,
            normalize_condition_features=normalize_condition_features,
        )

    def forward(
        self,
        features: torch.Tensor,
        time_embedding: torch.Tensor,
        condition_features: Optional[torch.Tensor],
        condition_mask: Optional[torch.Tensor],
    ) -> torch.Tensor:
        if self.training and self.gradient_checkpointing:
            return torch_checkpoint(
                self.block,
                features,
                time_embedding,
                condition_features,
                condition_mask,
                use_reentrant=False,
            )
        return self.block(features, time_embedding, condition_features, condition_mask)


class _UpsampleBlock(nn.Module):
    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        self.proj = nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1)

    def forward(self, x: torch.Tensor, target_hw: tuple[int, int]) -> torch.Tensor:
        x = F.interpolate(x, size=target_hw, mode="nearest")
        return self.proj(x)


class UNetFlowMatchingBranch(nn.Module):
    def __init__(
        self,
        input_feature_dim: int,
        output_dim: int,
        semantic_feature_dim: int = 0,
        condition_feature_dim: int = 0,
        hidden_size: int = 64,
        channel_multipliers: Sequence[int] | int | None = (1, 2),
        timestep_frequency_embedding_size: int = 64,
        num_inference_steps: int = 1,
        scheduler_config: Optional[dict] = None,
        gradient_checkpointing: bool = False,
        use_random_latent_init: bool = True,
        train_latent_init_mode: Optional[str] = None,
        eval_latent_init_mode: Optional[str] = None,
        fixed_latent_seed: int = 3407,
        training_timestep_sampler_config: Optional[dict] = None,
        normalize_condition_features: bool = False,
    ):
        super().__init__()
        self.output_dim = int(output_dim)
        self.input_feature_dim = int(input_feature_dim)
        self.semantic_feature_dim = int(semantic_feature_dim)
        self.condition_feature_dim = int(condition_feature_dim)
        self.gradient_checkpointing = gradient_checkpointing

        default_latent_mode = "random" if use_random_latent_init else "zero"
        self.train_latent_init_mode = self._validate_latent_init_mode(
            train_latent_init_mode or default_latent_mode
        )
        self.eval_latent_init_mode = self._validate_latent_init_mode(
            eval_latent_init_mode or self.train_latent_init_mode
        )
        self.fixed_latent_seed = int(fixed_latent_seed)

        widths = [int(hidden_size) * m for m in _as_tuple(channel_multipliers, (1, 2))]
        if not widths:
            raise ValueError("channel_multipliers must define at least one width.")
        self.widths = widths
        time_dim = max(widths[0] * 4, timestep_frequency_embedding_size)

        total_input_dim = self.output_dim + self.input_feature_dim + self.semantic_feature_dim
        self.input_proj = nn.Conv2d(total_input_dim, widths[0], kernel_size=3, padding=1)
        self.time_embedder = SinusoidalTimeEmbedding(time_dim)

        self.encoder_blocks = nn.ModuleList()
        self.downsample_blocks = nn.ModuleList()
        for idx, width in enumerate(widths):
            self.encoder_blocks.append(
                _StageResBlock(
                    hidden_dim=width,
                    time_dim=time_dim,
                    condition_dim=self.condition_feature_dim,
                    gradient_checkpointing=gradient_checkpointing,
                    normalize_condition_features=normalize_condition_features,
                )
            )
            if idx < len(widths) - 1:
                self.downsample_blocks.append(
                    nn.Conv2d(width, widths[idx + 1], kernel_size=3, stride=2, padding=1)
                )

        self.mid_block_1 = _StageResBlock(
            hidden_dim=widths[-1],
            time_dim=time_dim,
            condition_dim=self.condition_feature_dim,
            gradient_checkpointing=gradient_checkpointing,
            normalize_condition_features=normalize_condition_features,
        )
        self.mid_block_2 = _StageResBlock(
            hidden_dim=widths[-1],
            time_dim=time_dim,
            condition_dim=self.condition_feature_dim,
            gradient_checkpointing=gradient_checkpointing,
            normalize_condition_features=normalize_condition_features,
        )

        self.upsample_blocks = nn.ModuleList()
        self.decoder_blocks = nn.ModuleList()
        for idx in range(len(widths) - 1, 0, -1):
            self.upsample_blocks.append(_UpsampleBlock(widths[idx], widths[idx - 1]))
            self.decoder_blocks.append(
                _StageResBlock(
                    hidden_dim=widths[idx - 1],
                    time_dim=time_dim,
                    condition_dim=self.condition_feature_dim,
                    gradient_checkpointing=gradient_checkpointing,
                    normalize_condition_features=normalize_condition_features,
                )
            )

        self.output_head = nn.Sequential(
            nn.GroupNorm(_resolve_group_norm_groups(widths[0]), widths[0]),
            nn.SiLU(),
            nn.Conv2d(widths[0], self.output_dim, kernel_size=3, padding=1),
        )

        scheduler_kwargs = dict(scheduler_config or {})
        scheduler_kwargs["num_inference_steps"] = num_inference_steps
        self.scheduler = FlowMatchingEulerScheduler(**scheduler_kwargs)
        self.training_timestep_sampler = build_training_timestep_sampler(
            training_timestep_sampler_config
        )

    @staticmethod
    def _validate_latent_init_mode(mode: str) -> str:
        valid_modes = {"random", "zero", "fixed_random"}
        if mode not in valid_modes:
            raise ValueError(
                f"Unsupported latent init mode '{mode}'. Expected one of {sorted(valid_modes)}."
            )
        return mode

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
        sample = torch.randn(latent_shape, generator=generator, dtype=torch.float32)
        return sample.to(device=device, dtype=dtype)

    def _prepare_condition_features(
        self,
        condition_features: Optional[torch.Tensor],
        target_hw: tuple[int, int],
    ) -> Optional[torch.Tensor]:
        if condition_features is None or self.condition_feature_dim <= 0:
            return None
        if tuple(condition_features.shape[-2:]) != tuple(target_hw):
            return resize_condition_map(condition_features, target_hw)
        return condition_features

    def _prepare_branch_inputs(
        self,
        noisy_latent: torch.Tensor,
        input_features: torch.Tensor,
        semantic_features: Optional[torch.Tensor],
    ) -> torch.Tensor:
        inputs = [noisy_latent, input_features]
        if self.semantic_feature_dim > 0:
            if semantic_features is None:
                semantic_features = torch.zeros(
                    noisy_latent.shape[0],
                    self.semantic_feature_dim,
                    noisy_latent.shape[-2],
                    noisy_latent.shape[-1],
                    device=noisy_latent.device,
                    dtype=noisy_latent.dtype,
                )
            elif tuple(semantic_features.shape[-2:]) != tuple(noisy_latent.shape[-2:]):
                semantic_features = resize_condition_map(
                    semantic_features,
                    noisy_latent.shape[-2:],
                )
            inputs.append(semantic_features)
        return torch.cat(inputs, dim=1)

    def _predict_vector_field(
        self,
        input_features: torch.Tensor,
        noisy_latent: torch.Tensor,
        timesteps: torch.Tensor,
        semantic_features: Optional[torch.Tensor] = None,
        condition_features: Optional[torch.Tensor] = None,
        condition_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        branch_inputs = self._prepare_branch_inputs(
            noisy_latent=noisy_latent,
            input_features=input_features,
            semantic_features=semantic_features,
        )
        hidden = self.input_proj(branch_inputs)
        time_embedding = self.time_embedder(timesteps)

        skips = []
        for idx, block in enumerate(self.encoder_blocks):
            stage_condition = self._prepare_condition_features(
                condition_features,
                target_hw=hidden.shape[-2:],
            )
            hidden = block(
                hidden,
                time_embedding=time_embedding,
                condition_features=stage_condition,
                condition_mask=condition_mask,
            )
            if idx < len(self.downsample_blocks):
                skips.append(hidden)
                hidden = self.downsample_blocks[idx](hidden)

        stage_condition = self._prepare_condition_features(
            condition_features,
            target_hw=hidden.shape[-2:],
        )
        hidden = self.mid_block_1(
            hidden,
            time_embedding=time_embedding,
            condition_features=stage_condition,
            condition_mask=condition_mask,
        )
        hidden = self.mid_block_2(
            hidden,
            time_embedding=time_embedding,
            condition_features=stage_condition,
            condition_mask=condition_mask,
        )

        for upsample, block in zip(self.upsample_blocks, self.decoder_blocks):
            skip = skips.pop()
            hidden = upsample(hidden, target_hw=skip.shape[-2:])
            hidden = hidden + skip
            stage_condition = self._prepare_condition_features(
                condition_features,
                target_hw=hidden.shape[-2:],
            )
            hidden = block(
                hidden,
                time_embedding=time_embedding,
                condition_features=stage_condition,
                condition_mask=condition_mask,
            )

        return self.output_head(hidden)

    def sample(
        self,
        input_features: torch.Tensor,
        semantic_features: Optional[torch.Tensor] = None,
        condition_features: Optional[torch.Tensor] = None,
        condition_mask: Optional[torch.Tensor] = None,
        unconditioned_condition_features: Optional[torch.Tensor] = None,
        unconditioned_condition_mask: Optional[torch.Tensor] = None,
        cfg_config: Optional[CFGGuidanceConfig] = None,
        output_normalizer=None,
    ) -> torch.Tensor:
        batch_size = input_features.shape[0]
        latent_shape = (
            batch_size,
            self.output_dim,
            input_features.shape[-2],
            input_features.shape[-1],
        )
        sample = self._build_initial_latent(
            latent_shape=latent_shape,
            device=input_features.device,
            dtype=input_features.dtype,
        )
        timesteps = self.scheduler.get_timesteps(
            device=input_features.device,
            dtype=input_features.dtype,
        )
        for step_idx in range(self.scheduler.num_inference_steps):
            t_start = timesteps[step_idx]
            t_end = timesteps[step_idx + 1]
            t_batch = torch.full(
                (batch_size,),
                float(t_start),
                device=input_features.device,
                dtype=input_features.dtype,
            )

            if cfg_config is not None and cfg_config.enabled and cfg_config.guidance_scale > 1.0:
                if not cfg_config.share_noisy_latent:
                    raise ValueError(
                        "UNetFlowMatchingBranch.sample currently requires "
                        "share_noisy_latent=True for CFG inference."
                    )
                conditioned_vector_field = self._predict_vector_field(
                    input_features=input_features,
                    noisy_latent=sample,
                    timesteps=t_batch,
                    semantic_features=semantic_features,
                    condition_features=condition_features,
                    condition_mask=condition_mask,
                )
                effective_uncond_features = (
                    unconditioned_condition_features
                    if unconditioned_condition_features is not None
                    else condition_features
                )
                effective_uncond_mask = (
                    unconditioned_condition_mask
                    if unconditioned_condition_mask is not None
                    else (
                        torch.zeros_like(condition_mask)
                        if condition_mask is not None
                        else None
                    )
                )
                unconditioned_vector_field = self._predict_vector_field(
                    input_features=input_features,
                    noisy_latent=sample,
                    timesteps=t_batch,
                    semantic_features=semantic_features,
                    condition_features=effective_uncond_features,
                    condition_mask=effective_uncond_mask,
                )
                vector_field = (
                    unconditioned_vector_field
                    + cfg_config.guidance_scale
                    * (conditioned_vector_field - unconditioned_vector_field)
                )
            else:
                vector_field = self._predict_vector_field(
                    input_features=input_features,
                    noisy_latent=sample,
                    timesteps=t_batch,
                    semantic_features=semantic_features,
                    condition_features=condition_features,
                    condition_mask=condition_mask,
                )
            sample = self.scheduler.step(
                sample=sample,
                vector_field=vector_field,
                delta_t=(t_end - t_start),
            )
        return output_normalizer(sample) if output_normalizer is not None else sample

    def compute_flow_matching_loss(
        self,
        input_features: torch.Tensor,
        target: torch.Tensor,
        target_mask: Optional[torch.Tensor] = None,
        semantic_features: Optional[torch.Tensor] = None,
        condition_features: Optional[torch.Tensor] = None,
        condition_mask: Optional[torch.Tensor] = None,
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
            input_features=input_features,
            noisy_latent=xt,
            timesteps=timesteps,
            semantic_features=semantic_features,
            condition_features=condition_features,
            condition_mask=condition_mask,
        )
        squared_error = (pred_vector_field - target_vector_field).square()
        weighted_error = squared_error * target_mask
        denom = target_mask.sum().clamp(min=1.0)
        return weighted_error.sum() / denom


class RayUNetFMBranch(UNetFlowMatchingBranch):
    pass


class DepthUNetFMBranch(UNetFlowMatchingBranch):
    pass
