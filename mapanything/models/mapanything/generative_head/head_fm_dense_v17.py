from __future__ import annotations

from typing import Any, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint as torch_checkpoint

from mapanything.models.mapanything.generative_head.cfg_utils import (
    CFGGuidanceConfig,
)
from mapanything.models.mapanything.generative_head.cond_utils import (
    resize_condition_map,
)
from mapanything.models.mapanything.generative_head.dit_v8 import (
    PatchEmbed2D,
    SpatialDiT,
    TimestepEmbedder,
    build_2d_sincos_position_embedding,
)
from mapanything.models.mapanything.generative_head.head_fm_dense import (
    IntrinsicAwareFlowMatchingDenseHead,
    _config_get,
    _config_to_dict,
)
from mapanything.models.mapanything.generative_head.head_fm_dense_v10 import (
    _compute_multiscale_gradient_loss,
)
from mapanything.models.mapanything.generative_head.head_fm_dense_v13 import (
    CalibrationDepthUNetFlowMatchingDenseHeadV13,
)
from mapanything.models.mapanything.generative_head.head_fm_dense_v8 import (
    GenerativeDenseHeadOutputV8,
)
from mapanything.models.mapanything.generative_head.scheduler_fm import (
    FlowMatchingEulerScheduler,
)
from mapanything.models.mapanything.generative_head.training_timestep import (
    build_training_timestep_sampler,
)


class DepthTokenConcatAdaLNDiTBranch(nn.Module):
    def __init__(
        self,
        input_feature_dim: int,
        output_dim: int,
        semantic_feature_dim: int,
        condition_feature_dim: int,
        hidden_size: int = 48,
        dit_depth: int = 4,
        num_heads: int = 4,
        patch_size: int = 4,
        mlp_ratio: float = 4.0,
        num_inference_steps: int = 1,
        scheduler_config: Optional[dict] = None,
        gradient_checkpointing: bool = False,
        use_xformers_attention: bool = False,
        qk_norm: bool = True,
        rope_frequency: float = 100.0,
        fused_attn: bool = True,
        timestep_frequency_embedding_size: int = 64,
        use_random_latent_init: bool = True,
        train_latent_init_mode: Optional[str] = None,
        eval_latent_init_mode: Optional[str] = None,
        fixed_latent_seed: int = 3407,
        training_timestep_sampler_config: Optional[dict] = None,
        condition_token_dim: Optional[int] = None,
    ):
        super().__init__()
        self.output_dim = int(output_dim)
        self.input_feature_dim = int(input_feature_dim)
        self.semantic_feature_dim = int(semantic_feature_dim)
        self.condition_feature_dim = int(condition_feature_dim)
        self.hidden_size = int(hidden_size)
        self.gradient_checkpointing = bool(gradient_checkpointing)
        if self.condition_feature_dim <= 0:
            raise ValueError("condition_feature_dim must be positive for v17 depth DiT.")

        default_latent_mode = "random" if use_random_latent_init else "zero"
        self.train_latent_init_mode = (
            IntrinsicAwareFlowMatchingDenseHead._validate_latent_init_mode(
                train_latent_init_mode or default_latent_mode
            )
        )
        self.eval_latent_init_mode = (
            IntrinsicAwareFlowMatchingDenseHead._validate_latent_init_mode(
                eval_latent_init_mode or self.train_latent_init_mode
            )
        )
        self.fixed_latent_seed = int(fixed_latent_seed)

        main_in_channels = (
            self.output_dim + self.input_feature_dim + self.semantic_feature_dim
        )
        self.t_embedder = TimestepEmbedder(
            self.hidden_size,
            frequency_embedding_size=timestep_frequency_embedding_size,
        )
        self.dit = SpatialDiT(
            in_channels=main_in_channels,
            out_channels=self.output_dim,
            hidden_size=self.hidden_size,
            depth=dit_depth,
            num_heads=num_heads,
            patch_size=patch_size,
            mlp_ratio=mlp_ratio,
            gradient_checkpointing=gradient_checkpointing,
            use_xformers_attention=use_xformers_attention,
            qk_norm=qk_norm,
            rope_frequency=rope_frequency,
            fused_attn=fused_attn,
        )
        self.condition_token_dim = int(condition_token_dim or self.hidden_size)
        self.condition_embedder = PatchEmbed2D(
            in_channels=self.condition_feature_dim,
            embed_dim=self.condition_token_dim,
            patch_size=patch_size,
        )
        self.token_fuser = nn.Linear(
            self.hidden_size + self.condition_token_dim,
            self.hidden_size,
        )

        scheduler_kwargs = _config_to_dict(scheduler_config)
        scheduler_kwargs["num_inference_steps"] = num_inference_steps
        self.scheduler = FlowMatchingEulerScheduler(**scheduler_kwargs)
        self.training_timestep_sampler = build_training_timestep_sampler(
            training_timestep_sampler_config
        )
        self._initialize_weights()

    def _initialize_weights(self):
        nn.init.normal_(self.t_embedder.mlp[0].weight, std=0.02)
        nn.init.normal_(self.t_embedder.mlp[2].weight, std=0.02)

        cond_weight = self.condition_embedder.proj.weight.data
        nn.init.xavier_uniform_(cond_weight.view(cond_weight.shape[0], -1))
        nn.init.constant_(self.condition_embedder.proj.bias, 0)

        nn.init.xavier_uniform_(self.token_fuser.weight)
        nn.init.constant_(self.token_fuser.bias, 0)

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

    def _prepare_branch_inputs(
        self,
        noisy_latent: torch.Tensor,
        input_features: torch.Tensor,
        semantic_features: Optional[torch.Tensor],
    ) -> torch.Tensor:
        inputs = [noisy_latent, input_features]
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

    def _prepare_condition_map(
        self,
        batch_size: int,
        target_hw: tuple[int, int],
        device: torch.device,
        dtype: torch.dtype,
        condition_features: Optional[torch.Tensor],
    ) -> torch.Tensor:
        if condition_features is None:
            return torch.zeros(
                batch_size,
                self.condition_feature_dim,
                target_hw[0],
                target_hw[1],
                device=device,
                dtype=dtype,
            )
        if tuple(condition_features.shape[-2:]) != tuple(target_hw):
            return resize_condition_map(condition_features, target_hw)
        return condition_features

    def _predict_vector_field(
        self,
        input_features: torch.Tensor,
        noisy_latent: torch.Tensor,
        timesteps: torch.Tensor,
        semantic_features: Optional[torch.Tensor] = None,
        condition_features: Optional[torch.Tensor] = None,
        condition_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        del condition_mask

        model_input = self._prepare_branch_inputs(
            noisy_latent=noisy_latent,
            input_features=input_features,
            semantic_features=semantic_features,
        )
        orig_h, orig_w = model_input.shape[-2:]
        padded_input, (pad_h, pad_w) = self.dit._pad_input(model_input)
        main_tokens, grid_hw = self.dit.x_embedder(padded_input)

        condition_map = self._prepare_condition_map(
            batch_size=model_input.shape[0],
            target_hw=(orig_h, orig_w),
            device=model_input.device,
            dtype=model_input.dtype,
            condition_features=condition_features,
        )
        if pad_h > 0 or pad_w > 0:
            condition_map = F.pad(condition_map, (0, pad_w, 0, pad_h))
        condition_tokens, condition_grid_hw = self.condition_embedder(condition_map)
        if condition_grid_hw != grid_hw:
            raise ValueError(
                "Condition token grid does not match main token grid. "
                f"Got main={grid_hw}, condition={condition_grid_hw}."
            )

        tokens = self.token_fuser(torch.cat([main_tokens, condition_tokens], dim=-1))
        pos_embed = build_2d_sincos_position_embedding(
            grid_h=grid_hw[0],
            grid_w=grid_hw[1],
            dim=self.hidden_size,
            device=tokens.device,
            dtype=tokens.dtype,
        )
        tokens = tokens + pos_embed

        pos = None
        if self.dit.position_getter is not None:
            pos = self.dit.position_getter(
                batch_size=tokens.shape[0],
                height=grid_hw[0],
                width=grid_hw[1],
                device=tokens.device,
            )

        global_condition = self.t_embedder(timesteps)
        for block in self.dit.blocks:
            if self.training and self.dit.gradient_checkpointing:
                tokens = torch_checkpoint(
                    block,
                    tokens,
                    global_condition,
                    pos,
                    use_reentrant=False,
                )
            else:
                tokens = block(tokens, global_condition, pos)

        output_tokens = self.dit.final_layer(tokens, global_condition)
        output = self.dit._unpatchify(output_tokens, grid_hw)
        if pad_h > 0 or pad_w > 0:
            output = output[..., :orig_h, :orig_w]
        return output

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
        del unconditioned_condition_mask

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
                        "DepthTokenConcatAdaLNDiTBranch.sample requires "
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
                unconditioned_vector_field = self._predict_vector_field(
                    input_features=input_features,
                    noisy_latent=sample,
                    timesteps=t_batch,
                    semantic_features=semantic_features,
                    condition_features=unconditioned_condition_features,
                    condition_mask=None,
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


class CalibrationDepthDiTFlowMatchingDenseHeadV17(
    CalibrationDepthUNetFlowMatchingDenseHeadV13
):
    """
    v17 preserves the v14 depth-branch input surface while replacing the depth
    UNet FiLM branch with a token-concat DiT that uses timestep-only AdaLN-zero.
    """

    def __init__(
        self,
        feature_head,
        ray_branch_config: Any,
        depth_branch_config: Any,
        depth_condition_config: Any,
        plucker_condition_config: Any,
        confidence_mask_condition_config: Any | None = None,
        auxiliary_output_dim: int = 2,
        condition_config: dict | None = None,
        gradient_checkpointing: bool = False,
        depth_gradient_aux_config: Any | None = None,
        cfg_guidance_config: Any | None = None,
    ):
        super().__init__(
            feature_head=feature_head,
            ray_branch_config=ray_branch_config,
            depth_branch_config=depth_branch_config,
            depth_condition_config=depth_condition_config,
            plucker_condition_config=plucker_condition_config,
            confidence_mask_condition_config=confidence_mask_condition_config,
            auxiliary_output_dim=auxiliary_output_dim,
            condition_config=condition_config,
            gradient_checkpointing=gradient_checkpointing,
            depth_gradient_aux_config=depth_gradient_aux_config,
            cfg_guidance_config=cfg_guidance_config,
        )

        depth_input_feature_dim = _config_get(
            depth_branch_config,
            "input_feature_dim",
            None,
        )
        depth_semantic_dim = _config_get(depth_branch_config, "geo_feature_dim", 32)
        depth_condition_dim = _config_get(
            depth_branch_config,
            "geometry_feature_dim",
            32,
        )
        if depth_input_feature_dim is None:
            raise ValueError("v17 head requires depth_branch.input_feature_dim.")

        self.depth_branch = DepthTokenConcatAdaLNDiTBranch(
            input_feature_dim=depth_input_feature_dim,
            output_dim=1,
            semantic_feature_dim=depth_semantic_dim,
            condition_feature_dim=depth_condition_dim,
            hidden_size=_config_get(depth_branch_config, "hidden_size", 48),
            dit_depth=_config_get(depth_branch_config, "dit_depth", 4),
            num_heads=_config_get(depth_branch_config, "num_heads", 4),
            patch_size=_config_get(depth_branch_config, "patch_size", 4),
            mlp_ratio=_config_get(depth_branch_config, "mlp_ratio", 4.0),
            num_inference_steps=_config_get(
                depth_branch_config,
                "num_inference_steps",
                1,
            ),
            scheduler_config=_config_get(depth_branch_config, "scheduler_config", None),
            gradient_checkpointing=_config_get(
                depth_branch_config,
                "gradient_checkpointing",
                gradient_checkpointing,
            ),
            use_xformers_attention=_config_get(
                depth_branch_config,
                "use_xformers_attention",
                False,
            ),
            qk_norm=_config_get(depth_branch_config, "qk_norm", True),
            rope_frequency=_config_get(depth_branch_config, "rope_frequency", 100.0),
            fused_attn=_config_get(depth_branch_config, "fused_attn", True),
            timestep_frequency_embedding_size=_config_get(
                depth_branch_config,
                "timestep_frequency_embedding_size",
                64,
            ),
            use_random_latent_init=_config_get(
                depth_branch_config,
                "use_random_latent_init",
                True,
            ),
            train_latent_init_mode=_config_get(
                depth_branch_config,
                "train_latent_init_mode",
                None,
            ),
            eval_latent_init_mode=_config_get(
                depth_branch_config,
                "eval_latent_init_mode",
                None,
            ),
            fixed_latent_seed=_config_get(depth_branch_config, "fixed_latent_seed", 3407),
            training_timestep_sampler_config=_config_get(
                depth_branch_config,
                "training_timestep_sampler",
                None,
            ),
            condition_token_dim=_config_get(
                depth_branch_config,
                "condition_token_dim",
                None,
            ),
        )

    def forward(self, prediction_head_input, views=None) -> GenerativeDenseHeadOutputV8:
        feature_head_output = self.feature_head(prediction_head_input)
        dense_features = self._extract_feature_map(feature_head_output)
        target_output_shape = getattr(prediction_head_input, "target_output_shape", None)

        use_ray_cfg = (
            self.cfg_guidance_config.cfg_inference_enabled
            and self.cfg_guidance_config.ray_guidance_scale > 1.0
        )
        use_depth_cfg = (
            self.cfg_guidance_config.cfg_inference_enabled
            and self.cfg_guidance_config.depth_guidance_scale > 1.0
        )

        ray_geometry, ray_mask = self._build_ray_geometry(
            dense_features=dense_features,
            views=views,
        )
        ray_uncond_geometry = None
        ray_uncond_mask = None
        if use_ray_cfg:
            ray_uncond_geometry, ray_uncond_mask = self._build_ray_geometry(
                dense_features=dense_features,
                views=views,
                force_mask=torch.zeros_like(ray_mask),
            )
        predicted_ray_dirs = self.ray_branch.sample(
            input_features=dense_features,
            condition_features=ray_geometry,
            condition_mask=ray_mask,
            unconditioned_condition_features=ray_uncond_geometry,
            unconditioned_condition_mask=ray_uncond_mask,
            cfg_config=self._build_branch_cfg(
                self.cfg_guidance_config.ray_guidance_scale
            ),
            output_normalizer=self._normalize_ray_dirs,
        )

        depth_geo_features, depth_geometry, depth_mask = self._build_depth_features(
            dense_features=dense_features,
            views=views,
        )
        depth_uncond_geometry = None
        depth_uncond_mask = None
        if use_depth_cfg:
            _, depth_uncond_geometry, depth_uncond_mask = self._build_depth_features(
                dense_features=dense_features,
                views=views,
                force_mask=torch.zeros_like(depth_mask),
            )
        depth_rgb_condition = self._build_rgb_condition(
            views=views,
            target_hw=(dense_features.shape[-2], dense_features.shape[-1]),
            dtype=dense_features.dtype,
            device=dense_features.device,
        )
        predicted_depth_raw = self.depth_branch.sample(
            input_features=depth_rgb_condition,
            semantic_features=depth_geo_features,
            condition_features=depth_geometry,
            condition_mask=depth_mask,
            unconditioned_condition_features=depth_uncond_geometry,
            unconditioned_condition_mask=depth_uncond_mask,
            cfg_config=self._build_branch_cfg(
                self.cfg_guidance_config.depth_guidance_scale
            ),
        )

        auxiliary_channels = self.confidence_mask_head(dense_features)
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
        depth_gradient_loss = None
        total_fm_loss = None
        if views is not None and self.training:
            ray_target, ray_mask_target, depth_target, depth_mask_target = (
                self._build_gt_targets(
                    views=views,
                    target_hw=dense_features.shape[-2:],
                    device=dense_features.device,
                    dtype=dense_features.dtype,
                )
            )
            if ray_target is not None:
                ray_fm_loss = self.ray_branch.compute_flow_matching_loss(
                    input_features=dense_features,
                    target=ray_target,
                    target_mask=ray_mask_target,
                    condition_features=ray_geometry,
                    condition_mask=ray_mask,
                )
                depth_fm_loss = self.depth_branch.compute_flow_matching_loss(
                    input_features=depth_rgb_condition,
                    target=depth_target,
                    target_mask=depth_mask_target,
                    semantic_features=depth_geo_features,
                    condition_features=depth_geometry,
                    condition_mask=depth_mask,
                )
                total_fm_loss = (
                    self.ray_fm_loss_weight * ray_fm_loss
                    + self.depth_fm_loss_weight * depth_fm_loss
                )
                if self.depth_gradient_aux_enabled:
                    depth_gradient_loss = _compute_multiscale_gradient_loss(
                        prediction=predicted_depth_raw,
                        target=depth_target,
                        mask=depth_mask_target,
                        num_scales=self.depth_gradient_aux_num_scales,
                    )

        return GenerativeDenseHeadOutputV8(
            decoded_channels=dense_raw_output,
            flow_matching_loss=total_fm_loss,
            calibration_cond_ratio=ray_mask.float().mean(),
            ray_flow_matching_loss=ray_fm_loss,
            depth_flow_matching_loss=depth_fm_loss,
            depth_gradient_loss=depth_gradient_loss,
        )
