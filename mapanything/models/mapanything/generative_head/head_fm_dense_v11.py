from typing import Any, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint as torch_checkpoint

from mapanything.models.mapanything.generative_head.camera_pose_condition import (
    CameraPoseConditionProjector,
    build_camera_pose_summary_batch,
)
from mapanything.models.mapanything.generative_head.cfg_utils import (
    resolve_condition_mask,
)
from mapanything.models.mapanything.generative_head.cond_projector import (
    GeometryConditionProjector,
)
from mapanything.models.mapanything.generative_head.cond_utils import (
    resize_condition_map,
)
from mapanything.models.mapanything.generative_head.depth_intrinsics_condition import (
    _resolve_group_norm_groups,
    build_intrinsics_summary_batch,
)
from mapanything.models.mapanything.generative_head.depth_map_condition import (
    DepthMapConditionProjector,
    build_depth_map_condition_batch,
)
from mapanything.models.mapanything.generative_head.dit_v8 import (
    build_2d_sincos_position_embedding,
)
from mapanything.models.mapanything.generative_head.head_fm_dense import _config_get
from mapanything.models.mapanything.generative_head.head_fm_dense_v8 import (
    GenerativeDenseHeadOutputV8,
    _compute_multiscale_gradient_loss,
)
from mapanything.models.mapanything.generative_head.head_fm_dense_v10 import (
    DepthMidInjectDiTBranch,
    MidInjectFactorizedDiTFlowMatchingDenseHead,
    _inject_with_mask,
    _normalize_feature_map,
)
from mapanything.models.mapanything.generative_head.plucker_projector import (
    PluckerConditionProjector,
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
from uniception.models.encoders.image_normalizations import IMAGE_NORMALIZATION_DICT


class RayPerBlockInjectDiTBranch(nn.Module):
    def __init__(
        self,
        output_dim: int,
        hidden_size: int = 384,
        dit_depth: int = 8,
        num_heads: int = 8,
        patch_size: int = 1,
        mlp_ratio: float = 4.0,
        num_inference_steps: int = 1,
        scheduler_config: Optional[dict] = None,
        gradient_checkpointing: bool = False,
        use_xformers_attention: bool = False,
        qk_norm: bool = False,
        rope_frequency: float = 0.0,
        fused_attn: bool = True,
        timestep_frequency_embedding_size: int = 256,
        condition_input_dim: int = 3,
        use_random_latent_init: bool = True,
        train_latent_init_mode: Optional[str] = None,
        eval_latent_init_mode: Optional[str] = None,
        fixed_latent_seed: int = 3407,
        training_timestep_sampler_config: Optional[dict] = None,
        per_block_fusion_hidden_dim: Optional[int] = None,
    ):
        super().__init__()
        from mapanything.models.mapanything.generative_head.dit_v8 import SpatialDiT
        from mapanything.models.mapanything.generative_head.dit_v8 import TimestepEmbedder

        self.output_dim = int(output_dim)
        self.hidden_size = int(hidden_size)
        self.gradient_checkpointing = gradient_checkpointing
        self.branch_embed = nn.Parameter(torch.zeros(self.hidden_size))

        default_latent_mode = "random" if use_random_latent_init else "zero"
        from mapanything.models.mapanything.generative_head.head_fm_dense import (
            IntrinsicAwareFlowMatchingDenseHead,
            _config_to_dict,
        )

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
        self.fixed_latent_seed = fixed_latent_seed

        self.t_embedder = TimestepEmbedder(
            self.hidden_size,
            frequency_embedding_size=timestep_frequency_embedding_size,
        )
        self.dit = SpatialDiT(
            in_channels=self.output_dim + int(condition_input_dim),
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

        fusion_hidden_dim = int(per_block_fusion_hidden_dim or self.hidden_size * 2)
        self.semantic_injectors = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Linear(self.hidden_size * 2, fusion_hidden_dim),
                    nn.SiLU(),
                    nn.Linear(fusion_hidden_dim, self.hidden_size),
                )
                for _ in range(dit_depth)
            ]
        )
        self.geometry_injectors = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Linear(self.hidden_size * 2 + 1, fusion_hidden_dim),
                    nn.SiLU(),
                    nn.Linear(fusion_hidden_dim, self.hidden_size),
                )
                for _ in range(dit_depth)
            ]
        )

        scheduler_kwargs = _config_to_dict(scheduler_config)
        scheduler_kwargs["num_inference_steps"] = num_inference_steps
        self.scheduler = FlowMatchingEulerScheduler(**scheduler_kwargs)
        self.training_timestep_sampler = build_training_timestep_sampler(
            training_timestep_sampler_config
        )
        self._initialize_weights()

    def _initialize_weights(self):
        nn.init.normal_(self.branch_embed, std=0.02)
        nn.init.normal_(self.t_embedder.mlp[0].weight, std=0.02)
        nn.init.normal_(self.t_embedder.mlp[2].weight, std=0.02)
        for injector in list(self.semantic_injectors) + list(self.geometry_injectors):
            for layer in injector:
                if isinstance(layer, nn.Linear):
                    nn.init.xavier_uniform_(layer.weight)
                    nn.init.constant_(layer.bias, 0)
            nn.init.zeros_(injector[-1].weight)
            nn.init.zeros_(injector[-1].bias)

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

    def _project_feature_to_tokens(
        self,
        feature_map: Optional[torch.Tensor],
        padded_hw: tuple[int, int],
        grid_hw: tuple[int, int],
        template_tokens: torch.Tensor,
    ) -> torch.Tensor:
        if feature_map is None:
            return torch.zeros_like(template_tokens)

        feature_map = resize_condition_map(feature_map, padded_hw)
        if feature_map.shape[-2:] != grid_hw:
            feature_map = F.interpolate(
                feature_map,
                size=grid_hw,
                mode="bilinear",
                align_corners=False,
            )
        return feature_map.flatten(2).transpose(1, 2)

    def _apply_per_block_injection(
        self,
        tokens: torch.Tensor,
        semantic_tokens: torch.Tensor,
        geometry_tokens: torch.Tensor,
        geometry_mask: Optional[torch.Tensor],
        block_idx: int,
    ) -> torch.Tensor:
        semantic_delta = self.semantic_injectors[block_idx](
            torch.cat([tokens, semantic_tokens], dim=-1)
        )

        if geometry_mask is None:
            geometry_mask_token = torch.zeros(
                tokens.shape[0],
                tokens.shape[1],
                1,
                device=tokens.device,
                dtype=tokens.dtype,
            )
            geometry_delta = torch.zeros_like(tokens)
        else:
            geometry_mask_token = geometry_mask[:, None, None].to(tokens.dtype).expand(
                -1, tokens.shape[1], 1
            )
            geometry_delta = self.geometry_injectors[block_idx](
                torch.cat([tokens, geometry_tokens, geometry_mask_token], dim=-1)
            )
            geometry_delta = geometry_delta * geometry_mask_token

        return tokens + semantic_delta + geometry_delta

    def _predict_vector_field(
        self,
        noisy_latent: torch.Tensor,
        rgb_condition: torch.Tensor,
        timesteps: torch.Tensor,
        semantic_features: Optional[torch.Tensor] = None,
        geometry_features: Optional[torch.Tensor] = None,
        geometry_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        model_input = torch.cat([noisy_latent, rgb_condition], dim=1)
        orig_h, orig_w = model_input.shape[-2:]
        padded_input, (pad_h, pad_w) = self.dit._pad_input(model_input)
        tokens, grid_hw = self.dit.x_embedder(padded_input)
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

        global_condition = self.t_embedder(timesteps) + self.branch_embed.unsqueeze(0)
        padded_hw = padded_input.shape[-2:]
        semantic_tokens = self._project_feature_to_tokens(
            feature_map=semantic_features,
            padded_hw=padded_hw,
            grid_hw=grid_hw,
            template_tokens=tokens,
        )
        geometry_tokens = self._project_feature_to_tokens(
            feature_map=geometry_features,
            padded_hw=padded_hw,
            grid_hw=grid_hw,
            template_tokens=tokens,
        )

        for block_idx, block in enumerate(self.dit.blocks):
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

            tokens = self._apply_per_block_injection(
                tokens=tokens,
                semantic_tokens=semantic_tokens,
                geometry_tokens=geometry_tokens,
                geometry_mask=geometry_mask,
                block_idx=block_idx,
            )

        output_tokens = self.dit.final_layer(tokens, global_condition)
        output = self.dit._unpatchify(output_tokens, grid_hw)
        if pad_h > 0 or pad_w > 0:
            output = output[..., :orig_h, :orig_w]
        return output

    def sample(
        self,
        rgb_condition: torch.Tensor,
        semantic_features: Optional[torch.Tensor] = None,
        geometry_features: Optional[torch.Tensor] = None,
        geometry_mask: Optional[torch.Tensor] = None,
        output_normalizer=None,
    ) -> torch.Tensor:
        batch_size = rgb_condition.shape[0]
        latent_shape = (
            batch_size,
            self.output_dim,
            rgb_condition.shape[-2],
            rgb_condition.shape[-1],
        )
        sample = self._build_initial_latent(
            latent_shape=latent_shape,
            device=rgb_condition.device,
            dtype=rgb_condition.dtype,
        )
        timesteps = self.scheduler.get_timesteps(
            device=rgb_condition.device,
            dtype=rgb_condition.dtype,
        )
        for step_idx in range(self.scheduler.num_inference_steps):
            t_start = timesteps[step_idx]
            t_end = timesteps[step_idx + 1]
            t_batch = torch.full(
                (batch_size,),
                float(t_start),
                device=rgb_condition.device,
                dtype=rgb_condition.dtype,
            )
            vector_field = self._predict_vector_field(
                noisy_latent=sample,
                rgb_condition=rgb_condition,
                timesteps=t_batch,
                semantic_features=semantic_features,
                geometry_features=geometry_features,
                geometry_mask=geometry_mask,
            )
            sample = self.scheduler.step(
                sample=sample,
                vector_field=vector_field,
                delta_t=(t_end - t_start),
            )
        return output_normalizer(sample) if output_normalizer is not None else sample

    def compute_flow_matching_loss(
        self,
        rgb_condition: torch.Tensor,
        target: torch.Tensor,
        target_mask: Optional[torch.Tensor] = None,
        semantic_features: Optional[torch.Tensor] = None,
        geometry_features: Optional[torch.Tensor] = None,
        geometry_mask: Optional[torch.Tensor] = None,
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
            noisy_latent=xt,
            rgb_condition=rgb_condition,
            timesteps=timesteps,
            semantic_features=semantic_features,
            geometry_features=geometry_features,
            geometry_mask=geometry_mask,
        )
        squared_error = (pred_vector_field - target_vector_field).square()
        weighted_error = squared_error * target_mask
        denom = target_mask.sum().clamp(min=1.0)
        return weighted_error.sum() / denom


class AugGeometryObedientDualDiTFlowMatchingDenseHead(
    MidInjectFactorizedDiTFlowMatchingDenseHead
):
    def __init__(
        self,
        feature_head: nn.Module,
        ray_branch_config: Any,
        depth_branch_config: Any,
        depth_condition_config: Any,
        plucker_condition_config: Any,
        confidence_mask_condition_config: Optional[Any] = None,
        auxiliary_output_dim: int = 2,
        condition_config: Optional[dict] = None,
        gradient_checkpointing: bool = False,
        depth_gradient_aux_config: Optional[Any] = None,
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
        )

        ray_input_feature_dim = _config_get(ray_branch_config, "input_feature_dim", None)
        ray_hidden_size = _config_get(ray_branch_config, "hidden_size", 384)
        ray_geometry_hidden_dim = _config_get(
            ray_branch_config,
            "per_block_geometry_projector_dim",
            ray_hidden_size,
        )
        ray_pose_hidden_dim = _config_get(
            ray_branch_config,
            "pose_condition_hidden_dim",
            max(ray_hidden_size // 2, 16),
        )
        self.ray_normalize_per_block_semantic_features = _config_get(
            ray_branch_config,
            "normalize_per_block_semantic_features",
            True,
        )
        self.ray_normalize_per_block_geometry_features = _config_get(
            ray_branch_config,
            "normalize_per_block_geometry_features",
            True,
        )
        self.ray_use_pose_summary_per_block_injection = _config_get(
            ray_branch_config,
            "use_pose_summary_per_block_injection",
            True,
        )
        self.ray_use_world_space_plucker_per_block_injection = _config_get(
            ray_branch_config,
            "use_world_space_plucker_per_block_injection",
            False,
        )

        semantic_groups = _resolve_group_norm_groups(ray_hidden_size)
        self.ray_semantic_projector = nn.Sequential(
            nn.Conv2d(ray_input_feature_dim, ray_hidden_size, kernel_size=1),
            nn.GroupNorm(semantic_groups, ray_hidden_size),
            nn.SiLU(),
            nn.Conv2d(ray_hidden_size, ray_hidden_size, kernel_size=1),
        )
        self.ray_per_block_local_projector = GeometryConditionProjector(
            input_dim=_config_get(ray_branch_config, "condition_input_dim", 3),
            hidden_dim=ray_hidden_size,
            renormalize_input_condition_map=_config_get(
                ray_branch_config,
                "renormalize_input_condition_map",
                True,
            ),
        )
        self.ray_pose_projector = CameraPoseConditionProjector(
            summary_dim=13,
            hidden_dim=ray_pose_hidden_dim,
            output_dim=ray_hidden_size,
            refine_spatial=True,
        )
        if self.ray_use_world_space_plucker_per_block_injection:
            self.ray_per_block_plucker_projector = PluckerConditionProjector(
                input_dim=_config_get(plucker_condition_config, "condition_input_dim", 6),
                hidden_dim=ray_geometry_hidden_dim,
                output_dim=ray_hidden_size,
                fusion_mode=_config_get(
                    ray_branch_config,
                    "plucker_fusion_mode",
                    _config_get(plucker_condition_config, "fusion_mode", "concat_conv"),
                ),
                dir_init_weight=_config_get(
                    ray_branch_config,
                    "plucker_dir_init_weight",
                    _config_get(plucker_condition_config, "dir_init_weight", 1.0),
                ),
                moment_init_weight=_config_get(
                    ray_branch_config,
                    "plucker_moment_init_weight",
                    _config_get(plucker_condition_config, "moment_init_weight", 1.0),
                ),
                learnable_gates=_config_get(
                    ray_branch_config,
                    "learnable_plucker_gates",
                    _config_get(plucker_condition_config, "learnable_gates", False),
                ),
            )
        else:
            self.ray_per_block_plucker_projector = None

        self.ray_branch = RayPerBlockInjectDiTBranch(
            output_dim=3,
            hidden_size=ray_hidden_size,
            dit_depth=_config_get(ray_branch_config, "dit_depth", 8),
            num_heads=_config_get(ray_branch_config, "num_heads", 8),
            patch_size=_config_get(ray_branch_config, "patch_size", 1),
            mlp_ratio=_config_get(ray_branch_config, "mlp_ratio", 4.0),
            num_inference_steps=_config_get(
                ray_branch_config, "num_inference_steps", 1
            ),
            scheduler_config=_config_get(ray_branch_config, "scheduler_config", None),
            gradient_checkpointing=_config_get(
                ray_branch_config,
                "gradient_checkpointing",
                gradient_checkpointing,
            ),
            use_xformers_attention=_config_get(
                ray_branch_config, "use_xformers_attention", False
            ),
            qk_norm=_config_get(ray_branch_config, "qk_norm", False),
            rope_frequency=_config_get(ray_branch_config, "rope_frequency", 0.0),
            fused_attn=_config_get(ray_branch_config, "fused_attn", True),
            timestep_frequency_embedding_size=_config_get(
                ray_branch_config,
                "timestep_frequency_embedding_size",
                256,
            ),
            condition_input_dim=_config_get(
                ray_branch_config,
                "condition_input_dim",
                3,
            ),
            use_random_latent_init=_config_get(
                ray_branch_config,
                "use_random_latent_init",
                True,
            ),
            train_latent_init_mode=_config_get(
                ray_branch_config,
                "train_latent_init_mode",
                None,
            ),
            eval_latent_init_mode=_config_get(
                ray_branch_config,
                "eval_latent_init_mode",
                None,
            ),
            fixed_latent_seed=_config_get(ray_branch_config, "fixed_latent_seed", 3407),
            training_timestep_sampler_config=_config_get(
                ray_branch_config,
                "training_timestep_sampler",
                None,
            ),
            per_block_fusion_hidden_dim=_config_get(
                ray_branch_config,
                "per_block_fusion_hidden_dim",
                ray_hidden_size * 2,
            ),
        )

        depth_hidden_size = _config_get(depth_branch_config, "hidden_size", 384)
        depth_geometry_hidden_dim = _config_get(
            depth_branch_config,
            "mid_geometry_projector_dim",
            depth_hidden_size,
        )
        self.depth_use_depth_input_mid_injection = _config_get(
            depth_branch_config,
            "use_depth_input_mid_injection",
            True,
        )
        self.depth_use_pose_summary_mid_injection = _config_get(
            depth_branch_config,
            "use_pose_summary_mid_injection",
            True,
        )
        self.depth_pose_projector = CameraPoseConditionProjector(
            summary_dim=13,
            hidden_dim=_config_get(
                depth_branch_config,
                "pose_condition_hidden_dim",
                depth_geometry_hidden_dim,
            ),
            output_dim=depth_hidden_size,
            refine_spatial=True,
        )
        self.depth_map_projector = DepthMapConditionProjector(
            hidden_dim=_config_get(
                depth_branch_config,
                "depth_input_condition_hidden_dim",
                depth_geometry_hidden_dim,
            ),
            output_dim=depth_hidden_size,
        )

    def _build_rgb_condition(
        self,
        views,
        target_hw: tuple[int, int],
        dtype: torch.dtype,
        device: torch.device,
    ) -> torch.Tensor:
        rgb_conditions = []
        for view in views:
            image = view["img"].to(device=device, dtype=dtype)
            data_norm_type = view["data_norm_type"]
            if isinstance(data_norm_type, list):
                if len(data_norm_type) == 0:
                    raise ValueError("data_norm_type list is empty.")
                norm_type = data_norm_type[0]
            else:
                norm_type = data_norm_type

            if norm_type == "identity":
                rgb = image
            else:
                if norm_type not in IMAGE_NORMALIZATION_DICT:
                    raise ValueError(f"Unsupported image normalization type: {norm_type}")
                img_norm = IMAGE_NORMALIZATION_DICT[norm_type]
                mean = img_norm.mean.to(device=device, dtype=dtype)[None, :, None, None]
                std = img_norm.std.to(device=device, dtype=dtype)[None, :, None, None]
                rgb = image * std + mean

            rgb = rgb.clamp(min=0.0, max=1.0) - 0.5
            if tuple(rgb.shape[-2:]) != tuple(target_hw):
                rgb = F.interpolate(
                    rgb,
                    size=target_hw,
                    mode="bilinear",
                    align_corners=False,
                )
            rgb_conditions.append(rgb)

        return torch.cat(rgb_conditions, dim=0)

    def _build_ray_per_block_features(
        self,
        dense_features: torch.Tensor,
        views,
        plucker_condition_map: torch.Tensor,
        plucker_cond_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        semantic_features = self.ray_semantic_projector(dense_features)
        if self.ray_normalize_per_block_semantic_features:
            semantic_features = _normalize_feature_map(semantic_features)

        ray_condition_output = build_ray_condition_batch(
            views=views,
            dtype=dense_features.dtype,
            device=dense_features.device,
            prefer_input_ray_directions=self.prefer_input_ray_directions,
            build_ray_from_intrinsics_if_missing=self.build_ray_from_intrinsics_if_missing,
            null_condition_strategy=self.null_condition_strategy,
        )
        ray_condition_mask = resolve_condition_mask(
            condition_available=ray_condition_output.calibration_cond_mask,
            cfg_config=self.condition_config,
            training=self.training,
        )
        geometry_parts = [
            self.ray_per_block_local_projector(
                condition_map=ray_condition_output.condition_map,
                calibration_cond_mask=ray_condition_mask,
                target_hw=dense_features.shape[-2:],
            )
        ]
        combined_mask = ray_condition_mask

        if self.ray_use_pose_summary_per_block_injection:
            pose_summary_output = build_camera_pose_summary_batch(
                views=views,
                dtype=dense_features.dtype,
                device=dense_features.device,
            )
            pose_mask = resolve_condition_mask(
                condition_available=pose_summary_output.calibration_cond_mask,
                cfg_config=self.condition_config,
                training=self.training,
            )
            pose_features = self.ray_pose_projector(
                summary_vector=pose_summary_output.summary_vector,
                calibration_cond_mask=pose_mask,
                target_hw=dense_features.shape[-2:],
            )
            geometry_parts.append(pose_features)
            combined_mask = combined_mask | pose_mask

        if (
            self.ray_use_world_space_plucker_per_block_injection
            and self.ray_per_block_plucker_projector is not None
        ):
            plucker_features = self.ray_per_block_plucker_projector(
                condition_map=plucker_condition_map,
                calibration_cond_mask=plucker_cond_mask,
                target_hw=dense_features.shape[-2:],
            )
            geometry_parts.append(plucker_features)
            combined_mask = combined_mask | plucker_cond_mask

        geometry_features = torch.stack(geometry_parts, dim=0).mean(dim=0)
        if self.ray_normalize_per_block_geometry_features:
            geometry_features = _normalize_feature_map(geometry_features)

        return semantic_features, geometry_features, combined_mask

    def _build_depth_mid_injection_features(
        self,
        dense_features: torch.Tensor,
        views,
        plucker_condition_map: torch.Tensor,
        plucker_cond_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        semantic_mid = self.depth_mid_semantic_projector(dense_features)
        if self.depth_normalize_mid_semantic_features:
            semantic_mid = _normalize_feature_map(semantic_mid)

        geometry_parts = []
        target_hw = dense_features.shape[-2:]
        if self.depth_use_local_ray_mid_injection:
            ray_condition_output = build_ray_condition_batch(
                views=views,
                dtype=dense_features.dtype,
                device=dense_features.device,
                prefer_input_ray_directions=self.prefer_input_ray_directions,
                build_ray_from_intrinsics_if_missing=self.build_ray_from_intrinsics_if_missing,
                null_condition_strategy=self.null_condition_strategy,
            )
            ray_local_mask = resolve_condition_mask(
                condition_available=ray_condition_output.calibration_cond_mask,
                cfg_config=self.condition_config,
                training=self.training,
            )
            ray_mid = self.depth_mid_ray_projector(
                condition_map=ray_condition_output.condition_map,
                calibration_cond_mask=ray_local_mask,
                target_hw=target_hw,
            )
            geometry_parts.append(ray_mid)

        if self.depth_use_intrinsics_summary_mid_injection:
            intrinsics_summary_output = build_intrinsics_summary_batch(
                views=views,
                dtype=dense_features.dtype,
                device=dense_features.device,
            )
            intrinsics_mask = resolve_condition_mask(
                condition_available=intrinsics_summary_output.calibration_cond_mask,
                cfg_config=self.condition_config,
                training=self.training,
            )
            intrinsics_mid = self.depth_mid_intrinsics_projector(
                summary_vector=intrinsics_summary_output.summary_vector,
                calibration_cond_mask=intrinsics_mask,
                target_hw=target_hw,
            )
            geometry_parts.append(intrinsics_mid)

        if self.depth_use_depth_input_mid_injection:
            depth_condition_output = build_depth_map_condition_batch(
                views=views,
                dtype=dense_features.dtype,
                device=dense_features.device,
            )
            depth_input_mask = resolve_condition_mask(
                condition_available=depth_condition_output.calibration_cond_mask,
                cfg_config=self.condition_config,
                training=self.training,
            )
            depth_mid = self.depth_map_projector(
                depth_map=depth_condition_output.depth_map,
                valid_mask=depth_condition_output.valid_mask,
                calibration_cond_mask=depth_input_mask,
                target_hw=target_hw,
            )
            geometry_parts.append(depth_mid)

        if self.depth_use_pose_summary_mid_injection:
            pose_summary_output = build_camera_pose_summary_batch(
                views=views,
                dtype=dense_features.dtype,
                device=dense_features.device,
            )
            pose_mask = resolve_condition_mask(
                condition_available=pose_summary_output.calibration_cond_mask,
                cfg_config=self.condition_config,
                training=self.training,
            )
            pose_mid = self.depth_pose_projector(
                summary_vector=pose_summary_output.summary_vector,
                calibration_cond_mask=pose_mask,
                target_hw=target_hw,
            )
            geometry_parts.append(pose_mid)

        if (
            self.depth_use_world_space_plucker_mid_injection
            and self.depth_mid_plucker_projector is not None
        ):
            plucker_mid = self.depth_mid_plucker_projector(
                condition_map=plucker_condition_map,
                calibration_cond_mask=plucker_cond_mask,
                target_hw=target_hw,
            )
            geometry_parts.append(plucker_mid)

        if len(geometry_parts) == 0:
            geometry_mid = torch.zeros_like(semantic_mid)
        else:
            geometry_mid = torch.stack(geometry_parts, dim=0).mean(dim=0)

        if self.depth_normalize_mid_geometry_features:
            geometry_mid = _normalize_feature_map(geometry_mid)

        return semantic_mid, geometry_mid

    def forward(self, prediction_head_input, views=None) -> GenerativeDenseHeadOutputV8:
        feature_head_output = self.feature_head(prediction_head_input)
        dense_features = self._extract_feature_map(feature_head_output)
        target_output_shape = getattr(
            prediction_head_input,
            "target_output_shape",
            None,
        )

        plucker_condition_output = self._build_plucker_condition_output(
            dense_features=dense_features,
            views=views,
        )
        plucker_cond_mask = resolve_condition_mask(
            condition_available=plucker_condition_output.calibration_cond_mask,
            cfg_config=self.condition_config,
            training=self.training,
        )
        ray_features, _, ray_condition_mask = self._build_ray_features_and_conditions(
            dense_features=dense_features,
            views=views,
            plucker_condition_map=plucker_condition_output.condition_map,
            plucker_condition_available=plucker_condition_output.calibration_cond_mask,
            plucker_cond_mask=plucker_cond_mask,
        )
        rgb_condition = self._build_rgb_condition(
            views=views,
            target_hw=(dense_features.shape[-2], dense_features.shape[-1]),
            dtype=dense_features.dtype,
            device=dense_features.device,
        )
        ray_semantic_features, ray_geometry_features, ray_geometry_mask = (
            self._build_ray_per_block_features(
                dense_features=dense_features,
                views=views,
                plucker_condition_map=plucker_condition_output.condition_map,
                plucker_cond_mask=plucker_cond_mask,
            )
        )
        predicted_ray_dirs = self.ray_branch.sample(
            rgb_condition=rgb_condition,
            semantic_features=ray_semantic_features,
            geometry_features=ray_geometry_features,
            geometry_mask=ray_geometry_mask,
            output_normalizer=self._normalize_ray_dirs,
        )

        depth_semantic_mid, depth_geometry_mid = self._build_depth_mid_injection_features(
            dense_features=dense_features,
            views=views,
            plucker_condition_map=plucker_condition_output.condition_map,
            plucker_cond_mask=plucker_cond_mask,
        )
        predicted_depth_raw = self.depth_branch.sample(
            rgb_condition=rgb_condition,
            mid_semantic_features=depth_semantic_mid,
            mid_geometry_features=depth_geometry_mid,
        )

        conf_features = ray_features
        if self.use_plucker_for_confidence_mask:
            conf_plucker_features = self.confidence_mask_plucker_projector(
                condition_map=plucker_condition_output.condition_map,
                calibration_cond_mask=plucker_cond_mask,
                target_hw=dense_features.shape[-2:],
            )
            conf_features = _inject_with_mask(
                base_features=ray_features,
                condition_features=conf_plucker_features,
                condition_mask=plucker_cond_mask,
                injector=self.confidence_mask_injector,
            )
        auxiliary_channels = self.confidence_mask_head(conf_features)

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
            ray_target, ray_mask, depth_target, depth_mask = self._build_gt_targets(
                views=views,
                target_hw=dense_features.shape[-2:],
                device=dense_features.device,
                dtype=dense_features.dtype,
            )
            if ray_target is not None:
                ray_fm_loss = self.ray_branch.compute_flow_matching_loss(
                    rgb_condition=rgb_condition,
                    target=ray_target,
                    target_mask=ray_mask,
                    semantic_features=ray_semantic_features,
                    geometry_features=ray_geometry_features,
                    geometry_mask=ray_geometry_mask,
                )
                depth_fm_loss = self.depth_branch.compute_flow_matching_loss(
                    rgb_condition=rgb_condition,
                    target=depth_target,
                    target_mask=depth_mask,
                    mid_semantic_features=depth_semantic_mid,
                    mid_geometry_features=depth_geometry_mid,
                )
                total_fm_loss = (
                    self.ray_fm_loss_weight * ray_fm_loss
                    + self.depth_fm_loss_weight * depth_fm_loss
                )
                if self.depth_gradient_aux_enabled:
                    depth_gradient_loss = _compute_multiscale_gradient_loss(
                        prediction=predicted_depth_raw,
                        target=depth_target,
                        mask=depth_mask,
                        num_scales=self.depth_gradient_aux_num_scales,
                    )

        combined_cond_mask = ray_geometry_mask
        if combined_cond_mask is None:
            combined_cond_mask = ray_condition_mask
        if combined_cond_mask is None:
            combined_cond_mask = plucker_cond_mask

        return GenerativeDenseHeadOutputV8(
            decoded_channels=dense_raw_output,
            flow_matching_loss=total_fm_loss,
            calibration_cond_ratio=combined_cond_mask.float().mean(),
            ray_flow_matching_loss=ray_fm_loss,
            depth_flow_matching_loss=depth_fm_loss,
            depth_gradient_loss=depth_gradient_loss,
        )
