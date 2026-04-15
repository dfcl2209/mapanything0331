from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from mapanything.models.mapanything.generative_head.cfg_utils import (
    resolve_condition_mask,
)
from mapanything.models.mapanything.generative_head.cond_projector import (
    GeometryConditionProjector,
)
from mapanything.models.mapanything.generative_head.depth_intrinsics_condition import (
    _resolve_group_norm_groups,
)
from mapanything.models.mapanything.generative_head.depth_map_condition import (
    DepthMapConditionProjector,
    build_depth_map_condition_batch,
)
from mapanything.models.mapanything.generative_head.head_fm_dense import _config_get
from mapanything.models.mapanything.generative_head.head_fm_dense_v8 import (
    GenerativeDenseHeadOutputV8,
)
from mapanything.models.mapanything.generative_head.head_fm_dense_v10 import (
    MidInjectFactorizedDiTFlowMatchingDenseHead,
    _compute_multiscale_gradient_loss,
)
from mapanything.models.mapanything.generative_head.ray_condition import (
    build_ray_condition_batch,
)
from mapanything.models.mapanything.generative_head.unet_fm_branch import (
    DepthUNetFMBranch,
    RayUNetFMBranch,
)
from uniception.models.encoders.image_normalizations import IMAGE_NORMALIZATION_DICT


class CalibrationDepthUNetFlowMatchingDenseHead(
    MidInjectFactorizedDiTFlowMatchingDenseHead
):
    def __init__(
        self,
        feature_head: nn.Module,
        ray_branch_config: Any,
        depth_branch_config: Any,
        depth_condition_config: Any,
        plucker_condition_config: Any,
        confidence_mask_condition_config: Any | None = None,
        auxiliary_output_dim: int = 2,
        condition_config: dict | None = None,
        gradient_checkpointing: bool = False,
        depth_gradient_aux_config: Any | None = None,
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
        shared_feature_dim = ray_input_feature_dim
        depth_input_feature_dim = _config_get(
            depth_branch_config, "input_feature_dim", None
        )
        if ray_input_feature_dim is None or depth_input_feature_dim is None:
            raise ValueError("v12 head requires input_feature_dim for ray and depth branches.")

        ray_condition_dim = _config_get(
            ray_branch_config, "condition_projector_dim", 32
        )
        depth_condition_dim = _config_get(depth_branch_config, "geometry_feature_dim", 32)
        depth_geo_feature_dim = _config_get(depth_branch_config, "geo_feature_dim", 32)

        # Remove unused v8/v10/v11 branch modules from the registry so only the v12
        # trainable surface remains.
        self.ray_dense_fuser = None
        self.ray_plucker_projector = None
        self.ray_plucker_injector = None
        self.depth_mid_semantic_projector = None
        self.depth_mid_ray_projector = None
        self.depth_mid_intrinsics_projector = None
        self.depth_mid_plucker_projector = None
        self.depth_branch = None
        self.ray_branch = None
        self.use_plucker_for_confidence_mask = False
        self.confidence_mask_plucker_projector = None
        self.confidence_mask_injector = None

        self.ray_geometry_projector = GeometryConditionProjector(
            input_dim=_config_get(ray_branch_config, "condition_input_dim", 3),
            hidden_dim=ray_condition_dim,
            renormalize_input_condition_map=_config_get(
                ray_branch_config,
                "renormalize_input_condition_map",
                True,
            ),
        )
        self.ray_branch = RayUNetFMBranch(
            input_feature_dim=ray_input_feature_dim,
            output_dim=3,
            semantic_feature_dim=0,
            condition_feature_dim=ray_condition_dim,
            hidden_size=_config_get(ray_branch_config, "hidden_size", 64),
            channel_multipliers=_config_get(
                ray_branch_config, "channel_multipliers", (1, 2)
            ),
            timestep_frequency_embedding_size=_config_get(
                ray_branch_config,
                "timestep_frequency_embedding_size",
                64,
            ),
            num_inference_steps=_config_get(
                ray_branch_config, "num_inference_steps", 1
            ),
            scheduler_config=_config_get(ray_branch_config, "scheduler_config", None),
            gradient_checkpointing=_config_get(
                ray_branch_config,
                "gradient_checkpointing",
                gradient_checkpointing,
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
            training_timestep_sampler_config=_config_get(
                ray_branch_config, "training_timestep_sampler", None
            ),
            normalize_condition_features=_config_get(
                ray_branch_config, "normalize_condition_features", False
            ),
        )

        geo_groups = _resolve_group_norm_groups(depth_geo_feature_dim)
        self.depth_geo_feature_projector = nn.Sequential(
            nn.Conv2d(shared_feature_dim, depth_geo_feature_dim, kernel_size=1),
            nn.GroupNorm(geo_groups, depth_geo_feature_dim),
            nn.SiLU(),
            nn.Conv2d(depth_geo_feature_dim, depth_geo_feature_dim, kernel_size=1),
        )
        self.depth_condition_projector = DepthMapConditionProjector(
            hidden_dim=_config_get(
                depth_branch_config,
                "depth_input_condition_hidden_dim",
                depth_condition_dim,
            ),
            output_dim=depth_condition_dim,
        )
        self.depth_branch = DepthUNetFMBranch(
            input_feature_dim=depth_input_feature_dim,
            output_dim=1,
            semantic_feature_dim=depth_geo_feature_dim,
            condition_feature_dim=depth_condition_dim,
            hidden_size=_config_get(depth_branch_config, "hidden_size", 64),
            channel_multipliers=_config_get(
                depth_branch_config, "channel_multipliers", (1, 2)
            ),
            timestep_frequency_embedding_size=_config_get(
                depth_branch_config,
                "timestep_frequency_embedding_size",
                64,
            ),
            num_inference_steps=_config_get(
                depth_branch_config, "num_inference_steps", 1
            ),
            scheduler_config=_config_get(
                depth_branch_config, "scheduler_config", None
            ),
            gradient_checkpointing=_config_get(
                depth_branch_config,
                "gradient_checkpointing",
                gradient_checkpointing,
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
            fixed_latent_seed=_config_get(
                depth_branch_config, "fixed_latent_seed", 3407
            ),
            training_timestep_sampler_config=_config_get(
                depth_branch_config, "training_timestep_sampler", None
            ),
            normalize_condition_features=_config_get(
                depth_branch_config, "normalize_condition_features", False
            ),
        )

    def _build_ray_geometry(
        self,
        dense_features: torch.Tensor,
        views,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        ray_condition_output = build_ray_condition_batch(
            views=views,
            dtype=dense_features.dtype,
            device=dense_features.device,
            prefer_input_ray_directions=self.prefer_input_ray_directions,
            build_ray_from_intrinsics_if_missing=self.build_ray_from_intrinsics_if_missing,
            null_condition_strategy=self.null_condition_strategy,
        )
        ray_mask = resolve_condition_mask(
            condition_available=ray_condition_output.calibration_cond_mask,
            cfg_config=self.condition_config,
            training=self.training,
        )
        ray_geometry = self.ray_geometry_projector(
            condition_map=ray_condition_output.condition_map,
            calibration_cond_mask=ray_mask,
            target_hw=dense_features.shape[-2:],
        )
        return ray_geometry, ray_mask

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

    def _build_depth_features(
        self,
        dense_features: torch.Tensor,
        views,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        geo_features = self.depth_geo_feature_projector(dense_features)
        depth_condition_output = build_depth_map_condition_batch(
            views=views,
            dtype=dense_features.dtype,
            device=dense_features.device,
        )
        depth_mask = resolve_condition_mask(
            condition_available=depth_condition_output.calibration_cond_mask,
            cfg_config=self.condition_config,
            training=self.training,
        )
        geometry_features = self.depth_condition_projector(
            depth_map=depth_condition_output.depth_map,
            valid_mask=depth_condition_output.valid_mask,
            calibration_cond_mask=depth_mask,
            target_hw=dense_features.shape[-2:],
        )
        return geo_features, geometry_features, depth_mask

    def forward(self, prediction_head_input, views=None) -> GenerativeDenseHeadOutputV8:
        feature_head_output = self.feature_head(prediction_head_input)
        dense_features = self._extract_feature_map(feature_head_output)
        target_output_shape = getattr(prediction_head_input, "target_output_shape", None)

        ray_geometry, ray_mask = self._build_ray_geometry(
            dense_features=dense_features,
            views=views,
        )
        predicted_ray_dirs = self.ray_branch.sample(
            input_features=dense_features,
            condition_features=ray_geometry,
            condition_mask=ray_mask,
            output_normalizer=self._normalize_ray_dirs,
        )

        depth_geo_features, depth_geometry, depth_mask = self._build_depth_features(
            dense_features=dense_features,
            views=views,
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
        )

        auxiliary_channels = self.confidence_mask_head(dense_features)
        dense_raw_output = torch.cat(
            [predicted_ray_dirs, predicted_depth_raw, auxiliary_channels], dim=1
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
