from __future__ import annotations

from typing import Any

import torch
import torch.nn.functional as F

from mapanything.models.mapanything.generative_head.cfg_utils import (
    CFGGuidanceConfig,
    ConditionDropConfig,
    resolve_condition_mask,
)
from mapanything.models.mapanything.generative_head.head_fm_dense import (
    _config_get,
    _config_to_dict,
)
from mapanything.models.mapanything.generative_head.head_fm_dense_v10 import (
    _compute_multiscale_gradient_loss,
)
from mapanything.models.mapanything.generative_head.head_fm_dense_v12 import (
    CalibrationDepthUNetFlowMatchingDenseHead,
)
from mapanything.models.mapanything.generative_head.head_fm_dense_v8 import (
    GenerativeDenseHeadOutputV8,
)
from mapanything.models.mapanything.generative_head.ray_condition import (
    build_ray_condition_batch,
)
from mapanything.models.mapanything.generative_head.depth_map_condition import (
    build_depth_map_condition_batch,
)


class CalibrationDepthUNetFlowMatchingDenseHeadV13(
    CalibrationDepthUNetFlowMatchingDenseHead
):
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
        )

        base_cfg = _config_to_dict(_config_get(condition_config, "cfg", condition_config))
        ray_cfg = dict(base_cfg)
        ray_cfg["train_condition_dropout_prob"] = _config_get(
            ray_branch_config,
            "ray_cond_dropout_prob",
            ray_cfg.get("train_condition_dropout_prob", 0.0),
        )
        depth_cfg = dict(base_cfg)
        depth_cfg["train_condition_dropout_prob"] = _config_get(
            depth_branch_config,
            "depth_cond_dropout_prob",
            depth_cfg.get("train_condition_dropout_prob", 0.0),
        )
        self.ray_condition_config = ConditionDropConfig(**ray_cfg)
        self.depth_condition_config = ConditionDropConfig(**depth_cfg)

        guidance_cfg = _config_to_dict(cfg_guidance_config)
        self.cfg_guidance_config = CFGGuidanceConfig(**guidance_cfg)

    def _build_ray_geometry(
        self,
        dense_features: torch.Tensor,
        views,
        force_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        ray_condition_output = build_ray_condition_batch(
            views=views,
            dtype=dense_features.dtype,
            device=dense_features.device,
            prefer_input_ray_directions=self.prefer_input_ray_directions,
            build_ray_from_intrinsics_if_missing=self.build_ray_from_intrinsics_if_missing,
            null_condition_strategy=self.null_condition_strategy,
        )
        condition_available = ray_condition_output.calibration_cond_mask
        if force_mask is None:
            ray_mask = resolve_condition_mask(
                condition_available=condition_available,
                cfg_config=self.ray_condition_config,
                training=self.training,
            )
        else:
            ray_mask = force_mask.to(device=condition_available.device, dtype=torch.bool)
            ray_mask = ray_mask & condition_available
        ray_geometry = self.ray_geometry_projector(
            condition_map=ray_condition_output.condition_map,
            calibration_cond_mask=ray_mask,
            target_hw=dense_features.shape[-2:],
        )
        return ray_geometry, ray_mask

    def _build_depth_features(
        self,
        dense_features: torch.Tensor,
        views,
        force_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        geo_features = self.depth_geo_feature_projector(dense_features)
        depth_condition_output = build_depth_map_condition_batch(
            views=views,
            dtype=dense_features.dtype,
            device=dense_features.device,
        )
        condition_available = depth_condition_output.calibration_cond_mask
        if force_mask is None:
            depth_mask = resolve_condition_mask(
                condition_available=condition_available,
                cfg_config=self.depth_condition_config,
                training=self.training,
            )
        else:
            depth_mask = force_mask.to(
                device=condition_available.device, dtype=torch.bool
            )
            depth_mask = depth_mask & condition_available
        geometry_features = self.depth_condition_projector(
            depth_map=depth_condition_output.depth_map,
            valid_mask=depth_condition_output.valid_mask,
            calibration_cond_mask=depth_mask,
            target_hw=dense_features.shape[-2:],
        )
        return geo_features, geometry_features, depth_mask

    def _build_branch_cfg(self, guidance_scale: float) -> CFGGuidanceConfig:
        return CFGGuidanceConfig(
            enabled=self.cfg_guidance_config.cfg_inference_enabled,
            cfg_inference_enabled=self.cfg_guidance_config.cfg_inference_enabled,
            guidance_scale=guidance_scale,
            share_noisy_latent=self.cfg_guidance_config.share_noisy_latent,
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
