from typing import Any, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from mapanything.models.mapanything.generative_head.cfg_utils import (
    resolve_condition_mask,
)
from mapanything.models.mapanything.generative_head.head_fm_dense import _config_get
from mapanything.models.mapanything.generative_head.head_fm_dense_v8 import (
    GenerativeDenseHeadOutputV8,
    _compute_multiscale_gradient_loss,
)
from mapanything.models.mapanything.generative_head.head_fm_dense_v10 import (
    MidInjectFactorizedDiTFlowMatchingDenseHead,
    _inject_with_mask,
)
from mapanything.models.mapanything.generative_head.depth_intrinsics_condition import (
    _resolve_group_norm_groups,
)


class RayRegressionHead(nn.Module):
    def __init__(
        self,
        input_feature_dim: int,
        hidden_dim: int = 128,
        output_dim: int = 3,
        num_blocks: int = 2,
    ):
        super().__init__()
        groups = _resolve_group_norm_groups(hidden_dim)
        layers = [
            nn.Conv2d(input_feature_dim, hidden_dim, kernel_size=3, padding=1),
            nn.GroupNorm(groups, hidden_dim),
            nn.SiLU(),
        ]
        for _ in range(max(int(num_blocks) - 1, 0)):
            layers.extend(
                [
                    nn.Conv2d(hidden_dim, hidden_dim, kernel_size=3, padding=1),
                    nn.GroupNorm(groups, hidden_dim),
                    nn.SiLU(),
                ]
            )
        layers.append(nn.Conv2d(hidden_dim, output_dim, kernel_size=1))
        self.head = nn.Sequential(*layers)

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        return self.head(features)

    def sample(
        self,
        features: torch.Tensor,
        output_normalizer=None,
    ) -> torch.Tensor:
        prediction = self(features)
        if output_normalizer is not None:
            prediction = output_normalizer(prediction)
        return prediction

    def compute_regression_loss(
        self,
        features: torch.Tensor,
        target: torch.Tensor,
        target_mask: Optional[torch.Tensor] = None,
        output_normalizer=None,
    ) -> torch.Tensor:
        prediction = self.sample(features, output_normalizer=output_normalizer)
        if target_mask is None:
            target_mask = torch.ones_like(target)

        abs_error = torch.abs(prediction - target) * target_mask
        per_pixel_error = abs_error.sum(dim=1, keepdim=True)
        pixel_mask = target_mask.amax(dim=1, keepdim=True)
        denom = pixel_mask.sum().clamp(min=1.0)
        return per_pixel_error.sum() / denom


class MidInjectHybridRayRegressionDiTFlowMatchingDenseHead(
    MidInjectFactorizedDiTFlowMatchingDenseHead
):
    def __init__(
        self,
        feature_head: nn.Module,
        ray_branch_config: Any,
        ray_regressor_head_config: Any,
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

        ray_input_feature_dim = _config_get(
            ray_regressor_head_config,
            "input_feature_dim",
            _config_get(ray_branch_config, "input_feature_dim", None),
        )
        self.ray_regression_loss_weight = _config_get(
            ray_regressor_head_config,
            "loss_weight",
            1.0,
        )
        self.ray_regressor_head = RayRegressionHead(
            input_feature_dim=ray_input_feature_dim,
            hidden_dim=_config_get(ray_regressor_head_config, "hidden_dim", 128),
            output_dim=_config_get(ray_regressor_head_config, "output_dim", 3),
            num_blocks=_config_get(ray_regressor_head_config, "num_blocks", 2),
        )
        # Drop the FM ray branch so this variant stays structurally focused on depth FM.
        self.ray_branch = None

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
        predicted_ray_dirs = self.ray_regressor_head.sample(
            features=ray_features,
            output_normalizer=self._normalize_ray_dirs,
        )

        depth_semantic_mid, depth_geometry_mid = self._build_depth_mid_injection_features(
            dense_features=dense_features,
            views=views,
            plucker_condition_map=plucker_condition_output.condition_map,
            plucker_cond_mask=plucker_cond_mask,
        )
        depth_rgb_condition = self._build_depth_rgb_condition(
            views=views,
            target_hw=(dense_features.shape[-2], dense_features.shape[-1]),
            dtype=dense_features.dtype,
            device=dense_features.device,
        )
        predicted_depth_raw = self.depth_branch.sample(
            rgb_condition=depth_rgb_condition,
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

        ray_regression_loss = None
        depth_fm_loss = None
        depth_gradient_loss = None
        total_aux_loss = None
        if views is not None and self.training:
            ray_target, ray_mask, depth_target, depth_mask = self._build_gt_targets(
                views=views,
                target_hw=dense_features.shape[-2:],
                device=dense_features.device,
                dtype=dense_features.dtype,
            )
            if ray_target is not None:
                ray_regression_loss = self.ray_regressor_head.compute_regression_loss(
                    features=ray_features,
                    target=ray_target,
                    target_mask=ray_mask,
                    output_normalizer=self._normalize_ray_dirs,
                )
                depth_fm_loss = self.depth_branch.compute_flow_matching_loss(
                    rgb_condition=depth_rgb_condition,
                    target=depth_target,
                    target_mask=depth_mask,
                    mid_semantic_features=depth_semantic_mid,
                    mid_geometry_features=depth_geometry_mid,
                )
                total_aux_loss = (
                    self.ray_regression_loss_weight * ray_regression_loss
                    + self.depth_fm_loss_weight * depth_fm_loss
                )
                if self.depth_gradient_aux_enabled:
                    depth_gradient_loss = _compute_multiscale_gradient_loss(
                        prediction=predicted_depth_raw,
                        target=depth_target,
                        mask=depth_mask,
                        num_scales=self.depth_gradient_aux_num_scales,
                    )

        combined_cond_mask = ray_condition_mask
        if combined_cond_mask is None:
            combined_cond_mask = plucker_cond_mask

        return GenerativeDenseHeadOutputV8(
            decoded_channels=dense_raw_output,
            flow_matching_loss=total_aux_loss,
            calibration_cond_ratio=combined_cond_mask.float().mean(),
            ray_regression_loss=ray_regression_loss,
            depth_flow_matching_loss=depth_fm_loss,
            depth_gradient_loss=depth_gradient_loss,
        )
