from __future__ import annotations

from typing import Any

import torch
import torch.nn.functional as F

from mapanything.models.mapanything.generative_head.cfg_utils import (
    resolve_condition_mask,
)
from mapanything.models.mapanything.generative_head.depth_map_condition import (
    build_depth_map_condition_batch,
)
from mapanything.models.mapanything.generative_head.head_fm_dense import _config_get
from mapanything.models.mapanything.generative_head.head_fm_dense_v10 import (
    _compute_multiscale_gradient_loss,
)
from mapanything.models.mapanything.generative_head.head_fm_dense_v13 import (
    CalibrationDepthUNetFlowMatchingDenseHeadV13,
)
from mapanything.models.mapanything.generative_head.head_fm_dense_v8 import (
    GenerativeDenseHeadOutputV8,
)
from mapanything.models.mapanything.generative_head.unet_fm_branch import (
    DepthUNetFMBranch,
)


class CalibrationDepthUNetFlowMatchingDenseHeadV15(
    CalibrationDepthUNetFlowMatchingDenseHeadV13
):
    """
    v15 removes the direct RGB shortcut from the depth branch.

    Depth prediction now receives:
    - latent
    - shared dense features
    - depth condition features

    This is a more symmetric design relative to the ray branch and removes the
    raw-RGB shortcut that may reduce depth-condition obedience.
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

        shared_feature_dim = _config_get(ray_branch_config, "input_feature_dim", None)
        depth_input_feature_dim = _config_get(
            depth_branch_config, "input_feature_dim", None
        )
        if shared_feature_dim is None or depth_input_feature_dim is None:
            raise ValueError(
                "v15 head requires input_feature_dim for both ray and depth branches."
            )

        if depth_input_feature_dim != shared_feature_dim:
            raise ValueError(
                "v15 expects depth_branch.input_feature_dim to match the shared "
                f"dense feature dim. Got depth={depth_input_feature_dim}, "
                f"shared={shared_feature_dim}."
            )
        depth_condition_dim = _config_get(depth_branch_config, "geometry_feature_dim", 32)
        self.depth_geo_feature_projector = None
        self.depth_branch = DepthUNetFMBranch(
            input_feature_dim=depth_input_feature_dim,
            output_dim=1,
            semantic_feature_dim=0,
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

    def _build_depth_geometry(
        self,
        dense_features: torch.Tensor,
        views,
        force_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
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
        depth_geometry = self.depth_condition_projector(
            depth_map=depth_condition_output.depth_map,
            valid_mask=depth_condition_output.valid_mask,
            calibration_cond_mask=depth_mask,
            target_hw=dense_features.shape[-2:],
        )
        return depth_geometry, depth_mask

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

        depth_geometry, depth_mask = self._build_depth_geometry(
            dense_features=dense_features,
            views=views,
        )
        depth_uncond_geometry = None
        depth_uncond_mask = None
        if use_depth_cfg:
            depth_uncond_geometry, depth_uncond_mask = self._build_depth_geometry(
                dense_features=dense_features,
                views=views,
                force_mask=torch.zeros_like(depth_mask),
            )
        predicted_depth_raw = self.depth_branch.sample(
            input_features=dense_features,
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
                    input_features=dense_features,
                    target=depth_target,
                    target_mask=depth_mask_target,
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
