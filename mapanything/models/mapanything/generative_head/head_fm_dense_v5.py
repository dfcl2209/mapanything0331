from typing import Any, Optional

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
from mapanything.models.mapanything.generative_head.depth_intrinsics_condition import (
    DepthIntrinsicsConditionProjector,
    build_intrinsics_summary_batch,
)
from mapanything.models.mapanything.generative_head.head_fm_dense import (
    FlowMatchingLatentBranch,
    GenerativeDenseHeadOutput,
    IntrinsicAwareFlowMatchingDenseHead,
    _config_get,
    _config_to_dict,
)
from mapanything.models.mapanything.generative_head.ray_condition import (
    build_ray_condition_batch,
)


class IntrinsicsControlledFactorizedFlowMatchingDenseHead(nn.Module):
    def __init__(
        self,
        feature_head: nn.Module,
        ray_branch_config: Any,
        depth_branch_config: Any,
        depth_condition_config: Any,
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
        self.depth_condition_type = _config_get(
            depth_condition_config,
            "condition_type",
            "intrinsics_summary",
        )
        if self.depth_condition_type != "intrinsics_summary":
            raise ValueError(
                "IntrinsicsControlledFactorizedFlowMatchingDenseHead only supports "
                "depth_condition.condition_type='intrinsics_summary'."
            )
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
            scheduler_config=_config_get(ray_branch_config, "scheduler_config", None),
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
        depth_hidden_dim = _config_get(depth_branch_config, "hidden_dim", 64)
        depth_condition_dim = _config_get(
            depth_branch_config, "condition_projector_dim", depth_hidden_dim
        )
        self.min_depth_value = _config_get(depth_branch_config, "min_depth_value", 1e-8)
        self.depth_fm_loss_weight = _config_get(
            depth_branch_config, "fm_loss_weight", 1.0
        )
        self.depth_condition_injection_block_ids = list(
            _config_get(depth_branch_config, "condition_injection_block_ids", [])
        )

        self.depth_condition_projector = DepthIntrinsicsConditionProjector(
            summary_dim=_config_get(depth_condition_config, "summary_dim", 7),
            hidden_dim=_config_get(
                depth_condition_config, "hidden_dim", depth_condition_dim
            ),
            output_dim=_config_get(
                depth_condition_config, "output_dim", depth_condition_dim
            ),
            refine_spatial=_config_get(
                depth_condition_config, "refine_spatial", True
            ),
        )

        self.depth_branch = FlowMatchingLatentBranch(
            input_feature_dim=depth_input_feature_dim,
            output_dim=1,
            hidden_dim=depth_hidden_dim,
            num_flow_blocks=_config_get(depth_branch_config, "num_flow_blocks", 2),
            time_embed_dim=_config_get(depth_branch_config, "time_embed_dim", 64),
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
                self.depth_condition_projector.output_dim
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

        intrinsics_summary_output = build_intrinsics_summary_batch(
            views=views,
            dtype=dense_features.dtype,
            device=dense_features.device,
        )
        depth_calibration_cond_mask = resolve_condition_mask(
            condition_available=intrinsics_summary_output.calibration_cond_mask,
            cfg_config=self.condition_config,
            training=self.training,
        )
        depth_condition_features = self.depth_condition_projector(
            summary_vector=intrinsics_summary_output.summary_vector,
            calibration_cond_mask=depth_calibration_cond_mask,
            target_hw=dense_features.shape[-2:],
        )
        predicted_depth_raw = self.depth_branch.sample(
            features=dense_features,
            condition_features=(
                depth_condition_features
                if len(self.depth_condition_injection_block_ids) > 0
                else None
            ),
            condition_mask=(
                depth_calibration_cond_mask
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
                    features=dense_features,
                    target=depth_target,
                    target_mask=depth_mask,
                    condition_features=(
                        depth_condition_features
                        if len(self.depth_condition_injection_block_ids) > 0
                        else None
                    ),
                    condition_mask=(
                        depth_calibration_cond_mask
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
