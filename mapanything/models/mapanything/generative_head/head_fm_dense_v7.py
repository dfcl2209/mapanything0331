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
from mapanything.models.mapanything.generative_head.plucker_condition import (
    build_world_space_plucker_condition_map,
)
from mapanything.models.mapanything.generative_head.plucker_projector import (
    PluckerConditionInjector,
    PluckerConditionProjector,
    PluckerContextProjector,
)
from mapanything.models.mapanything.generative_head.ray_condition import (
    build_ray_condition_batch,
)


def _inject_with_mask(
    base_features: torch.Tensor,
    condition_features: Optional[torch.Tensor],
    condition_mask: Optional[torch.Tensor],
    injector: Optional[nn.Module],
) -> torch.Tensor:
    if condition_features is None or condition_mask is None or injector is None:
        return base_features
    injected = injector(base_features, condition_features, condition_mask)
    selector = condition_mask[:, None, None, None]
    return torch.where(selector, injected, base_features)


def _combine_projected_conditions(
    primary_features: Optional[torch.Tensor],
    primary_mask: Optional[torch.Tensor],
    fallback_features: Optional[torch.Tensor],
    fallback_mask: Optional[torch.Tensor],
) -> tuple[Optional[torch.Tensor], Optional[torch.Tensor]]:
    if primary_features is None and fallback_features is None:
        return None, None

    template = primary_features if primary_features is not None else fallback_features
    assert template is not None
    combined_features = torch.zeros_like(template)
    combined_mask = torch.zeros(
        template.shape[0],
        dtype=torch.bool,
        device=template.device,
    )

    if fallback_features is not None and fallback_mask is not None:
        combined_features = torch.where(
            fallback_mask[:, None, None, None],
            fallback_features,
            combined_features,
        )
        combined_mask = combined_mask | fallback_mask

    if primary_features is not None and primary_mask is not None:
        combined_features = torch.where(
            primary_mask[:, None, None, None],
            primary_features,
            combined_features,
        )
        combined_mask = combined_mask | primary_mask

    return combined_features, combined_mask


def _get_plucker_fusion_kwargs(
    branch_config: Any,
    shared_config: Any,
    prefix: str = "plucker",
) -> dict:
    return {
        "fusion_mode": _config_get(
            branch_config,
            f"{prefix}_fusion_mode",
            _config_get(shared_config, "fusion_mode", "concat_conv"),
        ),
        "dir_init_weight": _config_get(
            branch_config,
            f"{prefix}_dir_init_weight",
            _config_get(shared_config, "dir_init_weight", 1.0),
        ),
        "moment_init_weight": _config_get(
            branch_config,
            f"{prefix}_moment_init_weight",
            _config_get(shared_config, "moment_init_weight", 1.0),
        ),
        "learnable_gates": _config_get(
            branch_config,
            f"learnable_{prefix}_gates",
            _config_get(shared_config, "learnable_gates", False),
        ),
    }


class PluckerControlledFactorizedFlowMatchingDenseHead(nn.Module):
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
        self.plucker_moment_rescale = _config_get(
            plucker_condition_config,
            "moment_rescale",
            1.0,
        )

        ray_input_feature_dim = _config_get(ray_branch_config, "input_feature_dim", None)
        ray_hidden_dim = _config_get(ray_branch_config, "hidden_dim", 128)
        ray_condition_projector_dim = _config_get(
            ray_branch_config, "condition_projector_dim", 64
        )
        self.ray_fm_loss_weight = _config_get(ray_branch_config, "fm_loss_weight", 1.0)
        self.ray_plucker_injection_mode = _config_get(
            ray_branch_config,
            "plucker_injection_mode",
            "projector_add",
        )

        self.ray_condition_projector = GeometryConditionProjector(
            input_dim=_config_get(ray_branch_config, "condition_input_dim", 3),
            hidden_dim=ray_condition_projector_dim,
            renormalize_input_condition_map=_config_get(
                ray_branch_config, "renormalize_input_condition_map", True
            ),
        )
        self.ray_dense_fuser = DenseConditionFuser(
            feature_dim=ray_input_feature_dim,
            condition_dim=ray_condition_projector_dim,
        )
        self.ray_plucker_projector = PluckerConditionProjector(
            input_dim=_config_get(plucker_condition_config, "condition_input_dim", 6),
            hidden_dim=_config_get(
                ray_branch_config,
                "plucker_condition_projector_dim",
                ray_condition_projector_dim,
            ),
            output_dim=ray_condition_projector_dim,
            **_get_plucker_fusion_kwargs(
                ray_branch_config,
                plucker_condition_config,
                prefix="plucker",
            ),
        )
        self.ray_plucker_injector = PluckerConditionInjector(
            feature_dim=ray_input_feature_dim,
            condition_dim=ray_condition_projector_dim,
            mode=self.ray_plucker_injection_mode,
        )

        ray_num_flow_blocks = _config_get(ray_branch_config, "num_flow_blocks", 2)
        ray_per_block_condition_injection = _config_get(
            ray_branch_config, "per_block_condition_injection", True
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
                True,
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
        self.depth_plucker_injection_mode = _config_get(
            depth_branch_config,
            "plucker_injection_mode",
            "staged",
        )
        self.depth_condition_injection_block_ids = list(
            _config_get(depth_branch_config, "condition_injection_block_ids", [1])
        )
        self.depth_plucker_early_block_ids = list(
            _config_get(depth_branch_config, "plucker_early_block_ids", [0])
        )
        self.depth_plucker_late_block_ids = list(
            _config_get(depth_branch_config, "plucker_late_block_ids", [1])
        )

        self.depth_condition_projector = DepthIntrinsicsConditionProjector(
            summary_dim=_config_get(depth_condition_config, "summary_dim", 7),
            hidden_dim=_config_get(
                depth_condition_config, "hidden_dim", depth_condition_dim
            ),
            output_dim=depth_condition_dim,
            refine_spatial=_config_get(
                depth_condition_config, "refine_spatial", True
            ),
        )
        self.depth_plucker_projector = PluckerConditionProjector(
            input_dim=_config_get(plucker_condition_config, "condition_input_dim", 6),
            hidden_dim=_config_get(
                depth_branch_config,
                "plucker_condition_projector_dim",
                depth_condition_dim,
            ),
            output_dim=depth_condition_dim,
            **_get_plucker_fusion_kwargs(
                depth_branch_config,
                plucker_condition_config,
                prefix="plucker",
            ),
        )
        self.depth_plucker_context_projector = PluckerContextProjector(
            input_dim=_config_get(plucker_condition_config, "condition_input_dim", 6),
            hidden_dim=_config_get(
                depth_branch_config,
                "plucker_context_hidden_dim",
                depth_condition_dim,
            ),
            output_dim=depth_condition_dim,
            **_get_plucker_fusion_kwargs(
                depth_branch_config,
                plucker_condition_config,
                prefix="plucker_context",
            ),
        )
        self.depth_plucker_injector = PluckerConditionInjector(
            feature_dim=depth_input_feature_dim,
            condition_dim=depth_condition_dim,
            mode=(
                "projector_add"
                if self.depth_plucker_injection_mode == "staged"
                else self.depth_plucker_injection_mode
            ),
        )

        depth_condition_dim_by_block = None
        depth_condition_injection_block_ids = self.depth_condition_injection_block_ids
        if self.depth_plucker_injection_mode == "staged":
            staged_block_ids = set(
                self.depth_plucker_early_block_ids + self.depth_plucker_late_block_ids
            )
            depth_condition_dim_by_block = {
                block_idx: depth_condition_dim for block_idx in staged_block_ids
            }
            depth_condition_injection_block_ids = sorted(staged_block_ids)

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
                None if depth_condition_dim_by_block is not None else depth_condition_dim
            ),
            condition_dim_by_block=depth_condition_dim_by_block,
            condition_injection_block_ids=depth_condition_injection_block_ids,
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
            training_timestep_sampler_config=_config_get(
                depth_branch_config, "training_timestep_sampler", None
            ),
        )

        confidence_mask_condition_config = confidence_mask_condition_config or {}
        self.use_plucker_for_confidence_mask = _config_get(
            confidence_mask_condition_config,
            "enabled",
            True,
        )
        conf_condition_dim = _config_get(
            confidence_mask_condition_config,
            "condition_projector_dim",
            ray_condition_projector_dim,
        )
        self.confidence_mask_plucker_projector = PluckerConditionProjector(
            input_dim=_config_get(plucker_condition_config, "condition_input_dim", 6),
            hidden_dim=conf_condition_dim,
            output_dim=conf_condition_dim,
            **_get_plucker_fusion_kwargs(
                confidence_mask_condition_config,
                plucker_condition_config,
                prefix="plucker",
            ),
        )
        self.confidence_mask_injector = PluckerConditionInjector(
            feature_dim=ray_input_feature_dim,
            condition_dim=conf_condition_dim,
            mode=_config_get(
                confidence_mask_condition_config,
                "plucker_injection_mode",
                "projector_add",
            ),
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

    def _build_ray_features_and_conditions(
        self,
        dense_features: torch.Tensor,
        views,
        plucker_condition_map: torch.Tensor,
        plucker_condition_available: torch.Tensor,
        plucker_cond_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, Optional[torch.Tensor], Optional[torch.Tensor]]:
        ray_condition_output = build_ray_condition_batch(
            views=views,
            dtype=dense_features.dtype,
            device=dense_features.device,
            prefer_input_ray_directions=self.prefer_input_ray_directions,
            build_ray_from_intrinsics_if_missing=self.build_ray_from_intrinsics_if_missing,
            null_condition_strategy=self.null_condition_strategy,
        )
        ray_fallback_available = torch.logical_and(
            ray_condition_output.calibration_cond_mask,
            ~plucker_condition_available,
        )
        ray_fallback_mask = resolve_condition_mask(
            condition_available=ray_fallback_available,
            cfg_config=self.condition_config,
            training=self.training,
        )
        ray_fallback_features = self.ray_condition_projector(
            condition_map=ray_condition_output.condition_map,
            calibration_cond_mask=ray_fallback_mask,
            target_hw=dense_features.shape[-2:],
        )
        ray_fallback_fused = self.ray_dense_fuser(
            dense_features=dense_features,
            condition_features=ray_fallback_features,
            calibration_cond_mask=ray_fallback_mask,
        )
        ray_base_features = torch.where(
            ray_fallback_mask[:, None, None, None],
            ray_fallback_fused,
            dense_features,
        )

        ray_plucker_features = self.ray_plucker_projector(
            condition_map=plucker_condition_map,
            calibration_cond_mask=plucker_cond_mask,
            target_hw=dense_features.shape[-2:],
        )
        ray_features = _inject_with_mask(
            base_features=ray_base_features,
            condition_features=ray_plucker_features,
            condition_mask=plucker_cond_mask,
            injector=self.ray_plucker_injector,
        )
        ray_condition_features, ray_condition_mask = _combine_projected_conditions(
            primary_features=ray_plucker_features,
            primary_mask=plucker_cond_mask,
            fallback_features=ray_fallback_features,
            fallback_mask=ray_fallback_mask,
        )
        return ray_features, ray_condition_features, ray_condition_mask

    def _build_depth_conditions(
        self,
        dense_features: torch.Tensor,
        views,
        plucker_condition_map: torch.Tensor,
        plucker_condition_available: torch.Tensor,
        plucker_cond_mask: torch.Tensor,
    ) -> dict:
        intrinsics_summary_output = build_intrinsics_summary_batch(
            views=views,
            dtype=dense_features.dtype,
            device=dense_features.device,
        )
        depth_fallback_available = torch.logical_and(
            intrinsics_summary_output.calibration_cond_mask,
            ~plucker_condition_available,
        )
        depth_fallback_mask = resolve_condition_mask(
            condition_available=depth_fallback_available,
            cfg_config=self.condition_config,
            training=self.training,
        )
        depth_fallback_features = self.depth_condition_projector(
            summary_vector=intrinsics_summary_output.summary_vector,
            calibration_cond_mask=depth_fallback_mask,
            target_hw=dense_features.shape[-2:],
        )

        if self.depth_plucker_injection_mode == "staged":
            plucker_early_features = self.depth_plucker_projector(
                condition_map=plucker_condition_map,
                calibration_cond_mask=plucker_cond_mask,
                target_hw=dense_features.shape[-2:],
            )
            plucker_late_features = self.depth_plucker_context_projector(
                condition_map=plucker_condition_map,
                calibration_cond_mask=plucker_cond_mask,
                target_hw=dense_features.shape[-2:],
            )
            late_condition_features, late_condition_mask = _combine_projected_conditions(
                primary_features=plucker_late_features,
                primary_mask=plucker_cond_mask,
                fallback_features=depth_fallback_features,
                fallback_mask=depth_fallback_mask,
            )
            condition_features_by_block = {}
            condition_masks_by_block = {}
            for block_idx in self.depth_plucker_early_block_ids:
                condition_features_by_block[block_idx] = plucker_early_features
                condition_masks_by_block[block_idx] = plucker_cond_mask
            for block_idx in self.depth_plucker_late_block_ids:
                condition_features_by_block[block_idx] = late_condition_features
                condition_masks_by_block[block_idx] = late_condition_mask
            return {
                "features": dense_features,
                "condition_features": None,
                "condition_mask": None,
                "condition_features_by_block": condition_features_by_block,
                "condition_masks_by_block": condition_masks_by_block,
            }

        plucker_depth_features = self.depth_plucker_projector(
            condition_map=plucker_condition_map,
            calibration_cond_mask=plucker_cond_mask,
            target_hw=dense_features.shape[-2:],
        )
        combined_condition_features, combined_condition_mask = _combine_projected_conditions(
            primary_features=plucker_depth_features,
            primary_mask=plucker_cond_mask,
            fallback_features=depth_fallback_features,
            fallback_mask=depth_fallback_mask,
        )
        depth_features = _inject_with_mask(
            base_features=dense_features,
            condition_features=plucker_depth_features,
            condition_mask=plucker_cond_mask,
            injector=self.depth_plucker_injector,
        )
        return {
            "features": depth_features,
            "condition_features": combined_condition_features,
            "condition_mask": combined_condition_mask,
            "condition_features_by_block": None,
            "condition_masks_by_block": None,
        }

    def forward(self, prediction_head_input, views=None) -> GenerativeDenseHeadOutput:
        feature_head_output = self.feature_head(prediction_head_input)
        dense_features = self._extract_feature_map(feature_head_output)
        target_output_shape = getattr(
            prediction_head_input,
            "target_output_shape",
            None,
        )

        plucker_condition_output = build_world_space_plucker_condition_map(
            views=views,
            dtype=dense_features.dtype,
            device=dense_features.device,
            prefer_input_ray_directions=self.prefer_input_ray_directions,
            build_ray_from_intrinsics_if_missing=self.build_ray_from_intrinsics_if_missing,
            moment_rescale=self.plucker_moment_rescale,
            null_condition_strategy=self.null_condition_strategy,
        )
        plucker_cond_mask = resolve_condition_mask(
            condition_available=plucker_condition_output.calibration_cond_mask,
            cfg_config=self.condition_config,
            training=self.training,
        )
        plucker_condition_available = plucker_condition_output.calibration_cond_mask
        ray_features, ray_condition_features, ray_condition_mask = (
            self._build_ray_features_and_conditions(
                dense_features=dense_features,
                views=views,
                plucker_condition_map=plucker_condition_output.condition_map,
                plucker_condition_available=plucker_condition_available,
                plucker_cond_mask=plucker_cond_mask,
            )
        )
        predicted_ray_dirs = self.ray_branch.sample(
            features=ray_features,
            condition_features=ray_condition_features,
            condition_mask=ray_condition_mask,
            output_normalizer=self._normalize_ray_dirs,
        )

        depth_branch_inputs = self._build_depth_conditions(
            dense_features=dense_features,
            views=views,
            plucker_condition_map=plucker_condition_output.condition_map,
            plucker_condition_available=plucker_condition_available,
            plucker_cond_mask=plucker_cond_mask,
        )
        predicted_depth_raw = self.depth_branch.sample(
            features=depth_branch_inputs["features"],
            condition_features=depth_branch_inputs["condition_features"],
            condition_mask=depth_branch_inputs["condition_mask"],
            condition_features_by_block=depth_branch_inputs[
                "condition_features_by_block"
            ],
            condition_masks_by_block=depth_branch_inputs["condition_masks_by_block"],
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
                    features=ray_features,
                    target=ray_target,
                    target_mask=ray_mask,
                    condition_features=ray_condition_features,
                    condition_mask=ray_condition_mask,
                )
                depth_fm_loss = self.depth_branch.compute_flow_matching_loss(
                    features=depth_branch_inputs["features"],
                    target=depth_target,
                    target_mask=depth_mask,
                    condition_features=depth_branch_inputs["condition_features"],
                    condition_mask=depth_branch_inputs["condition_mask"],
                    condition_features_by_block=depth_branch_inputs[
                        "condition_features_by_block"
                    ],
                    condition_masks_by_block=depth_branch_inputs[
                        "condition_masks_by_block"
                    ],
                )
                total_fm_loss = (
                    self.ray_fm_loss_weight * ray_fm_loss
                    + self.depth_fm_loss_weight * depth_fm_loss
                )

        combined_cond_mask = ray_condition_mask
        if combined_cond_mask is None:
            combined_cond_mask = plucker_cond_mask

        return GenerativeDenseHeadOutput(
            decoded_channels=dense_raw_output,
            flow_matching_loss=total_fm_loss,
            calibration_cond_ratio=combined_cond_mask.float().mean(),
            ray_flow_matching_loss=ray_fm_loss,
            depth_flow_matching_loss=depth_fm_loss,
        )
