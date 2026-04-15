from dataclasses import dataclass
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
from mapanything.models.mapanything.generative_head.dit_v8 import (
    SpatialDiT,
    TimestepEmbedder,
)
from mapanything.models.mapanything.generative_head.head_fm_dense import (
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
class GenerativeDenseHeadOutputV8:
    decoded_channels: torch.Tensor
    flow_matching_loss: Optional[torch.Tensor] = None
    calibration_cond_ratio: Optional[torch.Tensor] = None
    ray_flow_matching_loss: Optional[torch.Tensor] = None
    ray_regression_loss: Optional[torch.Tensor] = None
    depth_flow_matching_loss: Optional[torch.Tensor] = None
    depth_gradient_loss: Optional[torch.Tensor] = None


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


def _compute_multiscale_gradient_loss(
    prediction: torch.Tensor,
    target: torch.Tensor,
    mask: torch.Tensor,
    num_scales: int = 4,
) -> torch.Tensor:
    total = prediction.new_zeros(())
    for scale in range(num_scales):
        step = 2 ** scale
        total = total + _compute_gradient_loss(
            prediction[:, :, ::step, ::step],
            target[:, :, ::step, ::step],
            mask[:, :, ::step, ::step],
        )
    return total


def _compute_gradient_loss(
    prediction: torch.Tensor,
    target: torch.Tensor,
    mask: torch.Tensor,
) -> torch.Tensor:
    diff = (prediction - target) * mask
    grad_x = torch.abs(diff[:, :, :, 1:] - diff[:, :, :, :-1])
    mask_x = mask[:, :, :, 1:] * mask[:, :, :, :-1]
    grad_x = grad_x * mask_x
    grad_y = torch.abs(diff[:, :, 1:, :] - diff[:, :, :-1, :])
    mask_y = mask[:, :, 1:, :] * mask[:, :, :-1, :]
    grad_y = grad_y * mask_y
    image_loss = torch.sum(grad_x, dim=(1, 2, 3)) + torch.sum(grad_y, dim=(1, 2, 3))
    denom = torch.sum(mask, dim=(1, 2, 3)).clamp(min=1.0)
    return torch.sum(image_loss / denom) / max(prediction.shape[0], 1)


class FlowMatchingDiTBranch(nn.Module):
    def __init__(
        self,
        input_feature_dim: int,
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
        condition_dim: Optional[int] = None,
        use_random_latent_init: bool = True,
        train_latent_init_mode: Optional[str] = None,
        eval_latent_init_mode: Optional[str] = None,
        fixed_latent_seed: int = 3407,
        training_timestep_sampler_config: Optional[dict] = None,
    ):
        super().__init__()
        self.output_dim = int(output_dim)
        self.input_feature_dim = int(input_feature_dim)
        self.condition_dim = int(condition_dim or 0)
        self.hidden_size = int(hidden_size)
        self.gradient_checkpointing = gradient_checkpointing

        default_latent_mode = "random" if use_random_latent_init else "zero"
        self.train_latent_init_mode = IntrinsicAwareFlowMatchingDenseHead._validate_latent_init_mode(
            train_latent_init_mode or default_latent_mode
        )
        self.eval_latent_init_mode = IntrinsicAwareFlowMatchingDenseHead._validate_latent_init_mode(
            eval_latent_init_mode or self.train_latent_init_mode
        )
        self.fixed_latent_seed = fixed_latent_seed

        local_condition_channels = self.condition_dim + 1
        self.t_embedder = TimestepEmbedder(
            self.hidden_size,
            frequency_embedding_size=timestep_frequency_embedding_size,
        )
        self.branch_embed = nn.Parameter(torch.zeros(self.hidden_size))
        self.feature_summary_proj = nn.Sequential(
            nn.LayerNorm(self.input_feature_dim),
            nn.Linear(self.input_feature_dim, self.hidden_size),
            nn.SiLU(),
            nn.Linear(self.hidden_size, self.hidden_size),
        )
        self.condition_summary_proj = nn.Sequential(
            nn.LayerNorm(local_condition_channels),
            nn.Linear(local_condition_channels, self.hidden_size),
            nn.SiLU(),
            nn.Linear(self.hidden_size, self.hidden_size),
        )
        self.dit = SpatialDiT(
            in_channels=self.output_dim + self.input_feature_dim + local_condition_channels,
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
        nn.init.normal_(self.branch_embed, std=0.02)
        for module in [self.feature_summary_proj, self.condition_summary_proj]:
            for layer in module:
                if isinstance(layer, nn.Linear):
                    nn.init.xavier_uniform_(layer.weight)
                    nn.init.constant_(layer.bias, 0)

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

    def _build_condition_inputs(
        self,
        features: torch.Tensor,
        condition_features: Optional[torch.Tensor],
        condition_mask: Optional[torch.Tensor],
    ) -> tuple[torch.Tensor, torch.Tensor]:
        batch_size, _, height, width = features.shape
        dtype = features.dtype
        device = features.device

        if condition_features is None:
            local_condition = torch.zeros(
                batch_size,
                self.condition_dim,
                height,
                width,
                device=device,
                dtype=dtype,
            )
        else:
            if tuple(condition_features.shape[-2:]) != (height, width):
                local_condition = resize_condition_map(condition_features, (height, width))
            else:
                local_condition = condition_features

        if condition_mask is None:
            mask_map = torch.zeros(
                batch_size,
                1,
                height,
                width,
                device=device,
                dtype=dtype,
            )
            mask_summary = torch.zeros(batch_size, 1, device=device, dtype=dtype)
        else:
            mask_summary = condition_mask.to(dtype=dtype).unsqueeze(-1)
            mask_map = mask_summary[:, :, None, None].expand(-1, 1, height, width)

        if self.condition_dim == 0:
            local_condition = torch.zeros(
                batch_size,
                0,
                height,
                width,
                device=device,
                dtype=dtype,
            )

        summary_condition = torch.cat(
            [local_condition.mean(dim=(-2, -1)), mask_summary],
            dim=1,
        )
        local_condition_with_mask = torch.cat([local_condition, mask_map], dim=1)
        return local_condition_with_mask, summary_condition

    def _build_global_condition(
        self,
        features: torch.Tensor,
        condition_summary: torch.Tensor,
        timesteps: torch.Tensor,
    ) -> torch.Tensor:
        global_condition = self.t_embedder(timesteps)
        global_condition = global_condition + self.branch_embed.unsqueeze(0)
        feature_summary = features.mean(dim=(-2, -1))
        global_condition = global_condition + self.feature_summary_proj(feature_summary)
        global_condition = global_condition + self.condition_summary_proj(condition_summary)
        return global_condition

    def _predict_vector_field(
        self,
        features: torch.Tensor,
        noisy_latent: torch.Tensor,
        timesteps: torch.Tensor,
        condition_features: Optional[torch.Tensor] = None,
        condition_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        local_condition, condition_summary = self._build_condition_inputs(
            features=features,
            condition_features=condition_features,
            condition_mask=condition_mask,
        )
        global_condition = self._build_global_condition(
            features=features,
            condition_summary=condition_summary,
            timesteps=timesteps,
        )
        model_input = torch.cat([noisy_latent, features, local_condition], dim=1)
        return self.dit(model_input, global_condition)

    def sample(
        self,
        features: torch.Tensor,
        condition_features: Optional[torch.Tensor] = None,
        condition_mask: Optional[torch.Tensor] = None,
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
        )
        squared_error = (pred_vector_field - target_vector_field).square()
        weighted_error = squared_error * target_mask
        denom = target_mask.sum().clamp(min=1.0)
        return weighted_error.sum() / denom


class PluckerControlledFactorizedDiTFlowMatchingDenseHead(nn.Module):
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
        self.depth_gradient_aux_enabled = _config_get(
            depth_gradient_aux_config,
            "enabled",
            False,
        )
        self.depth_gradient_aux_num_scales = _config_get(
            depth_gradient_aux_config,
            "num_scales",
            4,
        )

        ray_input_feature_dim = _config_get(ray_branch_config, "input_feature_dim", None)
        ray_condition_projector_dim = _config_get(
            ray_branch_config, "condition_projector_dim", 64
        )
        self.ray_fm_loss_weight = _config_get(ray_branch_config, "fm_loss_weight", 1.0)
        self.ray_plucker_injection_mode = _config_get(
            ray_branch_config,
            "plucker_injection_mode",
            "projector_add",
        )
        self.ray_use_world_space_plucker_condition = _config_get(
            ray_branch_config,
            "use_world_space_plucker_condition",
            True,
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
        self.ray_branch = FlowMatchingDiTBranch(
            input_feature_dim=ray_input_feature_dim,
            output_dim=3,
            hidden_size=_config_get(ray_branch_config, "hidden_size", 384),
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
                ray_branch_config, "timestep_frequency_embedding_size", 256
            ),
            condition_dim=ray_condition_projector_dim,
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
        depth_condition_dim = _config_get(
            depth_branch_config, "condition_projector_dim", 64
        )
        self.min_depth_value = _config_get(depth_branch_config, "min_depth_value", 1e-8)
        self.depth_fm_loss_weight = _config_get(
            depth_branch_config, "fm_loss_weight", 1.0
        )
        self.depth_plucker_injection_mode = _config_get(
            depth_branch_config,
            "plucker_injection_mode",
            "projector_add",
        )
        self.depth_use_world_space_plucker_condition = _config_get(
            depth_branch_config,
            "use_world_space_plucker_condition",
            True,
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
        self.depth_plucker_injector = PluckerConditionInjector(
            feature_dim=depth_input_feature_dim,
            condition_dim=depth_condition_dim,
            mode=self.depth_plucker_injection_mode,
        )
        self.depth_branch = FlowMatchingDiTBranch(
            input_feature_dim=depth_input_feature_dim,
            output_dim=1,
            hidden_size=_config_get(depth_branch_config, "hidden_size", 384),
            dit_depth=_config_get(depth_branch_config, "dit_depth", 8),
            num_heads=_config_get(depth_branch_config, "num_heads", 8),
            patch_size=_config_get(depth_branch_config, "patch_size", 1),
            mlp_ratio=_config_get(depth_branch_config, "mlp_ratio", 4.0),
            num_inference_steps=_config_get(
                depth_branch_config, "num_inference_steps", 1
            ),
            scheduler_config=_config_get(depth_branch_config, "scheduler_config", None),
            gradient_checkpointing=_config_get(
                depth_branch_config,
                "gradient_checkpointing",
                gradient_checkpointing,
            ),
            use_xformers_attention=_config_get(
                depth_branch_config, "use_xformers_attention", False
            ),
            qk_norm=_config_get(depth_branch_config, "qk_norm", False),
            rope_frequency=_config_get(depth_branch_config, "rope_frequency", 0.0),
            fused_attn=_config_get(depth_branch_config, "fused_attn", True),
            timestep_frequency_embedding_size=_config_get(
                depth_branch_config, "timestep_frequency_embedding_size", 256
            ),
            condition_dim=depth_condition_dim,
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
            nn.Conv2d(ray_input_feature_dim, ray_input_feature_dim, kernel_size=3, padding=1),
            nn.GroupNorm(8, ray_input_feature_dim),
            nn.SiLU(),
            nn.Conv2d(ray_input_feature_dim, auxiliary_output_dim, kernel_size=3, padding=1),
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
        ray_local_available = ray_condition_output.calibration_cond_mask
        ray_local_mask = resolve_condition_mask(
            condition_available=ray_local_available,
            cfg_config=self.condition_config,
            training=self.training,
        )
        ray_local_features = self.ray_condition_projector(
            condition_map=ray_condition_output.condition_map,
            calibration_cond_mask=ray_local_mask,
            target_hw=dense_features.shape[-2:],
        )
        ray_local_fused = self.ray_dense_fuser(
            dense_features=dense_features,
            condition_features=ray_local_features,
            calibration_cond_mask=ray_local_mask,
        )
        ray_features = torch.where(
            ray_local_mask[:, None, None, None],
            ray_local_fused,
            dense_features,
        )
        ray_condition_features = ray_local_features
        ray_condition_mask = ray_local_mask

        if self.ray_use_world_space_plucker_condition:
            ray_plucker_features = self.ray_plucker_projector(
                condition_map=plucker_condition_map,
                calibration_cond_mask=plucker_cond_mask,
                target_hw=dense_features.shape[-2:],
            )
            ray_features = _inject_with_mask(
                base_features=ray_features,
                condition_features=ray_plucker_features,
                condition_mask=plucker_cond_mask,
                injector=self.ray_plucker_injector,
            )
        return ray_features, ray_condition_features, ray_condition_mask

    def _build_depth_conditions(
        self,
        dense_features: torch.Tensor,
        views,
        plucker_condition_map: torch.Tensor,
        plucker_condition_available: torch.Tensor,
        plucker_cond_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, Optional[torch.Tensor], Optional[torch.Tensor]]:
        intrinsics_summary_output = build_intrinsics_summary_batch(
            views=views,
            dtype=dense_features.dtype,
            device=dense_features.device,
        )
        depth_local_available = intrinsics_summary_output.calibration_cond_mask
        depth_local_mask = resolve_condition_mask(
            condition_available=depth_local_available,
            cfg_config=self.condition_config,
            training=self.training,
        )
        depth_local_features = self.depth_condition_projector(
            summary_vector=intrinsics_summary_output.summary_vector,
            calibration_cond_mask=depth_local_mask,
            target_hw=dense_features.shape[-2:],
        )
        depth_features = dense_features
        depth_condition_features = depth_local_features
        depth_condition_mask = depth_local_mask

        if self.depth_use_world_space_plucker_condition:
            plucker_depth_features = self.depth_plucker_projector(
                condition_map=plucker_condition_map,
                calibration_cond_mask=plucker_cond_mask,
                target_hw=dense_features.shape[-2:],
            )
            depth_features = _inject_with_mask(
                base_features=depth_features,
                condition_features=plucker_depth_features,
                condition_mask=plucker_cond_mask,
                injector=self.depth_plucker_injector,
            )
        return depth_features, depth_condition_features, depth_condition_mask

    def forward(self, prediction_head_input, views=None) -> GenerativeDenseHeadOutputV8:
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

        (
            depth_features,
            depth_condition_features,
            depth_condition_mask,
        ) = self._build_depth_conditions(
            dense_features=dense_features,
            views=views,
            plucker_condition_map=plucker_condition_output.condition_map,
            plucker_condition_available=plucker_condition_available,
            plucker_cond_mask=plucker_cond_mask,
        )
        predicted_depth_raw = self.depth_branch.sample(
            features=depth_features,
            condition_features=depth_condition_features,
            condition_mask=depth_condition_mask,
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
                    features=ray_features,
                    target=ray_target,
                    target_mask=ray_mask,
                    condition_features=ray_condition_features,
                    condition_mask=ray_condition_mask,
                )
                depth_fm_loss = self.depth_branch.compute_flow_matching_loss(
                    features=depth_features,
                    target=depth_target,
                    target_mask=depth_mask,
                    condition_features=depth_condition_features,
                    condition_mask=depth_condition_mask,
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
