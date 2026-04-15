from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from mapanything.models.mapanything.generative_head.cond_utils import (
    resize_condition_map,
)


def _resolve_group_norm_groups(num_channels: int, max_groups: int = 8) -> int:
    for num_groups in range(min(max_groups, num_channels), 0, -1):
        if num_channels % num_groups == 0:
            return num_groups
    return 1


def _make_positive_gate_parameter(init_value: float) -> nn.Parameter:
    init_value = max(float(init_value), 1e-6)
    init_tensor = torch.tensor(init_value, dtype=torch.float32)
    return nn.Parameter(torch.log(torch.expm1(init_tensor)))


class PluckerConditionProjector(nn.Module):
    def __init__(
        self,
        input_dim: int = 6,
        hidden_dim: int = 64,
        output_dim: Optional[int] = None,
        normalize_directions: bool = True,
        fusion_mode: str = "concat_conv",
        dir_init_weight: float = 1.0,
        moment_init_weight: float = 1.0,
        learnable_gates: bool = False,
    ):
        super().__init__()
        if input_dim != 6:
            raise ValueError(
                f"PluckerConditionProjector expects input_dim=6, got {input_dim}."
            )
        output_dim = hidden_dim if output_dim is None else output_dim
        self.fusion_mode = fusion_mode
        self.learnable_gates = learnable_gates
        if self.fusion_mode not in {"concat_conv", "gated_sum"}:
            raise ValueError(
                f"Unsupported PluckerConditionProjector fusion_mode: {self.fusion_mode}"
            )

        out_groups = _resolve_group_norm_groups(output_dim)
        if self.fusion_mode == "concat_conv":
            half_hidden_dim = max(hidden_dim // 2, 8)
            dir_groups = _resolve_group_norm_groups(half_hidden_dim)
            moment_groups = _resolve_group_norm_groups(half_hidden_dim)
            self.direction_projector = nn.Sequential(
                nn.Conv2d(3, half_hidden_dim, kernel_size=3, padding=1),
                nn.GroupNorm(dir_groups, half_hidden_dim),
                nn.SiLU(),
            )
            self.moment_projector = nn.Sequential(
                nn.Conv2d(3, half_hidden_dim, kernel_size=3, padding=1),
                nn.GroupNorm(moment_groups, half_hidden_dim),
                nn.SiLU(),
            )
            self.projector = nn.Sequential(
                nn.Conv2d(half_hidden_dim * 2, output_dim, kernel_size=1),
                nn.GroupNorm(out_groups, output_dim),
                nn.SiLU(),
                nn.Conv2d(output_dim, output_dim, kernel_size=3, padding=1),
            )
        else:
            self.direction_projector = nn.Sequential(
                nn.Conv2d(3, output_dim, kernel_size=3, padding=1),
                nn.GroupNorm(out_groups, output_dim),
                nn.SiLU(),
                nn.Conv2d(output_dim, output_dim, kernel_size=3, padding=1),
            )
            self.moment_projector = nn.Sequential(
                nn.Conv2d(3, output_dim, kernel_size=3, padding=1),
                nn.GroupNorm(out_groups, output_dim),
                nn.SiLU(),
                nn.Conv2d(output_dim, output_dim, kernel_size=3, padding=1),
            )
            self.projector = nn.Sequential(
                nn.GroupNorm(out_groups, output_dim),
                nn.SiLU(),
                nn.Conv2d(output_dim, output_dim, kernel_size=3, padding=1),
            )
            if self.learnable_gates:
                self.direction_gate_raw = _make_positive_gate_parameter(dir_init_weight)
                self.moment_gate_raw = _make_positive_gate_parameter(moment_init_weight)
            else:
                self.register_buffer(
                    "direction_gate_value",
                    torch.tensor(float(dir_init_weight), dtype=torch.float32),
                )
                self.register_buffer(
                    "moment_gate_value",
                    torch.tensor(float(moment_init_weight), dtype=torch.float32),
                )

        self.normalize_directions = normalize_directions
        self.output_dim = output_dim
        self.null_condition = nn.Parameter(torch.zeros(1, output_dim, 1, 1))

    def _get_fusion_weights(
        self, dtype: torch.dtype, device: torch.device
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if self.fusion_mode != "gated_sum":
            raise RuntimeError("Fusion weights are only defined for gated_sum mode")
        if self.learnable_gates:
            dir_weight = F.softplus(self.direction_gate_raw)
            moment_weight = F.softplus(self.moment_gate_raw)
        else:
            dir_weight = self.direction_gate_value
            moment_weight = self.moment_gate_value
        return dir_weight.to(device=device, dtype=dtype), moment_weight.to(
            device=device,
            dtype=dtype,
        )

    def forward(
        self,
        condition_map: torch.Tensor,
        calibration_cond_mask: torch.Tensor,
        target_hw: tuple[int, int],
    ) -> torch.Tensor:
        condition_map = resize_condition_map(condition_map, target_hw)
        ray_directions = condition_map[:, :3]
        ray_moments = condition_map[:, 3:]
        if self.normalize_directions:
            ray_directions = ray_directions / ray_directions.norm(
                dim=1,
                keepdim=True,
            ).clamp(min=1e-8)
        dir_features = self.direction_projector(ray_directions)
        moment_features = self.moment_projector(ray_moments)
        if self.fusion_mode == "concat_conv":
            projected = self.projector(torch.cat([dir_features, moment_features], dim=1))
        else:
            dir_weight, moment_weight = self._get_fusion_weights(
                dtype=dir_features.dtype,
                device=dir_features.device,
            )
            projected = self.projector(
                dir_weight.view(1, 1, 1, 1) * dir_features
                + moment_weight.view(1, 1, 1, 1) * moment_features
            )
        cond_mask = calibration_cond_mask[:, None, None, None].to(projected.dtype)
        return projected * cond_mask + self.null_condition * (1 - cond_mask)


class PluckerContextProjector(nn.Module):
    def __init__(
        self,
        input_dim: int = 6,
        hidden_dim: int = 64,
        output_dim: Optional[int] = None,
        fusion_mode: str = "mlp",
        dir_init_weight: float = 1.0,
        moment_init_weight: float = 1.0,
        learnable_gates: bool = False,
    ):
        super().__init__()
        output_dim = hidden_dim if output_dim is None else output_dim
        self.fusion_mode = fusion_mode
        self.learnable_gates = learnable_gates
        if self.fusion_mode not in {"mlp", "gated_sum"}:
            raise ValueError(
                f"Unsupported PluckerContextProjector fusion_mode: {self.fusion_mode}"
            )
        self.output_dim = output_dim
        if self.fusion_mode == "mlp":
            self.projector = nn.Sequential(
                nn.Linear(input_dim, hidden_dim),
                nn.SiLU(),
                nn.Linear(hidden_dim, output_dim),
            )
        else:
            self.direction_projector = nn.Sequential(
                nn.Linear(3, hidden_dim),
                nn.SiLU(),
                nn.Linear(hidden_dim, output_dim),
            )
            self.moment_projector = nn.Sequential(
                nn.Linear(3, hidden_dim),
                nn.SiLU(),
                nn.Linear(hidden_dim, output_dim),
            )
            self.projector = nn.Sequential(
                nn.LayerNorm(output_dim),
                nn.SiLU(),
                nn.Linear(output_dim, output_dim),
            )
            if self.learnable_gates:
                self.direction_gate_raw = _make_positive_gate_parameter(dir_init_weight)
                self.moment_gate_raw = _make_positive_gate_parameter(moment_init_weight)
            else:
                self.register_buffer(
                    "direction_gate_value",
                    torch.tensor(float(dir_init_weight), dtype=torch.float32),
                )
                self.register_buffer(
                    "moment_gate_value",
                    torch.tensor(float(moment_init_weight), dtype=torch.float32),
                )
        self.null_condition = nn.Parameter(torch.zeros(1, output_dim))

    def _get_fusion_weights(
        self, dtype: torch.dtype, device: torch.device
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if self.fusion_mode != "gated_sum":
            raise RuntimeError("Fusion weights are only defined for gated_sum mode")
        if self.learnable_gates:
            dir_weight = F.softplus(self.direction_gate_raw)
            moment_weight = F.softplus(self.moment_gate_raw)
        else:
            dir_weight = self.direction_gate_value
            moment_weight = self.moment_gate_value
        return dir_weight.to(device=device, dtype=dtype), moment_weight.to(
            device=device,
            dtype=dtype,
        )

    def forward(
        self,
        condition_map: torch.Tensor,
        calibration_cond_mask: torch.Tensor,
        target_hw: Optional[tuple[int, int]] = None,
    ) -> torch.Tensor:
        pooled = condition_map.mean(dim=(-2, -1))
        if self.fusion_mode == "mlp":
            projected = self.projector(pooled)
        else:
            dir_features = self.direction_projector(pooled[:, :3])
            moment_features = self.moment_projector(pooled[:, 3:])
            dir_weight, moment_weight = self._get_fusion_weights(
                dtype=dir_features.dtype,
                device=dir_features.device,
            )
            projected = self.projector(
                dir_weight.view(1, 1) * dir_features
                + moment_weight.view(1, 1) * moment_features
            )
        cond_mask = calibration_cond_mask[:, None].to(projected.dtype)
        projected = projected * cond_mask + self.null_condition * (1 - cond_mask)
        if target_hw is None:
            return projected
        return projected[:, :, None, None].expand(-1, -1, target_hw[0], target_hw[1])


class PluckerTokenProjector(nn.Module):
    def __init__(
        self,
        input_dim: int = 6,
        hidden_dim: int = 128,
        output_dim: int = 128,
    ):
        super().__init__()
        self.projector = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, output_dim),
        )

    def forward(
        self,
        plucker_tokens: torch.Tensor,
        calibration_cond_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        projected = self.projector(plucker_tokens)
        if calibration_cond_mask is None:
            return projected
        return projected * calibration_cond_mask[:, None, None].to(projected.dtype)


class PluckerConditionInjector(nn.Module):
    def __init__(
        self,
        feature_dim: int,
        condition_dim: int,
        mode: str = "projector_add",
    ):
        super().__init__()
        self.mode = mode
        if self.mode not in {"projector_add", "concat_proj", "film_gated"}:
            raise ValueError(
                f"Unsupported PluckerConditionInjector mode: {self.mode}"
            )

        self.condition_to_feature = nn.Conv2d(condition_dim, feature_dim, kernel_size=1)
        if self.mode == "concat_proj":
            groups = _resolve_group_norm_groups(feature_dim)
            self.concat_fuser = nn.Sequential(
                nn.Conv2d(feature_dim + condition_dim + 1, feature_dim, kernel_size=1),
                nn.GroupNorm(groups, feature_dim),
                nn.SiLU(),
                nn.Conv2d(feature_dim, feature_dim, kernel_size=3, padding=1),
            )
        elif self.mode == "film_gated":
            self.context_to_modulation = nn.Sequential(
                nn.AdaptiveAvgPool2d(1),
                nn.Conv2d(condition_dim, feature_dim * 3, kernel_size=1),
            )

    def forward(
        self,
        dense_features: torch.Tensor,
        condition_features: torch.Tensor,
        calibration_cond_mask: torch.Tensor,
    ) -> torch.Tensor:
        cond_mask = calibration_cond_mask[:, None, None, None].to(dense_features.dtype)
        if self.mode == "projector_add":
            return dense_features + self.condition_to_feature(condition_features) * cond_mask

        if self.mode == "concat_proj":
            mask_map = cond_mask.expand(
                -1,
                1,
                dense_features.shape[-2],
                dense_features.shape[-1],
            )
            fused = torch.cat(
                [dense_features, condition_features, mask_map],
                dim=1,
            )
            return dense_features + self.concat_fuser(fused)

        modulation = self.context_to_modulation(condition_features)
        scale, shift, gate = modulation.chunk(3, dim=1)
        gate = torch.sigmoid(gate) * cond_mask
        modulated = dense_features * (1 + scale) + shift
        return dense_features + gate * modulated
