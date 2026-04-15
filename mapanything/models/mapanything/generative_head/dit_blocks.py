import math

import torch
import torch.nn as nn


class SinusoidalTimeEmbedding(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.dim = dim
        self.mlp = nn.Sequential(
            nn.Linear(dim, dim),
            nn.SiLU(),
            nn.Linear(dim, dim),
        )

    def forward(self, timesteps: torch.Tensor) -> torch.Tensor:
        half_dim = self.dim // 2
        exponent = -math.log(10000.0) / max(half_dim - 1, 1)
        frequencies = torch.exp(
            torch.arange(half_dim, device=timesteps.device, dtype=timesteps.dtype)
            * exponent
        )
        args = timesteps[:, None] * frequencies[None, :]
        embedding = torch.cat([torch.sin(args), torch.cos(args)], dim=-1)
        if embedding.shape[-1] < self.dim:
            embedding = torch.nn.functional.pad(
                embedding, (0, self.dim - embedding.shape[-1])
            )
        return self.mlp(embedding)


class FlowMatchingResidualBlock(nn.Module):
    def __init__(
        self,
        hidden_dim: int,
        time_dim: int,
        condition_dim: int | None = None,
        normalize_condition_features: bool = False,
    ):
        super().__init__()
        self.norm1 = nn.GroupNorm(8, hidden_dim)
        self.conv1 = nn.Conv2d(hidden_dim, hidden_dim, kernel_size=3, padding=1)
        self.norm2 = nn.GroupNorm(8, hidden_dim)
        self.conv2 = nn.Conv2d(hidden_dim, hidden_dim, kernel_size=3, padding=1)
        self.time_proj = nn.Linear(time_dim, hidden_dim)
        self.activation = nn.SiLU()
        self.uses_condition = condition_dim is not None and condition_dim > 0
        self.normalize_condition_features = normalize_condition_features
        if self.uses_condition:
            if self.normalize_condition_features:
                self.condition_norm = nn.GroupNorm(8, condition_dim, affine=False)
            else:
                self.condition_norm = None
            self.condition_proj1 = nn.Conv2d(
                condition_dim + 1,
                hidden_dim * 2,
                kernel_size=1,
            )
            self.condition_proj2 = nn.Conv2d(
                condition_dim + 1,
                hidden_dim * 2,
                kernel_size=1,
            )
            nn.init.zeros_(self.condition_proj1.weight)
            nn.init.zeros_(self.condition_proj1.bias)
            nn.init.zeros_(self.condition_proj2.weight)
            nn.init.zeros_(self.condition_proj2.bias)
        else:
            self.condition_norm = None
            self.condition_proj1 = None
            self.condition_proj2 = None

    def _apply_condition_modulation(
        self,
        hidden: torch.Tensor,
        condition_features: torch.Tensor | None,
        calibration_cond_mask: torch.Tensor | None,
        condition_proj: nn.Conv2d | None,
    ) -> torch.Tensor:
        if (
            not self.uses_condition
            or condition_features is None
            or calibration_cond_mask is None
            or condition_proj is None
        ):
            return hidden

        mask_map = calibration_cond_mask[:, None, None, None].to(hidden.dtype)
        mask_map = mask_map.expand(-1, 1, hidden.shape[-2], hidden.shape[-1])
        if self.condition_norm is not None:
            condition_features = self.condition_norm(condition_features)
        scale_shift = condition_proj(torch.cat([condition_features, mask_map], dim=1))
        scale, shift = scale_shift.chunk(2, dim=1)
        return hidden * (1.0 + scale) + shift

    def forward(
        self,
        features: torch.Tensor,
        time_embedding: torch.Tensor,
        condition_features: torch.Tensor | None = None,
        calibration_cond_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        residual = features
        hidden = self.norm1(features)
        hidden = self._apply_condition_modulation(
            hidden,
            condition_features=condition_features,
            calibration_cond_mask=calibration_cond_mask,
            condition_proj=self.condition_proj1,
        )
        hidden = self.conv1(self.activation(hidden))
        hidden = hidden + self.time_proj(time_embedding)[:, :, None, None]
        hidden = self.norm2(hidden)
        hidden = self._apply_condition_modulation(
            hidden,
            condition_features=condition_features,
            calibration_cond_mask=calibration_cond_mask,
            condition_proj=self.condition_proj2,
        )
        hidden = self.conv2(self.activation(hidden))
        return residual + hidden
