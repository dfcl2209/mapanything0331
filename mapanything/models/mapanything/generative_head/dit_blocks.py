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
    def __init__(self, hidden_dim: int, time_dim: int):
        super().__init__()
        self.norm1 = nn.GroupNorm(8, hidden_dim)
        self.conv1 = nn.Conv2d(hidden_dim, hidden_dim, kernel_size=3, padding=1)
        self.norm2 = nn.GroupNorm(8, hidden_dim)
        self.conv2 = nn.Conv2d(hidden_dim, hidden_dim, kernel_size=3, padding=1)
        self.time_proj = nn.Linear(time_dim, hidden_dim)
        self.activation = nn.SiLU()

    def forward(self, features: torch.Tensor, time_embedding: torch.Tensor) -> torch.Tensor:
        residual = features
        hidden = self.conv1(self.activation(self.norm1(features)))
        hidden = hidden + self.time_proj(time_embedding)[:, :, None, None]
        hidden = self.conv2(self.activation(self.norm2(hidden)))
        return residual + hidden
