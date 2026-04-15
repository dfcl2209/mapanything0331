from __future__ import annotations

from typing import Any, Sequence

import torch


def _config_get(config: Any, key: str, default):
    if config is None:
        return default
    if isinstance(config, dict):
        return config.get(key, default)
    if hasattr(config, "get"):
        return config.get(key, default)
    return getattr(config, key, default)


class UniformTrainingTimesteps:
    def __init__(self, max_t: float = 1.0):
        self.max_t = float(max_t)

    def sample(
        self,
        size: Sequence[int],
        device: torch.device,
        dtype: torch.dtype,
    ) -> torch.Tensor:
        return torch.rand(size, device=device, dtype=dtype) * self.max_t


class LogitNormalTrainingTimesteps:
    """
    Continuous logit-normal sampling on [0, max_t].

    This mirrors the key idea used in Pixel-Perfect Depth, while staying aligned
    with MapAnything's continuous t in [0, 1] flow-matching parameterization.
    """

    def __init__(
        self,
        loc: float = 0.0,
        scale: float = 1.0,
        max_t: float = 1.0,
    ):
        self.loc = float(loc)
        self.scale = float(scale)
        self.max_t = float(max_t)

    def sample(
        self,
        size: Sequence[int],
        device: torch.device,
        dtype: torch.dtype,
    ) -> torch.Tensor:
        normal = torch.randn(size, device=device, dtype=dtype)
        return torch.sigmoid(self.loc + self.scale * normal) * self.max_t


def build_training_timestep_sampler(config: Any):
    sampler_type = _config_get(config, "type", "uniform")
    max_t = _config_get(config, "max_t", 1.0)

    if sampler_type == "uniform":
        return UniformTrainingTimesteps(max_t=max_t)
    if sampler_type in {"logit_normal", "logitnormal"}:
        return LogitNormalTrainingTimesteps(
            loc=_config_get(config, "loc", 0.0),
            scale=_config_get(config, "scale", 1.0),
            max_t=max_t,
        )

    raise ValueError(
        f"Unsupported training timestep sampler type '{sampler_type}'. "
        "Expected one of ['uniform', 'logit_normal']."
    )
