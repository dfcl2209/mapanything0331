from dataclasses import dataclass

import torch


@dataclass
class ConditionDropConfig:
    enabled: bool = True
    train_condition_dropout_prob: float = 0.0
    only_drop_when_condition_missing: bool = True
    use_cfg_in_inference: bool = False
    cfg_scale: float = 1.0


@dataclass
class CFGGuidanceConfig:
    enabled: bool = False
    cfg_inference_enabled: bool = False
    guidance_scale: float = 1.0
    ray_guidance_scale: float = 1.0
    depth_guidance_scale: float = 1.0
    share_noisy_latent: bool = True


def resolve_condition_mask(
    condition_available: torch.Tensor,
    cfg_config: ConditionDropConfig,
    training: bool,
) -> torch.Tensor:
    """
    v1 hard constraint:
    - if condition exists, use it deterministically
    - only fall back to null-condition when the data itself has no calibration
    """
    if not cfg_config.enabled:
        return condition_available
    if not training:
        return condition_available
    if cfg_config.only_drop_when_condition_missing:
        return condition_available
    if cfg_config.train_condition_dropout_prob <= 0:
        return condition_available

    keep_mask = (
        torch.rand_like(condition_available.float())
        >= cfg_config.train_condition_dropout_prob
    )
    return condition_available & keep_mask.bool()
