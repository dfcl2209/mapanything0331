import torch
import torch.nn as nn


class DenseConditionFuser(nn.Module):
    def __init__(self, feature_dim: int, condition_dim: int):
        super().__init__()
        self.fuser = nn.Sequential(
            nn.Conv2d(feature_dim + condition_dim + 1, feature_dim, kernel_size=1),
            nn.GroupNorm(8, feature_dim),
            nn.SiLU(),
            nn.Conv2d(feature_dim, feature_dim, kernel_size=3, padding=1),
        )

    def forward(
        self,
        dense_features: torch.Tensor,
        condition_features: torch.Tensor,
        calibration_cond_mask: torch.Tensor,
    ) -> torch.Tensor:
        mask_map = calibration_cond_mask[:, None, None, None].to(dense_features.dtype)
        mask_map = mask_map.expand(
            -1,
            1,
            dense_features.shape[-2],
            dense_features.shape[-1],
        )
        fused = torch.cat([dense_features, condition_features, mask_map], dim=1)
        return dense_features + self.fuser(fused)
