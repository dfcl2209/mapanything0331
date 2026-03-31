import torch
import torch.nn as nn

from mapanything.models.mapanything.generative_head.cond_utils import (
    resize_condition_map,
)


class GeometryConditionProjector(nn.Module):
    def __init__(self, input_dim: int, hidden_dim: int):
        super().__init__()
        self.projector = nn.Sequential(
            nn.Conv2d(input_dim, hidden_dim, kernel_size=3, padding=1),
            nn.GroupNorm(8, hidden_dim),
            nn.SiLU(),
            nn.Conv2d(hidden_dim, hidden_dim, kernel_size=3, padding=1),
        )
        self.null_condition = nn.Parameter(torch.zeros(1, hidden_dim, 1, 1))

    def forward(
        self,
        condition_map: torch.Tensor,
        calibration_cond_mask: torch.Tensor,
        target_hw: tuple[int, int],
    ) -> torch.Tensor:
        condition_map = resize_condition_map(condition_map, target_hw)
        projected = self.projector(condition_map)
        cond_mask = calibration_cond_mask[:, None, None, None].to(projected.dtype)
        return projected * cond_mask + self.null_condition * (1 - cond_mask)
