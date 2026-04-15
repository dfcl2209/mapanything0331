import torch
import torch.nn as nn

from mapanything.models.mapanything.generative_head.cond_utils import (
    resize_condition_map,
)


class GeometryConditionProjector(nn.Module):
    def __init__(
        self,
        input_dim: int,
        hidden_dim: int,
        renormalize_input_condition_map: bool = False,
    ):
        super().__init__()
        self.input_dim = input_dim
        self.renormalize_input_condition_map = renormalize_input_condition_map
        self.projector = nn.Sequential(
            nn.Conv2d(input_dim, hidden_dim, kernel_size=3, padding=1),
            nn.GroupNorm(8, hidden_dim),
            nn.SiLU(),
            nn.Conv2d(hidden_dim, hidden_dim, kernel_size=3, padding=1),
        )
        self.null_condition = nn.Parameter(torch.zeros(1, hidden_dim, 1, 1))

    def _normalize_condition_map(self, condition_map: torch.Tensor) -> torch.Tensor:
        if not self.renormalize_input_condition_map:
            return condition_map
        if self.input_dim != 3:
            return condition_map
        return condition_map / condition_map.norm(dim=1, keepdim=True).clamp(min=1e-8)

    def forward(
        self,
        condition_map: torch.Tensor,
        calibration_cond_mask: torch.Tensor,
        target_hw: tuple[int, int],
    ) -> torch.Tensor:
        condition_map = resize_condition_map(condition_map, target_hw)
        condition_map = self._normalize_condition_map(condition_map)
        projected = self.projector(condition_map)
        cond_mask = calibration_cond_mask[:, None, None, None].to(projected.dtype)
        return projected * cond_mask + self.null_condition * (1 - cond_mask)
