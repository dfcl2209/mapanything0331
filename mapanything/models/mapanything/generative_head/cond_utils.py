from typing import List

import torch
import torch.nn.functional as F


def resize_condition_map(
    condition_map: torch.Tensor,
    target_hw: tuple[int, int],
) -> torch.Tensor:
    if condition_map.shape[-2:] == target_hw:
        return condition_map
    return F.interpolate(
        condition_map,
        size=target_hw,
        mode="bilinear",
        align_corners=False,
    )


def flatten_per_view_tensors(per_view_tensors: List[torch.Tensor]) -> torch.Tensor:
    return torch.cat(per_view_tensors, dim=0)
