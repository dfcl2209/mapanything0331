import torch
import torch.nn.functional as F

from mapanything.models.mapanything.generative_head.plucker_condition import (
    build_world_space_plucker_map_from_camera_rays,
    build_world_space_plucker_map_from_intrinsics_pose,
)
from mapanything.train.losses import MultiLoss
from mapanything.utils.geometry import (
    quaternion_to_rotation_matrix,
    transform_pose_using_quats_and_trans_2_to_1,
)


def _get_intrinsics_from_view(view: dict) -> torch.Tensor | None:
    if "camera_intrinsics" in view:
        return view["camera_intrinsics"]
    if "intrinsics" in view:
        return view["intrinsics"]
    return None


def _get_ray_dirs_from_view(view: dict) -> torch.Tensor | None:
    if "ray_directions_cam" in view:
        return view["ray_directions_cam"]
    if "ray_directions" in view:
        return view["ray_directions"]
    return None


def _pose_quats_trans_to_matrix(
    pose_quats: torch.Tensor,
    pose_trans: torch.Tensor,
) -> torch.Tensor:
    pose_quats = pose_quats / pose_quats.norm(dim=-1, keepdim=True).clamp(min=1e-8)
    pose_rot = quaternion_to_rotation_matrix(pose_quats)
    pose_mat = torch.eye(
        4,
        dtype=pose_quats.dtype,
        device=pose_quats.device,
    ).unsqueeze(0).repeat(pose_quats.shape[0], 1, 1)
    pose_mat[:, :3, :3] = pose_rot
    pose_mat[:, :3, 3] = pose_trans
    return pose_mat


def _resize_ray_dirs_if_needed(
    ray_directions: torch.Tensor,
    target_hw: tuple[int, int],
) -> torch.Tensor:
    if tuple(ray_directions.shape[1:3]) == tuple(target_hw):
        return ray_directions
    ray_directions = F.interpolate(
        ray_directions.permute(0, 3, 1, 2),
        size=target_hw,
        mode="bilinear",
        align_corners=False,
    )
    return ray_directions.permute(0, 2, 3, 1).contiguous()


class GenerativeDenseAuxLoss(MultiLoss):
    """
    Reads the auxiliary flow-matching scalar emitted by the generative dense head.
    """

    def __init__(self, aux_key: str = "_generative_dense_fm_loss"):
        super().__init__()
        self.aux_key = aux_key

    def get_name(self):
        return f"GenerativeDenseAuxLoss(aux_key='{self.aux_key}')"

    def compute_loss(self, batch, preds, **kw):
        if not preds or self.aux_key not in preds[0]:
            device = batch[0]["img"].device
            zero = torch.zeros((), device=device)
            return zero, {self.aux_key: 0.0}

        loss = preds[0][self.aux_key]
        return loss, {self.aux_key: float(loss.detach())}


class GenerativePoseAuxLoss(GenerativeDenseAuxLoss):
    """
    Alias for auxiliary losses emitted by the v7 generative pose branch.
    """

    def get_name(self):
        return f"GenerativePoseAuxLoss(aux_key='{self.aux_key}')"


class WorldSpacePluckerConsistencyLoss(MultiLoss):
    """
    Align predicted camera-frame rays + predicted pose with the GT world-space
    Plucker conditioning built from calibration / pose supervision.
    """

    def __init__(
        self,
        prefer_input_ray_directions: bool = True,
        build_ray_from_intrinsics_if_missing: bool = True,
        moment_rescale: float = 1.0,
        direction_loss_weight: float = 1.0,
        moment_loss_weight: float = 1.0,
    ):
        super().__init__()
        self.prefer_input_ray_directions = prefer_input_ray_directions
        self.build_ray_from_intrinsics_if_missing = build_ray_from_intrinsics_if_missing
        self.moment_rescale = moment_rescale
        self.direction_loss_weight = direction_loss_weight
        self.moment_loss_weight = moment_loss_weight

    def get_name(self):
        return (
            "WorldSpacePluckerConsistencyLoss("
            f"direction_loss_weight={self.direction_loss_weight}, "
            f"moment_loss_weight={self.moment_loss_weight}, "
            f"moment_rescale={self.moment_rescale})"
        )

    def _build_gt_pose_in_view0(
        self,
        batch: list[dict],
        view_idx: int,
        dtype: torch.dtype,
        device: torch.device,
    ) -> torch.Tensor:
        if view_idx == 0:
            batch_size = batch[0]["img"].shape[0]
            return torch.eye(4, dtype=dtype, device=device).unsqueeze(0).repeat(
                batch_size, 1, 1
            )

        gt_quats_in_view0, gt_trans_in_view0 = transform_pose_using_quats_and_trans_2_to_1(
            batch[0]["camera_pose_quats"].to(device=device, dtype=dtype),
            batch[0]["camera_pose_trans"].to(device=device, dtype=dtype),
            batch[view_idx]["camera_pose_quats"].to(device=device, dtype=dtype),
            batch[view_idx]["camera_pose_trans"].to(device=device, dtype=dtype),
        )
        return _pose_quats_trans_to_matrix(gt_quats_in_view0, gt_trans_in_view0)

    def compute_loss(self, batch, preds, **kw):
        device = preds[0]["ray_directions"].device
        dtype = preds[0]["ray_directions"].dtype

        total_loss = torch.zeros((), device=device, dtype=dtype)
        total_dir_loss = torch.zeros((), device=device, dtype=dtype)
        total_moment_loss = torch.zeros((), device=device, dtype=dtype)
        valid_view_count = 0
        details = {}
        self_name = type(self).__name__

        for view_idx, (gt_view, pred_view) in enumerate(zip(batch, preds)):
            pred_pose = _pose_quats_trans_to_matrix(
                pred_view["cam_quats"].to(device=device, dtype=dtype),
                pred_view["cam_trans"].to(device=device, dtype=dtype),
            )
            pred_target_hw = tuple(pred_view["ray_directions"].shape[1:3])
            pred_plucker = build_world_space_plucker_map_from_camera_rays(
                ray_directions_cam=pred_view["ray_directions"].to(device=device, dtype=dtype),
                camera_pose=pred_pose,
                dtype=dtype,
                device=device,
                moment_rescale=self.moment_rescale,
            )

            gt_ray_dirs = _get_ray_dirs_from_view(gt_view)
            gt_intrinsics = _get_intrinsics_from_view(gt_view)
            gt_pose_in_view0 = self._build_gt_pose_in_view0(
                batch=batch,
                view_idx=view_idx,
                dtype=dtype,
                device=device,
            )

            gt_plucker = None
            if gt_ray_dirs is not None and self.prefer_input_ray_directions:
                gt_plucker = build_world_space_plucker_map_from_camera_rays(
                    ray_directions_cam=_resize_ray_dirs_if_needed(
                        gt_ray_dirs.to(device=device, dtype=dtype),
                        pred_target_hw,
                    ),
                    camera_pose=gt_pose_in_view0,
                    dtype=dtype,
                    device=device,
                    moment_rescale=self.moment_rescale,
                )
            elif (
                gt_intrinsics is not None
                and self.build_ray_from_intrinsics_if_missing
            ):
                gt_plucker = build_world_space_plucker_map_from_intrinsics_pose(
                    intrinsics=gt_intrinsics.to(device=device, dtype=dtype),
                    camera_pose=gt_pose_in_view0,
                    image_hw=pred_target_hw,
                    dtype=dtype,
                    device=device,
                    moment_rescale=self.moment_rescale,
                )

            if gt_plucker is None:
                continue

            dir_loss = (pred_plucker[..., :3] - gt_plucker[..., :3]).square().mean()
            moment_loss = (pred_plucker[..., 3:] - gt_plucker[..., 3:]).square().mean()
            view_loss = (
                self.direction_loss_weight * dir_loss
                + self.moment_loss_weight * moment_loss
            )

            total_loss = total_loss + view_loss
            total_dir_loss = total_dir_loss + dir_loss
            total_moment_loss = total_moment_loss + moment_loss
            valid_view_count += 1

            details[f"{self_name}_view{view_idx + 1}"] = float(view_loss.detach())
            details[f"{self_name}_dir_view{view_idx + 1}"] = float(dir_loss.detach())
            details[f"{self_name}_moment_view{view_idx + 1}"] = float(
                moment_loss.detach()
            )

        if valid_view_count == 0:
            zero = torch.zeros((), device=device, dtype=dtype)
            details[f"{self_name}_avg"] = 0.0
            details[f"{self_name}_dir_avg"] = 0.0
            details[f"{self_name}_moment_avg"] = 0.0
            return zero, details

        total_loss = total_loss / valid_view_count
        total_dir_loss = total_dir_loss / valid_view_count
        total_moment_loss = total_moment_loss / valid_view_count
        details[f"{self_name}_avg"] = float(total_loss.detach())
        details[f"{self_name}_dir_avg"] = float(total_dir_loss.detach())
        details[f"{self_name}_moment_avg"] = float(total_moment_loss.detach())
        return total_loss, details
