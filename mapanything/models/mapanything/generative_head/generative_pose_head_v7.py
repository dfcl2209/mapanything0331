from dataclasses import dataclass
from typing import Any, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from mapanything.models.mapanything.generative_head.cfg_utils import (
    ConditionDropConfig,
    resolve_condition_mask,
)
from mapanything.models.mapanything.generative_head.head_fm_dense import (
    FlowMatchingLatentBranch,
    _config_get,
    _config_to_dict,
)
from mapanything.models.mapanything.generative_head.plucker_condition import (
    build_world_space_plucker_condition_map,
    build_world_space_plucker_map_from_camera_rays,
    build_world_space_plucker_map_from_intrinsics_pose,
    plucker_to_tokens,
)
from mapanything.models.mapanything.generative_head.plucker_projector import (
    PluckerContextProjector,
    PluckerTokenProjector,
)
from mapanything.utils.geometry import (
    quaternion_to_rotation_matrix,
    rotation_matrix_to_quaternion,
)


@dataclass
class GenerativePoseHeadOutput:
    decoded_channels: torch.Tensor
    flow_matching_loss: Optional[torch.Tensor] = None
    plucker_supervision_loss: Optional[torch.Tensor] = None
    calibration_cond_ratio: Optional[torch.Tensor] = None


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


def _get_pose_targets_from_view(
    view: dict,
    dtype: torch.dtype,
    device: torch.device,
) -> tuple[Optional[torch.Tensor], Optional[torch.Tensor]]:
    if "camera_pose_quats" in view and "camera_pose_trans" in view:
        pose_quats = view["camera_pose_quats"].to(device=device, dtype=dtype)
        pose_quats = pose_quats / pose_quats.norm(dim=-1, keepdim=True).clamp(min=1e-8)
        pose_trans = view["camera_pose_trans"].to(device=device, dtype=dtype)
        return pose_quats, pose_trans

    if "camera_poses" in view:
        camera_pose = view["camera_poses"]
        if isinstance(camera_pose, tuple) and len(camera_pose) == 2:
            pose_quats, pose_trans = camera_pose
            pose_quats = pose_quats.to(device=device, dtype=dtype)
            pose_quats = pose_quats / pose_quats.norm(dim=-1, keepdim=True).clamp(
                min=1e-8
            )
            pose_trans = pose_trans.to(device=device, dtype=dtype)
            return pose_quats, pose_trans
        if torch.is_tensor(camera_pose) and camera_pose.shape[-2:] == (4, 4):
            camera_pose = camera_pose.to(device=device, dtype=dtype)
            rotation = camera_pose[:, :3, :3]
            pose_trans = camera_pose[:, :3, 3]
            pose_quats = rotation_matrix_to_quaternion(rotation)
            pose_quats = pose_quats / pose_quats.norm(dim=-1, keepdim=True).clamp(
                min=1e-8
            )
            return pose_quats, pose_trans

    return None, None


class GenerativePoseHeadV7(nn.Module):
    def __init__(
        self,
        input_feature_dim: int,
        hidden_dim: int = 256,
        token_dim: int = 256,
        num_cross_attn_layers: int = 1,
        num_attention_heads: int = 8,
        plucker_token_hidden_dim: int = 128,
        time_embed_dim: int = 128,
        num_flow_blocks: int = 2,
        num_inference_steps: int = 1,
        scheduler_config: Optional[dict] = None,
        gradient_checkpointing: bool = False,
        use_random_latent_init: bool = True,
        train_latent_init_mode: Optional[str] = None,
        eval_latent_init_mode: Optional[str] = None,
        fixed_latent_seed: int = 3407,
        training_timestep_sampler_config: Optional[dict] = None,
        condition_config: Optional[dict] = None,
        plucker_condition_config: Optional[dict] = None,
        plucker_injection_mode: str = "cross_attn",
    ):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.plucker_injection_mode = plucker_injection_mode
        self.prefer_input_ray_directions = _config_get(
            condition_config,
            "prefer_input_ray_directions",
            True,
        )
        self.build_ray_from_intrinsics_if_missing = _config_get(
            condition_config,
            "build_ray_from_intrinsics_if_missing",
            True,
        )
        self.null_condition_strategy = _config_get(
            condition_config,
            "null_condition_strategy",
            "zeros",
        )
        self.moment_rescale = _config_get(
            plucker_condition_config,
            "moment_rescale",
            1.0,
        )
        cfg_config = _config_to_dict(_config_get(condition_config, "cfg", condition_config))
        self.condition_config = ConditionDropConfig(**cfg_config)

        self.pose_token_projector = nn.Linear(input_feature_dim, token_dim)
        self.plucker_token_projector = PluckerTokenProjector(
            input_dim=_config_get(plucker_condition_config, "condition_input_dim", 6),
            hidden_dim=plucker_token_hidden_dim,
            output_dim=token_dim,
        )
        if self.plucker_injection_mode == "cross_attn":
            self.cross_attn_layers = nn.ModuleList(
                [
                    nn.MultiheadAttention(
                        embed_dim=token_dim,
                        num_heads=num_attention_heads,
                        batch_first=True,
                    )
                    for _ in range(num_cross_attn_layers)
                ]
            )
            self.cross_attn_norms = nn.ModuleList(
                [nn.LayerNorm(token_dim) for _ in range(num_cross_attn_layers)]
            )
            self.concat_token_fuser = None
        elif self.plucker_injection_mode == "concat_proj":
            self.cross_attn_layers = nn.ModuleList()
            self.cross_attn_norms = nn.ModuleList()
            self.concat_token_fuser = nn.Sequential(
                nn.Linear(token_dim * 2, token_dim),
                nn.SiLU(),
                nn.Linear(token_dim, token_dim),
            )
        else:
            raise ValueError(
                f"Unsupported GenerativePoseHeadV7 plucker_injection_mode: {self.plucker_injection_mode}"
            )

        self.global_feature_projector = nn.Sequential(
            nn.Linear(token_dim, hidden_dim),
            nn.SiLU(),
        )
        self.global_condition_projector = nn.Sequential(
            nn.Linear(token_dim, hidden_dim),
            nn.SiLU(),
        )
        self.global_condition_context = PluckerContextProjector(
            input_dim=_config_get(plucker_condition_config, "condition_input_dim", 6),
            hidden_dim=hidden_dim,
            output_dim=hidden_dim,
        )
        self.pose_branch = FlowMatchingLatentBranch(
            input_feature_dim=hidden_dim,
            output_dim=7,
            hidden_dim=hidden_dim,
            num_flow_blocks=num_flow_blocks,
            time_embed_dim=time_embed_dim,
            num_inference_steps=num_inference_steps,
            scheduler_config=scheduler_config,
            gradient_checkpointing=gradient_checkpointing,
            condition_dim=hidden_dim,
            condition_injection_block_ids=list(range(num_flow_blocks)),
            normalize_condition_features=True,
            use_random_latent_init=use_random_latent_init,
            train_latent_init_mode=train_latent_init_mode,
            eval_latent_init_mode=eval_latent_init_mode,
            fixed_latent_seed=fixed_latent_seed,
            training_timestep_sampler_config=training_timestep_sampler_config,
        )

    @staticmethod
    def _normalize_pose_output(sample: torch.Tensor) -> torch.Tensor:
        pose_trans = sample[:, :3]
        pose_quats = sample[:, 3:]
        pose_quats = pose_quats / pose_quats.norm(dim=1, keepdim=True).clamp(min=1e-8)
        return torch.cat([pose_trans, pose_quats], dim=1)

    @staticmethod
    def _pose_vectors_to_matrix(
        pose_vectors: torch.Tensor,
        dtype: torch.dtype,
        device: torch.device,
    ) -> torch.Tensor:
        pose_trans = pose_vectors[:, :3].to(device=device, dtype=dtype)
        pose_quats = pose_vectors[:, 3:].to(device=device, dtype=dtype)
        pose_quats = pose_quats / pose_quats.norm(dim=-1, keepdim=True).clamp(min=1e-8)
        pose_rotation = quaternion_to_rotation_matrix(pose_quats)
        camera_pose = torch.eye(4, dtype=dtype, device=device).unsqueeze(0).repeat(
            pose_vectors.shape[0], 1, 1
        )
        camera_pose[:, :3, :3] = pose_rotation
        camera_pose[:, :3, 3] = pose_trans
        return camera_pose

    def _build_pose_targets(
        self,
        views,
        dtype: torch.dtype,
        device: torch.device,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        pose_targets = []
        pose_masks = []

        for view in views:
            batch_size = view["img"].shape[0]
            pose_quats, pose_trans = _get_pose_targets_from_view(
                view=view,
                dtype=dtype,
                device=device,
            )
            if pose_quats is None or pose_trans is None:
                pose_targets.append(torch.zeros(batch_size, 7, dtype=dtype, device=device))
                pose_masks.append(torch.zeros(batch_size, 7, dtype=dtype, device=device))
                continue

            pose_targets.append(torch.cat([pose_trans, pose_quats], dim=1))
            pose_masks.append(torch.ones(batch_size, 7, dtype=dtype, device=device))

        return torch.cat(pose_targets, dim=0), torch.cat(pose_masks, dim=0)

    def _compute_plucker_supervision_loss(
        self,
        predicted_pose_vectors: torch.Tensor,
        views,
        patch_hw: tuple[int, int],
        gt_patch_plucker_map: torch.Tensor,
        gt_available_mask: torch.Tensor,
        dtype: torch.dtype,
        device: torch.device,
    ) -> Optional[torch.Tensor]:
        split_sizes = [view["img"].shape[0] for view in views]
        predicted_pose_splits = predicted_pose_vectors.split(split_sizes, dim=0)
        gt_plucker_splits = gt_patch_plucker_map.split(split_sizes, dim=0)
        gt_mask_splits = gt_available_mask.split(split_sizes, dim=0)

        pred_patch_maps = []
        pred_masks = []

        for predicted_pose_view, gt_mask_view, view in zip(
            predicted_pose_splits,
            gt_mask_splits,
            views,
        ):
            intrinsics = _get_intrinsics_from_view(view)
            ray_directions_cam = _get_ray_dirs_from_view(view)
            if intrinsics is None and ray_directions_cam is None:
                pred_patch_maps.append(
                    torch.zeros(
                        predicted_pose_view.shape[0],
                        6,
                        patch_hw[0],
                        patch_hw[1],
                        dtype=dtype,
                        device=device,
                    )
                )
                pred_masks.append(torch.zeros_like(gt_mask_view))
                continue

            predicted_pose_matrix = self._pose_vectors_to_matrix(
                pose_vectors=predicted_pose_view,
                dtype=dtype,
                device=device,
            )
            if ray_directions_cam is not None and self.prefer_input_ray_directions:
                predicted_plucker = build_world_space_plucker_map_from_camera_rays(
                    ray_directions_cam=ray_directions_cam.to(device=device, dtype=dtype),
                    camera_pose=predicted_pose_matrix,
                    dtype=dtype,
                    device=device,
                    moment_rescale=self.moment_rescale,
                )
            elif intrinsics is not None and self.build_ray_from_intrinsics_if_missing:
                predicted_plucker = build_world_space_plucker_map_from_intrinsics_pose(
                    intrinsics=intrinsics.to(device=device, dtype=dtype),
                    camera_pose=predicted_pose_matrix,
                    image_hw=view["img"].shape[-2:],
                    dtype=dtype,
                    device=device,
                    moment_rescale=self.moment_rescale,
                )
            else:
                predicted_plucker = None

            if predicted_plucker is None:
                pred_patch_maps.append(
                    torch.zeros(
                        predicted_pose_view.shape[0],
                        6,
                        patch_hw[0],
                        patch_hw[1],
                        dtype=dtype,
                        device=device,
                    )
                )
                pred_masks.append(torch.zeros_like(gt_mask_view))
                continue

            pred_patch_map, _ = plucker_to_tokens(
                condition_map=predicted_plucker.permute(0, 3, 1, 2),
                patch_hw=patch_hw,
            )
            pred_patch_maps.append(pred_patch_map)
            pred_masks.append(gt_mask_view)

        if len(pred_patch_maps) == 0:
            return None

        pred_patch_maps = torch.cat(pred_patch_maps, dim=0)
        gt_patch_maps = torch.cat(gt_plucker_splits, dim=0)
        pred_masks = torch.cat(pred_masks, dim=0)
        valid_mask = pred_masks.float()[:, None, None, None]
        denom = valid_mask.sum().clamp(min=1.0)
        return ((pred_patch_maps - gt_patch_maps).square() * valid_mask).sum() / denom

    def forward(
        self,
        pose_features: torch.Tensor,
        views,
    ) -> GenerativePoseHeadOutput:
        if pose_features.ndim != 4:
            raise ValueError(
                f"GenerativePoseHeadV7 expects pose_features to be 4D, got {pose_features.shape}."
            )

        batch_size, _, token_h, token_w = pose_features.shape
        pose_tokens = pose_features.flatten(2).transpose(1, 2).contiguous()
        pose_tokens = self.pose_token_projector(pose_tokens)

        plucker_condition_output = build_world_space_plucker_condition_map(
            views=views,
            dtype=pose_features.dtype,
            device=pose_features.device,
            prefer_input_ray_directions=self.prefer_input_ray_directions,
            build_ray_from_intrinsics_if_missing=self.build_ray_from_intrinsics_if_missing,
            moment_rescale=self.moment_rescale,
            null_condition_strategy=self.null_condition_strategy,
            patch_hw=(token_h, token_w),
        )
        plucker_cond_mask = resolve_condition_mask(
            condition_available=plucker_condition_output.calibration_cond_mask,
            cfg_config=self.condition_config,
            training=self.training,
        )
        plucker_tokens = self.plucker_token_projector(
            plucker_condition_output.patch_tokens,
            calibration_cond_mask=plucker_cond_mask,
        )

        if self.plucker_injection_mode == "cross_attn":
            for cross_attn, norm in zip(self.cross_attn_layers, self.cross_attn_norms):
                attended_tokens, _ = cross_attn(
                    query=pose_tokens,
                    key=plucker_tokens,
                    value=plucker_tokens,
                    need_weights=False,
                )
                pose_tokens = norm(pose_tokens + attended_tokens)
        else:
            pose_tokens = self.concat_token_fuser(
                torch.cat([pose_tokens, plucker_tokens], dim=-1)
            )

        pooled_pose_features = pose_tokens.mean(dim=1)
        pooled_plucker_features = plucker_tokens.mean(dim=1)
        global_features = self.global_feature_projector(pooled_pose_features)
        global_conditions = self.global_condition_projector(pooled_plucker_features)
        global_conditions = global_conditions + self.global_condition_context(
            condition_map=plucker_condition_output.condition_map,
            calibration_cond_mask=plucker_cond_mask,
            target_hw=None,
        )

        global_features = global_features[:, :, None, None]
        global_conditions = global_conditions[:, :, None, None]

        predicted_pose = self.pose_branch.sample(
            features=global_features,
            condition_features=global_conditions,
            condition_mask=plucker_cond_mask,
            output_normalizer=self._normalize_pose_output,
        )
        predicted_pose = predicted_pose.view(batch_size, 7)

        pose_fm_loss = None
        plucker_supervision_loss = None
        if self.training and views is not None:
            pose_targets, pose_target_mask = self._build_pose_targets(
                views=views,
                dtype=pose_features.dtype,
                device=pose_features.device,
            )
            pose_fm_loss = self.pose_branch.compute_flow_matching_loss(
                features=global_features,
                target=pose_targets[:, :, None, None],
                target_mask=pose_target_mask[:, :, None, None],
                condition_features=global_conditions,
                condition_mask=plucker_cond_mask,
            )
            plucker_supervision_loss = self._compute_plucker_supervision_loss(
                predicted_pose_vectors=predicted_pose,
                views=views,
                patch_hw=(token_h, token_w),
                gt_patch_plucker_map=plucker_condition_output.patch_condition_map,
                gt_available_mask=plucker_condition_output.calibration_cond_mask,
                dtype=pose_features.dtype,
                device=pose_features.device,
            )

        return GenerativePoseHeadOutput(
            decoded_channels=predicted_pose,
            flow_matching_loss=pose_fm_loss,
            plucker_supervision_loss=plucker_supervision_loss,
            calibration_cond_ratio=plucker_cond_mask.float().mean(),
        )
