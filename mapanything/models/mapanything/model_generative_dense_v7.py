from typing import List, Tuple, Union

import torch

from mapanything.models.mapanything.generative_head import (
    PluckerControlledFactorizedFlowMatchingDenseHead,
)
from mapanything.models.mapanything.model_generative_dense import (
    MapAnythingGenerativeDense,
)
from uniception.models.prediction_heads.base import (
    AdaptorInput,
    PredictionHeadInput,
    PredictionHeadLayeredInput,
    PredictionHeadTokenInput,
)
from uniception.models.prediction_heads.dpt import DPTFeature
from uniception.models.prediction_heads.mlp_head import MLPHead
from uniception.models.prediction_heads.pose_head import PoseHead


class MapAnythingGenerativeDenseV7(MapAnythingGenerativeDense):
    """
    v7 keeps all earlier models intact and adds a new full-geometry branch:
    - v5-style factorized dense FM backbone
    - world-space Plucker-conditioned dense branches
    - pose head stays on the stable regression path for training robustness
    """

    def _initialize_prediction_heads(self, pred_head_config):
        self._dense_conditioning_enabled = True
        self._pose_conditioning_enabled = True

        pred_head_config["feature_head"]["patch_size"] = self.encoder.patch_size
        if self.use_encoder_features_for_dpt:
            pred_head_config["feature_head"]["input_feature_dims"] = [
                self.encoder.enc_embed_dim
            ] + [self.info_sharing.dim] * 3
        else:
            pred_head_config["feature_head"]["input_feature_dims"] = [
                self.info_sharing.dim
            ] * 4

        pred_head_config["pose_head"]["patch_size"] = self.encoder.patch_size
        pred_head_config["pose_head"]["input_feature_dim"] = self.info_sharing.dim
        pred_head_config["scale_head"]["input_feature_dim"] = self.info_sharing.dim
        pred_head_config["ray_branch"]["input_feature_dim"] = pred_head_config[
            "feature_head"
        ]["feature_dim"]
        pred_head_config["ray_branch"]["scheduler_config"] = pred_head_config[
            "scheduler"
        ]
        pred_head_config["depth_branch"]["input_feature_dim"] = pred_head_config[
            "feature_head"
        ]["feature_dim"]
        pred_head_config["depth_branch"]["scheduler_config"] = pred_head_config[
            "scheduler"
        ]

        self.dpt_feature_head = DPTFeature(**pred_head_config["feature_head"])
        self.dense_head = PluckerControlledFactorizedFlowMatchingDenseHead(
            feature_head=self.dpt_feature_head,
            ray_branch_config=pred_head_config["ray_branch"],
            depth_branch_config=pred_head_config["depth_branch"],
            depth_condition_config=pred_head_config["depth_condition"],
            plucker_condition_config=pred_head_config["plucker_condition"],
            confidence_mask_condition_config=pred_head_config.get(
                "confidence_mask_condition", None
            ),
            auxiliary_output_dim=pred_head_config["auxiliary_output_dim"],
            condition_config=pred_head_config["cond"],
            gradient_checkpointing=pred_head_config["gradient_checkpointing"],
        )
        self.pose_head = PoseHead(**pred_head_config["pose_head"])
        self.scale_head = MLPHead(**pred_head_config["scale_head"])

    def _prepare_dense_condition_views(self, views: List[dict]) -> List[dict]:
        use_calibration = getattr(self, "_dense_conditioning_enabled", True)
        use_pose = getattr(self, "_pose_conditioning_enabled", True)
        if use_calibration and use_pose:
            return views

        stripped_views = []
        for view in views:
            stripped_view = dict(view)
            if not use_calibration:
                for key in [
                    "ray_directions_cam",
                    "ray_directions",
                    "camera_intrinsics",
                    "intrinsics",
                ]:
                    stripped_view.pop(key, None)
            if not use_pose:
                for key in [
                    "camera_pose_quats",
                    "camera_pose_trans",
                    "camera_poses",
                ]:
                    stripped_view.pop(key, None)
            stripped_views.append(stripped_view)
        return stripped_views

    def _configure_geometric_input_config(
        self,
        use_calibration: bool,
        use_depth: bool,
        use_pose: bool,
        use_depth_scale: bool,
        use_pose_scale: bool,
    ):
        super()._configure_geometric_input_config(
            use_calibration=use_calibration,
            use_depth=use_depth,
            use_pose=use_pose,
            use_depth_scale=use_depth_scale,
            use_pose_scale=use_pose_scale,
        )
        self._dense_conditioning_enabled = use_calibration
        self._pose_conditioning_enabled = use_pose

    def _restore_original_geometric_input_config(self):
        super()._restore_original_geometric_input_config()
        self._dense_conditioning_enabled = True
        self._pose_conditioning_enabled = True

    def downstream_head(
        self,
        dense_head_inputs: Union[torch.Tensor, List[torch.Tensor]],
        scale_head_inputs: torch.Tensor,
        img_shape: Tuple[int, int],
        memory_efficient_inference: bool = False,
        minibatch_size: int = None,
    ):
        if memory_efficient_inference:
            batch_size = dense_head_inputs[0].shape[0]
            minibatch = (
                minibatch_size
                if minibatch_size is not None
                else self._compute_adaptive_minibatch_size()
            )
            num_batches = (batch_size + minibatch - 1) // minibatch

            dense_final_outputs_list = []
            pose_final_outputs_list = []

            flow_loss_numer = None
            flow_loss_denom = 0
            ray_flow_loss_numer = None
            depth_flow_loss_numer = None
            dense_cond_ratio_numer = None
            dense_cond_ratio_denom = 0

            for batch_idx in range(num_batches):
                start_idx = batch_idx * minibatch
                end_idx = min((batch_idx + 1) * minibatch, batch_size)
                current_batch_size = end_idx - start_idx
                dense_head_inputs_batch = [
                    x[start_idx:end_idx] for x in dense_head_inputs
                ]
                views_batch = self._slice_views_for_flat_batch(
                    self._current_forward_views,
                    start_idx=start_idx,
                    end_idx=end_idx,
                )
                conditioned_views_batch = self._prepare_dense_condition_views(views_batch)

                dense_final_outputs_batch, dense_aux_batch = self.downstream_dense_head(
                    dense_head_inputs_batch,
                    img_shape,
                    views=views_batch,
                )
                dense_final_outputs_list.append(dense_final_outputs_batch)

                if dense_aux_batch.flow_matching_loss is not None:
                    batch_flow_loss = dense_aux_batch.flow_matching_loss * current_batch_size
                    flow_loss_numer = (
                        batch_flow_loss
                        if flow_loss_numer is None
                        else flow_loss_numer + batch_flow_loss
                    )
                    flow_loss_denom += current_batch_size
                if dense_aux_batch.ray_flow_matching_loss is not None:
                    batch_ray_flow_loss = (
                        dense_aux_batch.ray_flow_matching_loss * current_batch_size
                    )
                    ray_flow_loss_numer = (
                        batch_ray_flow_loss
                        if ray_flow_loss_numer is None
                        else ray_flow_loss_numer + batch_ray_flow_loss
                    )
                if dense_aux_batch.depth_flow_matching_loss is not None:
                    batch_depth_flow_loss = (
                        dense_aux_batch.depth_flow_matching_loss * current_batch_size
                    )
                    depth_flow_loss_numer = (
                        batch_depth_flow_loss
                        if depth_flow_loss_numer is None
                        else depth_flow_loss_numer + batch_depth_flow_loss
                    )
                if dense_aux_batch.calibration_cond_ratio is not None:
                    batch_cond_ratio = (
                        dense_aux_batch.calibration_cond_ratio * current_batch_size
                    )
                    dense_cond_ratio_numer = (
                        batch_cond_ratio
                        if dense_cond_ratio_numer is None
                        else dense_cond_ratio_numer + batch_cond_ratio
                    )
                    dense_cond_ratio_denom += current_batch_size

                pose_head_inputs_batch = dense_head_inputs[-1][start_idx:end_idx]
                pose_head_outputs_batch = self.pose_head(
                    PredictionHeadInput(last_feature=pose_head_inputs_batch)
                )
                pose_final_outputs_batch = self.pose_adaptor(
                    AdaptorInput(
                        adaptor_feature=pose_head_outputs_batch.decoded_channels,
                        output_shape_hw=img_shape,
                    )
                )
                pose_final_outputs_list.append(pose_final_outputs_batch)

            available_keys = dense_final_outputs_list[-1].__dict__.keys()
            dense_pred_data_dict = {
                key: torch.cat(
                    [getattr(output, key) for output in dense_final_outputs_list], dim=0
                )
                for key in available_keys
            }
            dense_final_outputs = dense_final_outputs_list[-1].__class__(
                **dense_pred_data_dict
            )

            available_keys = pose_final_outputs_list[-1].__dict__.keys()
            pose_pred_data_dict = {
                key: torch.cat(
                    [getattr(output, key) for output in pose_final_outputs_list], dim=0
                )
                for key in available_keys
            }
            pose_final_outputs = pose_final_outputs_list[-1].__class__(
                **pose_pred_data_dict
            )

            self._last_dense_head_aux = {
                "_generative_dense_fm_loss": (
                    flow_loss_numer / flow_loss_denom
                    if flow_loss_numer is not None and flow_loss_denom > 0
                    else None
                ),
                "_generative_dense_cond_ratio": (
                    dense_cond_ratio_numer / dense_cond_ratio_denom
                    if dense_cond_ratio_numer is not None and dense_cond_ratio_denom > 0
                    else None
                ),
                "_generative_dense_ray_fm_loss": (
                    ray_flow_loss_numer / flow_loss_denom
                    if ray_flow_loss_numer is not None and flow_loss_denom > 0
                    else None
                ),
                "_generative_dense_depth_fm_loss": (
                    depth_flow_loss_numer / flow_loss_denom
                    if depth_flow_loss_numer is not None and flow_loss_denom > 0
                    else None
                ),
            }
            self._last_pose_head_aux = None
        else:
            dense_final_outputs, dense_aux_outputs = self.downstream_dense_head(
                dense_head_inputs,
                img_shape,
            )
            pose_head_outputs = self.pose_head(
                PredictionHeadInput(last_feature=dense_head_inputs[-1])
            )
            pose_final_outputs = self.pose_adaptor(
                AdaptorInput(
                    adaptor_feature=pose_head_outputs.decoded_channels,
                    output_shape_hw=img_shape,
                )
            )
            self._last_dense_head_aux = {
                "_generative_dense_fm_loss": dense_aux_outputs.flow_matching_loss,
                "_generative_dense_cond_ratio": dense_aux_outputs.calibration_cond_ratio,
                "_generative_dense_ray_fm_loss": dense_aux_outputs.ray_flow_matching_loss,
                "_generative_dense_depth_fm_loss": dense_aux_outputs.depth_flow_matching_loss,
            }
            self._last_pose_head_aux = None

        scale_head_output = self.scale_head(
            PredictionHeadTokenInput(last_feature=scale_head_inputs)
        )
        scale_final_output = self.scale_adaptor(
            AdaptorInput(
                adaptor_feature=scale_head_output.decoded_channels,
                output_shape_hw=img_shape,
            )
        )
        scale_final_output = scale_final_output.value.squeeze(-1)

        return dense_final_outputs, pose_final_outputs, scale_final_output

    def forward(self, views, memory_efficient_inference=False, minibatch_size=None):
        res = super().forward(
            views=views,
            memory_efficient_inference=memory_efficient_inference,
            minibatch_size=minibatch_size,
        )
        pose_aux = getattr(self, "_last_pose_head_aux", None)
        if pose_aux is not None and res:
            for pred in res:
                if pose_aux["_generative_pose_fm_loss"] is not None:
                    pred["_generative_pose_fm_loss"] = pose_aux["_generative_pose_fm_loss"]
                if pose_aux["_generative_pose_plucker_loss"] is not None:
                    pred["_generative_pose_plucker_loss"] = pose_aux[
                        "_generative_pose_plucker_loss"
                    ]
                pred["_generative_pose_cond_ratio"] = pose_aux[
                    "_generative_pose_cond_ratio"
                ]
        return res

    @torch.inference_mode()
    def infer(self, *args, **kwargs):
        preds = super().infer(*args, **kwargs)
        for pred in preds:
            pred.pop("_generative_pose_fm_loss", None)
            pred.pop("_generative_pose_plucker_loss", None)
            pred.pop("_generative_pose_cond_ratio", None)
        return preds
