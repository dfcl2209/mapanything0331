from typing import List, Tuple, Union

import torch

from mapanything.models.mapanything.generative_head import (
    FactorizedIntrinsicAwareFlowMatchingDenseHead,
    IntrinsicAwareFlowMatchingDenseHead,
    IntrinsicsControlledFactorizedFlowMatchingDenseHead,
    IntrinsicsControlledStagedFlowMatchingDenseHead,
)
from mapanything.models.mapanything.model import MapAnything
from uniception.models.prediction_heads.base import (
    AdaptorInput,
    PredictionHeadInput,
    PredictionHeadLayeredInput,
    PredictionHeadTokenInput,
)
from uniception.models.prediction_heads.dpt import DPTFeature
from uniception.models.prediction_heads.mlp_head import MLPHead
from uniception.models.prediction_heads.pose_head import PoseHead


class MapAnythingGenerativeDense(MapAnything):
    """
    MapAnything v1:
    - keeps pose and scale heads unchanged
    - replaces only dense DPT regressor with intrinsic-aware flow matching head
    """

    def _initialize_prediction_heads(self, pred_head_config):
        self._dense_conditioning_enabled = True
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

        self.dpt_feature_head = DPTFeature(**pred_head_config["feature_head"])
        if (
            "ray_branch" in pred_head_config
            and "depth_branch" in pred_head_config
            and "depth_early_condition" in pred_head_config
            and "depth_late_condition" in pred_head_config
        ):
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
            self.dense_head = IntrinsicsControlledStagedFlowMatchingDenseHead(
                feature_head=self.dpt_feature_head,
                ray_branch_config=pred_head_config["ray_branch"],
                depth_branch_config=pred_head_config["depth_branch"],
                depth_early_condition_config=pred_head_config["depth_early_condition"],
                depth_late_condition_config=pred_head_config["depth_late_condition"],
                auxiliary_output_dim=pred_head_config["auxiliary_output_dim"],
                condition_config=pred_head_config["cond"],
                gradient_checkpointing=pred_head_config["gradient_checkpointing"],
            )
        elif (
            "ray_branch" in pred_head_config
            and "depth_branch" in pred_head_config
            and "depth_condition" in pred_head_config
        ):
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
            self.dense_head = IntrinsicsControlledFactorizedFlowMatchingDenseHead(
                feature_head=self.dpt_feature_head,
                ray_branch_config=pred_head_config["ray_branch"],
                depth_branch_config=pred_head_config["depth_branch"],
                depth_condition_config=pred_head_config["depth_condition"],
                auxiliary_output_dim=pred_head_config["auxiliary_output_dim"],
                condition_config=pred_head_config["cond"],
                gradient_checkpointing=pred_head_config["gradient_checkpointing"],
            )
        elif "ray_branch" in pred_head_config and "depth_branch" in pred_head_config:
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
            self.dense_head = FactorizedIntrinsicAwareFlowMatchingDenseHead(
                feature_head=self.dpt_feature_head,
                ray_branch_config=pred_head_config["ray_branch"],
                depth_branch_config=pred_head_config["depth_branch"],
                auxiliary_output_dim=pred_head_config["auxiliary_output_dim"],
                condition_config=pred_head_config["cond"],
                gradient_checkpointing=pred_head_config["gradient_checkpointing"],
            )
        else:
            pred_head_config["regressor_head"]["input_feature_dim"] = pred_head_config[
                "feature_head"
            ]["feature_dim"]
            self.dense_head = IntrinsicAwareFlowMatchingDenseHead(
                feature_head=self.dpt_feature_head,
                **pred_head_config["regressor_head"],
            )
        self.pose_head = PoseHead(**pred_head_config["pose_head"])
        self.scale_head = MLPHead(**pred_head_config["scale_head"])

    def downstream_dense_head(
        self,
        dense_head_inputs: Union[torch.Tensor, List[torch.Tensor]],
        img_shape: Tuple[int, int],
        views: List[dict] | None = None,
    ):
        views = self._prepare_dense_condition_views(
            self._current_forward_views if views is None else views
        )
        dense_head_outputs = self.dense_head(
            PredictionHeadLayeredInput(
                list_features=dense_head_inputs,
                target_output_shape=img_shape,
            ),
            views=views,
        )
        dense_final_outputs = self.dense_adaptor(
            AdaptorInput(
                adaptor_feature=dense_head_outputs.decoded_channels,
                output_shape_hw=img_shape,
            )
        )
        return dense_final_outputs, dense_head_outputs

    def _prepare_dense_condition_views(self, views: List[dict]) -> List[dict]:
        if getattr(self, "_dense_conditioning_enabled", True):
            return views

        stripped_views = []
        for view in views:
            stripped_view = dict(view)
            for key in [
                "ray_directions_cam",
                "ray_directions",
                "camera_intrinsics",
                "intrinsics",
            ]:
                stripped_view.pop(key, None)
            stripped_views.append(stripped_view)
        return stripped_views

    def _slice_views_for_flat_batch(
        self,
        views: List[dict],
        start_idx: int,
        end_idx: int,
    ) -> List[dict]:
        batch_size_per_view = views[0]["img"].shape[0]
        sliced_views = []
        flat_offset = 0
        for view in views:
            view_start = flat_offset
            view_end = flat_offset + batch_size_per_view
            overlap_start = max(start_idx, view_start)
            overlap_end = min(end_idx, view_end)
            flat_offset = view_end
            if overlap_start >= overlap_end:
                continue

            local_start = overlap_start - view_start
            local_end = overlap_end - view_start
            sliced_view = {}
            for key, value in view.items():
                if (
                    torch.is_tensor(value)
                    and value.ndim > 0
                    and value.shape[0] == batch_size_per_view
                ):
                    sliced_view[key] = value[local_start:local_end]
                else:
                    sliced_view[key] = value
            sliced_views.append(sliced_view)
        return sliced_views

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

    def _restore_original_geometric_input_config(self):
        super()._restore_original_geometric_input_config()
        self._dense_conditioning_enabled = True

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
            cond_ratio_numer = None
            cond_ratio_denom = 0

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
                batch_cond_ratio = (
                    dense_aux_batch.calibration_cond_ratio * current_batch_size
                )
                cond_ratio_numer = (
                    batch_cond_ratio
                    if cond_ratio_numer is None
                    else cond_ratio_numer + batch_cond_ratio
                )
                cond_ratio_denom += current_batch_size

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
                    cond_ratio_numer / cond_ratio_denom
                    if cond_ratio_numer is not None and cond_ratio_denom > 0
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
        # Keep a shallow-copied view list so the base model can attach sampled
        # optional-geometry fields without mutating the caller's input objects.
        self._current_forward_views = [dict(view) for view in views]
        res = super().forward(
            views=views,
            memory_efficient_inference=memory_efficient_inference,
            minibatch_size=minibatch_size,
        )
        dense_aux = getattr(self, "_last_dense_head_aux", None)
        if dense_aux is not None and res:
            for pred in res:
                if dense_aux["_generative_dense_fm_loss"] is not None:
                    pred["_generative_dense_fm_loss"] = dense_aux[
                        "_generative_dense_fm_loss"
                    ]
                if dense_aux["_generative_dense_ray_fm_loss"] is not None:
                    pred["_generative_dense_ray_fm_loss"] = dense_aux[
                        "_generative_dense_ray_fm_loss"
                    ]
                if dense_aux["_generative_dense_depth_fm_loss"] is not None:
                    pred["_generative_dense_depth_fm_loss"] = dense_aux[
                        "_generative_dense_depth_fm_loss"
                    ]
                pred["_generative_dense_cond_ratio"] = dense_aux[
                    "_generative_dense_cond_ratio"
                ]
        return res

    @torch.inference_mode()
    def infer(self, *args, **kwargs):
        preds = super().infer(*args, **kwargs)
        for pred in preds:
            pred.pop("_generative_dense_fm_loss", None)
            pred.pop("_generative_dense_ray_fm_loss", None)
            pred.pop("_generative_dense_depth_fm_loss", None)
            pred.pop("_generative_dense_cond_ratio", None)
        return preds
