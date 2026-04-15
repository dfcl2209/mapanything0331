from mapanything.models.mapanything.generative_head import (
    CalibrationDepthDiTFlowMatchingDenseHeadV18,
)
from mapanything.models.mapanything.model_generative_dense_v13 import (
    MapAnythingGenerativeDenseV13,
)
from uniception.models.prediction_heads.dpt import DPTFeature
from uniception.models.prediction_heads.mlp_head import MLPHead
from uniception.models.prediction_heads.pose_head import PoseHead


class MapAnythingGenerativeDenseV18(MapAnythingGenerativeDenseV13):
    """
    v18 keeps the v16 depth-branch input surface and swaps in the v17 DiT
    depth denoiser with token-concat condition injection.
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
            "depth_branch"
        ]["geo_feature_dim"]
        pred_head_config["depth_branch"]["scheduler_config"] = pred_head_config[
            "scheduler"
        ]

        self.dpt_feature_head = DPTFeature(**pred_head_config["feature_head"])
        self.dense_head = CalibrationDepthDiTFlowMatchingDenseHeadV18(
            feature_head=self.dpt_feature_head,
            ray_branch_config=pred_head_config["ray_branch"],
            depth_branch_config=pred_head_config["depth_branch"],
            depth_condition_config=pred_head_config["depth_condition"],
            plucker_condition_config=pred_head_config["plucker_condition"],
            confidence_mask_condition_config=pred_head_config.get(
                "confidence_mask_condition",
                None,
            ),
            auxiliary_output_dim=pred_head_config["auxiliary_output_dim"],
            condition_config=pred_head_config["cond"],
            gradient_checkpointing=pred_head_config["gradient_checkpointing"],
            depth_gradient_aux_config=pred_head_config.get(
                "depth_gradient_aux",
                None,
            ),
            cfg_guidance_config=pred_head_config.get("cfg_config", None),
        )
        self.pose_head = PoseHead(**pred_head_config["pose_head"])
        self.scale_head = MLPHead(**pred_head_config["scale_head"])
