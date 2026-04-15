# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the Apache License, Version 2.0
# found in the LICENSE file in the root directory of this source tree.

"""
MapAnything demo using ETH3D scene folders as input.

This script supports the ETH3D folder layout already present in this workspace, e.g.:

scene_path/
  images/
    dslr_images/
    dslr_images_undistorted/
  dslr_calibration_jpg/
    cameras.txt
    images.txt
    points3D.txt
  dslr_calibration_undistorted/
    cameras.txt
    images.txt
    points3D.txt

By default the script uses the undistorted image/calibration pair.
"""

import argparse
import os
import re

os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

import numpy as np
import rerun as rr
import torch
from PIL import Image

from mapanything.models import MapAnything, init_model_from_config
from mapanything.utils.colmap import get_camera_matrix, qvec2rotmat, read_model
from mapanything.utils.colmap_export import export_predictions_to_colmap
from mapanything.utils.device import get_device
from mapanything.utils.geometry import closed_form_pose_inverse, depthmap_to_world_frame
from mapanything.utils.image import preprocess_inputs
from mapanything.utils.viz import predictions_to_glb, script_add_rerun_args


VARIANT_TO_SUBDIRS = {
    "undistorted": {
        "image_subdir": "dslr_images_undistorted",
        "calibration_subdir": "dslr_calibration_undistorted",
    },
    "jpg": {
        "image_subdir": "dslr_images",
        "calibration_subdir": "dslr_calibration_jpg",
    },
}

INPUT_MODE_TO_IGNORES = {
    "image_only": {
        "ignore_calibration_inputs": True,
        "ignore_pose_inputs": True,
    },
    "image_intrinsics": {
        "ignore_calibration_inputs": False,
        "ignore_pose_inputs": True,
    },
    "image_pose": {
        "ignore_calibration_inputs": True,
        "ignore_pose_inputs": False,
    },
    "image_intrinsics_pose": {
        "ignore_calibration_inputs": False,
        "ignore_pose_inputs": False,
    },
}


def resolve_eth3d_paths(scene_path, variant, image_subdir=None, calibration_subdir=None):
    if variant not in VARIANT_TO_SUBDIRS:
        raise ValueError(
            f"Unsupported ETH3D variant: {variant}. "
            f"Expected one of {sorted(VARIANT_TO_SUBDIRS)}"
        )

    variant_defaults = VARIANT_TO_SUBDIRS[variant]
    image_subdir = image_subdir or variant_defaults["image_subdir"]
    calibration_subdir = calibration_subdir or variant_defaults["calibration_subdir"]

    images_root = os.path.join(scene_path, "images")
    selected_images_dir = os.path.join(images_root, image_subdir)
    calibration_dir = os.path.join(scene_path, calibration_subdir)

    if not os.path.isdir(images_root):
        raise ValueError(f"Required ETH3D images root not found: {images_root}")
    if not os.path.isdir(selected_images_dir):
        raise ValueError(f"Required ETH3D image folder not found: {selected_images_dir}")
    if not os.path.isdir(calibration_dir):
        raise ValueError(f"Required ETH3D calibration folder not found: {calibration_dir}")

    return {
        "images_root": images_root,
        "selected_images_dir": selected_images_dir,
        "calibration_dir": calibration_dir,
        "image_subdir": image_subdir,
        "calibration_subdir": calibration_subdir,
    }


def collect_eth3d_image_names(images_root, selected_images_dir):
    available_images = set()
    for root, _, file_names in os.walk(selected_images_dir):
        for file_name in file_names:
            if file_name.lower().endswith((".jpg", ".jpeg", ".png")):
                file_path = os.path.join(root, file_name)
                rel_path = os.path.relpath(file_path, images_root)
                available_images.add(rel_path)
    return available_images


def load_eth3d_data(
    scene_path,
    stride=1,
    verbose=False,
    variant="undistorted",
    image_subdir=None,
    calibration_subdir=None,
):
    """
    Load ETH3D scene data for MapAnything inference.

    Returns:
        tuple: (views_list, image_names_list)
            - views_list: List of view dictionaries for MapAnything inference
            - image_names_list: Flat image file names for export convenience
    """
    resolved_paths = resolve_eth3d_paths(
        scene_path=scene_path,
        variant=variant,
        image_subdir=image_subdir,
        calibration_subdir=calibration_subdir,
    )
    images_root = resolved_paths["images_root"]
    selected_images_dir = resolved_paths["selected_images_dir"]
    calibration_dir = resolved_paths["calibration_dir"]

    if verbose:
        print(f"Loading ETH3D data from: {scene_path}")
        print(f"Variant: {variant}")
        print(f"Selected image folder: {selected_images_dir}")
        print(f"Calibration folder: {calibration_dir}")

    try:
        cameras, images_colmap, points3d = read_model(calibration_dir, ext=".txt")
    except Exception as exc:
        raise ValueError(f"Failed to read ETH3D calibration from {calibration_dir}: {exc}")

    if verbose:
        print(
            f"Loaded ETH3D calibration with {len(cameras)} cameras, "
            f"{len(images_colmap)} images, {len(points3d)} 3D points"
        )

    available_images = collect_eth3d_image_names(images_root, selected_images_dir)
    if not available_images:
        raise ValueError(f"No image files found in {selected_images_dir}")

    views_example = []
    image_names_list = []
    processed_count = 0

    colmap_image_names = set(img_info.name for img_info in images_colmap.values())
    missing_images = colmap_image_names - available_images
    if missing_images:
        preview = sorted(missing_images)[:5]
        raise ValueError(
            "ETH3D calibration references images that are missing from the selected "
            f"image folder. First few: {preview}"
        )

    for img_id, img_info in images_colmap.items():
        if processed_count % stride != 0:
            processed_count += 1
            continue

        img_name = img_info.name
        image_path = os.path.join(images_root, img_name)

        try:
            image = Image.open(image_path).convert("RGB")
            image_array = np.array(image).astype(np.uint8)

            cam_info = cameras[img_info.camera_id]
            cam_params = cam_info.params
            intrinsics, _ = get_camera_matrix(
                camera_params=cam_params,
                camera_model=cam_info.model,
            )

            world2cam_matrix = np.eye(4, dtype=np.float32)
            world2cam_matrix[:3, :3] = qvec2rotmat(img_info.qvec).astype(np.float32)
            world2cam_matrix[:3, 3] = img_info.tvec.astype(np.float32)
            pose_matrix = closed_form_pose_inverse(world2cam_matrix[None, :, :])[0]

            view = {
                "img": torch.from_numpy(image_array),
                "intrinsics": torch.from_numpy(intrinsics.astype(np.float32)),
                "camera_poses": torch.from_numpy(pose_matrix.astype(np.float32)),
                "is_metric_scale": torch.tensor([True]),
            }

            views_example.append(view)
            image_names_list.append(os.path.basename(img_name))
            processed_count += 1

            if verbose:
                print(
                    f"Loaded view {len(views_example) - 1}: {img_name} "
                    f"(shape: {image_array.shape}, camera_id: {img_info.camera_id})"
                )

        except Exception as exc:
            if verbose:
                print(f"Warning: Failed to load data for {img_name}: {exc}")
            processed_count += 1
            continue

    if not views_example:
        raise ValueError("No valid ETH3D views found")

    if verbose:
        print(f"Successfully loaded {len(views_example)} ETH3D views with stride={stride}")

    return views_example, image_names_list


def log_data_to_rerun(
    image, depthmap, pose, intrinsics, pts3d, mask, base_name, pts_name, viz_mask=None
):
    height, width = image.shape[0], image.shape[1]
    rr.log(
        base_name,
        rr.Transform3D(
            translation=pose[:3, 3],
            mat3x3=pose[:3, :3],
        ),
    )
    rr.log(
        f"{base_name}/pinhole",
        rr.Pinhole(
            image_from_camera=intrinsics,
            height=height,
            width=width,
            camera_xyz=rr.ViewCoordinates.RDF,
            image_plane_distance=0.1,
        ),
    )
    rr.log(
        f"{base_name}/pinhole/rgb",
        rr.Image(image),
    )
    rr.log(
        f"{base_name}/pinhole/depth",
        rr.DepthImage(depthmap),
    )
    if viz_mask is not None:
        rr.log(
            f"{base_name}/pinhole/mask",
            rr.SegmentationImage(viz_mask.astype(int)),
        )

    filtered_pts = pts3d[mask]
    filtered_pts_col = image[mask]
    rr.log(
        pts_name,
        rr.Points3D(
            positions=filtered_pts.reshape(-1, 3),
            colors=filtered_pts_col.reshape(-1, 3),
        ),
    )


def colorize_depth(depth_map, mask=None):
    if depth_map is None:
        return None

    depth_normalized = depth_map.copy()
    valid_mask = np.isfinite(depth_normalized) & (depth_normalized > 0)
    if mask is not None:
        valid_mask = valid_mask & mask

    if valid_mask.sum() > 0:
        valid_depths = depth_normalized[valid_mask]
        p5 = np.percentile(valid_depths, 5)
        p95 = np.percentile(valid_depths, 95)
        denom = max(p95 - p5, 1e-6)
        depth_normalized[valid_mask] = (depth_normalized[valid_mask] - p5) / denom
        depth_normalized[valid_mask] = np.clip(depth_normalized[valid_mask], 0.0, 1.0)

    import matplotlib.pyplot as plt

    colored = plt.cm.turbo_r(depth_normalized)
    colored = (colored[:, :, :3] * 255).astype(np.uint8)
    colored[~valid_mask] = [255, 255, 255]
    return colored


def save_depth_outputs(output_directory, view_idx, depthmap, mask):
    depth_viz_dir = os.path.join(output_directory, "depth_viz")
    depth_raw_dir = os.path.join(output_directory, "depth_raw")
    os.makedirs(depth_viz_dir, exist_ok=True)
    os.makedirs(depth_raw_dir, exist_ok=True)

    depth_viz = colorize_depth(depthmap, mask=mask)
    Image.fromarray(depth_viz).save(
        os.path.join(depth_viz_dir, f"view_{view_idx:03d}.png")
    )
    np.save(os.path.join(depth_raw_dir, f"view_{view_idx:03d}.npy"), depthmap)


def _extract_state_dict(checkpoint_obj):
    if isinstance(checkpoint_obj, dict) and "model" in checkpoint_obj:
        state_dict = checkpoint_obj["model"]
    else:
        state_dict = checkpoint_obj

    if not isinstance(state_dict, dict):
        raise ValueError("Checkpoint does not contain a valid state_dict")

    if any(key.startswith("module.") for key in state_dict.keys()):
        state_dict = {
            key[len("module.") :] if key.startswith("module.") else key: value
            for key, value in state_dict.items()
        }

    return state_dict


def sanitize_path_component(value):
    sanitized = re.sub(r"[^A-Za-z0-9._-]+", "_", str(value).strip())
    sanitized = sanitized.strip("._")
    return sanitized or "unknown"


def get_model_tag(args):
    if args.model_loader == "hf":
        hf_model_name = (
            "facebook/map-anything-apache" if args.apache else args.hf_model_name
        )
        return sanitize_path_component(hf_model_name.replace("/", "__"))
    return sanitize_path_component(args.model_config_name or "config_model")


def get_checkpoint_tag(args):
    if not args.checkpoint_path:
        return "no_checkpoint"
    checkpoint_name = os.path.basename(args.checkpoint_path)
    checkpoint_stem, _ = os.path.splitext(checkpoint_name)
    return sanitize_path_component(checkpoint_stem)


def resolve_output_directory(args):
    if args.output_directory:
        return args.output_directory

    scene_tag = sanitize_path_component(os.path.basename(os.path.normpath(args.scene_path)))
    model_tag = get_model_tag(args)
    checkpoint_tag = get_checkpoint_tag(args)
    input_mode_tag = sanitize_path_component(args.input_mode)
    return os.path.join(
        "outputs",
        "eth3d_demo",
        scene_tag,
        model_tag,
        checkpoint_tag,
        input_mode_tag,
    )


def load_model(args, device):
    if args.model_loader == "hf":
        hf_model_name = args.hf_model_name
        if args.apache:
            hf_model_name = "facebook/map-anything-apache"
        print(f"Loading HuggingFace model: {hf_model_name}")
        model = MapAnything.from_pretrained(hf_model_name).to(device)
    else:
        if not args.model_config_name:
            raise ValueError(
                "--model_config_name is required when --model_loader=config"
            )
        print(
            f"Loading config model: {args.model_config_name} "
            f"(machine={args.machine})"
        )
        model = init_model_from_config(
            model_name=args.model_config_name,
            device=device,
            machine=args.machine,
        )

    if args.checkpoint_path:
        print(f"Loading checkpoint weights from: {args.checkpoint_path}")
        checkpoint_obj = torch.load(
            args.checkpoint_path,
            map_location=device,
            weights_only=False,
        )
        state_dict = _extract_state_dict(checkpoint_obj)
        print(model.load_state_dict(state_dict, strict=False))

    model.eval()
    return model


def get_parser():
    parser = argparse.ArgumentParser(
        description="MapAnything demo using ETH3D scene folders as input"
    )
    parser.add_argument(
        "--input_mode",
        type=str,
        default="image_intrinsics_pose",
        choices=sorted(INPUT_MODE_TO_IGNORES),
        help="Which inputs to expose to the model during inference",
    )
    parser.add_argument(
        "--model_loader",
        type=str,
        default="hf",
        choices=["hf", "config"],
        help="Load model from HuggingFace or from a local config name",
    )
    parser.add_argument(
        "--hf_model_name",
        type=str,
        default="facebook/map-anything",
        help="HuggingFace model id to load when --model_loader=hf",
    )
    parser.add_argument(
        "--model_config_name",
        type=str,
        default=None,
        help="Config name under configs/model to use when --model_loader=config",
    )
    parser.add_argument(
        "--checkpoint_path",
        type=str,
        default=None,
        help="Optional local checkpoint (.pth) to load on top of the selected model",
    )
    parser.add_argument(
        "--machine",
        type=str,
        default="local",
        help="Machine config name used for config-based model loading",
    )
    parser.add_argument(
        "--scene_path",
        type=str,
        required=True,
        help="Path to the ETH3D scene directory, e.g. /path/to/eth3d/playground",
    )
    parser.add_argument(
        "--variant",
        type=str,
        default="undistorted",
        choices=sorted(VARIANT_TO_SUBDIRS),
        help="ETH3D data variant to use (default: undistorted)",
    )
    parser.add_argument(
        "--image_subdir",
        type=str,
        default=None,
        help="Optional override for the image subdir under scene_path/images/",
    )
    parser.add_argument(
        "--calibration_subdir",
        type=str,
        default=None,
        help="Optional override for the calibration folder under the scene root",
    )
    parser.add_argument(
        "--stride",
        type=int,
        default=1,
        help="Load every nth image (default: 1)",
    )
    parser.add_argument(
        "--apache",
        action="store_true",
        help="Convenience flag for --hf_model_name facebook/map-anything-apache",
    )
    parser.add_argument(
        "--viz",
        action="store_true",
        default=False,
        help="Enable visualization with Rerun",
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        default=False,
        help="Verbose printouts for loading",
    )
    parser.add_argument(
        "--save_glb",
        action="store_true",
        default=False,
        help="Save reconstruction as GLB file",
    )
    parser.add_argument(
        "--output_directory",
        type=str,
        default=None,
        help="Output directory for saved artifacts. Defaults to an auto-generated path based on scene/model/checkpoint/input_mode",
    )
    parser.add_argument(
        "--save_input_images_when_saving_glb",
        action="store_true",
        default=False,
        help="Save input images alongside GLB output when saving GLB",
    )
    parser.add_argument(
        "--save_colmap",
        action="store_true",
        default=False,
        help="Save outputs in COLMAP format",
    )
    parser.add_argument(
        "--save_depth_outputs",
        action="store_true",
        default=False,
        help="Save per-view depth visualization PNGs and raw depth NPYs",
    )
    parser.add_argument(
        "--voxel_fraction",
        type=float,
        default=0.01,
        help="Fraction of IQR-based scene extent for voxel downsampling (default: 0.01 = 1%%)",
    )
    parser.add_argument(
        "--voxel_size",
        type=float,
        default=None,
        help="Explicit voxel size in meters (overrides --voxel_fraction)",
    )
    parser.add_argument(
        "--skip_point2d",
        action="store_true",
        default=False,
        help="Skip Point2D backprojection for faster COLMAP export",
    )
    return parser


def main():
    parser = get_parser()
    script_add_rerun_args(parser)
    args = parser.parse_args()

    device = get_device()
    print(f"Using device: {device}")
    input_mode_settings = INPUT_MODE_TO_IGNORES[args.input_mode]
    args.output_directory = resolve_output_directory(args)
    print(f"Output directory: {args.output_directory}")
    model = load_model(args, device)

    print(f"Loading ETH3D scene from: {args.scene_path}")
    views_example, image_names = load_eth3d_data(
        scene_path=args.scene_path,
        stride=args.stride,
        verbose=args.verbose,
        variant=args.variant,
        image_subdir=args.image_subdir,
        calibration_subdir=args.calibration_subdir,
    )
    print(f"Loaded {len(views_example)} views")

    print("Preprocessing ETH3D inputs...")
    processed_views = preprocess_inputs(views_example, verbose=False)

    print("Running MapAnything inference on ETH3D data...")
    outputs = model.infer(
        processed_views,
        memory_efficient_inference=True,
        minibatch_size=1,
        ignore_calibration_inputs=input_mode_settings["ignore_calibration_inputs"],
        ignore_depth_inputs=True,
        ignore_pose_inputs=input_mode_settings["ignore_pose_inputs"],
        ignore_depth_scale_inputs=True,
        ignore_pose_scale_inputs=False,
        use_amp=True,
        amp_dtype="bf16",
        apply_mask=True,
        mask_edges=True,
    )
    print("ETH3D inference complete!")

    world_points_list = []
    images_list = []
    masks_list = []

    if args.viz:
        print("Starting visualization...")
        rr.script_setup(args, "MapAnything_ETH3D_Inference_Visualization")
        rr.set_time("stable_time", sequence=0)
        rr.log("mapanything", rr.ViewCoordinates.RDF, static=True)

    if args.save_depth_outputs:
        os.makedirs(args.output_directory, exist_ok=True)

    for view_idx, pred in enumerate(outputs):
        depthmap_torch = pred["depth_z"][0].squeeze(-1)
        intrinsics_torch = pred["intrinsics"][0]
        camera_pose_torch = pred["camera_poses"][0]

        pts3d_computed, valid_mask = depthmap_to_world_frame(
            depthmap_torch, intrinsics_torch, camera_pose_torch
        )

        mask = pred["mask"][0].squeeze(-1).cpu().numpy().astype(bool)
        mask = mask & valid_mask.cpu().numpy()
        depthmap_np = depthmap_torch.cpu().numpy()
        pts3d_np = pts3d_computed.cpu().numpy()
        image_np = pred["img_no_norm"][0].cpu().numpy()

        if args.save_glb:
            world_points_list.append(pts3d_np)
            images_list.append(image_np)
            masks_list.append(mask)

        if args.viz:
            log_data_to_rerun(
                image=image_np,
                depthmap=depthmap_np,
                pose=camera_pose_torch.cpu().numpy(),
                intrinsics=intrinsics_torch.cpu().numpy(),
                pts3d=pts3d_np,
                mask=mask,
                base_name=f"mapanything/view_{view_idx}",
                pts_name=f"mapanything/pointcloud_view_{view_idx}",
                viz_mask=mask,
            )

        if args.save_depth_outputs:
            save_depth_outputs(
                output_directory=args.output_directory,
                view_idx=view_idx,
                depthmap=depthmap_np,
                mask=mask,
            )

    if args.viz:
        print("Visualization complete! Check the Rerun viewer.")

    if args.save_colmap:
        print("Exporting to COLMAP format...")
        os.makedirs(args.output_directory, exist_ok=True)
        _ = export_predictions_to_colmap(
            outputs=outputs,
            processed_views=processed_views,
            image_names=image_names,
            output_dir=args.output_directory,
            voxel_fraction=args.voxel_fraction,
            voxel_size=args.voxel_size,
            data_norm_type=model.encoder.data_norm_type,
            save_ply=True,
            skip_point2d=args.skip_point2d,
        )
        print(f"COLMAP reconstruction saved to: {args.output_directory}/sparse/")

    if args.save_glb:
        scene_output_dir = args.output_directory
        os.makedirs(scene_output_dir, exist_ok=True)
        scene_prefix = os.path.basename(os.path.abspath(scene_output_dir))
        glb_output_path = os.path.join(
            scene_output_dir, f"{scene_prefix}_mapanything_eth3d_output.glb"
        )
        print(f"Saving GLB file to: {glb_output_path}")

        if args.save_input_images_when_saving_glb:
            processed_images_dir = os.path.join(
                scene_output_dir, f"{scene_prefix}_input_images"
            )
            os.makedirs(processed_images_dir, exist_ok=True)
            print(f"Saving processed input images to: {processed_images_dir}")

            for view_idx, pred in enumerate(outputs):
                processed_image = pred["img_no_norm"][0].cpu().numpy() * 255
                img_pil = Image.fromarray(processed_image.astype(np.uint8))
                img_path = os.path.join(processed_images_dir, f"view_{view_idx}.png")
                img_pil.save(img_path)

            print(
                f"Saved {len(outputs)} processed input images to: {processed_images_dir}"
            )

        world_points = np.stack(world_points_list, axis=0)
        images = np.stack(images_list, axis=0)
        final_masks = np.stack(masks_list, axis=0)
        predictions = {
            "world_points": world_points,
            "images": images,
            "final_masks": final_masks,
        }
        scene_3d = predictions_to_glb(predictions, as_mesh=True)
        scene_3d.export(glb_output_path)
        print(f"Successfully saved GLB file: {glb_output_path}")
        print(f"All outputs saved to: {scene_output_dir}")

    if args.save_depth_outputs:
        print(f"Depth outputs saved to: {args.output_directory}")


if __name__ == "__main__":
    main()
