#!/usr/bin/env python3

from __future__ import annotations

import argparse
import json
import math
import re
from collections import OrderedDict
from pathlib import Path


SCALE_TOKEN_RE = re.compile(r"m?[0-9]+(?:p[0-9]+)?")
LEGACY_DIR_RE = re.compile(r"cfg_scale_(?P<scale>m?[0-9]+(?:p[0-9]+)?)")
MULTI_DIR_RE = re.compile(r"cfg_scales__(?P<body>.+)")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Select the best v14 CFG inference scale from benchmark outputs."
    )
    parser.add_argument("--root", required=True, help="Root directory of the sweep outputs.")
    parser.add_argument(
        "--dataset-key",
        default="Average",
        help="Dataset key inside per_dataset_results.json. Default: Average",
    )
    parser.add_argument(
        "--metric-key",
        default="metric_scale_abs_rel",
        help="Metric key used for selection. Default: metric_scale_abs_rel",
    )
    parser.add_argument(
        "--goal",
        choices=("min", "max"),
        default="min",
        help="Whether lower or higher metric is better.",
    )
    return parser.parse_args()


def decode_scale(value: str) -> float:
    return float(value.replace("m", "-").replace("p", "."))


def parse_guidance_scales(dir_name: str) -> dict[str, float] | None:
    legacy_match = LEGACY_DIR_RE.fullmatch(dir_name)
    if legacy_match is not None:
        shared_scale = decode_scale(legacy_match.group("scale"))
        return {
            "ray_guidance_scale": shared_scale,
            "depth_guidance_scale": shared_scale,
        }

    multi_match = MULTI_DIR_RE.fullmatch(dir_name)
    if multi_match is None:
        return None

    guidance_scales: OrderedDict[str, float] = OrderedDict()
    for pair_text in multi_match.group("body").split("__"):
        if "_" not in pair_text:
            return None
        head_key, scale_token = pair_text.rsplit("_", 1)
        if not head_key or SCALE_TOKEN_RE.fullmatch(scale_token) is None:
            return None
        guidance_scales[f"{head_key}_guidance_scale"] = decode_scale(scale_token)

    if not guidance_scales:
        return None
    return guidance_scales


def infer_shared_cfg_scale(guidance_scales: dict[str, float]) -> float | None:
    unique_scales = {value for value in guidance_scales.values()}
    if len(unique_scales) != 1:
        return None
    return next(iter(unique_scales))


def build_hydra_overrides(guidance_scales: dict[str, float]) -> list[str]:
    return [
        f"model.pred_head.cfg_config.{key}={value}"
        for key, value in sorted(guidance_scales.items())
    ]


def score_better(candidate: float, best: float | None, goal: str) -> bool:
    if best is None:
        return True
    if goal == "min":
        return candidate < best
    return candidate > best


def main() -> int:
    args = parse_args()
    root = Path(args.root)
    if not root.exists():
        raise FileNotFoundError(f"Root directory does not exist: {root}")

    best_entry = None
    best_score = None
    checked = 0

    for result_path in sorted(root.glob("*/per_dataset_results.json")):
        guidance_scales = parse_guidance_scales(result_path.parent.name)
        if guidance_scales is None:
            continue

        payload = json.loads(result_path.read_text())
        dataset_payload = payload.get(args.dataset_key)
        if not isinstance(dataset_payload, dict):
            continue

        raw_score = dataset_payload.get(args.metric_key)
        if raw_score is None:
            continue
        score = float(raw_score)
        if math.isnan(score):
            continue

        checked += 1
        if score_better(score, best_score, args.goal):
            best_score = score
            shared_cfg_scale = infer_shared_cfg_scale(guidance_scales)
            best_entry = {
                "cfg_scales": guidance_scales,
                "score": score,
                "metric_key": args.metric_key,
                "dataset_key": args.dataset_key,
                "goal": args.goal,
                "result_file": str(result_path),
                "hydra_overrides": build_hydra_overrides(guidance_scales),
            }
            best_entry.update(guidance_scales)
            if shared_cfg_scale is not None:
                best_entry["cfg_scale"] = shared_cfg_scale

    if best_entry is None:
        raise RuntimeError(
            f"No valid results found under {root} for "
            f"{args.dataset_key}.{args.metric_key}"
        )

    summary_path = root / "selection_summary.json"
    summary_path.write_text(json.dumps(best_entry, indent=2))

    print(f"checked_runs={checked}")
    print(f"best_metric={best_entry['score']}")
    if "cfg_scale" in best_entry:
        print(f"best_cfg_scale={best_entry['cfg_scale']}")
    else:
        print("best_cfg_scale=mixed")
    print(
        "best_cfg_scales_json="
        + json.dumps(best_entry["cfg_scales"], sort_keys=True)
    )
    for key, value in sorted(best_entry["cfg_scales"].items()):
        print(f"best_{key}={value}")
    print(f"result_file={best_entry['result_file']}")
    print("hydra_overrides_json=" + json.dumps(best_entry["hydra_overrides"]))
    print(f"summary_json={summary_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
