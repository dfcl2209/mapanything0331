#!/usr/bin/env python3
"""Aggregate MapAnything benchmarking results into tables and plots.

Supports one or more benchmark result roots, including layouts such as:

1. checkpoint-best style:
   root/<condition>/dense_<N>_view/per_dataset_results.json

2. basemodel style:
   root/dense_<N>_view/<run>/<checkpoint>/<condition>/per_dataset_results.json

The script writes:
- metrics_long.csv: one row per metric
- metrics_wide.csv: pivoted summary table
- plots/<dataset>/<metric>.png: metric-vs-view line plots
- comparison_table.xlsx: paper-style table (when --make-table is set)
"""

from __future__ import annotations

import argparse
import re
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


VIEW_PATTERN = re.compile(r"^dense_(\d+)_view$")
CFG_SCALE_PATTERN = re.compile(r"^cfg_scale_|^cfg_scales__")
LEGACY_SCALE_RE = re.compile(r"^cfg_scale_(?P<scale>m?[0-9]+(?:p[0-9]+)?)$")
MULTI_SCALE_RE = re.compile(r"^cfg_scales__(?P<body>.+)$")

# ── Paper-style condition display names ──────────────────────────────────────
CONDITION_LABELS = {
    "images_only":          "a) Images",
    "intrinsic_only":       "b) Images & Intrinsics",
    "depth_only":           "c) Images & Depth",
    "intrinsic+depth":      "d) Images, Intrinsics & Depth",
    "intrinsic+pose":       "e) Images, Intrinsics & Poses",
    "posed_only":           "f) Images & Poses",
    "intrinsic+pose+depth": "g) Images, Intrinsics, Poses & Depth",
}

# ── Metric display names and optimality direction ────────────────────────────
METRIC_META = {
    "metric_scale_abs_rel":      ("Scale rel↓",   "lower"),
    "pointmaps_abs_rel":         ("Points rel↓",  "lower"),
    "pointmaps_inlier_thres_103":("Points τ↑",    "higher"),
    "pose_ate_rmse":             ("Pose ATE↓",    "lower"),
    "pose_auc_5":                ("Pose AUC↑",    "higher"),
    "z_depth_abs_rel":           ("Depth rel↓",   "lower"),
    "depth_along_ray_abs_rel_median_scale": ("Depth rel median-scale↓", "lower"),
    "depth_along_ray_abs_rel_gt_scale": ("Depth rel GT-scale↓", "lower"),
    "z_depth_inlier_thres_103":  ("Depth τ↑",     "higher"),
    "ray_dirs_err_deg":          ("Rays err↓",    "lower"),
}


# ── Argument parsing ─────────────────────────────────────────────────────────

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Aggregate benchmark metrics from one or more result directories."
    )
    parser.add_argument(
        "paths",
        nargs="+",
        help="One or more benchmark result roots to scan recursively.",
    )
    parser.add_argument(
        "--labels",
        nargs="+",
        help="Optional labels for each input path. Must match the number of paths.",
    )
    parser.add_argument(
        "--output-dir",
        default="benchmark_plots",
        help="Output directory for CSV tables and plots.",
    )
    parser.add_argument(
        "--metrics",
        nargs="+",
        help="Optional list of metrics to keep. Default: keep all discovered metrics.",
    )
    parser.add_argument(
        "--datasets",
        nargs="+",
        help="Optional list of datasets to keep. Default: keep all discovered datasets.",
    )
    parser.add_argument(
        "--exclude-average",
        action="store_true",
        help="Exclude the synthetic 'Average' dataset from tables and plots.",
    )
    parser.add_argument(
        "--plot-format",
        default="png",
        choices=["png", "pdf", "svg"],
        help="Image format for saved plots.",
    )
    parser.add_argument(
        "--dpi",
        type=int,
        default=180,
        help="DPI for raster plots.",
    )
    parser.add_argument(
        "--title-prefix",
        default="",
        help="Optional prefix added to all plot titles.",
    )
    parser.add_argument(
        "--make-table",
        action="store_true",
        help="Also generate a paper-style Excel comparison table (comparison_table.xlsx).",
    )
    parser.add_argument(
        "--table-datasets",
        nargs="+",
        help=(
            "Datasets to include when building the Excel table. "
            "Default: average across all datasets present in the CSV."
        ),
    )
    parser.add_argument(
        "--table-num-views",
        type=int,
        help=(
            "If set, only rows with this num_views value are used when building "
            "the Excel comparison table. CSV tables and plots remain unchanged."
        ),
    )
    return parser.parse_args()


# ── Path / data helpers ──────────────────────────────────────────────────────

def sanitize_filename(text: str) -> str:
    text = text.strip().replace("/", "_")
    return re.sub(r"[^A-Za-z0-9._-]+", "_", text)


def is_checkpoint_like(name: str) -> bool:
    lowered = name.lower()
    return lowered.startswith("checkpoint") or lowered in {".hydra"}


def is_cfg_scale_like(name: str) -> bool:
    return CFG_SCALE_PATTERN.search(name) is not None


def decode_scale_token(token: str) -> float:
    return float(token.replace("m", "-").replace("p", "."))


def humanize_run_context(name: str) -> str:
    if not name:
        return name

    legacy_match = LEGACY_SCALE_RE.fullmatch(name)
    if legacy_match is not None:
        scale = decode_scale_token(legacy_match.group("scale"))
        return f"Wray={scale:.1f}, Wdepth={scale:.1f}"

    multi_match = MULTI_SCALE_RE.fullmatch(name)
    if multi_match is not None:
        pairs: list[str] = []
        for pair_text in multi_match.group("body").split("__"):
            if "_" not in pair_text:
                return name
            head_key, scale_token = pair_text.rsplit("_", 1)
            try:
                scale = decode_scale_token(scale_token)
            except ValueError:
                return name
            pairs.append(f"W{head_key}={scale:.1f}")
        return ", ".join(pairs)

    return name


def extract_fm_version_label(text: str) -> str | None:
    match = re.search(r"(?:^|[^a-z0-9])(?:fm_)?v(\d+)(?:[^a-z0-9]|$)", text.lower())
    if match is None:
        return None
    return f"fm_v{int(match.group(1))}"


def simplify_table_label(source_label: str, run_context: str) -> str:
    source_label = str(source_label).strip()
    run_context = str(run_context).strip()
    lowered = source_label.lower()
    fm_version_label = extract_fm_version_label(source_label)

    # Baseline / prior checkpoints should keep the concise method name only.
    if lowered == "baseline" or lowered.startswith("fm_v"):
        return source_label

    # For cfg-sweep results, the run context already contains the useful label.
    if "taskaware" in lowered and fm_version_label is not None:
        return f"{fm_version_label} | {run_context}" if run_context else fm_version_label

    if fm_version_label is not None:
        return f"{fm_version_label} | {run_context}" if run_context else fm_version_label

    if run_context:
        return f"{source_label} | {run_context}"
    return source_label


def table_label_sort_key(label: str) -> tuple[int, int, str]:
    text = str(label).strip()
    lowered = text.lower()

    if lowered == "baseline":
        return (0, 0, text)

    if lowered.startswith("fm_v"):
        match = re.search(r"fm_v(\d+)", lowered)
        version = int(match.group(1)) if match else 10_000
        return (1, version, text)

    return (2, 0, text)


def find_view_index(parts: list[str]) -> int:
    for idx, part in enumerate(parts):
        if VIEW_PATTERN.match(part):
            return idx
    raise ValueError(f"Could not find dense_<N>_view in path parts: {parts}")


def split_context(relative_path: Path) -> dict[str, str | int]:
    parts = list(relative_path.parts)
    view_idx = find_view_index(parts)
    view_name = parts[view_idx]
    match = VIEW_PATTERN.match(view_name)
    assert match is not None
    num_views = int(match.group(1))

    before_view = parts[:view_idx]
    after_view = parts[view_idx + 1: -1]

    # Support cfg-sweep layouts such as:
    # root/dense_<N>_view/<run>/<checkpoint>/<task>/<cfg_scale>/per_dataset_results.json
    if len(after_view) >= 2 and is_cfg_scale_like(after_view[-1]):
        condition = after_view[-2]
        run_context_parts = [after_view[-1]]
    elif after_view:
        condition = after_view[-1]
        run_context_parts = before_view + after_view[:-1]
    elif before_view:
        condition = before_view[-1]
        run_context_parts = before_view[:-1]
    else:
        condition = "default"
        run_context_parts = []

    run_context_parts = [p for p in run_context_parts if not is_checkpoint_like(p)]
    run_context = "/".join(run_context_parts)

    return {
        "view_name": view_name,
        "num_views": num_views,
        "condition": condition,
        "run_context": humanize_run_context(run_context),
        "relative_dir": str(relative_path.parent),
    }


def load_result_rows(root: Path, label: str) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    files = sorted(root.rglob("per_dataset_results.json"))
    for result_file in files:
        rel = result_file.relative_to(root)
        try:
            context = split_context(rel)
        except ValueError:
            continue

        data = pd.read_json(result_file)
        for dataset_name in data.columns:
            dataset_metrics = data[dataset_name].dropna().to_dict()
            for metric, value in dataset_metrics.items():
                if isinstance(value, (int, float)):
                    rows.append(
                        {
                            "source_root": str(root),
                            "source_label": label,
                            "view_name": context["view_name"],
                            "num_views": context["num_views"],
                            "condition": context["condition"],
                            "run_context": context["run_context"],
                            "dataset": str(dataset_name).strip(),
                            "metric": str(metric),
                            "value": float(value),
                            "result_file": str(result_file),
                            "relative_dir": context["relative_dir"],
                        }
                    )
    return rows


def build_series_labels(df: pd.DataFrame) -> pd.DataFrame:
    multi_root = df["source_label"].nunique() > 1
    unique_contexts = df[["source_label", "condition", "run_context"]].drop_duplicates()
    duplicate_condition = (
        unique_contexts.groupby(["source_label", "condition"])["run_context"]
        .nunique()
        .rename("run_context_count")
        .reset_index()
    )
    duplicate_condition["needs_run_context"] = duplicate_condition["run_context_count"] > 1
    needs_run_context = {
        (row.source_label, row.condition): row.needs_run_context
        for row in duplicate_condition.itertuples(index=False)
    }

    series = []
    for row in df.itertuples(index=False):
        parts = []
        if multi_root:
            parts.append(row.source_label)
        if row.run_context and needs_run_context.get((row.source_label, row.condition), False):
            parts.append(row.run_context)
        parts.append(row.condition)
        series.append(" | ".join(parts))

    result = df.copy()
    result["series"] = series
    return result


def filter_dataframe(df: pd.DataFrame, args: argparse.Namespace) -> pd.DataFrame:
    filtered = df.copy()
    if args.exclude_average:
        filtered = filtered[filtered["dataset"] != "Average"]
    if args.datasets:
        filtered = filtered[filtered["dataset"].isin(args.datasets)]
    if args.metrics:
        filtered = filtered[filtered["metric"].isin(args.metrics)]
    return filtered


# ── CSV output ───────────────────────────────────────────────────────────────

def save_tables(df: pd.DataFrame, output_dir: Path) -> tuple[Path, Path]:
    output_dir.mkdir(parents=True, exist_ok=True)

    long_csv = output_dir / "metrics_long.csv"
    df.sort_values(
        by=["dataset", "metric", "num_views", "source_label", "run_context", "condition"]
    ).to_csv(long_csv, index=False)

    wide_csv = output_dir / "metrics_wide.csv"
    wide = (
        df.pivot_table(
            index=["dataset", "metric", "num_views"],
            columns="series",
            values="value",
            aggfunc="mean",
        )
        .sort_index()
        .reset_index()
    )
    wide.to_csv(wide_csv, index=False)
    return long_csv, wide_csv


# ── Plots ────────────────────────────────────────────────────────────────────

def plot_metric_curves(
    df: pd.DataFrame,
    output_dir: Path,
    plot_format: str,
    dpi: int,
    title_prefix: str,
) -> list[Path]:
    plots_dir = output_dir / "plots"
    plots_dir.mkdir(parents=True, exist_ok=True)

    saved_paths: list[Path] = []
    grouped = df.groupby(["dataset", "metric"], sort=True)
    for (dataset, metric), group in grouped:
        pivot = (
            group.pivot_table(
                index="num_views",
                columns="series",
                values="value",
                aggfunc="mean",
            )
            .sort_index()
            .sort_index(axis=1)
        )
        if pivot.empty:
            continue

        num_series = max(len(pivot.columns), 1)
        fig_width = 12
        fig_height = max(5.5, 4.8 + 0.18 * num_series)
        fig, ax = plt.subplots(
            figsize=(fig_width, fig_height),
            constrained_layout=True,
        )
        for column in pivot.columns:
            ax.plot(
                pivot.index,
                pivot[column],
                marker="o",
                linewidth=2,
                markersize=5,
                label=column,
            )

        ax.set_xlabel("Number of Views")
        ax.set_ylabel(metric)
        title_parts = [part for part in [title_prefix, dataset, metric] if part]
        ax.set_title(" | ".join(title_parts))
        ax.set_xticks(list(pivot.index))
        ax.grid(True, linestyle="--", alpha=0.35)
        ax.legend(
            loc="center left",
            bbox_to_anchor=(1.02, 0.5),
            fontsize=8,
            frameon=False,
        )

        dataset_dir = plots_dir / sanitize_filename(dataset)
        dataset_dir.mkdir(parents=True, exist_ok=True)
        plot_path = dataset_dir / f"{sanitize_filename(metric)}.{plot_format}"
        fig.savefig(plot_path, dpi=dpi, bbox_inches="tight")
        plt.close(fig)
        saved_paths.append(plot_path)

    return saved_paths


# ── Excel paper-style table ──────────────────────────────────────────────────

def make_paper_table(
    df: pd.DataFrame,
    labels: list[str],
    output_path: Path,
    table_datasets: list[str] | None,
    table_num_views: int | None,
) -> None:
    from openpyxl import Workbook
    from openpyxl.styles import Font, PatternFill, Alignment, Border, Side
    from openpyxl.utils import get_column_letter

    tdf = df.copy()
    if table_datasets:
        tdf = tdf[tdf["dataset"].isin(table_datasets)]
    if table_num_views is not None:
        tdf = tdf[tdf["num_views"] == table_num_views]
    if tdf.empty:
        raise RuntimeError(
            "No rows remain for the Excel table after applying "
            "--table-datasets/--table-num-views filters."
        )

    # For cfg-sweep style results, keep the run_context (e.g. cfg scale)
    # as the comparison column so different scales are not averaged together.
    tdf["table_label"] = tdf.apply(
        lambda row: simplify_table_label(
            source_label=row["source_label"],
            run_context=row["run_context"],
        ),
        axis=1,
    )

    agg = (
        tdf.groupby(["table_label", "condition", "metric"])["value"]
        .mean()
        .reset_index()
    )

    present_metrics = [m for m in METRIC_META if m in agg["metric"].unique()]

    pivot = agg.pivot_table(
        index=["condition", "table_label"],
        columns="metric",
        values="value",
        aggfunc="mean",
    ).reindex(columns=present_metrics)

    # ── Styles ────────────────────────────────────────────────────────────────
    HEADER_FILL  = PatternFill("solid", start_color="2F4F8F")
    SECTION_FILL = PatternFill("solid", start_color="D9E1F2")
    BEST_FILL    = PatternFill("solid", start_color="C6EFCE")
    HEADER_FONT  = Font(name="Arial", bold=True, color="FFFFFF", size=10)
    SECTION_FONT = Font(name="Arial", bold=True, size=10)
    BODY_FONT    = Font(name="Arial", size=10)
    BOLD_FONT    = Font(name="Arial", bold=True, size=10)
    CENTER       = Alignment(horizontal="center", vertical="center", wrap_text=True)
    LEFT         = Alignment(horizontal="left",   vertical="center")

    # 细线（内部）
    thin  = Side(style="thin",   color="BBBBBB")
    # 粗线（condition 块外框）
    thick = Side(style="medium", color="000000")

    BORDER_INNER = Border(left=thin, right=thin, top=thin, bottom=thin)

    wb = Workbook()
    ws = wb.active
    ws.title = "Comparison"

    total_cols = 2 + len(present_metrics)  # Condition + Method + metrics

    # ── Header row ────────────────────────────────────────────────────────────
    ws.row_dimensions[1].height = 44
    for col, text in enumerate(["Condition", "Method"], start=1):
        c = ws.cell(1, col, text)
        c.font = HEADER_FONT
        c.fill = HEADER_FILL
        c.alignment = CENTER
        c.border = BORDER_INNER

    for col_offset, m in enumerate(present_metrics, start=3):
        display, _ = METRIC_META[m]
        c = ws.cell(1, col_offset, display)
        c.font = HEADER_FONT
        c.fill = HEADER_FILL
        c.alignment = CENTER
        c.border = BORDER_INNER

    # ── Data rows ─────────────────────────────────────────────────────────────
    condition_order = [k for k in CONDITION_LABELS if k in pivot.index.get_level_values(0)]
    extra_conds = [k for k in pivot.index.get_level_values(0).unique()
                   if k not in CONDITION_LABELS]
    condition_order += extra_conds

    row = 2
    for cond in condition_order:
        if cond not in pivot.index.get_level_values(0):
            continue
        cond_label = CONDITION_LABELS.get(cond, cond)

        cond_labels = list(pivot.loc[cond].index)
        cond_labels = sorted(cond_labels, key=table_label_sort_key)

        start_row = row
        end_row   = row + len(cond_labels) - 1

        if len(cond_labels) > 1:
            ws.merge_cells(start_row=start_row, start_column=1,
                           end_row=end_row,   end_column=1)

        c = ws.cell(start_row, 1, cond_label)
        c.font      = SECTION_FONT
        c.fill      = SECTION_FILL
        c.alignment = LEFT
        c.border    = BORDER_INNER

        # 每个 condition 内的最优值
        best: dict[str, float | None] = {}
        for m in present_metrics:
            _, direction = METRIC_META[m]
            vals = []
            for lbl in cond_labels:
                v = pivot.loc[(cond, lbl), m] if (cond, lbl) in pivot.index else None
                if v is not None and not pd.isna(v):
                    vals.append(float(v))
            if vals:
                best[m] = min(vals) if direction == "lower" else max(vals)
            else:
                best[m] = None

        for i, lbl in enumerate(cond_labels):
            r = start_row + i
            mc = ws.cell(r, 2, lbl)
            mc.font      = BODY_FONT
            mc.alignment = CENTER
            mc.border    = BORDER_INNER

            for col_offset, m in enumerate(present_metrics, start=3):
                v = pivot.loc[(cond, lbl), m] if (cond, lbl) in pivot.index else None
                cell = ws.cell(r, col_offset)
                if v is None or pd.isna(v):
                    cell.value = "—"
                    cell.font  = BODY_FONT
                else:
                    cell.value = round(float(v), 3)
                    is_best = best[m] is not None and abs(float(v) - best[m]) < 1e-9
                    cell.font = BOLD_FONT if is_best else BODY_FONT
                    if is_best:
                        cell.fill = BEST_FILL
                cell.alignment = CENTER
                cell.border    = BORDER_INNER

        # ── 对整个 condition 块加粗外框 ──────────────────────────────────────
        for r in range(start_row, end_row + 1):
            for col in range(1, total_cols + 1):
                cell = ws.cell(r, col)
                is_top    = (r == start_row)
                is_bottom = (r == end_row)
                is_left   = (col == 1)
                is_right  = (col == total_cols)
                cell.border = Border(
                    top    = thick if is_top    else thin,
                    bottom = thick if is_bottom else thin,
                    left   = thick if is_left   else thin,
                    right  = thick if is_right  else thin,
                )

        row = end_row + 1

    # ── Column widths ─────────────────────────────────────────────────────────
    ws.column_dimensions["A"].width = 30
    ws.column_dimensions["B"].width = 14
    for i in range(len(present_metrics)):
        ws.column_dimensions[get_column_letter(i + 3)].width = 14

    ws.freeze_panes = "A2"

    wb.save(output_path)
    print(f"Saved paper table : {output_path}")


# ── Label validation ─────────────────────────────────────────────────────────

def validate_labels(paths: list[str], labels: list[str] | None) -> list[str]:
    if labels is None:
        return [Path(path).name for path in paths]
    if len(labels) != len(paths):
        raise ValueError("--labels must have the same number of items as paths")
    return labels


# ── Main ─────────────────────────────────────────────────────────────────────

def main() -> None:
    args = parse_args()
    labels = validate_labels(args.paths, args.labels)

    rows: list[dict[str, object]] = []
    for path_str, label in zip(args.paths, labels, strict=True):
        root = Path(path_str).expanduser().resolve()
        if not root.exists():
            raise FileNotFoundError(f"Input path does not exist: {root}")
        rows.extend(load_result_rows(root, label))

    if not rows:
        raise RuntimeError("No per_dataset_results.json files were found under the given paths")

    df = pd.DataFrame(rows)
    df = build_series_labels(df)
    df = filter_dataframe(df, args)
    if df.empty:
        raise RuntimeError("No rows remain after filtering. Check --metrics/--datasets options.")

    output_dir = Path(args.output_dir).expanduser().resolve()
    long_csv, wide_csv = save_tables(df, output_dir)
    plot_paths = plot_metric_curves(
        df=df,
        output_dir=output_dir,
        plot_format=args.plot_format,
        dpi=args.dpi,
        title_prefix=args.title_prefix,
    )

    print(f"Saved long table  : {long_csv}")
    print(f"Saved wide table  : {wide_csv}")
    print(f"Saved plots       : {len(plot_paths)} files under {output_dir / 'plots'}")

    if args.make_table:
        table_path = output_dir / "comparison_table.xlsx"
        make_paper_table(
            df=df,
            labels=labels,
            output_path=table_path,
            table_datasets=args.table_datasets,
            table_num_views=args.table_num_views,
        )

    print("Discovered summary:")
    print(f"  sources    : {df['source_label'].nunique()}")
    print(f"  conditions : {df['condition'].nunique()}")
    print(f"  views      : {sorted(df['num_views'].unique().tolist())}")
    print(f"  datasets   : {sorted(df['dataset'].unique().tolist())}")
    print(f"  metrics    : {sorted(df['metric'].unique().tolist())}")


if __name__ == "__main__":
    main()

# ── Example usage ─────────────────────────────────────────────────────────────
# python scripts/benchmark_plotter.py \
#     /xs-train-nas/jxs/LC/experiments/mapanything/benchmarking/basemodel \
#     /xs-train-nas/jxs/LC/experiments/mapanything/benchmarking/generative_dense_v12 \
#     /xs-train-nas/jxs/LC/experiments/mapanything/benchmarking/generative_dense_v13 \
#     /xs-train-nas/jxs/LC/experiments/mapanything/benchmarking/generative_dense_v15 \
#     --labels baseline fm_v12 fm_v13 fm_v15 \
#     --exclude-average \
#     --output-dir benchmark_comparison \
#     --title-prefix "Baseline vs FM_v12 vs FM_v13 vs FM_v15" \
#     --make-table
#
# # Only show one dataset in the Excel table
# python benchmark_plotter.py ... --make-table --table-datasets eth3d
#
# # Three models
# python benchmark_plotter.py \
#     ${root_experiments_dir}/mapanything/benchmarking/basemodel \
#     ${root_experiments_dir}/mapanything/benchmarking/generative_dense_v12 \
#     ${root_experiments_dir}/mapanything/benchmarking/generative_dense_v13 \
#     ${root_experiments_dir}/mapanything/benchmarking/generative_dense_v15 \
#     --labels baseline fm_v12 fm_v13 fm_v15 \
#     --exclude-average \
#     --output-dir benchmark_comparison \
#     --title-prefix "Baseline vs FM_v12 vs FM_v13 vs FM_v15" \
#     --make-table

# python /xs-train-nas/jxs/LC/mapanything0331/scripts/benchmark_plotter.py \
#   /xs-train-nas/jxs/LC/experiments/mapanything/benchmarking/basemodel \
#   /xs-train-nas/jxs/LC/experiments/mapanything/benchmarking/generative_dense_v12 \
#   /xs-train-nas/jxs/LC/experiments/mapanything/benchmarking/generative_dense_v14_cfg_taskaware \
#   --labels baseline fm_v12 v14_taskaware \
#   --output-dir /xs-train-nas/jxs/LC/experiments/mapanything/benchmarking/compare_baseline_v12_v14_allmetrics_4viewtable \
#   --title-prefix "Baseline vs V12 vs V14" \
#   --make-table \
#   --table-num-views 4

# python /xs-train-nas/jxs/LC/mapanything/scripts/benchmark_plotter.py \
#   /xs-train-nas/jxs/LC/experiments/mapanything/benchmarking/basemodel \
#   /xs-train-nas/jxs/LC/experiments/mapanything/benchmarking/generative_dense_v12 \
#   /xs-train-nas/jxs/LC/experiments/mapanything/benchmarking/generative_dense_v14_cfg_taskaware \
#   /xs-train-nas/jxs/LC/experiments/mapanything/benchmarking/generative_dense_v15_cfg \
#   /xs-train-nas/jxs/LC/experiments/mapanything/benchmarking/generative_dense_v16_cfg \
#   --labels baseline fm_v12 v14 v15 v16 \
#   --output-dir /xs-train-nas/jxs/LC/experiments/mapanything/benchmarking/compare_baseline_v12_v14_v15_v16a_4viewtable \
#   --title-prefix "Baseline vs V12 vs V14 vs V15 vs V16" \
#   --make-table \
#   --table-num-views 4

# python /xs-train-nas/jxs/LC/mapanything/scripts/benchmark_plotter.py \
#   /xs-train-nas/jxs/LC/experiments/mapanything/benchmarking/basemodel_4gpu \
#   /xs-train-nas/jxs/LC/experiments/mapanything/benchmarking/generative_dense_v12 \
#   /xs-train-nas/jxs/LC/experiments/mapanything/benchmarking/generative_dense_v14_cfg_taskaware \
#   /xs-train-nas/jxs/LC/experiments/mapanything/benchmarking/generative_dense_v17_depthdit_cfg_taskaware \
#   --labels baseline fm_v12 v14 v17 \
#   --output-dir /xs-train-nas/jxs/LC/experiments/mapanything/benchmarking/compare_baseline4gpu_v12_v14_v17_4viewtable_0413 \
#   --title-prefix "Baseline vs V12 vs V14 vs V17" \
#   --make-table \
#   --table-num-views 4
