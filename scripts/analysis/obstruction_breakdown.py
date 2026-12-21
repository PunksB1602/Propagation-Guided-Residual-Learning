#!/usr/bin/env python
"""Obstruction breakdown of WallPath-PI predictions (LOS/NLOS and wall bins).

Operates on a saved ``eval_outputs_primary.npz`` (written when a run sets
``evaluation.export_npz: true``, e.g. the ``final_map_export`` config). For every
method it pools the per-pixel absolute error over all evaluation samples and
reports RMSE / MAE / P90 broken down by:

* line-of-sight condition: LOS vs NLOS, and
* wall-count bins: 0, 1, 2, and 3+ walls along the Tx->pixel ray.

Outputs a machine-readable CSV and a paper-facing Markdown table next to the
input (or under ``--out-dir``).

CLI
---
python scripts/analysis/obstruction_breakdown.py \
    --run-dir results/wallpath_pi_icassp2025_task1_final_map_export/run_1
python scripts/analysis/obstruction_breakdown.py \
    --npz results/.../eval_outputs_primary.npz --out-dir results/summaries/obstruction
"""
from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np
import pandas as pd

METHOD_ORDER: Tuple[str, ...] = (
    "log_distance",
    "multi_wall",
    "idw",
    "multi_wall_residual_idw",
    "direct_rf_geometry",
    "direct_rf_sparse_anchor",
    "direct_rf_all_features",
    "direct_extra_all_features",
    "wallpath_rf",
    "wallpath_extra",
    "wallpath_calibrated",
)

PAPER_LABELS = {
    "log_distance": "Log-distance",
    "multi_wall": "Multi-wall",
    "idw": "IDW",
    "multi_wall_residual_idw": "Multi-wall + IDW",
    "direct_rf_geometry": "Direct RF (geometry)",
    "direct_rf_sparse_anchor": "Direct RF (sparse anchor)",
    "direct_rf_all_features": "Direct RF (all features)",
    "direct_extra_all_features": "Direct ExtraTrees (all features)",
    "wallpath_rf": "WallPath-RF",
    "wallpath_extra": "WallPath-PI",
    "wallpath_calibrated": "WallPath-Calibrated",
}

# Ordered output regions: overall, LOS condition, then wall-count bins.
REGION_ORDER: Tuple[str, ...] = ("overall", "LOS", "NLOS", "walls=0", "walls=1", "walls=2", "walls>=3")


def paper_label(method: str) -> str:
    return PAPER_LABELS.get(str(method), str(method).replace("_", " "))


def wall_bin_labels(wall_counts: np.ndarray) -> np.ndarray:
    """Map per-pixel integer wall counts to bin labels (0, 1, 2, '>=3')."""
    rounded = np.rint(np.asarray(wall_counts, dtype=float)).astype(int)
    rounded = np.clip(rounded, 0, 3)
    lut = np.array(["walls=0", "walls=1", "walls=2", "walls>=3"], dtype=object)
    return lut[rounded]


def _metrics_from_abs_err(abs_err: np.ndarray) -> Dict[str, float]:
    abs_err = np.asarray(abs_err, dtype=float)
    abs_err = abs_err[np.isfinite(abs_err)]
    if abs_err.size == 0:
        return {"n_pixels": 0, "rmse": float("nan"), "mae": float("nan"), "p90": float("nan")}
    return {
        "n_pixels": int(abs_err.size),
        "rmse": float(np.sqrt(np.mean(abs_err ** 2))),
        "mae": float(np.mean(abs_err)),
        "p90": float(np.percentile(abs_err, 90)),
    }


def load_eval_outputs(npz_path: Path) -> Dict[str, object]:
    """Load a pipeline-generated ``eval_outputs_primary.npz`` (trusted artifact).

    Falls back to ``allow_pickle=True`` only when the archive stores variable-shape
    object arrays (different building sizes), which the pipeline writes itself.
    """
    npz_path = Path(npz_path)
    try:
        data = np.load(npz_path, allow_pickle=False)
        _ = data["targets"].shape  # forces a read; raises for object arrays
        return {k: data[k] for k in data.files}
    except (ValueError, OSError):
        data = np.load(npz_path, allow_pickle=True)
        return {k: data[k] for k in data.files}


def iter_samples(data: Dict[str, object]):
    """Yield ``(preds_by_method, target, valid_mask, wall_counts, los)`` per sample."""
    methods = [str(m) for m in np.asarray(data["methods"]).tolist()]
    predictions = data["predictions"]
    targets = data["targets"]
    valid_masks = data["valid_masks"]
    wall_counts = data["wall_counts"]
    los_masks = data["los_masks"]
    n_samples = len(targets)
    for si in range(n_samples):
        target = np.asarray(targets[si], dtype=float)
        valid = np.asarray(valid_masks[si]).astype(bool)
        walls = np.asarray(wall_counts[si], dtype=float)
        los = np.asarray(los_masks[si], dtype=float)
        preds = {methods[mi]: np.asarray(predictions[mi][si], dtype=float) for mi in range(len(methods))}
        yield preds, target, valid, walls, los


def compute_breakdown(data: Dict[str, object]) -> pd.DataFrame:
    """Per-method, pixel-pooled RMSE/MAE/P90 by LOS/NLOS and wall-count bins."""
    methods = [str(m) for m in np.asarray(data["methods"]).tolist()]

    # Pre-extract per-sample valid-pixel target, LOS flag and wall-bin once so the
    # per-method loop only reads each method's prediction maps.
    cache: List[Dict[str, np.ndarray]] = []
    for _, target, valid, walls, los in iter_samples(data):
        cache.append({
            "valid": valid,
            "target": target[valid],
            "los": (los[valid] >= 0.5),
            "wall_bin": wall_bin_labels(walls[valid]),
        })

    rows: List[dict] = []
    ordered = [m for m in METHOD_ORDER if m in methods] + [m for m in methods if m not in METHOD_ORDER]
    for method in ordered:
        abs_errs: List[np.ndarray] = []
        los_flags: List[np.ndarray] = []
        wall_bins: List[np.ndarray] = []
        for (preds, _t, _v, _w, _l), c in zip(iter_samples(data), cache):
            pred = preds[method][c["valid"]]
            abs_errs.append(np.abs(pred - c["target"]))
            los_flags.append(c["los"])
            wall_bins.append(c["wall_bin"])
        if not abs_errs:
            continue
        abs_err = np.concatenate(abs_errs)
        los_flag = np.concatenate(los_flags)
        wall_bin = np.concatenate(wall_bins)

        regions: Dict[str, np.ndarray] = {
            "overall": np.ones_like(abs_err, dtype=bool),
            "LOS": los_flag,
            "NLOS": ~los_flag,
            "walls=0": wall_bin == "walls=0",
            "walls=1": wall_bin == "walls=1",
            "walls=2": wall_bin == "walls=2",
            "walls>=3": wall_bin == "walls>=3",
        }
        for region in REGION_ORDER:
            mask = regions[region]
            met = _metrics_from_abs_err(abs_err[mask])
            rows.append({
                "method": method,
                "method_label": paper_label(method),
                "region": region,
                **met,
            })
    return pd.DataFrame(rows)


def to_markdown(breakdown: pd.DataFrame, *, decimals: int = 3) -> str:
    """Render the breakdown as paper-facing Markdown (one table per region)."""
    lines: List[str] = []
    lines.append("# WallPath-PI obstruction breakdown")
    lines.append("")
    lines.append(
        "Pixel-pooled RMSE / MAE / P90 (dB) over all evaluation samples, broken "
        "down by line-of-sight condition and wall-count bin. Proposed method: "
        "**WallPath-PI** (`wallpath_extra`); `direct_rf_all_features` is a "
        "diagnostic reference."
    )
    header = "| Method | n (px) | RMSE | MAE | P90 |"
    divider = "|---|---|---|---|---|"
    present_regions = [r for r in REGION_ORDER if r in set(breakdown["region"])]
    for region in present_regions:
        sub = breakdown[breakdown["region"] == region]
        lines.append("")
        lines.append(f"## {region}")
        lines.append("")
        lines.append(header)
        lines.append(divider)
        for _, r in sub.iterrows():
            lines.append(
                f"| {r['method_label']} | {int(r['n_pixels']):,} | "
                f"{r['rmse']:.{decimals}f} | {r['mae']:.{decimals}f} | {r['p90']:.{decimals}f} |"
            )
    lines.append("")
    return "\n".join(lines)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="LOS/NLOS and wall-count obstruction breakdown from saved eval outputs.")
    src = parser.add_mutually_exclusive_group(required=True)
    src.add_argument("--npz", type=Path, default=None, help="Path to eval_outputs_primary.npz.")
    src.add_argument("--run-dir", type=Path, default=None, help="Run directory containing eval_outputs_primary.npz.")
    parser.add_argument("--out-dir", type=Path, default=None, help="Output directory (default: alongside the NPZ).")
    parser.add_argument("--out-prefix", type=str, default="obstruction_breakdown", help="Output file stem.")
    parser.add_argument("--decimals", type=int, default=3, help="Decimal places in the Markdown table.")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    npz_path = Path(args.npz) if args.npz is not None else Path(args.run_dir) / "eval_outputs_primary.npz"
    if not npz_path.exists():
        raise FileNotFoundError(
            f"Missing {npz_path}. Run an experiment with evaluation.export_npz: true "
            "(e.g. configs/config_icassp2025_task1_final_map_export.yaml)."
        )
    data = load_eval_outputs(npz_path)
    breakdown = compute_breakdown(data)

    out_dir = Path(args.out_dir) if args.out_dir is not None else npz_path.parent
    out_dir.mkdir(parents=True, exist_ok=True)
    csv_path = out_dir / f"{args.out_prefix}.csv"
    md_path = out_dir / f"{args.out_prefix}.md"
    breakdown.to_csv(csv_path, index=False)
    md_path.write_text(to_markdown(breakdown, decimals=int(args.decimals)), encoding="utf-8")
    print(f"Wrote {csv_path}")
    print(f"Wrote {md_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
