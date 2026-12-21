#!/usr/bin/env python
"""Audit a converted WallPath-PI dataset for integrity and diversity.

The audit loads a dataset through :class:`WallPathManifest`, reports aggregate
statistics, renders per-sample diagnostic figures, writes summary CSVs, and
fails loudly when a sample violates the data contract. It works on any dataset
that satisfies ``docs/DATA_CONTRACT.md`` (synthetic or ICASSP 2025 converted).

Example
-------
python scripts/analysis/audit_dataset.py \
  --data-root data/icassp2025_indoor_converted \
  --manifest manifest.csv \
  --out-dir results/audit_icassp \
  --num-samples 6
"""
from __future__ import annotations

import argparse
import sys
from collections import Counter
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "src"))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402  (must follow backend selection)
import pandas as pd  # noqa: E402

from wallpath_pi.data.dataset import SceneSample, WallPathManifest, resolve_scene_path  # noqa: E402

OPTIONAL_ARRAYS = ("wall_mask", "transmittance", "reflectance")


class AuditError(Exception):
    """Raised when the dataset fails one or more integrity checks."""


# Per-sample inspection
def _raw_keys(path: Path) -> set:
    """Return the array names physically stored in a scene NPZ (pickle-free)."""
    with np.load(path, allow_pickle=False) as handle:
        return set(handle.files)


def _validate_sample(sample: SceneSample, raw_keys: set, min_valid_pixels: int) -> List[str]:
    """Return a list of human-readable issues for a single sample (empty if clean)."""
    issues: List[str] = []
    height, width = sample.shape
    tx_x, tx_y = float(sample.tx_xy[0]), float(sample.tx_xy[1])

    if not (0.0 <= tx_x <= width - 1) or not (0.0 <= tx_y <= height - 1):
        issues.append(
            f"{sample.sample_id}: tx_xy=({tx_x:.2f}, {tx_y:.2f}) is outside the "
            f"{width}x{height} map."
        )

    if sample.wall_mask.shape != sample.path_loss.shape:
        issues.append(
            f"{sample.sample_id}: wall_mask shape {sample.wall_mask.shape} does not "
            f"match path_loss shape {sample.path_loss.shape}."
        )

    valid_count = int(sample.valid_mask.sum())
    if valid_count < min_valid_pixels:
        issues.append(
            f"{sample.sample_id}: valid_mask has only {valid_count} pixels "
            f"(minimum required is {min_valid_pixels})."
        )
    elif not np.isfinite(sample.path_loss[sample.valid_mask]).all():
        n_bad = int((~np.isfinite(sample.path_loss[sample.valid_mask])).sum())
        issues.append(
            f"{sample.sample_id}: path_loss has {n_bad} non-finite value(s) on "
            f"valid pixels."
        )

    return issues


def _sample_record(sample: SceneSample, raw_keys: set) -> Dict[str, object]:
    """Compute the per-sample audit row."""
    height, width = sample.shape
    valid = sample.valid_mask
    valid_count = int(valid.sum())
    pl_valid = sample.path_loss[valid]
    finite = pl_valid[np.isfinite(pl_valid)] if pl_valid.size else pl_valid
    wall_fraction = float(sample.wall_mask.mean())
    return {
        "scene_id": sample.scene_id,
        "sample_id": sample.sample_id,
        "height": height,
        "width": width,
        "frequency_hz": float(sample.frequency_hz),
        "resolution_m": float(sample.resolution_m),
        "tx_x": float(sample.tx_xy[0]),
        "tx_y": float(sample.tx_xy[1]),
        "valid_pixels": valid_count,
        "valid_fraction": valid_count / float(height * width),
        "wall_fraction": wall_fraction,
        "pl_min": float(finite.min()) if finite.size else float("nan"),
        "pl_max": float(finite.max()) if finite.size else float("nan"),
        "pl_mean": float(finite.mean()) if finite.size else float("nan"),
        "pl_std": float(finite.std()) if finite.size else float("nan"),
        "has_wall_mask": "wall_mask" in raw_keys,
        "has_transmittance": "transmittance" in raw_keys,
        "has_reflectance": "reflectance" in raw_keys,
    }


# Figures
def _save_sample_figure(sample: SceneSample, out_base: Path) -> Path:
    """Render a multi-panel diagnostic figure for one sample."""
    panels = [
        ("path_loss (dB) + Tx", sample.path_loss, "viridis", True),
        ("valid_mask", sample.valid_mask.astype(np.float32), "gray", False),
        ("wall_mask", sample.wall_mask.astype(np.float32), "gray", False),
        ("material_map", sample.material_map.astype(np.float32), "tab20", False),
    ]
    if sample.transmittance is not None:
        panels.append(("transmittance", sample.transmittance, "magma", False))
    if sample.reflectance is not None:
        panels.append(("reflectance", sample.reflectance, "magma", False))

    ncols = 3
    nrows = int(np.ceil(len(panels) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(4.2 * ncols, 3.8 * nrows), squeeze=False)
    tx_x, tx_y = float(sample.tx_xy[0]), float(sample.tx_xy[1])

    for idx, (title, data, cmap, mark_tx) in enumerate(panels):
        ax = axes[idx // ncols][idx % ncols]
        im = ax.imshow(data, cmap=cmap, origin="upper", interpolation="nearest")
        if mark_tx:
            ax.plot(tx_x, tx_y, marker="*", color="red", markersize=14, markeredgecolor="white")
        ax.set_title(title, fontsize=10)
        ax.set_xticks([])
        ax.set_yticks([])
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    for blank in range(len(panels), nrows * ncols):
        axes[blank // ncols][blank % ncols].axis("off")

    fig.suptitle(
        f"{sample.scene_id} / {sample.sample_id}  "
        f"({sample.frequency_hz / 1e6:.0f} MHz, {sample.resolution_m:g} m/px)",
        fontsize=11,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    out_base.parent.mkdir(parents=True, exist_ok=True)
    png_path = out_base.with_suffix(".png")
    fig.savefig(png_path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return png_path


def _select_indices(total: int, num_samples: int) -> List[int]:
    """Pick evenly spaced sample indices to capture dataset diversity."""
    if total <= 0 or num_samples <= 0:
        return []
    count = min(num_samples, total)
    raw = np.linspace(0, total - 1, count)
    return sorted(set(int(round(v)) for v in raw))


# Audit driver
def audit_dataset(
    data_root: Path,
    manifest_file: str | Path = "manifest.csv",
    out_dir: Optional[Path] = None,
    num_samples: int = 6,
    *,
    min_valid_pixels: int = 16,
    min_scenes: int = 2,
    write_outputs: bool = True,
    verbose: bool = True,
) -> Dict[str, object]:
    """Audit a converted dataset; raise :class:`AuditError` on contract violations."""
    data_root = Path(data_root).expanduser().resolve()
    manifest_path = Path(manifest_file)
    if not manifest_path.is_absolute():
        manifest_path = data_root / manifest_path
    manifest = WallPathManifest(manifest_path, data_root)

    records: List[Dict[str, object]] = []
    samples: List[SceneSample] = []
    issues: List[str] = []

    for idx in range(len(manifest)):
        sample = manifest.sample(idx)
        raw_keys = _raw_keys(resolve_scene_path(data_root, str(manifest.df.iloc[idx]["scene_path"])))
        issues.extend(_validate_sample(sample, raw_keys, min_valid_pixels))
        records.append(_sample_record(sample, raw_keys))
        samples.append(sample)

    scene_ids = sorted({rec["scene_id"] for rec in records})
    if len(scene_ids) < min_scenes:
        issues.append(
            f"No scene diversity: found {len(scene_ids)} unique scene(s); "
            f"at least {min_scenes} are required."
        )

    if issues:
        raise AuditError("Dataset audit failed:\n  - " + "\n  - ".join(issues))

    per_sample = pd.DataFrame.from_records(records)
    summary = _build_summary(per_sample, data_root, manifest_path)

    if verbose:
        _print_summary(summary, per_sample)

    if write_outputs and out_dir is not None:
        out_dir = Path(out_dir).expanduser().resolve()
        figures_dir = out_dir / "figures"
        out_dir.mkdir(parents=True, exist_ok=True)
        per_sample.to_csv(out_dir / "per_sample_audit.csv", index=False)
        _write_summary_csv(summary, out_dir / "audit_summary.csv")
        figure_paths = []
        for idx in _select_indices(len(samples), num_samples):
            figure_paths.append(_save_sample_figure(samples[idx], figures_dir / f"sample_{samples[idx].sample_id}"))
        summary["figures_written"] = len(figure_paths)
        if verbose:
            print(f"\nWrote per_sample_audit.csv, audit_summary.csv and {len(figure_paths)} figure(s) to {out_dir}")

    return summary


def _build_summary(per_sample: pd.DataFrame, data_root: Path, manifest_path: Path) -> Dict[str, object]:
    total_valid = int(per_sample["valid_pixels"].sum())
    # Aggregate path-loss moments weighted by valid-pixel counts across samples.
    weights = per_sample["valid_pixels"].to_numpy(dtype=float)
    means = per_sample["pl_mean"].to_numpy(dtype=float)
    stds = per_sample["pl_std"].to_numpy(dtype=float)
    mask = weights > 0
    if mask.any():
        w = weights[mask]
        m = means[mask]
        s = stds[mask]
        grand_mean = float(np.average(m, weights=w))
        # Total variance = within-sample + between-sample (law of total variance).
        grand_var = float(np.average(s ** 2 + (m - grand_mean) ** 2, weights=w))
        pl_mean = grand_mean
        pl_std = float(np.sqrt(max(grand_var, 0.0)))
        pl_min = float(per_sample.loc[mask, "pl_min"].min())
        pl_max = float(per_sample.loc[mask, "pl_max"].max())
    else:
        pl_mean = pl_std = pl_min = pl_max = float("nan")

    shapes = Counter((int(r.height), int(r.width)) for r in per_sample.itertuples())
    freqs = Counter(round(float(f), 3) for f in per_sample["frequency_hz"])
    resolutions = Counter(round(float(v), 6) for v in per_sample["resolution_m"])

    return {
        "data_root": str(data_root),
        "manifest": str(manifest_path),
        "total_samples": int(len(per_sample)),
        "total_scenes": int(per_sample["scene_id"].nunique()),
        "shape_distribution": {f"{h}x{w}": int(c) for (h, w), c in sorted(shapes.items())},
        "frequency_distribution_hz": {f"{k:g}": int(v) for k, v in sorted(freqs.items())},
        "resolution_distribution_m": {f"{k:g}": int(v) for k, v in sorted(resolutions.items())},
        "path_loss_min": pl_min,
        "path_loss_max": pl_max,
        "path_loss_mean": pl_mean,
        "path_loss_std": pl_std,
        "valid_pixels_total": total_valid,
        "valid_pixels_mean": float(per_sample["valid_pixels"].mean()),
        "wall_fraction_mean": float(per_sample["wall_fraction"].mean()),
        "missing_wall_mask": int((~per_sample["has_wall_mask"]).sum()),
        "missing_transmittance": int((~per_sample["has_transmittance"]).sum()),
        "missing_reflectance": int((~per_sample["has_reflectance"]).sum()),
    }


def _print_summary(summary: Dict[str, object], per_sample: pd.DataFrame) -> None:
    print("=" * 64)
    print("WallPath-PI dataset audit")
    print("=" * 64)
    print(f"Data root            : {summary['data_root']}")
    print(f"Manifest             : {summary['manifest']}")
    print(f"Total samples        : {summary['total_samples']}")
    print(f"Total scenes         : {summary['total_scenes']}")
    print(f"Map shape distrib.   : {summary['shape_distribution']}")
    print(f"Frequency distrib.   : {summary['frequency_distribution_hz']}")
    print(f"Resolution distrib.  : {summary['resolution_distribution_m']}")
    print(
        "Path-loss (valid px) : "
        f"min={summary['path_loss_min']:.3f}  max={summary['path_loss_max']:.3f}  "
        f"mean={summary['path_loss_mean']:.3f}  std={summary['path_loss_std']:.3f}"
    )
    print(
        "Valid pixels         : "
        f"total={summary['valid_pixels_total']}  mean/sample={summary['valid_pixels_mean']:.1f}"
    )
    print(f"Wall fraction (mean) : {summary['wall_fraction_mean']:.4f}")
    print(
        "Missing optional     : "
        f"wall_mask={summary['missing_wall_mask']}  "
        f"transmittance={summary['missing_transmittance']}  "
        f"reflectance={summary['missing_reflectance']}"
    )
    print("=" * 64)


def _write_summary_csv(summary: Dict[str, object], path: Path) -> None:
    rows = []
    for key, value in summary.items():
        if isinstance(value, dict):
            value = "; ".join(f"{k}={v}" for k, v in value.items())
        rows.append({"metric": key, "value": value})
    pd.DataFrame(rows).to_csv(path, index=False)


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Audit a converted WallPath-PI dataset.")
    parser.add_argument("--data-root", type=Path, required=True, help="Dataset root containing scenes/ and the manifest.")
    parser.add_argument("--manifest", type=str, default="manifest.csv", help="Manifest file name or path.")
    parser.add_argument("--out-dir", type=Path, default=None, help="Directory for figures and summary CSVs.")
    parser.add_argument("--num-samples", type=int, default=6, help="Number of samples to render as figures.")
    parser.add_argument("--min-valid-pixels", type=int, default=16, help="Fail if any sample has fewer valid pixels.")
    parser.add_argument("--min-scenes", type=int, default=2, help="Fail if fewer unique scenes are present.")
    return parser


def main(argv: Optional[List[str]] = None) -> int:
    args = build_arg_parser().parse_args(argv)
    try:
        audit_dataset(
            data_root=args.data_root,
            manifest_file=args.manifest,
            out_dir=args.out_dir,
            num_samples=args.num_samples,
            min_valid_pixels=args.min_valid_pixels,
            min_scenes=args.min_scenes,
            write_outputs=args.out_dir is not None,
            verbose=True,
        )
    except AuditError as exc:
        print(str(exc), file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
