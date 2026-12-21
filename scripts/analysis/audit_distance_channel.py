from __future__ import annotations

"""Audit the stored ICASSP distance channel against geometric recomputation.

This script is intentionally audit-only. It never modifies converted data and
never trains or evaluates a model. The dense-map pipeline recomputes receiver
range from ``tx_xy`` and ``resolution_m``; the converter also preserves the
provided input-image channel as ``distance_img``. This audit quantifies whether
those two fields are numerically equivalent and checks whether swapping the
transmitter axes would better explain any discrepancy.
"""

import argparse
import hashlib
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class Candidate:
    name: str
    stored_m: np.ndarray
    recomputed_m: np.ndarray
    axis_order: str
    stored_interpretation: str
    floor_mode: str


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def geometric_distance(
    shape: tuple[int, int],
    tx_xy: np.ndarray,
    resolution_m: float,
    *,
    min_distance_m: float | None,
) -> np.ndarray:
    height, width = shape
    yy, xx = np.indices((height, width), dtype=np.float64)
    tx_x, tx_y = float(tx_xy[0]), float(tx_xy[1])
    distance = np.hypot(xx - tx_x, yy - tx_y) * float(resolution_m)
    if min_distance_m is not None:
        distance = np.maximum(distance, float(min_distance_m))
    return distance


def mismatch_metrics(
    stored_m: np.ndarray,
    recomputed_m: np.ndarray,
    valid_mask: np.ndarray,
    tolerance_m: float,
) -> dict[str, float | int]:
    mask = (
        np.asarray(valid_mask, dtype=bool)
        & np.isfinite(stored_m)
        & np.isfinite(recomputed_m)
    )
    differences = np.abs(
        np.asarray(stored_m, dtype=np.float64)[mask]
        - np.asarray(recomputed_m, dtype=np.float64)[mask]
    )
    if differences.size == 0:
        return {
            "valid_pixels": 0,
            "max_absolute_difference_m": float("nan"),
            "mean_absolute_difference_m": float("nan"),
            "mismatched_valid_pixels": 0,
            "mismatch_fraction": float("nan"),
        }
    mismatched = int(np.count_nonzero(differences > tolerance_m))
    return {
        "valid_pixels": int(differences.size),
        "max_absolute_difference_m": float(np.max(differences)),
        "mean_absolute_difference_m": float(np.mean(differences)),
        "mismatched_valid_pixels": mismatched,
        "mismatch_fraction": float(mismatched / differences.size),
    }


def candidate_fields(
    stored: np.ndarray,
    shape: tuple[int, int],
    tx_xy: np.ndarray,
    resolution_m: float,
    min_distance_m: float,
) -> list[Candidate]:
    canonical_floor = geometric_distance(
        shape, tx_xy, resolution_m, min_distance_m=min_distance_m
    )
    canonical_raw = geometric_distance(
        shape, tx_xy, resolution_m, min_distance_m=None
    )
    swapped = np.asarray([tx_xy[1], tx_xy[0]], dtype=np.float64)
    swapped_floor = geometric_distance(
        shape, swapped, resolution_m, min_distance_m=min_distance_m
    )
    swapped_raw = geometric_distance(
        shape, swapped, resolution_m, min_distance_m=None
    )

    stored_direct = np.asarray(stored, dtype=np.float64)
    stored_pixels_to_m = stored_direct * float(resolution_m)

    return [
        Candidate(
            "canonical_direct_pipeline",
            stored_direct,
            canonical_floor,
            "tx_xy=[x,y]",
            "stored values treated as metres",
            f"pipeline floor at {min_distance_m:g} m",
        ),
        Candidate(
            "canonical_direct_unfloored",
            stored_direct,
            canonical_raw,
            "tx_xy=[x,y]",
            "stored values treated as metres",
            "no distance floor",
        ),
        Candidate(
            "canonical_pixels_to_metres_pipeline",
            stored_pixels_to_m,
            canonical_floor,
            "tx_xy=[x,y]",
            "stored values treated as pixels then multiplied by resolution_m",
            f"pipeline floor at {min_distance_m:g} m",
        ),
        Candidate(
            "canonical_pixels_to_metres_unfloored",
            stored_pixels_to_m,
            canonical_raw,
            "tx_xy=[x,y]",
            "stored values treated as pixels then multiplied by resolution_m",
            "no distance floor",
        ),
        Candidate(
            "swapped_direct_pipeline",
            stored_direct,
            swapped_floor,
            "tx_xy swapped to [y,x]",
            "stored values treated as metres",
            f"pipeline floor at {min_distance_m:g} m",
        ),
        Candidate(
            "swapped_pixels_to_metres_pipeline",
            stored_pixels_to_m,
            swapped_floor,
            "tx_xy swapped to [y,x]",
            "stored values treated as pixels then multiplied by resolution_m",
            f"pipeline floor at {min_distance_m:g} m",
        ),
    ]


def resolve_npz_paths(data_root: Path, manifest_path: Path | None) -> list[Path]:
    data_root = data_root.expanduser().resolve()
    if manifest_path is None:
        candidate = data_root / "manifest.csv"
        manifest_path = candidate if candidate.exists() else None
    elif not manifest_path.is_absolute():
        manifest_path = (data_root / manifest_path).resolve()

    if manifest_path is not None:
        if not manifest_path.exists():
            raise FileNotFoundError(manifest_path)
        manifest = pd.read_csv(manifest_path)
        path_column = "scene_path" if "scene_path" in manifest else "map_path"
        if path_column not in manifest:
            raise ValueError(
                f"Manifest {manifest_path} must contain scene_path or map_path."
            )
        paths: list[Path] = []
        for value in manifest[path_column].astype(str):
            path = Path(value).expanduser()
            if not path.is_absolute():
                path = (data_root / path).resolve()
            paths.append(path)
        return paths

    return sorted(data_root.rglob("*.npz"))


def audit_distance_channels(
    npz_paths: Iterable[Path],
    *,
    tolerance_m: float,
    min_distance_m: float,
    limit: int | None = None,
) -> tuple[pd.DataFrame, dict]:
    rows: list[dict] = []
    paths = list(npz_paths)
    if limit is not None:
        paths = paths[:limit]
    if not paths:
        raise ValueError("No converted NPZ files were found.")

    for npz_path in paths:
        if not npz_path.exists():
            raise FileNotFoundError(npz_path)
        with np.load(npz_path, allow_pickle=False) as payload:
            required = {"distance_img", "tx_xy", "resolution_m", "valid_mask"}
            missing = sorted(required - set(payload.files))
            if missing:
                raise ValueError(f"{npz_path} is missing required fields: {missing}")
            stored = np.asarray(payload["distance_img"], dtype=np.float64)
            valid = np.asarray(payload["valid_mask"], dtype=bool)
            tx_xy = np.asarray(payload["tx_xy"], dtype=np.float64).reshape(-1)[:2]
            resolution_m = float(np.asarray(payload["resolution_m"]).reshape(-1)[0])
            if stored.shape != valid.shape:
                raise ValueError(
                    f"{npz_path}: distance_img shape {stored.shape} does not match "
                    f"valid_mask shape {valid.shape}."
                )

            sample_id = (
                str(np.asarray(payload["sample_id"]).reshape(-1)[0])
                if "sample_id" in payload
                else npz_path.stem
            )
            npz_hash = sha256_file(npz_path)
            for candidate in candidate_fields(
                stored,
                stored.shape,
                tx_xy,
                resolution_m,
                min_distance_m,
            ):
                metrics = mismatch_metrics(
                    candidate.stored_m,
                    candidate.recomputed_m,
                    valid,
                    tolerance_m,
                )
                rows.append(
                    {
                        "sample_id": sample_id,
                        "npz_path": str(npz_path),
                        "npz_sha256": npz_hash,
                        "height": int(stored.shape[0]),
                        "width": int(stored.shape[1]),
                        "tx_x": float(tx_xy[0]),
                        "tx_y": float(tx_xy[1]),
                        "resolution_m": resolution_m,
                        "candidate": candidate.name,
                        "axis_order": candidate.axis_order,
                        "stored_interpretation": candidate.stored_interpretation,
                        "floor_mode": candidate.floor_mode,
                        **metrics,
                    }
                )

    per_file = pd.DataFrame(rows)
    aggregate_rows: list[dict] = []
    for candidate, group in per_file.groupby("candidate", sort=False):
        weights = group["valid_pixels"].to_numpy(dtype=np.float64)
        mean_values = group["mean_absolute_difference_m"].to_numpy(dtype=np.float64)
        total_valid = int(weights.sum())
        aggregate_rows.append(
            {
                "candidate": candidate,
                "files": int(len(group)),
                "valid_pixels": total_valid,
                "maximum_absolute_difference_m": float(
                    group["max_absolute_difference_m"].max()
                ),
                "mean_absolute_difference_m": float(
                    np.average(mean_values, weights=weights)
                    if total_valid
                    else float("nan")
                ),
                "mismatched_valid_pixels": int(
                    group["mismatched_valid_pixels"].sum()
                ),
            }
        )

    aggregate = pd.DataFrame(aggregate_rows)
    aggregate["mismatch_fraction"] = (
        aggregate["mismatched_valid_pixels"] / aggregate["valid_pixels"]
    )
    best = aggregate.sort_values(
        ["mean_absolute_difference_m", "maximum_absolute_difference_m"]
    ).iloc[0]
    canonical = aggregate[
        aggregate["candidate"] == "canonical_direct_pipeline"
    ].iloc[0]
    swapped_candidates = aggregate[aggregate["candidate"].str.startswith("swapped")]
    best_swapped = swapped_candidates.sort_values(
        ["mean_absolute_difference_m", "maximum_absolute_difference_m"]
    ).iloc[0]

    axis_ordering_explains = bool(
        best_swapped["maximum_absolute_difference_m"] <= tolerance_m
        and canonical["maximum_absolute_difference_m"] > tolerance_m
    )
    numerically_equivalent = bool(
        canonical["maximum_absolute_difference_m"] <= tolerance_m
        and int(canonical["mismatched_valid_pixels"]) == 0
    )

    summary = {
        "audit_type": "distance_channel_equivalence",
        "files_audited": int(per_file["npz_path"].nunique()),
        "tolerance_m": float(tolerance_m),
        "pipeline_min_distance_m": float(min_distance_m),
        "primary_comparison": {
            "description": (
                "stored distance_img treated as metres versus the pipeline's "
                "canonical tx_xy=[x,y] geometric distance with distance floor"
            ),
            "maximum_absolute_difference_m": float(
                canonical["maximum_absolute_difference_m"]
            ),
            "mean_absolute_difference_m": float(
                canonical["mean_absolute_difference_m"]
            ),
            "mismatched_valid_pixels": int(
                canonical["mismatched_valid_pixels"]
            ),
            "valid_pixels": int(canonical["valid_pixels"]),
            "numerically_equivalent": numerically_equivalent,
        },
        "best_candidate": {
            key: (value.item() if isinstance(value, np.generic) else value)
            for key, value in best.to_dict().items()
        },
        "best_swapped_candidate": {
            key: (value.item() if isinstance(value, np.generic) else value)
            for key, value in best_swapped.to_dict().items()
        },
        "axis_ordering_explains_discrepancy": axis_ordering_explains,
        "manuscript_wording": (
            "The recomputed distance field was numerically equivalent to the "
            "provided distance image."
            if numerically_equivalent
            else "Distance was recomputed geometrically from transmitter coordinates and grid resolution."
        ),
    }
    return per_file, {"summary": summary, "aggregate_candidates": aggregate.to_dict("records")}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data-root",
        type=Path,
        nargs="+",
        required=True,
        help=(
            "One or more converted ICASSP dataset roots containing manifest.csv "
            "and NPZ files."
        ),
    )
    parser.add_argument(
        "--manifest",
        type=Path,
        default=None,
        help="Optional manifest path; relative paths are resolved below --data-root.",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("results/distance_channel_audit"),
    )
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--tolerance-m", type=float, default=1.0e-6)
    parser.add_argument("--min-distance-m", type=float, default=0.25)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if args.manifest is not None and len(args.data_root) != 1:
        raise ValueError("--manifest may be used only with one --data-root.")
    paths: list[Path] = []
    for data_root in args.data_root:
        paths.extend(resolve_npz_paths(data_root, args.manifest))
    per_file, report = audit_distance_channels(
        paths,
        tolerance_m=args.tolerance_m,
        min_distance_m=args.min_distance_m,
        limit=args.limit,
    )
    args.out_dir.mkdir(parents=True, exist_ok=True)
    per_file_path = args.out_dir / "distance_channel_per_file.csv"
    summary_path = args.out_dir / "distance_channel_audit.json"
    per_file.to_csv(per_file_path, index=False)
    summary_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    summary = report["summary"]
    primary = summary["primary_comparison"]
    print("DISTANCE-CHANNEL AUDIT")
    print("files_audited:", summary["files_audited"])
    print("maximum_absolute_difference_m:", primary["maximum_absolute_difference_m"])
    print("mean_absolute_difference_m:", primary["mean_absolute_difference_m"])
    print("mismatched_valid_pixels:", primary["mismatched_valid_pixels"])
    print("axis_ordering_explains_discrepancy:", summary["axis_ordering_explains_discrepancy"])
    print("manuscript_wording:", summary["manuscript_wording"])
    print(per_file_path)
    print(summary_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
