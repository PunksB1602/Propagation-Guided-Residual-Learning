from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Dict, List

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "src"))


def write_sample_npz(
    out_path: Path,
    *,
    path_loss: np.ndarray,
    valid_mask: np.ndarray,
    material_map: np.ndarray,
    tx_xy: np.ndarray,
    frequency_hz: float,
    resolution_m: float,
    extra_arrays: Dict[str, np.ndarray] | None = None,
) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    arrays = {
        "path_loss": np.asarray(path_loss, dtype=np.float32),
        "valid_mask": (np.asarray(valid_mask) > 0).astype(np.uint8),
        "material_map": np.asarray(material_map, dtype=np.int16),
        "tx_xy": np.asarray(tx_xy, dtype=np.float32),
        "frequency_hz": np.asarray(float(frequency_hz), dtype=np.float64),
        "resolution_m": np.asarray(float(resolution_m), dtype=np.float32),
    }
    if extra_arrays:
        arrays.update(extra_arrays)
    np.savez_compressed(out_path, **arrays)


def validate_npz(path: Path) -> None:
    arr = np.load(path, allow_pickle=False)
    required = {"path_loss", "valid_mask", "material_map", "tx_xy", "frequency_hz", "resolution_m"}
    missing = required - set(arr.files)
    if missing:
        raise ValueError(f"{path} missing arrays: {sorted(missing)}")
    shape = arr["path_loss"].shape
    for key in ["valid_mask", "material_map"]:
        if arr[key].shape != shape:
            raise ValueError(f"{path}: {key} shape {arr[key].shape} != path_loss shape {shape}")


def main() -> int:
    parser = argparse.ArgumentParser(description="Template converter from raw data to WallPath-PI NPZ/CSV contract.")
    parser.add_argument("--raw_dir", type=Path, required=True, help="Raw dataset directory.")
    parser.add_argument("--out_dir", type=Path, required=True, help="Converted dataset directory.")
    args = parser.parse_args()

    raise SystemExit(
        "This is a template. Implement dataset-specific parsing in this file, then write one row per sample to manifest.csv. "
        "The required contract is documented in docs/DATA_CONTRACT.md."
    )

    rows: List[Dict[str, str]] = []
    # Example row after writing scenes/sample_000001.npz:
    # rows.append({"scene_id": "layout_001", "sample_id": "layout_001_tx_001", "scene_path": "scenes/sample_000001.npz"})
    # pd.DataFrame(rows).to_csv(args.out_dir / "manifest.csv", index=False)
    # for row in rows: validate_npz(args.out_dir / row["scene_path"])
    # return 0


if __name__ == "__main__":
    raise SystemExit(main())
