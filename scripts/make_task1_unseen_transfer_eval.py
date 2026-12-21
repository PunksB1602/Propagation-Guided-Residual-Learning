#!/usr/bin/env python
"""Generate the strict unseen-building transfer evaluation manifest.

For a frozen Task 1 model, *every* Task 2 / Task 3 map is an unseen target-task
map. However, Task 2/3 reuse the same 25 buildings (B1-B25) as Task 1, and the
Task 1 ``full_strong`` run trained on buildings B1-B20. The strict
unseen-*building* transfer claim therefore restricts the target evaluation to
buildings the Task 1 model never saw during training: B21-B25.

This script reads a converted dataset's ``manifest.csv``, keeps only the rows
whose ``scene_id`` is one of the unseen buildings, and writes
``task1_unseen_buildings_eval.csv`` (same columns, same row order) next to it.
The output is a local data artifact under an ignored ``data/`` folder; it is not
committed. See ``docs/experimental_splits_icassp2025.md`` for the full protocol.

CLI
---
python scripts/make_task1_unseen_transfer_eval.py \
    --data-root data/icassp2025_indoor_converted_task2_full
python scripts/make_task1_unseen_transfer_eval.py \
    --data-root data/icassp2025_indoor_converted_task3_full
"""
from __future__ import annotations

import argparse
from pathlib import Path
from typing import List, Sequence, Tuple

import pandas as pd

# Buildings never used in Task 1 ``full_strong`` training (which used B1-B20).
# Restricting the transfer target to these makes the evaluation strictly
# unseen-building, not merely unseen target-task.
UNSEEN_BUILDINGS: Tuple[str, ...] = ("B21", "B22", "B23", "B24", "B25")

OUTPUT_NAME = "task1_unseen_buildings_eval.csv"


def filter_unseen(manifest: pd.DataFrame, buildings: Sequence[str]) -> pd.DataFrame:
    """Rows of ``manifest`` whose ``scene_id`` is one of ``buildings`` (order preserved)."""
    if "scene_id" not in manifest.columns:
        raise KeyError(f"manifest is missing required column 'scene_id'; found {list(manifest.columns)}.")
    wanted = {str(b) for b in buildings}
    return manifest[manifest["scene_id"].astype(str).isin(wanted)].copy()


def write_unseen_eval(
    data_root: Path,
    buildings: Sequence[str] = UNSEEN_BUILDINGS,
    manifest_path: Path | None = None,
    out_path: Path | None = None,
) -> Tuple[Path, pd.DataFrame]:
    """Write the strict unseen-building eval manifest; return ``(out_path, df)``.

    Reads ``<data_root>/manifest.csv`` (or ``manifest_path``), filters to the
    unseen ``buildings``, and writes ``<data_root>/task1_unseen_buildings_eval.csv``
    (or ``out_path``) with the manifest's columns and row order preserved.
    """
    data_root = Path(data_root)
    manifest_path = Path(manifest_path) if manifest_path is not None else data_root / "manifest.csv"
    out_path = Path(out_path) if out_path is not None else data_root / OUTPUT_NAME
    if not manifest_path.exists():
        raise FileNotFoundError(f"Missing manifest: {manifest_path}")

    manifest = pd.read_csv(manifest_path)
    filtered = filter_unseen(manifest, buildings)
    if filtered.empty:
        raise ValueError(
            f"No rows matched buildings {sorted(set(buildings))} in {manifest_path}. "
            "Check that the dataset was converted and uses scene_id values like 'B21'."
        )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    filtered.to_csv(out_path, index=False, columns=list(manifest.columns))
    return out_path, filtered


def _summarize(out_path: Path, filtered: pd.DataFrame, buildings: Sequence[str]) -> None:
    scenes = sorted(filtered["scene_id"].astype(str).unique(), key=lambda s: (len(s), s))
    print(f"Wrote {out_path}")
    print(f"  buildings requested : {sorted(set(map(str, buildings)), key=lambda s: (len(s), s))}")
    print(f"  buildings present   : {scenes}")
    print(f"  rows                : {len(filtered)}")
    per_scene = filtered["scene_id"].astype(str).value_counts().sort_index()
    print("  rows per building   : " + ", ".join(f"{k}:{int(v)}" for k, v in per_scene.items()))


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Write task1_unseen_buildings_eval.csv (B21-B25) from a converted dataset manifest."
    )
    parser.add_argument("--data-root", type=Path, required=True, help="Converted dataset directory containing manifest.csv.")
    parser.add_argument("--manifest", type=Path, default=None, help="Manifest CSV override (default <data-root>/manifest.csv).")
    parser.add_argument("--out", type=Path, default=None, help=f"Output CSV override (default <data-root>/{OUTPUT_NAME}).")
    parser.add_argument(
        "--buildings",
        type=str,
        nargs="*",
        default=list(UNSEEN_BUILDINGS),
        help="Unseen building scene_ids to keep (default: B21 B22 B23 B24 B25).",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    out_path, filtered = write_unseen_eval(
        data_root=args.data_root,
        buildings=args.buildings,
        manifest_path=args.manifest,
        out_path=args.out,
    )
    _summarize(out_path, filtered, args.buildings)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
