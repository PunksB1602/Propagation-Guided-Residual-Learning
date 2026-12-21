#!/usr/bin/env python
"""Frozen-transfer errors by transfer condition.

Reads the per-map results of the six frozen-transfer runs, groups the maps into
source-like (Ant1, f1), frequency-shift (Ant1, f2 and f3) and additional-antenna
(Ant2-Ant5) conditions, and writes the per-seed means and their mean and standard
deviation over seeds to ``results/transfer_condition_summary``. The data of the
transfer-condition figure are written to ``paper_artifacts/figure_sources``.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[2]
OUT = REPO_ROOT / "results" / "transfer_condition_summary"
FIGURE_DATA = REPO_ROOT / "paper_artifacts" / "figure_sources"
TRANSFER_RUNS = {
    task: [REPO_ROOT / "results" / f"transfer_task1_to_{task}_final_seed{seed}_r001" for seed in (11, 22, 33)]
    for task in ("task2", "task3")
}
METRICS = [
    "rmse",
    "non_anchor_rmse",
    "mae",
    "p90_ae",
    "los_rmse",
    "nlos_rmse",
    "high_wall_rmse",
    "free_space_rmse",
    "wall_region_rmse",
]


def parse_condition(sample_ids: pd.Series) -> pd.Series:
    text = sample_ids.astype(str)
    antenna = pd.to_numeric(text.str.extract(r"(?:^|_)Ant(\d+)(?:_|$)", expand=False), errors="raise")
    frequency = pd.to_numeric(text.str.extract(r"(?:^|_)f(\d+)(?:_|$)", expand=False), errors="raise")
    condition = np.select(
        [
            (antenna == 1) & (frequency == 1),
            (antenna == 1) & frequency.isin([2, 3]),
            antenna.isin([2, 3, 4, 5]),
        ],
        [
            "Ant1-f1 source-like",
            "Ant1-f2/f3 frequency shift",
            "Ant2-Ant5 additional antenna configurations",
        ],
        default="unexpected",
    )
    if np.any(condition == "unexpected"):
        bad = text[condition == "unexpected"].drop_duplicates().head().tolist()
        raise ValueError(f"Unexpected Task2/Task3 condition labels: {bad}")
    return pd.Series(condition, index=sample_ids.index)


def summarize(output_dir: Path) -> tuple[Path, Path]:
    frames: list[pd.DataFrame] = []
    for task, run_dirs in TRANSFER_RUNS.items():
        for run_dir in run_dirs:
            frame = pd.read_csv(run_dir / "per_sample_metrics.csv")
            summary = json.loads((run_dir / "run_summary.json").read_text(encoding="utf-8"))
            frame["task"] = task
            frame["verified_seed"] = int(summary["extra"]["evaluated_sparse_seeds"][0])
            frame["transfer_condition"] = parse_condition(frame["sample_id"])
            frames.append(frame)
    all_samples = pd.concat(frames, ignore_index=True)
    per_seed = (
        all_samples.groupby(["task", "verified_seed", "transfer_condition", "method"], sort=True)[METRICS]
        .mean()
        .reset_index()
    )
    mean_std = (
        per_seed.groupby(["task", "transfer_condition", "method"], sort=True)[METRICS]
        .agg(["mean", "std"])
        .reset_index()
    )
    mean_std.columns = ["_".join(str(part) for part in column if str(part)) for column in mean_std.columns]
    output_dir.mkdir(parents=True, exist_ok=True)
    per_seed_path = output_dir / "transfer_condition_per_seed.csv"
    mean_std_path = output_dir / "transfer_condition_mean_std.csv"
    per_seed.to_csv(per_seed_path, index=False)
    mean_std.to_csv(mean_std_path, index=False)
    return per_seed_path, mean_std_path


def write_figure_data(mean_std_path: Path, figure_data_dir: Path) -> None:
    # The figure script also draws a preview, which is not kept.
    with tempfile.TemporaryDirectory() as preview_dir:
        subprocess.run(
            [
                sys.executable,
                str(REPO_ROOT / "scripts" / "analysis" / "generate_transfer_condition_figure.py"),
                "--source", str(mean_std_path),
                "--figures-dir", preview_dir,
                "--figure-data-dir", str(figure_data_dir),
            ],
            cwd=REPO_ROOT,
            check=True,
            stdout=subprocess.DEVNULL,
        )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=OUT)
    parser.add_argument("--figure-data-dir", type=Path, default=FIGURE_DATA)
    args = parser.parse_args()
    per_seed_path, mean_std_path = summarize(args.output_dir)
    write_figure_data(mean_std_path, args.figure_data_dir)
    print(per_seed_path)
    print(mean_std_path)
    print(args.figure_data_dir / "figure_transfer_condition_main_metrics.csv")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
