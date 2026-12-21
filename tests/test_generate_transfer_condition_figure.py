from __future__ import annotations

import importlib.util
from pathlib import Path
import subprocess
import sys

import matplotlib.pyplot as plt
import pandas as pd
import pytest


MODULE_PATH = (
    Path(__file__).resolve().parents[1]
    / "scripts"
    / "analysis"
    / "generate_transfer_condition_figure.py"
)


def _load_module():
    spec = importlib.util.spec_from_file_location(
        "generate_transfer_condition_figure",
        MODULE_PATH,
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _source_frame(module):
    means = {
        "Ant1-f1 source-like": {
            "wallpath_extra": (2.97, 1.92, 4.81),
            "direct_rf_all_features": (2.89, 1.90, 4.78),
            "direct_extra_all_features": (2.88, 1.91, 4.79),
        },
        "Ant1-f2/f3 frequency shift": {
            "wallpath_extra": (5.74, 3.92, 9.56),
            "direct_rf_all_features": (5.95, 4.19, 10.02),
            "direct_extra_all_features": (6.84, 5.08, 11.48),
        },
        "Ant2-Ant5 additional antenna configurations": {
            "wallpath_extra": (5.40, 3.81, 8.93),
            "direct_rf_all_features": (6.02, 4.45, 10.04),
            "direct_extra_all_features": (8.12, 6.54, 13.08),
        },
    }
    rows = []
    for task in ("task2", "task3"):
        for condition, _ in module.CONDITIONS:
            if task == "task2" and condition == module.CONDITIONS[2][0]:
                continue
            for method in module.METHODS:
                rmse, mae, p90 = means[condition][method]
                rows.append({
                    "task": task,
                    "transfer_condition": condition,
                    "method": method,
                    "rmse_mean": rmse,
                    "rmse_std": 0.01,
                    "mae_mean": mae,
                    "mae_std": 0.02,
                    "p90_ae_mean": p90,
                    "p90_ae_std": 0.03,
                })
    return pd.DataFrame(rows)


def test_condition_source_deduplicates_shared_tasks_and_preserves_order(tmp_path):
    module = _load_module()
    source = tmp_path / "conditions.csv"
    _source_frame(module).to_csv(source, index=False)
    frame = module.load_condition_source(source)

    assert len(frame) == 9
    assert frame["condition"].drop_duplicates().tolist() == [
        "Source-like",
        "Frequency shift",
        "Additional antennas",
    ]
    assert frame["method"].drop_duplicates().tolist() == [
        "WallPath-PI",
        "Direct RF",
        "Direct ExtraTrees",
    ]


def test_condition_figure_has_three_panels_and_no_overall_title(tmp_path):
    module = _load_module()
    source = tmp_path / "conditions.csv"
    _source_frame(module).to_csv(source, index=False)
    frame = module.load_condition_source(source)

    fig, axes = module.create_figure(frame)
    try:
        assert len(axes) == 3
        assert fig._suptitle is None
        assert [axis.get_title() for axis in axes] == [
            "(a) RMSE",
            "(b) MAE",
            "(c) P90 absolute error",
        ]
    finally:
        plt.close(fig)


def test_condition_figure_writes_csv_png_and_pdf(tmp_path):
    module = _load_module()
    source = tmp_path / "conditions.csv"
    _source_frame(module).to_csv(source, index=False)
    outputs = module.generate(
        source,
        tmp_path / "figures",
        tmp_path / "figure_data",
    )
    assert [path.suffix for path in outputs] == [".csv", ".png", ".pdf"]
    assert all(path.exists() and path.stat().st_size > 0 for path in outputs)


def test_condition_source_rejects_task2_task3_mismatch(tmp_path):
    module = _load_module()
    source = tmp_path / "conditions.csv"
    frame = _source_frame(module)
    mask = (
        (frame["task"] == "task3")
        & (frame["transfer_condition"] == "Ant1-f1 source-like")
        & (frame["method"] == "wallpath_extra")
    )
    frame.loc[mask, "rmse_mean"] += 0.1
    frame.to_csv(source, index=False)

    with pytest.raises(
        ValueError,
        match="Shared Task2/Task3 condition mismatch",
    ):
        module.load_condition_source(source)

def test_condition_figure_cli_runs_from_repository_root(tmp_path):
    module = _load_module()
    source = tmp_path / "conditions.csv"
    figures_dir = tmp_path / "figures"
    figure_data_dir = tmp_path / "figure_data"
    _source_frame(module).to_csv(source, index=False)

    completed = subprocess.run(
        [
            sys.executable,
            str(MODULE_PATH),
            "--source",
            str(source),
            "--figures-dir",
            str(figures_dir),
            "--figure-data-dir",
            str(figure_data_dir),
        ],
        cwd=MODULE_PATH.parents[2],
        check=False,
        capture_output=True,
        text=True,
    )

    assert completed.returncode == 0, completed.stderr
    assert (
        figures_dir / "figure_transfer_condition_main_metrics.png"
    ).exists()
    assert (
        figures_dir / "figure_transfer_condition_main_metrics.pdf"
    ).exists()
    assert (
        figure_data_dir / "figure_transfer_condition_main_metrics.csv"
    ).exists()
