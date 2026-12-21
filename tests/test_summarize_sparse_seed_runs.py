from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.analysis.summarize_sparse_seed_runs import (
    aggregate_across_seeds,
    load_runs,
    paper_label,
    resolve_results_csv,
    to_markdown,
)


def _two_seed_df():
    return pd.DataFrame([
        {"method": "wallpath_extra", "sparse_rate": 0.005, "sparse_seed": 11,
         "rmse": 3.0, "mae": 2.0, "p90_ae": 5.0, "los_rmse": 1.0, "nlos_rmse": 3.5, "high_wall_rmse": 3.6},
        {"method": "wallpath_extra", "sparse_rate": 0.005, "sparse_seed": 22,
         "rmse": 4.0, "mae": 2.5, "p90_ae": 6.0, "los_rmse": 1.2, "nlos_rmse": 3.7, "high_wall_rmse": 3.8},
        {"method": "multi_wall", "sparse_rate": 0.005, "sparse_seed": 11,
         "rmse": 5.0, "mae": 4.0, "p90_ae": 9.0, "los_rmse": 9.0, "nlos_rmse": 4.0, "high_wall_rmse": 4.1},
        {"method": "multi_wall", "sparse_rate": 0.005, "sparse_seed": 22,
         "rmse": 5.0, "mae": 4.0, "p90_ae": 9.0, "los_rmse": 9.0, "nlos_rmse": 4.0, "high_wall_rmse": 4.1},
    ])


def test_paper_label_proposed_method():
    assert paper_label("wallpath_extra") == "WallPath-PI"
    assert paper_label("direct_rf_all_features") == "Direct RF (all features)"
    assert paper_label("wallpath_rf") == "WallPath-RF"


def test_aggregate_mean_std_and_ordering():
    summary = aggregate_across_seeds(_two_seed_df())
    # Stable order: multi_wall before wallpath_extra.
    methods = summary["method"].tolist()
    assert methods == ["multi_wall", "wallpath_extra"]

    we = summary[summary["method"] == "wallpath_extra"].iloc[0]
    assert we["n_runs"] == 2
    assert we["seeds"] == "11;22"
    assert np.isclose(we["rmse_mean"], 3.5)
    assert np.isclose(we["rmse_std"], np.std([3.0, 4.0], ddof=1))

    mw = summary[summary["method"] == "multi_wall"].iloc[0]
    assert np.isclose(mw["rmse_mean"], 5.0)
    assert np.isclose(mw["rmse_std"], 0.0)  # identical values


def test_aggregate_single_seed_std_is_nan():
    df = _two_seed_df().iloc[[0, 2]].copy()  # one seed each
    summary = aggregate_across_seeds(df)
    assert summary["n_runs"].tolist() == [1, 1]
    assert summary["rmse_std"].isna().all()


def test_to_markdown_contains_proposed_label():
    md = to_markdown(aggregate_across_seeds(_two_seed_df()))
    assert "WallPath-PI" in md
    assert "Sparse rate = 0.005" in md
    assert "RMSE" in md and "NLOS RMSE" in md


def test_load_runs_and_resolve(tmp_path):
    df = _two_seed_df()
    run1 = tmp_path / "run_1"
    run2 = tmp_path / "run_2"
    run1.mkdir()
    run2.mkdir()
    df[df["sparse_seed"] == 11].to_csv(run1 / "final_evaluation_results.csv", index=False)
    df[df["sparse_seed"] == 22].to_csv(run2 / "final_evaluation_results.csv", index=False)

    # resolve accepts a run dir or the csv directly.
    assert resolve_results_csv(run1).name == "final_evaluation_results.csv"
    assert resolve_results_csv(run1 / "final_evaluation_results.csv").name == "final_evaluation_results.csv"

    loaded = load_runs([run1, run2])
    assert len(loaded) == 4
    assert set(loaded["source_run"]) == {"run_1", "run_2"}
