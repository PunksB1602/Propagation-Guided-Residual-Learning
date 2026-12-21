from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pandas as pd

MODULE_PATH = Path(__file__).resolve().parents[1] / "scripts" / "analysis" / "compare_methods.py"


def _load_module():
    spec = importlib.util.spec_from_file_location("compare_methods", MODULE_PATH)
    mod = importlib.util.module_from_spec(spec)
    assert spec and spec.loader
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def _make_metrics_frame() -> pd.DataFrame:
    rng = np.random.default_rng(0)
    rows = []
    for sample in range(12):
        for rate in (0.05, 0.1):
            # multi_wall baseline error, wallpath_extra consistently a bit lower.
            base = 8.0 + rng.normal(0, 0.5)
            rows.append({"method": "multi_wall", "sample_id": f"s{sample}", "sparse_rate": rate, "sparse_seed": 11,
                         "rmse": base, "mae": base * 0.8, "nlos_rmse": base + 1.0, "high_wall_rmse": base + 2.0})
            rows.append({"method": "direct_rf", "sample_id": f"s{sample}", "sparse_rate": rate, "sparse_seed": 11,
                         "rmse": base + 0.2, "mae": base * 0.82, "nlos_rmse": base + 1.2, "high_wall_rmse": base + 2.1})
            rows.append({"method": "wallpath_extra", "sample_id": f"s{sample}", "sparse_rate": rate, "sparse_seed": 11,
                         "rmse": base - 1.0, "mae": base * 0.8 - 0.5, "nlos_rmse": base + 1.0 - 1.5, "high_wall_rmse": base + 2.0 - 2.0})
    return pd.DataFrame(rows)


def test_paired_deltas_are_negative_when_primary_better(tmp_path):
    mod = _load_module()
    csv = tmp_path / "per_sample_metrics.csv"
    _make_metrics_frame().to_csv(csv, index=False)
    res = mod.compare_methods(csv, out_dir=tmp_path, write_outputs=True, verbose=False)

    assert (tmp_path / "method_comparison.csv").exists()
    assert (tmp_path / "paired_delta_summary.csv").exists()
    assert (tmp_path / "method_comparison_summary.txt").exists()

    paired = res["paired_summary"]
    row = paired[(paired["baseline"] == "multi_wall") & (paired["metric"] == "rmse") & (paired["sparse_rate"] == "all")].iloc[0]
    assert row["mean_delta"] < 0  # WallPath-PI improves
    assert row["pct_improved"] == 100.0  # every paired sample improved
    assert row["win_rate"] == 1.0
    assert bool(row["ci_excludes_zero"]) is True
    assert bool(row["significant_95"]) is True  # 24/24 improved -> sign test tiny p
    assert row["n_pairs"] == 24  # 12 samples x 2 rates


def test_sign_test_and_ci_handle_no_difference(tmp_path):
    mod = _load_module()
    rows = []
    for sample in range(10):
        v = 5.0
        rows.append({"method": "multi_wall", "sample_id": f"s{sample}", "sparse_rate": 0.05, "sparse_seed": 11, "rmse": v})
        rows.append({"method": "wallpath_extra", "sample_id": f"s{sample}", "sparse_rate": 0.05, "sparse_seed": 11, "rmse": v})
    csv = tmp_path / "per_sample_metrics.csv"
    pd.DataFrame(rows).to_csv(csv, index=False)
    res = mod.compare_methods(csv, out_dir=tmp_path, baselines=["multi_wall"], metrics=["rmse"], write_outputs=False, verbose=False)
    row = res["paired_summary"].iloc[0]
    assert row["mean_delta"] == 0.0
    assert np.isnan(row["sign_test_p"])  # all ties -> uninformative, not a crash
    assert bool(row["ci_excludes_zero"]) is False
    assert bool(row["significant_95"]) is False


def test_sign_test_exact_value():
    mod = _load_module()
    # 9 improvements, 1 worsening: exact two-sided sign test.
    deltas = np.array([-1.0] * 9 + [1.0])
    p = mod.sign_test_two_sided(deltas)
    # two-sided p = 2 * sum_{i=0}^{1} C(10,i)/2^10 = 2*(1+10)/1024
    assert abs(p - (2 * 11 / 1024)) < 1e-12


def test_region_metric_nan_pairs_dropped(tmp_path):
    mod = _load_module()
    rows = []
    for sample in range(6):
        rows.append({"method": "multi_wall", "sample_id": f"s{sample}", "sparse_rate": 0.05, "sparse_seed": 11,
                     "rmse": 7.0, "nlos_rmse": np.nan if sample < 3 else 8.0})
        rows.append({"method": "wallpath_extra", "sample_id": f"s{sample}", "sparse_rate": 0.05, "sparse_seed": 11,
                     "rmse": 6.0, "nlos_rmse": np.nan if sample < 3 else 6.5})
    csv = tmp_path / "per_sample_metrics.csv"
    pd.DataFrame(rows).to_csv(csv, index=False)
    res = mod.compare_methods(csv, out_dir=tmp_path, baselines=["multi_wall"], metrics=["rmse", "nlos_rmse"], write_outputs=False, verbose=False)
    paired = res["paired_summary"]
    nlos = paired[(paired["metric"] == "nlos_rmse") & (paired["sparse_rate"] == "all")].iloc[0]
    assert nlos["n_pairs"] == 3  # the 3 NaN pairs were dropped
    rmse = paired[(paired["metric"] == "rmse") & (paired["sparse_rate"] == "all")].iloc[0]
    assert rmse["n_pairs"] == 6


def test_missing_primary_raises(tmp_path):
    mod = _load_module()
    rows = [{"method": "multi_wall", "sample_id": "s0", "sparse_rate": 0.05, "sparse_seed": 11, "rmse": 5.0}]
    csv = tmp_path / "per_sample_metrics.csv"
    pd.DataFrame(rows).to_csv(csv, index=False)
    import pytest
    with pytest.raises(ValueError):
        mod.compare_methods(csv, primary="wallpath_rf", write_outputs=False, verbose=False)
