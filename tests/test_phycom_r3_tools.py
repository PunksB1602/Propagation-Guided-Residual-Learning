"""Tools for the retrospective log-distance controls."""
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest
import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from test_logdistance_residual import tiny
from scripts.analysis.phycom_r3_common import (
    DEFAULT_PLAN,
    compare_metric_tables,
    load_plan,
    positions_subset,
)
from wallpath_pi.training.pipeline import _train_models_for_rate_seed

METHOD_TO_PREFIX = {"logdistance_direct_extra": "direct", "logdistance_residual_extra_no_wall": "no_wall"}


def _yaml(path):
    return yaml.safe_load((REPO_ROOT / path).read_text(encoding="utf-8"))


def test_committed_plan_matches_frozen_configs():
    runs = load_plan(DEFAULT_PLAN)
    assert len(runs) == 15
    blocks = {(r["method"], r["seed"]) for r in runs}
    assert blocks == {("logdistance_direct_extra", s) for s in (11, 22, 33)} | {
        ("logdistance_residual_extra_no_wall", s) for s in (22, 33)}
    for method, seed in blocks:
        kinds = sorted((r["kind"], r["task"]) for r in runs if (r["method"], r["seed"]) == (method, seed))
        assert kinds == [("train", 1), ("transfer", 2), ("transfer", 3)]
    outputs = [r.get("experiment_dir") or r.get("out_dir") for r in runs]
    assert len(set(outputs)) == len(outputs)
    for r in runs:
        prefix = METHOD_TO_PREFIX[r["method"]]
        seed = r["seed"]
        assert (REPO_ROOT / r["comparator"] / "per_sample_metrics.csv").is_file()
        assert r["comparator_method"] == "logdistance_residual_extra"
        if r["kind"] == "train":
            cfg = _yaml(r["config"])
            assert r["config"] == f"configs/config_phycom_logdistance_{prefix}_seed{seed}_r001.yaml"
            assert r["experiment_dir"] == f"results/phycom_logdistance_{prefix}_seed{seed}_r001"
            assert cfg["experiment"]["experiment_name"] == Path(r["experiment_dir"]).name
            assert cfg["paths"]["results_root"] == "./results"
            assert cfg["paths"]["data_root"].endswith("task1_full")
            assert cfg["train"]["methods"] == ["log_distance", r["method"]]
            assert cfg["train"]["sparse_seeds"] == [seed] and cfg["train"]["sparse_rates"] == [0.01]
            assert r["comparator"] == f"results/phycom_logdistance_residual_seed{seed}_r001/run_1"
        else:
            cfg = _yaml(r["target_config"])
            task = r["task"]
            assert cfg["paths"]["data_root"].endswith(f"task{task}_full")
            assert r["out_dir"] == f"results/phycom_logdistance_{prefix}_transfer_task{task}_seed{seed}_r001"
            assert r["source_run"] == f"results/phycom_logdistance_{prefix}_seed{seed}_r001/run_1"
            assert r["comparator"] == f"results/phycom_logdistance_transfer_task{task}_seed{seed}_r001"
            if prefix == "direct":
                assert r["target_config"] == f"configs/config_phycom_logdistance_direct_task{task}_transfer.yaml"
            else:  # the archived seed-11 no-wall transfers used the log-distance target configs
                assert r["target_config"] == f"configs/config_phycom_logdistance_task{task}_transfer.yaml"


def test_new_outputs_do_not_reuse_archived_names():
    archived = {"results/phycom_logdistance_no_wall_seed11_r001",
                "results/phycom_logdistance_no_wall_transfer_task2_seed11_r001",
                "results/phycom_logdistance_no_wall_transfer_task3_seed11_r001"}
    archived |= {f"results/phycom_logdistance_residual_seed{s}_r001" for s in (11, 22, 33)}
    archived |= {f"results/phycom_logdistance_transfer_task{t}_seed{s}_r001" for t in (2, 3) for s in (11, 22, 33)}
    outputs = {r.get("experiment_dir") or r.get("out_dir") for r in load_plan(DEFAULT_PLAN)}
    assert not outputs & archived


def test_plan_loader_rejects_transfer_before_training(tmp_path):
    bad = {"runs": [{"id": "t", "kind": "transfer", "method": "m", "seed": 11, "task": 2,
                     "source_run": "results/x/run_1", "target_config": "c.yaml", "out_dir": "o",
                     "comparator": "c", "comparator_method": "m"}]}
    path = tmp_path / "plan.json"
    path.write_text(__import__("json").dumps(bad), encoding="utf-8")
    with pytest.raises(ValueError, match="not trained earlier"):
        load_plan(path)


def test_positions_subset_rule():
    ids = [f"B{b}_Ant{a}_f{f}_S{s}" for b in (21, 22) for a in (1, 2) for f in (1, 3) for s in range(30)]
    chosen = positions_subset(ids, (0, 25))
    assert len(chosen) == 2 * 2 * 2 * 2
    assert all(c.endswith(("_S0", "_S25")) for c in chosen)
    with pytest.raises(ValueError):
        positions_subset([i for i in ids if i != "B21_Ant1_f1_S25"], (0, 25))


def test_compare_metric_tables_tolerances():
    a = pd.DataFrame({"sample_id": ["x", "y"], "rmse": [1.0, np.nan], "anchor_count": [10, 12],
                      "train_source": ["s", "s"]})
    assert compare_metric_tables(a, a.copy(), ["sample_id"], float_tolerance=0.0)["ok"]
    b = a.copy()
    b.loc[0, "rmse"] = 1.0 + 1e-9
    assert compare_metric_tables(a, b, ["sample_id"], float_tolerance=1e-6)["ok"]
    assert not compare_metric_tables(a, b, ["sample_id"], float_tolerance=1e-12)["ok"]
    c = a.copy()
    c.loc[1, "anchor_count"] = 13
    assert not compare_metric_tables(a, c, ["sample_id"], float_tolerance=1.0)["ok"]
    assert not compare_metric_tables(a, a.iloc[:1], ["sample_id"], float_tolerance=1.0)["ok"]


def test_training_row_verifier_accepts_matching_models_and_detects_changes(tiny, tmp_path):
    from scripts.analysis.verify_training_rows import _target_stats, check_model, rebuild_rows

    cfg, train, _ = tiny
    data_root = tmp_path / "data"
    cfg = dict(cfg, sparse_rates=[0.1], sparse_seeds=[11],
               _resolved_train_csv=str(data_root / "train_split.csv"), _resolved_data_root=str(data_root))
    methods = ["direct_extra_all_features", "wallpath_extra", "logdistance_residual_extra",
               "logdistance_residual_extra_no_wall", "logdistance_direct_extra"]
    models, names = _train_models_for_rate_seed(train, dict(cfg, methods=methods), 0.1, 11)
    paths = {}
    for method in methods:
        paths[method] = tmp_path / f"{method}.joblib"
        joblib.dump({"model": models[method], "feature_names": names[method], "method": method,
                     "sparse_rate": 0.1, "sparse_seed": 11}, paths[method])
    rows, schema, meta = rebuild_rows(cfg, jobs=1)
    # Worker processes (as used for the real rows) must give identical rows.
    rows_parallel, schema_parallel, _ = rebuild_rows(cfg, jobs=2)
    assert schema_parallel == schema
    for key, value in rows.items():
        np.testing.assert_array_equal(rows_parallel[key], value)
    targets = {k: _target_stats(rows[k]) for k in ("observed_path_loss", "multiwall_residual", "logdistance_residual")}
    for method in methods:
        res = check_model(paths[method], schema=schema, meta=meta, params=cfg["model_params"],
                          targets=targets, rows=rows, trees="all")
        assert res["ok"], (method, res["checks"])
    # A single changed target value or reordered feature rows must be detected.
    changed = dict(rows, observed_path_loss=rows["observed_path_loss"].copy())
    changed["observed_path_loss"][0] += 1.0
    changed_targets = dict(targets, observed_path_loss=_target_stats(changed["observed_path_loss"]))
    res = check_model(paths["logdistance_direct_extra"], schema=schema, meta=meta, params=cfg["model_params"],
                      targets=changed_targets, rows=changed, trees="all")
    assert not res["checks"]["node_means_checked_trees"] and not res["checks"]["root_mean_all_trees"]
    shuffled = dict(rows, log=rows["log"][np.random.default_rng(0).permutation(len(rows["log"]))])
    res = check_model(paths["logdistance_residual_extra"], schema=schema, meta=meta, params=cfg["model_params"],
                      targets=targets, rows=shuffled, trees="all")
    assert not res["ok"]
    # A model saved with another seed's metadata is rejected.
    joblib.dump({"model": models["logdistance_direct_extra"], "feature_names": names["logdistance_direct_extra"],
                 "method": "logdistance_direct_extra", "sparse_rate": 0.1, "sparse_seed": 22}, tmp_path / "wrong.joblib")
    res = check_model(tmp_path / "wrong.joblib", schema=schema, meta=meta, params=cfg["model_params"],
                      targets=targets, rows=None)
    assert not res["checks"]["sparse_seed"]


def test_paired_contrast_orientation_and_omit_one():
    from scripts.analysis.summarize_logdistance_controls import BUILDINGS, paired_contrast

    index = pd.MultiIndex.from_tuples([(b, f"{b}_m{i}") for b in BUILDINGS for i in range(2)],
                                      names=["scene_id", "sample_id"])
    by_method = {
        "cand": {s: pd.DataFrame({"rmse": np.full(len(index), 4.0)}, index=index) for s in (11, 22, 33)},
        "comp": {s: pd.DataFrame({"rmse": np.array([5.0 if b == "B21" else 4.5 for b, _ in index])}, index=index)
                 for s in (11, 22, 33)},
    }
    idx = np.random.default_rng(1).integers(0, 5, size=(200, 5))
    row, buildings = paired_contrast(by_method, "cand", "comp", "rmse", idx)
    assert row["mean_difference_db"] == pytest.approx(0.6)
    assert row["positive_buildings"] == 5 and row["positive_seeds"] == 3
    assert row["map_win_percent"] == 100.0
    assert row["omit_one_min_db"] == pytest.approx(0.5) and row["omit_one_max_db"] == pytest.approx(0.625)
    assert {b["building"]: b["mean_difference_db"] for b in buildings}["B21"] == pytest.approx(1.0)
