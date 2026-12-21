"""Matched direct counterpart of the log-distance residual control."""
import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pytest
import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from test_logdistance_residual import tiny
from wallpath_pi.models.registry import make_regressor
from wallpath_pi.training.pipeline import (
    LOGDISTANCE_DIRECT_METHODS,
    LOGDISTANCE_TABLE_METHODS,
    _logdistance_residual_table,
    _predictions_for_prepared,
    _prepare_sample,
    _prepare_train_sample_rows,
    _select_training_indices,
    _train_models_for_rate_seed,
)

DIRECT = "logdistance_direct_extra"
RESIDUAL = "logdistance_residual_extra"
NO_WALL = "logdistance_residual_extra_no_wall"
MW_CHANNELS = {"multi_wall_pred_db", "multi_wall_residual_idw_pred_db"}


def _stack_training_rows(cfg, samples, rate, seed):
    rows = [
        _prepare_train_sample_rows(s, cfg, rate, seed, int(cfg["max_train_points_per_sample"]))
        for s in samples
    ]
    yd = np.concatenate([r[1] for r in rows])
    log_residual = np.concatenate([r[6] for r in rows])
    return yd, log_residual


def test_method_registered_as_log_distance_table_method():
    assert LOGDISTANCE_DIRECT_METHODS == (DIRECT,)
    assert set(LOGDISTANCE_TABLE_METHODS) == {RESIDUAL, NO_WALL, DIRECT}


def test_factory_matches_logdistance_residual():
    from sklearn.ensemble import ExtraTreesRegressor
    params = {"extra_trees": {"n_estimators": 150, "max_depth": 20, "min_samples_leaf": 1, "n_jobs": 4}}
    a = make_regressor(DIRECT, params=params, seed=84)
    b = make_regressor(RESIDUAL, params=params, seed=84)
    assert isinstance(a, ExtraTreesRegressor)
    assert a.get_params() == b.get_params()


def test_training_rows_identical_and_direct_target_is_observed_path_loss(tiny):
    cfg, train, _ = tiny
    rate, seed = 0.1, 11
    residual_rows = _prepare_train_sample_rows(train[0], dict(cfg, methods=[RESIDUAL]), rate, seed, 70)
    direct_rows = _prepare_train_sample_rows(train[0], dict(cfg, methods=[DIRECT]), rate, seed, 70)
    assert len(residual_rows) == len(direct_rows) == 8
    for lhs, rhs in zip(residual_rows, direct_rows):
        if isinstance(lhs, np.ndarray):
            np.testing.assert_array_equal(lhs, rhs)
        else:
            assert lhs == rhs
    qi = _select_training_indices(int(train[0].valid_mask.sum()), 70, seed, train[0].sample_id)
    prep = _prepare_sample(train[0], cfg, rate, seed, query_indices=qi)
    tab = _logdistance_residual_table(prep, cfg, query_indices=qi)
    np.testing.assert_array_equal(direct_rows[1], tab.y)
    np.testing.assert_array_equal(direct_rows[5], tab.X)
    assert direct_rows[7] == tab.feature_names
    assert len(tab.feature_names) == 25
    assert MW_CHANNELS.isdisjoint(tab.feature_names)


def test_direct_and_residual_models_differ_only_in_target(tiny):
    cfg, train, _ = tiny
    rate, seed = 0.1, 11
    cfg["methods"] = [RESIDUAL, DIRECT]
    models, names = _train_models_for_rate_seed(train, cfg, rate, seed)
    direct, residual = models[DIRECT], models[RESIDUAL]
    assert names[DIRECT] == names[RESIDUAL]
    assert len(names[DIRECT]) == 25
    assert MW_CHANNELS.isdisjoint(names[DIRECT])
    assert direct.get_params() == residual.get_params()
    assert direct.random_state == int(cfg.get("seed", 42)) + seed + 31
    assert direct.n_features_in_ == residual.n_features_in_ == 25
    assert direct.bootstrap is False
    # Without bootstrapping every tree's root holds all rows and the mean target.
    yd, log_residual = _stack_training_rows(cfg, train, rate, seed)
    for model, target in ((direct, yd), (residual, log_residual)):
        for tree in model.estimators_:
            assert tree.tree_.n_node_samples[0] == len(target)
            assert tree.tree_.value[0, 0, 0] == pytest.approx(float(np.mean(target.astype(np.float64))), abs=1e-9)


def test_direct_prediction_is_model_output_without_prior(tiny):
    cfg, train, val = tiny
    rate, seed = 0.1, 11
    cfg["methods"] = [DIRECT]
    models, names = _train_models_for_rate_seed(train, cfg, rate, seed)
    prep = _prepare_sample(val[0], cfg, rate, seed)
    preds = _predictions_for_prepared(
        prep, models, [DIRECT], feature_names_by_method=names, crossfit_config=cfg,
    )
    valid = prep.feature_table.valid_mask
    log_table = _logdistance_residual_table(prep, cfg)
    cols = [log_table.feature_names.index(n) for n in names[DIRECT]]
    expected = models[DIRECT].predict(log_table.X[:, cols]).astype(np.float32)
    np.testing.assert_array_equal(preds[DIRECT][valid], expected)
    assert np.isnan(preds[DIRECT][~valid]).all()
    # Anchor pixels keep the model output; nothing is overwritten by observations.
    anchors = prep.sparse_mask & valid
    assert anchors.any()
    observed = prep.sample.path_loss[anchors]
    assert not np.array_equal(preds[DIRECT][anchors], observed)


def test_adding_direct_method_leaves_existing_models_unchanged(tiny):
    cfg, train, val = tiny
    rate, seed = 0.1, 11
    existing = ["wallpath_extra", RESIDUAL, NO_WALL]
    before_models, before_names = _train_models_for_rate_seed(train, dict(cfg, methods=existing), rate, seed)
    after_models, after_names = _train_models_for_rate_seed(train, dict(cfg, methods=existing + [DIRECT]), rate, seed)
    prep = _prepare_sample(val[0], cfg, rate, seed)
    before = _predictions_for_prepared(prep, before_models, existing,
                                       feature_names_by_method=before_names, crossfit_config=cfg)
    after = _predictions_for_prepared(prep, after_models, existing,
                                      feature_names_by_method=after_names, crossfit_config=cfg)
    for method in existing:
        assert before_names[method] == after_names[method]
        np.testing.assert_array_equal(before[method], after[method])


def _target_config(tmp_path, cfg_name="target.yaml"):
    from wallpath_pi.data.splits import make_scene_disjoint_split
    from wallpath_pi.data.synthetic import generate_synthetic_dataset

    raw = yaml.safe_load(Path("configs/config.yaml").read_text())
    target_data = tmp_path / "independent_target"
    synth = dict(raw["synthetic"])
    synth.update({"num_scenes": 3, "samples_per_scene": 1, "image_size": 24,
                  "seed": 879, "overwrite": True})
    generate_synthetic_dataset(target_data, synth)
    make_scene_disjoint_split(
        input_csv=target_data / "manifest.csv", train_out=target_data / "train_split.csv",
        val_out=target_data / "val_split.csv", meta_out=target_data / "split_meta.json",
        group_column="scene_id", val_ratio=0.34, seed=3,
    )
    raw["paths"]["data_root"] = str(target_data)
    raw["experiment"]["experiment_name"] = "new_target"
    raw["train"]["min_anchors"] = 4
    raw["train"]["primary_method"] = DIRECT
    raw["dataset"]["cache_features"] = False
    raw["evaluation"]["export_npz"] = False
    path = tmp_path / cfg_name
    path.write_text(yaml.safe_dump(raw, sort_keys=False), encoding="utf-8")
    return path


def _save_models(models, names, model_dir, rate, seed, override_names=None):
    from scripts.analysis.evaluate_transfer import model_filename
    model_dir.mkdir(parents=True, exist_ok=True)
    for method, model in models.items():
        feature_names = (override_names or {}).get(method, names[method])
        joblib.dump(
            {"model": model, "feature_names": feature_names, "method": method,
             "sparse_rate": rate, "sparse_seed": seed},
            model_dir / model_filename(method, rate, seed),
        )


def test_frozen_transfer_of_direct_model(tiny, tmp_path):
    import pandas as pd
    from scripts.analysis.evaluate_transfer import evaluate_transfer

    cfg, train, _ = tiny
    rate, seed = 0.1, 11
    cfg["methods"] = [RESIDUAL, DIRECT]
    models, names = _train_models_for_rate_seed(train, cfg, rate, seed)
    source_dir = tmp_path / "frozen_source"
    _save_models(models, names, source_dir / "models", rate, seed)
    before = {p.name: p.stat().st_mtime_ns for p in (source_dir / "models").glob("*.joblib")}
    out = tmp_path / "eval"
    evaluate_transfer(
        source_run=source_dir, target_config=_target_config(tmp_path), out_dir=out,
        methods=[DIRECT, RESIDUAL], source_sparse_rate=rate,
        sparse_rates=[rate], sparse_seeds=[seed],
    )
    final = pd.read_csv(out / "final_evaluation_results.csv")
    assert set(final["method"]) == {DIRECT, RESIDUAL}
    assert (final["retrained"] == False).all()  # noqa: E712
    assert np.isfinite(final["non_anchor_rmse"]).all()
    per_sample = pd.read_csv(out / "per_sample_metrics.csv")
    by_method = {m: g.set_index("sample_id").sort_index() for m, g in per_sample.groupby("method")}
    for column in ("anchor_count", "valid_count", "non_anchor_count"):
        np.testing.assert_array_equal(by_method[DIRECT][column], by_method[RESIDUAL][column])
    summary = json.loads((out / "run_summary.json").read_text(encoding="utf-8"))
    assert summary["extra"]["retrained"] is False
    assert summary["extra"]["bias_calibration"]["anchor_prediction_overwrite"] is False
    assert summary["metrics"]["primary_method"] == DIRECT
    after = {p.name: p.stat().st_mtime_ns for p in (source_dir / "models").glob("*.joblib")}
    assert before == after


def test_refuses_multiwall_feature_in_saved_direct_model(tiny, tmp_path):
    from scripts.analysis.evaluate_transfer import evaluate_transfer

    cfg, train, _ = tiny
    cfg["methods"] = [DIRECT]
    models, names = _train_models_for_rate_seed(train, cfg, 0.1, 11)
    run = tmp_path / "source"
    bad = {DIRECT: list(names[DIRECT]) + ["multi_wall_pred_db"]}
    _save_models(models, names, run / "models", 0.1, 11, override_names=bad)
    with pytest.raises(ValueError, match="multi-wall prediction features"):
        evaluate_transfer(source_run=run, target_config=_target_config(tmp_path),
                          out_dir=tmp_path / "out", methods=[DIRECT],
                          source_sparse_rate=0.1, sparse_rates=[0.1], sparse_seeds=[11])


@pytest.mark.parametrize("change", ["reordered", "subset"])
def test_refuses_altered_schema_in_saved_direct_model(tiny, tmp_path, change):
    from scripts.analysis.evaluate_transfer import evaluate_transfer

    cfg, train, _ = tiny
    cfg["methods"] = [DIRECT]
    models, names = _train_models_for_rate_seed(train, cfg, 0.1, 11)
    altered = list(names[DIRECT])
    altered = altered[::-1] if change == "reordered" else altered[:-1]
    run = tmp_path / "source"
    _save_models(models, names, run / "models", 0.1, 11, override_names={DIRECT: altered})
    with pytest.raises(ValueError, match="direct model feature schema differs"):
        evaluate_transfer(source_run=run, target_config=_target_config(tmp_path),
                          out_dir=tmp_path / "out", methods=[DIRECT],
                          source_sparse_rate=0.1, sparse_rates=[0.1], sparse_seeds=[11])


def test_normal_training_entrypoint_archives_direct_model(tiny, tmp_path):
    import pandas as pd
    from wallpath_pi.training.pipeline import run_experiment

    cfg, _, _ = tiny
    cfg = dict(cfg)
    cfg.update({
        "repo_root": str(tmp_path),
        "data_root": str(tmp_path / "data"),
        "results_root": str(tmp_path / "results"),
        "train_csv": "train_split.csv",
        "val_csv": "val_split.csv",
        "eval_csv": "val_split.csv",
        "methods": ["log_distance", DIRECT],
        "primary_method": DIRECT,
        "sparse_rates": [0.1],
        "sparse_seeds": [11],
        "cache_features": False,
        "evaluation": dict(cfg["evaluation"], export_npz=False, primary_sparse_rate=0.1, primary_sparse_seed=11),
        "experiment_name": "logdistance_direct_synthetic_integrated",
    })
    run = run_experiment(cfg)
    artifact = run / "models" / f"{DIRECT}_rate_0p1_seed_11.joblib"
    assert artifact.exists()
    assert sorted(p.name for p in (run / "models").glob("*.joblib")) == [artifact.name]
    obj = joblib.load(artifact)
    assert obj["method"] == DIRECT
    assert obj["sparse_seed"] == 11
    assert obj["sparse_rate"] == 0.1
    assert len(obj["feature_names"]) == 25
    assert MW_CHANNELS.isdisjoint(obj["feature_names"])
    per_sample = pd.read_csv(run / "per_sample_metrics.csv")
    assert set(per_sample["method"]) == {"log_distance", DIRECT}
    by_method = {m: g.set_index("sample_id").sort_index() for m, g in per_sample.groupby("method")}
    np.testing.assert_array_equal(by_method[DIRECT]["anchor_count"], by_method["log_distance"]["anchor_count"])
    scores = pd.read_csv(run / "final_evaluation_results.csv")
    assert np.isfinite(scores.loc[scores.method == DIRECT, "non_anchor_rmse"]).all()


def _load(path):
    return yaml.safe_load(Path(path).read_text(encoding="utf-8"))


@pytest.mark.parametrize("seed", [11, 22, 33])
def test_direct_source_configs_change_only_method_fields(seed):
    original = _load(f"configs/config_phycom_logdistance_residual_seed{seed}_r001.yaml")
    new = _load(f"configs/config_phycom_logdistance_direct_seed{seed}_r001.yaml")
    assert new["experiment"]["experiment_name"] == f"phycom_logdistance_direct_seed{seed}_r001"
    assert new["train"]["methods"] == ["log_distance", DIRECT]
    assert new["train"]["primary_method"] == DIRECT
    assert new["train"]["sparse_seeds"] == [seed]
    assert new["evaluation"]["primary_sparse_seed"] == seed
    new["experiment"]["experiment_name"] = original["experiment"]["experiment_name"]
    new["train"]["methods"] = original["train"]["methods"]
    new["train"]["primary_method"] = original["train"]["primary_method"]
    assert new == original


@pytest.mark.parametrize("task", [2, 3])
def test_direct_target_configs_change_only_method_fields(task):
    original = _load(f"configs/config_phycom_logdistance_task{task}_transfer.yaml")
    new = _load(f"configs/config_phycom_logdistance_direct_task{task}_transfer.yaml")
    assert new["experiment"]["experiment_name"] == f"phycom_logdistance_direct_task{task}_transfer"
    assert new["train"]["methods"] == [DIRECT]
    assert new["train"]["primary_method"] == DIRECT
    new["experiment"]["experiment_name"] = original["experiment"]["experiment_name"]
    new["train"]["methods"] = original["train"]["methods"]
    new["train"]["primary_method"] = original["train"]["primary_method"]
    assert new == original
