"""Independent log-distance residual control."""
import joblib
import sys
import numpy as np
import pytest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from wallpath_pi.data.dataset import WallPathManifest
from wallpath_pi.data.synthetic import generate_synthetic_dataset
from wallpath_pi.data.splits import make_scene_disjoint_split
from wallpath_pi.models.registry import make_regressor
from wallpath_pi.training.pipeline import (
    _logdistance_residual_table, _prepare_sample,
    _train_models_for_rate_seed, _predictions_for_prepared,
    _select_training_indices, _prepare_train_sample_rows,
)
from wallpath_pi.utils.config import load_config


@pytest.fixture
def tiny(tmp_path):
    cfg = load_config(Path("configs/config.yaml"))
    synth = dict(cfg["synthetic"])
    synth.update({"num_scenes": 4, "samples_per_scene": 1, "image_size": 24, "overwrite": True})
    data_root = tmp_path / "data"
    generate_synthetic_dataset(data_root, synth)
    make_scene_disjoint_split(
        input_csv=data_root / "manifest.csv",
        train_out=data_root / "train_split.csv",
        val_out=data_root / "val_split.csv",
        meta_out=data_root / "split_meta.json",
        group_column="scene_id", val_ratio=0.34, seed=7,
    )
    cfg["material_ids"] = [1,2,3]
    cfg["min_anchors"] = 4
    cfg["max_train_points_per_sample"] = 70
    cfg["prepare_n_jobs"] = 1
    cfg["model_params"] = {"extra_trees": {"n_estimators": 7, "max_depth": 5, "min_samples_leaf": 1, "n_jobs": 1}}
    cfg["methods"] = ["wallpath_extra", "logdistance_residual_extra"]
    train = list(WallPathManifest(data_root / "train_split.csv", data_root).iter_samples())
    val = list(WallPathManifest(data_root / "val_split.csv", data_root).iter_samples())
    return cfg, train, val


def test_factory_same_extratrees_family():
    from sklearn.ensemble import ExtraTreesRegressor
    a = make_regressor("logdistance_residual_extra", seed=53)
    b = make_regressor("wallpath_extra", seed=53)
    assert isinstance(a, ExtraTreesRegressor)
    assert a.get_params() == b.get_params()


def test_schema_excludes_multiwall_and_residuals_are_logdistance(tiny):
    cfg, train, _ = tiny
    p = _prepare_sample(train[0], cfg, 0.1, 11)
    tab = _logdistance_residual_table(p, cfg)
    assert set(("multi_wall_pred_db", "multi_wall_residual_idw_pred_db")).isdisjoint(tab.feature_names)
    assert "log_distance_pred_db" in tab.feature_names or not cfg["feature_set"].get("baseline_prediction_features")
    assert "wall_count" in tab.feature_names   # walls intentionally available as structural descriptors
    assert "anchor_residual_idw" in tab.feature_names
    np.testing.assert_allclose(tab.baseline_values, p.log_distance_pred[p.sample.valid_mask], rtol=0, atol=1e-6)
    assert "anchor_residual_nn_1" in tab.feature_names
    # At an observed anchor the nearest-anchor residual equals observed-minus-log-distance.
    anchors = np.flatnonzero(p.sparse_mask.ravel())
    valid_ids = np.flatnonzero(p.sample.valid_mask.ravel())
    row = np.searchsorted(valid_ids, anchors[0])
    measured_resid = p.sample.path_loss.ravel()[anchors[0]] - p.log_distance_pred.ravel()[anchors[0]]
    col = tab.feature_names.index("anchor_residual_nn_1")
    assert tab.X[row, col] == pytest.approx(float(measured_resid), abs=1e-5)


def test_training_rows_same_and_targets_correct(tiny):
    cfg, train, _ = tiny
    base = dict(cfg, methods=["wallpath_extra"])
    rate, seed = 0.1, 11
    a = _prepare_train_sample_rows(train[0], base, rate, seed, 70)
    b = _prepare_train_sample_rows(train[0], cfg, rate, seed, 70)
    assert len(a) == 5 and len(b) == 8
    for lhs, rhs in zip(a[:4], b[:4]):
        np.testing.assert_array_equal(lhs, rhs)
    assert a[4] == b[4]
    qi = _select_training_indices(int(train[0].valid_mask.sum()), 70, seed, train[0].sample_id)
    prep = _prepare_sample(train[0], cfg, rate, seed, query_indices=qi)
    tab = _logdistance_residual_table(prep, cfg, query_indices=qi)
    np.testing.assert_allclose(b[5], tab.X)
    np.testing.assert_allclose(b[6], tab.y - tab.baseline_values)
    assert b[7] == tab.feature_names


def test_fit_and_predict_uses_distinct_fitted_base(tiny):
    cfg, train, val = tiny
    rate, seed=0.1,11
    models,names=_train_models_for_rate_seed(train,cfg,rate,seed)
    assert set(models)=={"wallpath_extra","logdistance_residual_extra"}
    assert len(names["logdistance_residual_extra"]) < len(names["wallpath_extra"])
    prep=_prepare_sample(val[0],cfg,rate,seed)
    pred=_predictions_for_prepared(
        prep,models,cfg["methods"],feature_names_by_method=names,crossfit_config=cfg
    )
    assert pred.keys() == models.keys()
    for v in pred.values():
        assert np.isfinite(v[val[0].valid_mask]).all()
    log_table=_logdistance_residual_table(prep,cfg)
    X_log=log_table.X[:,[log_table.feature_names.index(n) for n in names["logdistance_residual_extra"]]]
    expected=log_table.baseline_values+models["logdistance_residual_extra"].predict(X_log)
    np.testing.assert_allclose(pred["logdistance_residual_extra"][val[0].valid_mask], expected,atol=2e-5)


def test_training_does_not_change_wallpath_extra(tiny):
    cfg, train, val = tiny
    base_cfg=dict(cfg,methods=["wallpath_extra"])
    both_models,both_names=_train_models_for_rate_seed(train,cfg,0.1,11)
    original_models,original_names=_train_models_for_rate_seed(train,base_cfg,0.1,11)
    assert both_names["wallpath_extra"] == original_names["wallpath_extra"]
    prep=_prepare_sample(val[0],cfg,0.1,11)
    x=prep.feature_table.X
    np.testing.assert_array_equal(both_models["wallpath_extra"].predict(x),original_models["wallpath_extra"].predict(x))


def test_frozen_transfer_uses_distinct_logdistance_schema(tiny, tmp_path):
    import json
    import pandas as pd
    import yaml
    from wallpath_pi.data.synthetic import generate_synthetic_dataset
    from wallpath_pi.data.splits import make_scene_disjoint_split
    from scripts.analysis.evaluate_transfer import evaluate_transfer, model_filename

    cfg, train, _ = tiny
    rate, seed = 0.1, 11
    models, names = _train_models_for_rate_seed(train, cfg, rate, seed)
    source_dir = tmp_path / "frozen_source"
    model_dir = source_dir / "models"
    model_dir.mkdir(parents=True)
    for method, model in models.items():
        joblib.dump(
            {"model": model, "feature_names": names[method], "method": method,
             "sparse_rate": rate, "sparse_seed": seed},
            model_dir / model_filename(method, rate, seed),
        )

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
    raw["train"]["sparse_rates"] = [0.2]
    raw["train"]["sparse_seeds"] = [11]
    raw["dataset"]["cache_features"] = False
    raw["evaluation"]["export_npz"] = False
    target_cfg = tmp_path / "target.yaml"
    target_cfg.write_text(yaml.safe_dump(raw, sort_keys=False), encoding="utf-8")
    before = {p.name: p.stat().st_mtime_ns for p in model_dir.glob("*.joblib")}
    out = tmp_path / "eval"
    evaluate_transfer(
        source_run=source_dir, target_config=target_cfg, out_dir=out,
        methods=["logdistance_residual_extra", "wallpath_extra"],
        source_sparse_rate=rate, sparse_rates=[0.2], sparse_seeds=[11],
    )
    df = pd.read_csv(out / "final_evaluation_results.csv")
    assert set(df["method"]) == {"wallpath_extra", "logdistance_residual_extra"}
    assert (df["retrained"] == False).all()
    assert (df["source_sparse_rate"] == rate).all()
    assert (df["sparse_rate"] == 0.2).all()
    assert np.isfinite(df["non_anchor_rmse"]).all()
    after = {p.name: p.stat().st_mtime_ns for p in model_dir.glob("*.joblib")}
    assert before == after
    summary = json.loads((out / "run_summary.json").read_text(encoding="utf-8"))
    assert summary["extra"]["retrained"] is False


def test_refuses_multiwall_feature_in_saved_logdistance_model(tiny, tmp_path):
    import yaml
    from scripts.analysis.evaluate_transfer import evaluate_transfer, model_filename
    cfg, train, _ = tiny
    models, names = _train_models_for_rate_seed(train, cfg, 0.1, 11)
    run = tmp_path / "source"
    (run / "models").mkdir(parents=True)
    bad_names = list(names["logdistance_residual_extra"]) + ["multi_wall_pred_db"]
    joblib.dump({"model": models["logdistance_residual_extra"], "feature_names":bad_names,
                 "method":"logdistance_residual_extra","sparse_rate":0.1,"sparse_seed":11},
                run / "models" / model_filename("logdistance_residual_extra", 0.1, 11))
    raw = yaml.safe_load(Path("configs/config.yaml").read_text())
    raw["paths"]["data_root"] = str(tmp_path / "data")
    raw["dataset"]["cache_features"] = False
    target_cfg = tmp_path / "target.yaml"
    target_cfg.write_text(yaml.safe_dump(raw, sort_keys=False), encoding="utf-8")
    with pytest.raises(ValueError, match="multi-wall prediction features"):
        evaluate_transfer(source_run=run, target_config=target_cfg,
                          out_dir=tmp_path / "out",
                          methods=["logdistance_residual_extra"],
                          source_sparse_rate=0.1, sparse_rates=[0.1], sparse_seeds=[11])


def test_normal_training_entrypoint_archives_logdistance_model(tiny, tmp_path):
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
        "methods": ["log_distance", "logdistance_residual_extra"],
        "primary_method": "logdistance_residual_extra",
        "sparse_rates": [0.1],
        "sparse_seeds": [11],
        "cache_features": False,
        "evaluation": dict(cfg["evaluation"], export_npz=False, primary_sparse_rate=0.1, primary_sparse_seed=11),
        "experiment_name": "logdistance_synthetic_integrated",
    })
    run = run_experiment(cfg)
    artifact = run / "models" / "logdistance_residual_extra_rate_0p1_seed_11.joblib"
    assert artifact.exists()
    obj = joblib.load(artifact)
    assert obj["method"] == "logdistance_residual_extra"
    assert obj["sparse_seed"] == 11
    assert obj["sparse_rate"] == 0.1
    assert "multi_wall_pred_db" not in obj["feature_names"]
    scores = pd.read_csv(run / "final_evaluation_results.csv")
    assert "logdistance_residual_extra" in scores["method"].values
    assert np.isfinite(scores.loc[scores.method == "logdistance_residual_extra", "non_anchor_rmse"]).all()
