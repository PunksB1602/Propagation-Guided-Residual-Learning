from __future__ import annotations

import json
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

from wallpath_pi.data.dataset import WallPathManifest
from wallpath_pi.data.splits import make_scene_disjoint_split
from wallpath_pi.data.synthetic import generate_synthetic_dataset
from wallpath_pi.training.pipeline import _train_models_for_rate_seed
from wallpath_pi.utils.config import load_config

from scripts.analysis.evaluate_transfer import (
    discover_source_models,
    evaluate_transfer,
    model_filename,
    parse_model_filename,
    resolve_feature_names,
)

RATE = 0.05
SEED = 7
SMALL_PARAMS = {
    "random_forest": {"n_estimators": 6, "max_depth": 5, "min_samples_leaf": 1, "n_jobs": 1},
    "extra_trees": {"n_estimators": 6, "max_depth": 5, "min_samples_leaf": 1, "n_jobs": 1},
}


def test_parse_and_filename_roundtrip():
    assert parse_model_filename("direct_rf_all_features_rate_0p005_seed_11") == ("direct_rf_all_features", 0.005, 11)
    assert parse_model_filename("wallpath_extra_rate_0p01_seed_7") == ("wallpath_extra", 0.01, 7)
    assert parse_model_filename("no_separators_here") is None
    # Filename builder is the exact inverse used by the training pipeline.
    assert model_filename("direct_rf_sparse_anchor", 0.05, 7) == "direct_rf_sparse_anchor_rate_0p05_seed_7.joblib"
    method, rate, seed = parse_model_filename(Path(model_filename("wallpath_extra", 0.005, 11)).stem)
    assert (method, round(rate, 9), seed) == ("wallpath_extra", 0.005, 11)


def test_discover_source_models(tmp_path):
    md = tmp_path / "models"
    md.mkdir()
    joblib.dump({"model": None}, md / "direct_rf_geometry_rate_0p005_seed_11.joblib")
    joblib.dump({"model": None}, md / "wallpath_extra_rate_0p01_seed_11.joblib")
    (md / "unparseable.joblib").write_bytes(b"x")  # no _rate_/_seed_ -> ignored
    index = discover_source_models(md)
    assert ("direct_rf_geometry", 0.005, 11) in index
    assert ("wallpath_extra", 0.01, 11) in index
    assert len(index) == 2


def test_resolve_feature_names_prefers_saved_then_infers():
    full = [
        "x_norm", "y_norm", "distance_m", "fspl_db",
        "multi_wall_pred_db", "anchor_residual_idw", "anchor_dist_px_nn_1", "anchor_density",
    ]
    # Saved feature names always win.
    assert resolve_feature_names(["distance_m", "fspl_db"], "wallpath_extra", full) == ["distance_m", "fspl_db"]
    # Geometry control inference drops baseline-prediction and residual features.
    geo = resolve_feature_names(None, "direct_rf_geometry", full)
    assert "multi_wall_pred_db" not in geo
    assert "anchor_residual_idw" not in geo
    assert "distance_m" in geo
    # All-feature / residual learners default to the full table.
    assert resolve_feature_names(None, "wallpath_extra", full) == full


def _make_source_run(tmp_path: Path, methods) -> Path:
    cfg = load_config(Path("configs/config.yaml"))
    synth = dict(cfg["synthetic"])
    synth.update({"num_scenes": 4, "samples_per_scene": 1, "image_size": 24, "overwrite": True})
    data_root = tmp_path / "source_data"
    generate_synthetic_dataset(data_root, synth)
    make_scene_disjoint_split(
        input_csv=data_root / "manifest.csv",
        train_out=data_root / "train_split.csv",
        val_out=data_root / "val_split.csv",
        meta_out=data_root / "split_meta.json",
        group_column="scene_id",
        val_ratio=0.34,
        seed=7,
    )
    cfg["material_ids"] = [1, 2, 3]
    cfg["min_anchors"] = 4
    cfg["max_train_points_per_sample"] = 150
    cfg["model_params"] = SMALL_PARAMS
    cfg["methods"] = list(methods)
    train_samples = list(WallPathManifest(data_root / "train_split.csv", data_root).iter_samples())
    models, fnbm = _train_models_for_rate_seed(train_samples, cfg, RATE, SEED)

    source_run = tmp_path / "source_run"
    (source_run / "models").mkdir(parents=True)
    for method, model in models.items():
        joblib.dump(
            {"model": model, "feature_names": fnbm[method], "method": method, "sparse_rate": RATE, "sparse_seed": SEED},
            source_run / "models" / model_filename(method, RATE, SEED),
        )
    # Nested resolved-config snapshot so the transfer run can label train_source.
    (source_run / "resolved_config.yaml").write_text(
        yaml.safe_dump(cfg["_full_config"], sort_keys=False), encoding="utf-8"
    )
    return source_run


def _make_target_config(tmp_path: Path) -> Path:
    raw = yaml.safe_load(Path("configs/config.yaml").read_text(encoding="utf-8"))
    target_data = tmp_path / "target_data"
    synth = dict(raw["synthetic"])
    synth.update({"num_scenes": 3, "samples_per_scene": 1, "image_size": 24, "seed": 999, "overwrite": True})
    generate_synthetic_dataset(target_data, synth)
    make_scene_disjoint_split(
        input_csv=target_data / "manifest.csv",
        train_out=target_data / "train_split.csv",
        val_out=target_data / "val_split.csv",
        meta_out=target_data / "split_meta.json",
        group_column="scene_id",
        val_ratio=0.34,
        seed=3,
    )
    raw["paths"]["data_root"] = str(target_data)
    raw["paths"]["eval_csv"] = "val_split.csv"
    raw["experiment"]["experiment_name"] = "target_task_transfer"
    raw["dataset"]["cache_features"] = False
    raw["train"]["min_anchors"] = 4
    raw["train"]["max_train_points_per_sample"] = 150
    raw["train"]["sparse_rates"] = [RATE]
    raw["train"]["sparse_seeds"] = [SEED]
    cfg_path = tmp_path / "target_config.yaml"
    cfg_path.write_text(yaml.safe_dump(raw, sort_keys=False), encoding="utf-8")
    return cfg_path


def test_transfer_end_to_end(tmp_path):
    source_run = _make_source_run(tmp_path, ["direct_rf_geometry", "direct_rf_all_features", "wallpath_extra"])
    target_config = _make_target_config(tmp_path)
    out_dir = tmp_path / "out"

    evaluate_transfer(source_run=source_run, target_config=target_config, out_dir=out_dir)

    final = pd.read_csv(out_dir / "final_evaluation_results.csv")
    methods = set(final["method"])
    # Non-trained baselines recomputed on the target.
    assert {"log_distance", "multi_wall", "idw", "multi_wall_residual_idw"}.issubset(methods)
    # Frozen source models transferred.
    assert {"direct_rf_geometry", "direct_rf_all_features", "wallpath_extra"}.issubset(methods)
    # Clear transfer labelling.
    assert bool((final["retrained"] == False).all())
    assert (final["train_source"] == "wallpath_pi_synthetic").all()
    assert (final["target_dataset"] == "target_task_transfer").all()
    assert np.isfinite(final["rmse"]).all()

    assert (out_dir / "per_sample_metrics.csv").exists()
    summary = json.loads((out_dir / "run_summary.json").read_text(encoding="utf-8"))
    assert summary["extra"]["retrained"] is False
    assert summary["extra"]["transfer_evaluation"] is True
    assert summary["extra"]["train_source"] == "wallpath_pi_synthetic"
    assert summary["extra"]["target_dataset"] == "target_task_transfer"


def test_transfer_skips_missing_model_with_warning(tmp_path, capsys):
    source_run = _make_source_run(tmp_path, ["direct_rf_geometry", "wallpath_extra"])
    target_config = _make_target_config(tmp_path)
    out_dir = tmp_path / "out2"

    # Request a method that was never trained in the source run.
    evaluate_transfer(
        source_run=source_run,
        target_config=target_config,
        out_dir=out_dir,
        methods=["multi_wall", "direct_rf_sparse_anchor", "wallpath_extra"],
    )

    final = pd.read_csv(out_dir / "final_evaluation_results.csv")
    methods = set(final["method"])
    assert {"multi_wall", "wallpath_extra"}.issubset(methods)
    assert "direct_rf_sparse_anchor" not in methods  # skipped, not crashed
    err = capsys.readouterr().err
    assert "no source model for method=direct_rf_sparse_anchor" in err


def test_transfer_does_not_write_npz(tmp_path):
    source_run = _make_source_run(tmp_path, ["wallpath_extra"])
    target_config = _make_target_config(tmp_path)
    out_dir = tmp_path / "out3"
    evaluate_transfer(source_run=source_run, target_config=target_config, out_dir=out_dir)
    assert list(out_dir.glob("*.npz")) == []


def test_transfer_records_cli_overrides_in_config_snapshot(tmp_path):
    source_run = _make_source_run(tmp_path, ["wallpath_extra"])
    target_config = _make_target_config(tmp_path)
    out_dir = tmp_path / "out4"

    # Target config advertises a cell this run will not evaluate.
    raw = yaml.safe_load(target_config.read_text(encoding="utf-8"))
    raw["train"]["sparse_rates"] = [0.5]
    raw["train"]["sparse_seeds"] = [999]
    raw.setdefault("evaluation", {})["primary_sparse_rate"] = 0.5
    raw["evaluation"]["primary_sparse_seed"] = 999
    target_config.write_text(yaml.safe_dump(raw, sort_keys=False), encoding="utf-8")

    evaluate_transfer(
        source_run=source_run,
        target_config=target_config,
        out_dir=out_dir,
        sparse_rates=[RATE],
        sparse_seeds=[SEED],
    )

    final = pd.read_csv(out_dir / "final_evaluation_results.csv")
    assert np.allclose(final["sparse_rate"].unique(), [RATE])
    assert set(final["sparse_seed"].unique()) == {SEED}

    summary = json.loads((out_dir / "run_summary.json").read_text(encoding="utf-8"))
    cfg = summary["config"]
    assert cfg["sparse_rates"] == [RATE]
    assert cfg["sparse_seeds"] == [SEED]
    assert cfg["evaluation"]["primary_sparse_rate"] == RATE
    assert cfg["evaluation"]["primary_sparse_seed"] == SEED
    assert summary["extra"]["evaluated_sparse_rates"] == [RATE]
    assert summary["extra"]["evaluated_sparse_seeds"] == [SEED]

    resolved = yaml.safe_load((out_dir / "resolved_config.yaml").read_text(encoding="utf-8"))
    assert resolved["train"]["sparse_rates"] == [RATE]
    assert resolved["train"]["sparse_seeds"] == [SEED]
    assert resolved["evaluation"]["primary_sparse_rate"] == RATE

    # The decoy primary rate must not suppress the method-comparison plot.
    assert "plot_error" not in summary["artifacts"]
    assert (out_dir / "plots" / f"model_comparison_rate_{str(RATE).replace('.', 'p')}.png").exists()


def test_fixed_source_rate_sweep_uses_one_saved_model_and_correct_primary_cell(tmp_path):
    source_run = _make_source_run(tmp_path, ["wallpath_extra", "direct_rf_all_features"])
    target_config = _make_target_config(tmp_path)
    out_dir = tmp_path / "fixed_source_sweep"
    raw = yaml.safe_load(target_config.read_text(encoding="utf-8"))
    raw["train"]["primary_method"] = "wallpath_extra"
    target_config.write_text(yaml.safe_dump(raw, sort_keys=False), encoding="utf-8")
    # Neither target rate has a corresponding saved source estimator.
    target_rates = [0.01, 0.10]

    evaluate_transfer(
        source_run=source_run,
        target_config=target_config,
        out_dir=out_dir,
        methods=["wallpath_extra", "direct_rf_all_features"],
        sparse_rates=target_rates,
        sparse_seeds=[SEED],
        source_sparse_rate=RATE,
    )

    final = pd.read_csv(out_dir / "final_evaluation_results.csv")
    assert set(np.round(final["sparse_rate"], 3)) == set(target_rates)
    assert set(final["method"]) == {"wallpath_extra", "direct_rf_all_features"}
    assert np.allclose(final["source_sparse_rate"], RATE)
    assert (final["retrained"] == False).all()
    assert np.isfinite(final["non_anchor_rmse"]).all()

    summary = json.loads((out_dir / "run_summary.json").read_text(encoding="utf-8"))
    assert summary["extra"]["retrained"] is False
    assert summary["extra"]["source_model_sparse_rate"] == RATE
    assert set(summary["extra"]["source_model_rates_by_cell"].values()) == {RATE}
    assert summary["extra"]["evaluated_sparse_rates"] == target_rates
    assert summary["config"]["evaluation"]["source_model_sparse_rate"] == RATE
    # The primary metric is the configured/fallback primary *cell*, not the
    # best-scoring rate picked post-hoc from the sweep.
    primary_rate = summary["config"]["evaluation"]["primary_sparse_rate"]
    primary_seed = summary["config"]["evaluation"]["primary_sparse_seed"]
    expected = final.loc[
        (final["method"] == "wallpath_extra")
        & np.isclose(final["sparse_rate"], primary_rate)
        & (final["sparse_seed"] == primary_seed), "rmse",
    ].iloc[0]
    assert np.isclose(summary["metrics"]["primary_rmse"], expected)
    resolved = yaml.safe_load((out_dir / "resolved_config.yaml").read_text(encoding="utf-8"))
    assert resolved["evaluation"]["source_model_sparse_rate"] == RATE
    assert resolved["train"]["sparse_rates"] == target_rates


def test_fixed_source_rate_missing_required_method_fails_closed(tmp_path):
    source_run = _make_source_run(tmp_path, ["wallpath_extra"])
    target_config = _make_target_config(tmp_path)
    out_dir = tmp_path / "missing_fixed_model"

    with pytest.raises(FileNotFoundError, match="Required frozen source model.*direct_rf_all_features"):
        evaluate_transfer(
            source_run=source_run,
            target_config=target_config,
            out_dir=out_dir,
            methods=["wallpath_extra", "direct_rf_all_features"],
            sparse_rates=[0.10],
            sparse_seeds=[SEED],
            source_sparse_rate=RATE,
        )
    assert not (out_dir / "final_evaluation_results.csv").exists()


def test_fixed_source_rate_rejects_wrong_model_metadata(tmp_path):
    source_run = _make_source_run(tmp_path, ["wallpath_extra"])
    target_config = _make_target_config(tmp_path)
    model_path = source_run / "models" / model_filename("wallpath_extra", RATE, SEED)
    payload = joblib.load(model_path)
    payload["sparse_rate"] = 0.10
    joblib.dump(payload, model_path)

    with pytest.raises(ValueError, match="Source model metadata rate mismatch"):
        evaluate_transfer(
            source_run=source_run,
            target_config=target_config,
            out_dir=tmp_path / "wrong_metadata",
            methods=["wallpath_extra"],
            sparse_rates=[0.01],
            sparse_seeds=[SEED],
            source_sparse_rate=RATE,
        )


def test_fixed_source_rate_rejects_feature_mismatch(tmp_path):
    source_run = _make_source_run(tmp_path, ["wallpath_extra"])
    target_config = _make_target_config(tmp_path)
    model_path = source_run / "models" / model_filename("wallpath_extra", RATE, SEED)
    payload = joblib.load(model_path)
    payload["feature_names"] = list(payload["feature_names"]) + ["unavailable_feature"]
    joblib.dump(payload, model_path)

    with pytest.raises(ValueError, match="absent target feature"):
        evaluate_transfer(
            source_run=source_run,
            target_config=target_config,
            out_dir=tmp_path / "feature_mismatch",
            methods=["wallpath_extra"],
            sparse_rates=[0.10],
            sparse_seeds=[SEED],
            source_sparse_rate=RATE,
        )


def test_fit_anchor_additive_bias_reads_only_masked_anchors():
    from wallpath_pi.training.pipeline import fit_anchor_additive_bias

    raw = np.array([[10., 11.], [12., 13.]], dtype=np.float32)
    truth = np.array([[12., 999999.], [15., -999999.]], dtype=np.float32)
    anchors = np.array([[True, False], [True, False]])
    valid = np.ones((2, 2), dtype=bool)
    bias, count = fit_anchor_additive_bias(raw, truth, anchors, valid)
    assert bias == pytest.approx(2.5)
    assert count == 2
    changed = truth.copy()
    changed[~anchors] *= -100
    assert fit_anchor_additive_bias(raw, changed, anchors, valid) == (bias, count)
    with pytest.raises(ValueError, match="no finite valid anchors"):
        fit_anchor_additive_bias(raw, truth, np.zeros_like(anchors), valid)
    with pytest.raises(ValueError, match="identical shapes"):
        fit_anchor_additive_bias(raw, truth[:1], anchors, valid)


def test_bias_calibrated_prediction_never_overwrites_anchor_and_reuses_raw():
    from types import SimpleNamespace
    from wallpath_pi.training.pipeline import _predictions_for_prepared

    class FrozenModel:
        def __init__(self):
            self.calls = 0
        def predict(self, X):
            self.calls += 1
            return X[:, 0]

    valid = np.ones((2, 2), dtype=bool)
    anchors = np.array([[True, False], [False, True]])
    raw = np.array([[10., 20.], [30., 40.]], dtype=np.float32)
    observations = np.array([[14., 1000.], [-1000., 46.]], dtype=np.float32)
    feat = SimpleNamespace(X=raw.reshape(-1, 1), valid_mask=valid, feature_names=["test_feature"])
    zeros = np.zeros((2, 2), dtype=np.float32)
    prep = SimpleNamespace(
        sample=SimpleNamespace(path_loss=observations, valid_mask=valid),
        feature_table=feat, sparse_mask=anchors,
        fspl_pred=zeros, log_distance_pred=zeros, multi_wall_pred=zeros,
        idw_pred=zeros, multi_wall_residual_idw_pred=zeros,
    )
    m = FrozenModel()
    offsets = {}
    preds = _predictions_for_prepared(
        prep, {"direct_rf_all_features": m},
        ["direct_rf_all_features_bias_calibrated", "direct_rf_all_features"],
        calibration_offsets=offsets,
    )
    assert m.calls == 1
    assert np.array_equal(preds["direct_rf_all_features"], raw)
    assert np.array_equal(preds["direct_rf_all_features_bias_calibrated"], raw + 5.)
    assert offsets["direct_rf_all_features_bias_calibrated"] == (5., 2)
    # Neither calibrated anchor pixel equals its own observation, hence no
    # anchor overwrite is being applied to the learned-model predictions.
    assert preds["direct_rf_all_features_bias_calibrated"][0, 0] != observations[0, 0]
    assert preds["direct_rf_all_features_bias_calibrated"][1, 1] != observations[1, 1]
    assert "direct_rf_all_features_bias_calibrated" not in vars(m)


@pytest.mark.parametrize("base,calibrated", [
    ("direct_rf_all_features", "direct_rf_all_features_bias_calibrated"),
    ("direct_extra_all_features", "direct_extra_all_features_bias_calibrated"),
])
def test_bias_calibration_transfer_alias_uses_frozen_source_and_exports_offsets(tmp_path, base, calibrated):
    source_run = _make_source_run(tmp_path, [base])
    target_cfg = _make_target_config(tmp_path)
    out = tmp_path / "calibration_out"
    source_path = source_run / "models" / model_filename(base, RATE, SEED)
    before = source_path.stat().st_mtime_ns

    # Request both versions; no source joblib with the calibrated name exists.
    assert not (source_run / "models" / model_filename(calibrated, RATE, SEED)).exists()
    evaluate_transfer(
        source_run, target_cfg, out,
        methods=[base, calibrated],
        sparse_rates=[RATE / 2], sparse_seeds=[SEED],
        source_sparse_rate=RATE,
    )
    assert source_path.stat().st_mtime_ns == before
    sample = pd.read_csv(out / "per_sample_metrics.csv")
    assert set(sample.method) == {base, calibrated}
    assert set(sample.source_model_method) == {base}
    assert np.allclose(sample.source_sparse_rate, RATE)
    assert np.allclose(sample.sparse_rate, RATE / 2)
    calibrated_rows = sample.loc[sample.method == calibrated]
    assert calibrated_rows["calibration_bias_db"].notna().all()
    assert np.isfinite(calibrated_rows["calibration_bias_db"]).all()
    assert (calibrated_rows["calibration_anchor_count"] == calibrated_rows["anchor_count"]).all()
    assert sample.loc[sample.method == base, "calibration_bias_db"].isna().all()
    assert np.isfinite(sample.rmse).all()
    assert np.isfinite(sample.non_anchor_rmse).all()
    summary = json.loads((out / "run_summary.json").read_text(encoding="utf-8"))
    assert summary["extra"]["retrained"] is False
    assert summary["extra"]["bias_calibration"]["anchor_features_cross_fitted"] is False
    assert summary["extra"]["bias_calibration"]["calibrated_methods_to_source_models"][calibrated] == base


def test_missing_frozen_base_for_calibrated_alias_fails_closed(tmp_path):
    source_run = _make_source_run(tmp_path, ["wallpath_extra"])
    target_cfg = _make_target_config(tmp_path)
    with pytest.raises(FileNotFoundError, match="direct_rf_all_features_bias_calibrated"):
        evaluate_transfer(
            source_run, target_cfg, tmp_path / "bad",
            methods=["direct_rf_all_features_bias_calibrated"],
            sparse_rates=[RATE], sparse_seeds=[SEED],
            source_sparse_rate=RATE,
        )


@pytest.mark.parametrize("base,crossfit", [
    ("direct_rf_all_features", "direct_rf_all_features_bias_crossfit"),
    ("direct_extra_all_features", "direct_extra_all_features_bias_crossfit"),
])
def test_crossfit_transfer_uses_source_model_and_all_heldout_anchors(tmp_path, base, crossfit):
    source_run = _make_source_run(tmp_path, [base])
    target_cfg = _make_target_config(tmp_path)
    out = tmp_path / "crossfit_out"
    assert not (source_run / "models" / model_filename(crossfit, RATE, SEED)).exists()
    source_file = source_run / "models" / model_filename(base, RATE, SEED)
    before = source_file.stat().st_mtime_ns
    evaluate_transfer(
        source_run, target_cfg, out,
        methods=[base, crossfit], sparse_rates=[RATE / 2],
        sparse_seeds=[SEED], source_sparse_rate=RATE,
        bias_crossfit_folds=3,
    )
    df = pd.read_csv(out / "per_sample_metrics.csv")
    cross = df[df["method"] == crossfit]
    assert len(cross) > 0
    assert cross["source_model_method"].eq(base).all()
    assert cross["calibration_anchor_count"].eq(cross["anchor_count"]).all()
    assert np.isfinite(cross["calibration_bias_db"]).all()
    assert np.isfinite(cross["non_anchor_rmse"]).all()
    assert df["retrained"].eq(False).all()
    assert source_file.stat().st_mtime_ns == before
    summary = json.loads((out / "run_summary.json").read_text())
    assert summary["extra"]["bias_calibration"]["crossfit_folds"] == 3
    assert summary["extra"]["retrained"] is False


def test_crossfit_fails_closed_for_invalid_folds_and_missing_source(tmp_path):
    source = _make_source_run(tmp_path, ["direct_rf_all_features"])
    target = _make_target_config(tmp_path)
    with pytest.raises(ValueError, match="bias-crossfit-folds"):
        evaluate_transfer(source, target, tmp_path / "bad", methods=["direct_rf_all_features_bias_crossfit"],
                          sparse_rates=[RATE / 2], sparse_seeds=[SEED], source_sparse_rate=RATE,
                          bias_crossfit_folds=1)
    with pytest.raises(FileNotFoundError, match="Required frozen source model"):
        evaluate_transfer(source, target, tmp_path / "missing",
                          methods=["direct_extra_all_features_bias_crossfit"],
                          sparse_rates=[RATE / 2], sparse_seeds=[SEED], source_sparse_rate=RATE)


def test_crossfit_target_observations_hidden_from_heldout_features(tmp_path, monkeypatch):
    from wallpath_pi.training import pipeline as pl
    from wallpath_pi.data.dataset import WallPathManifest
    source = _make_source_run(tmp_path, ["direct_rf_all_features"])
    target = _make_target_config(tmp_path)
    cfg = load_config(target)
    ds_root = Path(cfg["data_root"])
    sample = next(WallPathManifest(ds_root / "val_split.csv", ds_root).iter_samples())
    prep = pl._prepare_sample(sample, cfg, RATE, SEED)
    payload = joblib.load(source / "models" / model_filename("direct_rf_all_features", RATE, SEED))
    seen = []
    original = pl._prepare_sample
    def guard(censored_sample, config, rate, seed, query_indices=None):
        new = original(censored_sample, config, rate, seed, query_indices=query_indices)
        if query_indices is not None:
            heldout = censored_sample.valid_mask.ravel().nonzero()[0][query_indices]
            assert np.isnan(censored_sample.path_loss.ravel()[heldout]).all()
            assert np.isnan(new.feature_table.y).all()
            nonanchors = ~(new.sparse_mask)
            assert np.isnan(censored_sample.path_loss[nonanchors]).all()
            seen.append(True)
        return new
    monkeypatch.setattr(pl, "_prepare_sample", guard)
    bias, count = pl.fit_crossfit_anchor_bias(
        prep, payload["model"], cfg, RATE, SEED, payload["feature_names"], n_folds=3,
    )
    assert len(seen) == 3
    assert count == int(prep.sparse_mask.sum())
    assert np.isfinite(bias)
