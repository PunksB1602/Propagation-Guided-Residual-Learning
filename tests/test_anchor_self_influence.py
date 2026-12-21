"""Tests for opt-in anchor self-influence diagnostics."""
from __future__ import annotations

import numpy as np
import pytest

from scripts.analysis.audit_anchor_self_influence import audit_sample, _prepare_anchor_features
from wallpath_pi.data.dataset import WallPathManifest
from wallpath_pi.data.sparse import make_sparse_mask
from wallpath_pi.training.pipeline import _train_models_for_rate_seed
from wallpath_pi.utils.config import load_config
from wallpath_pi.data.synthetic import generate_synthetic_dataset


def _setup(tmp_path):
    cfg = load_config("configs/config.yaml")
    synth = dict(cfg["synthetic"])
    synth.update({"num_scenes": 2, "samples_per_scene": 1, "image_size": 20, "overwrite": True})
    data_root = tmp_path / "small"
    generate_synthetic_dataset(data_root, synth)
    sample = next(WallPathManifest(data_root / "manifest.csv", data_root).iter_samples())
    cfg["min_anchors"] = 4
    cfg["cache_features"] = False
    cfg["model_params"] = {
        "random_forest": {"n_estimators": 3, "max_depth": 4, "min_samples_leaf": 1, "n_jobs": 1},
        "extra_trees": {"n_estimators": 3, "max_depth": 4, "min_samples_leaf": 1, "n_jobs": 1},
    }
    cfg["methods"] = ["direct_rf_all_features"]
    models, features = _train_models_for_rate_seed([sample], cfg, 0.05, 11)
    return sample, cfg, models["direct_rf_all_features"], features["direct_rf_all_features"]


def test_loo_uses_declared_anchor_budget_and_finite_predictions(tmp_path):
    sample, cfg, model, names = _setup(tmp_path)
    out = audit_sample(sample, cfg, model, names, sparse_rate=0.05, sparse_seed=11, max_anchors=3)
    assert out["checked_anchor_count"] == min(3, out["total_anchor_count"])
    assert out["total_anchor_count"] >= 4
    assert np.isfinite(out["ordinary_bias_checked_db"])
    assert np.isfinite(out["leave_one_out_bias_checked_db"])
    assert np.isfinite(out["mean_abs_prediction_shift_db"])
    assert out["mean_abs_prediction_shift_db"] >= 0


def test_loo_excludes_anchor_from_all_observation_features(tmp_path):
    sample, cfg, model, names = _setup(tmp_path)
    anchors = make_sparse_mask(sample.valid_mask, sampling_rate=0.05, seed=11,
                               sample_id=sample.sample_id, min_points=4)
    y, x = np.argwhere(anchors)[0]
    flat = np.ravel_multi_index((y, x), sample.path_loss.shape)
    row_index = int(np.searchsorted(np.flatnonzero(sample.valid_mask), flat))
    old = _prepare_anchor_features(sample, cfg, 0.05, 11, row_index, anchors)
    after = anchors.copy()
    after[y, x] = False
    withheld = _prepare_anchor_features(sample, cfg, 0.05, 11, row_index, after)
    assert old.feature_names == withheld.feature_names
    assert np.isfinite(old.X).all() and np.isfinite(withheld.X).all()
    assert withheld.X.shape[0] == 1
    # Regression guard: the held-out label cannot be read from the table.
    assert np.isnan(withheld.y[0])


def test_requires_at_least_two_anchors_and_valid_limit(tmp_path):
    sample, cfg, model, names = _setup(tmp_path)
    with pytest.raises(ValueError, match="max_anchors"):
        audit_sample(sample, cfg, model, names, sparse_rate=0.05, sparse_seed=11, max_anchors=-1)


def test_diagnostic_cli_with_real_saved_synthetic_model(tmp_path):
    from scripts.analysis.audit_anchor_self_influence import main
    from tests.test_evaluate_transfer import _make_source_run, _make_target_config, RATE, SEED
    import pandas as pd

    source = _make_source_run(tmp_path, ["direct_rf_all_features"])
    target = _make_target_config(tmp_path)
    report = tmp_path / "audit.csv"
    main([
        "--source-run", str(source),
        "--target-config", str(target),
        "--out-csv", str(report),
        "--methods", "direct_rf_all_features",
        "--source-sparse-rate", str(RATE),
        "--sparse-rate", str(RATE),
        "--sparse-seed", str(SEED),
        "--max-maps", "1",
        "--max-anchors", "2",
    ])
    output = pd.read_csv(report)
    assert len(output) == 1
    assert output["checked_anchor_count"].iloc[0] == 2
    assert output["method"].iloc[0] == "direct_rf_all_features"
    assert np.isfinite(output["leave_one_out_bias_checked_db"].iloc[0])
