"""Controlled 2x2: base prediction x residual context."""
import numpy as np
from test_feature_ablation import CANONICAL_FEATURES, _tiny_dataset
from wallpath_pi.training.pipeline import (
    FACTORIAL_RESIDUAL_METHODS,
    _prepare_sample,
    _predictions_for_prepared,
    _select_feature_columns,
    _train_models_for_rate_seed,
    factorial_feature_names,
    factorial_uses_residual_idw_base,
)


def test_exact_factorial_feature_drop():
    full = CANONICAL_FEATURES
    expected_drop = {
        "anchor_residual_idw", "multi_wall_residual_idw_pred_db",
        *(f"anchor_residual_nn_{i}" for i in range(1, 5)),
    }
    for method in FACTORIAL_RESIDUAL_METHODS:
        names = factorial_feature_names(method, full)
        assert names == [n for n in full if n not in expected_drop] if method.endswith("no_residual_context") else names == full
        assert len(names) == (21 if method.endswith("no_residual_context") else 27)
    assert factorial_uses_residual_idw_base("ablation_mwidw_full")
    assert factorial_uses_residual_idw_base("ablation_mwidw_no_residual_context")
    assert not factorial_uses_residual_idw_base("ablation_mw_no_residual_context")


def test_factorial_training_and_prediction_bases(tmp_path):
    methods = ["wallpath_extra", *FACTORIAL_RESIDUAL_METHODS]
    cfg, samples = _tiny_dataset(tmp_path, methods)
    cfg["model_params"]["extra_trees"].update({"n_estimators": 7, "n_jobs": 1})
    models, names = _train_models_for_rate_seed(samples, cfg, 0.05, 7)
    prep = _prepare_sample(samples[0], cfg, 0.05, 7)
    valid = prep.feature_table.valid_mask
    assert all(models[m].random_state == models["wallpath_extra"].random_state for m in methods)
    assert names["ablation_mwidw_full"] == names["wallpath_extra"]
    preds = _predictions_for_prepared(
        prep, models, methods, feature_names_by_method=names,
        crossfit_config=cfg,
    )
    full_names = list(prep.feature_table.feature_names)
    for method in methods:
        x = _select_feature_columns(prep.feature_table.X, full_names, names[method])
        residual = models[method].predict(x).astype(np.float32)
        base = (prep.multi_wall_residual_idw_pred[valid]
                if method.startswith("ablation_mwidw_")
                else prep.feature_table.baseline_values)
        assert np.allclose(preds[method][valid], base + residual, rtol=0, atol=1e-5)
        assert np.isfinite(preds[method][valid]).all()
