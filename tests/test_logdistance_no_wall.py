"""Feature-only no-explicit-wall ablation of the log-distance residual control."""
from pathlib import Path

import numpy as np
import pytest
import yaml

from test_logdistance_residual import tiny
from wallpath_pi.training.pipeline import (
    _logdistance_residual_table,
    _prepare_sample,
    _predictions_for_prepared,
    _train_models_for_rate_seed,
    feature_group_of,
    logdistance_no_wall_feature_names,
)


_REMOVED = {
    "los", "wall_count", "wall_fraction", "mat_1_count", "mat_2_count",
    "mat_3_count", "transmittance_sum", "reflectance_sum",
}


def test_no_wall_feature_selection_exact(tiny):
    cfg, train, _ = tiny
    prep = _prepare_sample(train[0], cfg, 0.1, 11)
    table = _logdistance_residual_table(prep, cfg)
    names = list(table.feature_names)
    selected = logdistance_no_wall_feature_names(names)
    assert len(names) == 25
    assert len(selected) == 17
    assert set(names) - set(selected) == _REMOVED
    assert selected == [name for name in names if name not in _REMOVED]
    assert all(feature_group_of(n) not in {"los", "wall_count", "material"} for n in selected)
    assert "anchor_residual_idw" in selected
    assert "anchor_residual_nn_1" in selected
    assert "log_distance_pred_db" in selected
    assert "multi_wall_pred_db" not in selected


def test_no_wall_log_training_and_predictions_match_protocol(tiny):
    cfg, train, val = tiny
    cfg["methods"] = ["logdistance_residual_extra", "logdistance_residual_extra_no_wall"]
    models, names = _train_models_for_rate_seed(train, cfg, 0.1, 11)
    full = names["logdistance_residual_extra"]
    reduced = names["logdistance_residual_extra_no_wall"]
    assert reduced == logdistance_no_wall_feature_names(full)
    a, b = models.values()
    assert a.random_state == b.random_state
    assert a.n_estimators == b.n_estimators
    assert a.max_depth == b.max_depth
    assert a.n_features_in_ == 25
    assert b.n_features_in_ == 17
    prep = _prepare_sample(val[0], cfg, 0.1, 11)
    preds = _predictions_for_prepared(
        prep, models, cfg["methods"], feature_names_by_method=names,
        crossfit_config=cfg,
    )
    valid = prep.feature_table.valid_mask
    assert all(np.isfinite(preds[m][valid]).all() for m in cfg["methods"])
    assert preds[cfg["methods"][0]].shape == preds[cfg["methods"][1]].shape


def test_no_wall_config_changes_only_three_fields():
    original = yaml.safe_load(Path("configs/config_phycom_logdistance_residual_seed11_r001.yaml").read_text())
    new = yaml.safe_load(Path("configs/config_phycom_logdistance_no_wall_seed11_r001.yaml").read_text())
    assert new["train"]["methods"] == ["log_distance", "logdistance_residual_extra_no_wall"]
    assert new["train"]["primary_method"] == "logdistance_residual_extra_no_wall"
    assert new["train"]["sparse_seeds"] == [11]
    new["experiment"]["experiment_name"] = original["experiment"]["experiment_name"]
    new["train"]["methods"] = original["train"]["methods"]
    new["train"]["primary_method"] = original["train"]["primary_method"]
    assert new == original


@pytest.mark.parametrize("seed", [22, 33])
def test_no_wall_seed_configs_mirror_seed11_relation(seed):
    original = yaml.safe_load(Path(f"configs/config_phycom_logdistance_residual_seed{seed}_r001.yaml").read_text())
    new = yaml.safe_load(Path(f"configs/config_phycom_logdistance_no_wall_seed{seed}_r001.yaml").read_text())
    seed11 = yaml.safe_load(Path("configs/config_phycom_logdistance_no_wall_seed11_r001.yaml").read_text())
    assert new["experiment"]["experiment_name"] == f"phycom_logdistance_no_wall_seed{seed}_r001"
    assert new["train"]["methods"] == ["log_distance", "logdistance_residual_extra_no_wall"]
    assert new["train"]["primary_method"] == "logdistance_residual_extra_no_wall"
    assert new["train"]["sparse_seeds"] == [seed]
    assert new["evaluation"]["primary_sparse_seed"] == seed
    # Apart from the seed fields, identical to the archived seed-11 no-wall run.
    same_seed11 = yaml.safe_load(yaml.safe_dump(new))
    same_seed11["experiment"]["experiment_name"] = seed11["experiment"]["experiment_name"]
    same_seed11["train"]["sparse_seeds"] = seed11["train"]["sparse_seeds"]
    same_seed11["evaluation"]["primary_sparse_seed"] = seed11["evaluation"]["primary_sparse_seed"]
    assert same_seed11 == seed11
    new["experiment"]["experiment_name"] = original["experiment"]["experiment_name"]
    new["train"]["methods"] = original["train"]["methods"]
    new["train"]["primary_method"] = original["train"]["primary_method"]
    assert new == original
