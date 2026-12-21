from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from sklearn.ensemble import ExtraTreesRegressor

from wallpath_pi.data.dataset import WallPathManifest
from wallpath_pi.data.splits import make_scene_disjoint_split
from wallpath_pi.data.synthetic import generate_synthetic_dataset
from wallpath_pi.training.pipeline import (
    FEATURE_GROUP_NAMES,
    _predictions_for_prepared,
    _prepare_sample,
    _train_models_for_rate_seed,
    feature_group_columns,
    feature_group_of,
    is_ablation_method,
)
from wallpath_pi.utils.config import load_config

# A representative full feature table, mirroring build_feature_table output.
CANONICAL_FEATURES = [
    "x_norm", "y_norm",
    "distance_m", "log10_distance_m", "fspl_db", "los", "wall_count", "wall_fraction",
    "mat_1_count", "mat_2_count", "mat_3_count", "transmittance_sum", "reflectance_sum",
    "fspl_pred_db", "log_distance_pred_db", "multi_wall_pred_db", "multi_wall_residual_idw_pred_db",
    "anchor_residual_idw",
    "anchor_residual_nn_1", "anchor_residual_nn_2", "anchor_residual_nn_3", "anchor_residual_nn_4",
    "anchor_dist_px_nn_1", "anchor_dist_px_nn_2", "anchor_dist_px_nn_3", "anchor_dist_px_nn_4",
    "anchor_density",
]

EXPECTED_GROUP = {
    "x_norm": "coordinates", "y_norm": "coordinates",
    "distance_m": "distance", "log10_distance_m": "distance", "fspl_db": "distance",
    "los": "los",
    "wall_count": "wall_count", "wall_fraction": "wall_count",
    "mat_1_count": "material", "mat_2_count": "material", "mat_3_count": "material",
    "transmittance_sum": "material", "reflectance_sum": "material",
    "fspl_pred_db": "baseline_prediction", "log_distance_pred_db": "baseline_prediction",
    "multi_wall_pred_db": "baseline_prediction", "multi_wall_residual_idw_pred_db": "baseline_prediction",
    "anchor_residual_idw": "sparse_residual",
    "anchor_residual_nn_1": "sparse_residual", "anchor_residual_nn_4": "sparse_residual",
    "anchor_dist_px_nn_1": "sparse_anchor", "anchor_dist_px_nn_4": "sparse_anchor",
    "anchor_density": "sparse_anchor",
}


def test_feature_group_of_maps_every_canonical_feature():
    for name, group in EXPECTED_GROUP.items():
        assert feature_group_of(name) == group, name
    # No canonical feature falls through to "other".
    assert all(feature_group_of(n) != "other" for n in CANONICAL_FEATURES)


def test_union_of_all_groups_is_full_table_in_order():
    selected = feature_group_columns(CANONICAL_FEATURES, FEATURE_GROUP_NAMES)
    assert selected == CANONICAL_FEATURES  # order preserved, nothing dropped


def test_feature_group_columns_is_cumulative_and_ordered():
    distance = feature_group_columns(CANONICAL_FEATURES, ["distance"])
    assert distance == ["distance_m", "log10_distance_m", "fspl_db"]
    dist_coord = feature_group_columns(CANONICAL_FEATURES, ["distance", "coordinates"])
    assert set(distance).issubset(set(dist_coord))
    assert dist_coord == ["x_norm", "y_norm", "distance_m", "log10_distance_m", "fspl_db"]
    # baseline_prediction is the increment from sparse_residual to the full table.
    no_pred = feature_group_columns(CANONICAL_FEATURES, [g for g in FEATURE_GROUP_NAMES if g != "baseline_prediction"])
    assert all(not n.endswith("_pred_db") for n in no_pred)


def test_is_ablation_method_prefix():
    assert is_ablation_method("ablation_distance")
    assert not is_ablation_method("wallpath_extra")
    assert not is_ablation_method("direct_rf_all_features")


def test_config_exposes_feature_groups_by_method():
    cfg = load_config(Path("configs/config_icassp2025_task1_feature_ablation.yaml"))
    fgbm = cfg.get("feature_groups_by_method")
    assert isinstance(fgbm, dict)
    assert fgbm["ablation_distance"] == ["distance"]
    assert "ablation_sparse_residual" in fgbm
    assert any(is_ablation_method(m) for m in cfg["methods"])


def test_ablation_methods_are_accepted_by_verify():
    repo_root = Path(__file__).resolve().parents[1]
    if str(repo_root) not in sys.path:
        sys.path.insert(0, str(repo_root))
    from scripts.verify_repo_ready import KNOWN_METHODS

    methods = ["multi_wall", "wallpath_extra", "ablation_distance", "ablation_material"]
    unknown = [m for m in methods if m not in KNOWN_METHODS and not is_ablation_method(m)]
    assert unknown == []


def _tiny_dataset(tmp_path: Path, methods, feature_groups_by_method=None):
    cfg = load_config(Path("configs/config.yaml"))
    synth_cfg = dict(cfg["synthetic"])
    synth_cfg.update({"num_scenes": 3, "samples_per_scene": 1, "image_size": 24, "overwrite": True})
    data_root = tmp_path / "data"
    generate_synthetic_dataset(data_root, synth_cfg)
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
    cfg["max_train_points_per_sample"] = 200
    cfg["methods"] = list(methods)
    if feature_groups_by_method is not None:
        cfg["feature_groups_by_method"] = feature_groups_by_method
    train_manifest = WallPathManifest(data_root / "train_split.csv", data_root)
    train_samples = list(train_manifest.iter_samples())
    return cfg, train_samples


def test_ablation_variant_trains_restricted_extra_trees(tmp_path):
    fgbm = {
        "ablation_distance": ["distance"],
        "ablation_material": ["distance", "coordinates", "los", "wall_count", "material"],
    }
    methods = ["wallpath_extra", "ablation_distance", "ablation_material"]
    cfg, train_samples = _tiny_dataset(tmp_path, methods, feature_groups_by_method=fgbm)
    models, fnbm = _train_models_for_rate_seed(train_samples, cfg, 0.05, 7)

    for name in ("ablation_distance", "ablation_material"):
        assert isinstance(models[name], ExtraTreesRegressor)
        assert models[name].n_features_in_ == len(fnbm[name])
        # Restricted to exactly the configured groups (subset of the full table).
        assert set(fnbm[name]).issubset(set(fnbm["wallpath_extra"]))
        for feat in fnbm[name]:
            assert feature_group_of(feat) in fgbm[name]

    assert fnbm["ablation_distance"] == ["distance_m", "log10_distance_m", "fspl_db"]
    assert len(fnbm["ablation_distance"]) < len(fnbm["ablation_material"]) < len(fnbm["wallpath_extra"])

    # Ablation variants are residual learners: full-map predictions are finite.
    sample = train_samples[0]
    prep = _prepare_sample(sample, cfg, sparse_rate=0.05, sparse_seed=7)
    preds = _predictions_for_prepared(prep, models, methods, feature_names_by_method=fnbm)
    for name in ("ablation_distance", "ablation_material"):
        arr = preds[name]
        assert arr.shape == sample.path_loss.shape
        assert np.isfinite(arr[prep.feature_table.valid_mask]).all()


def test_ablation_does_not_change_existing_method_outputs(tmp_path):
    existing = ["multi_wall", "wallpath_extra"]

    cfg_base, train_base = _tiny_dataset(tmp_path / "base", existing)
    models_base, fnbm_base = _train_models_for_rate_seed(train_base, cfg_base, 0.05, 7)

    cfg_abl, train_abl = _tiny_dataset(
        tmp_path / "abl", existing + ["ablation_distance"],
        feature_groups_by_method={"ablation_distance": ["distance"]},
    )
    models_abl, fnbm_abl = _train_models_for_rate_seed(train_abl, cfg_abl, 0.05, 7)

    prep_base = _prepare_sample(train_base[0], cfg_base, sparse_rate=0.05, sparse_seed=7)
    prep_abl = _prepare_sample(train_abl[0], cfg_abl, sparse_rate=0.05, sparse_seed=7)
    preds_base = _predictions_for_prepared(prep_base, models_base, existing, feature_names_by_method=fnbm_base)
    preds_abl = _predictions_for_prepared(prep_abl, models_abl, existing, feature_names_by_method=fnbm_abl)

    for method in existing:
        np.testing.assert_array_equal(preds_base[method], preds_abl[method])


def test_mw_reduced_columns_are_exactly_25_and_keep_residual_channels():
    from wallpath_pi.training.pipeline import mw_reduced_feature_names

    selected = mw_reduced_feature_names(CANONICAL_FEATURES)
    assert len(selected) == 25
    assert selected == [
        f for f in CANONICAL_FEATURES
        if f not in {"multi_wall_pred_db", "multi_wall_residual_idw_pred_db"}
    ]
    assert "anchor_residual_idw" in selected
    assert "log_distance_pred_db" in selected
    assert "wall_count" in selected


def test_mw_reduced_variant_matches_original_training_setup(tmp_path):
    from wallpath_pi.training.pipeline import mw_reduced_feature_names

    methods = ["wallpath_extra", "wallpath_extra_no_mw_channels"]
    cfg, train_samples = _tiny_dataset(tmp_path, methods)
    models, names = _train_models_for_rate_seed(train_samples, cfg, 0.05, 7)
    full, reduced = names["wallpath_extra"], names["wallpath_extra_no_mw_channels"]
    assert reduced == mw_reduced_feature_names(full)
    assert models["wallpath_extra"].random_state == models["wallpath_extra_no_mw_channels"].random_state
    assert models["wallpath_extra_no_mw_channels"].n_features_in_ == len(reduced)
    prep = _prepare_sample(train_samples[0], cfg, sparse_rate=0.05, sparse_seed=7)
    preds = _predictions_for_prepared(prep, models, methods, feature_names_by_method=names)
    assert np.isfinite(preds["wallpath_extra_no_mw_channels"][prep.feature_table.valid_mask]).all()
    assert preds["wallpath_extra_no_mw_channels"].shape == preds["wallpath_extra"].shape
