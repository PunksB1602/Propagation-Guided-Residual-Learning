from __future__ import annotations

from pathlib import Path

import numpy as np

from wallpath_pi.data.dataset import WallPathManifest
from wallpath_pi.data.splits import make_scene_disjoint_split
from wallpath_pi.data.synthetic import generate_synthetic_dataset
from wallpath_pi.training.pipeline import (
    _resolve_prepare_backend,
    _resolve_prepare_n_jobs,
    _train_models_for_rate_seed,
)
from wallpath_pi.utils.config import load_config


def _tiny_dataset(tmp_path: Path, prepare_n_jobs=None, backend=None):
    cfg = load_config(Path("configs/config.yaml"))
    synth_cfg = dict(cfg["synthetic"])
    synth_cfg.update({"num_scenes": 4, "samples_per_scene": 1, "image_size": 24, "overwrite": True})
    data_root = tmp_path / "data"
    generate_synthetic_dataset(data_root, synth_cfg)
    make_scene_disjoint_split(
        input_csv=data_root / "manifest.csv",
        train_out=data_root / "train_split.csv",
        val_out=data_root / "val_split.csv",
        meta_out=data_root / "split_meta.json",
        group_column="scene_id",
        val_ratio=0.25,
        seed=7,
    )
    cfg["material_ids"] = [1, 2, 3]
    cfg["min_anchors"] = 4
    cfg["max_train_points_per_sample"] = 150
    cfg["methods"] = ["direct_rf_geometry", "direct_rf_all_features", "wallpath_rf", "wallpath_extra"]
    if prepare_n_jobs is not None:
        cfg["prepare_n_jobs"] = prepare_n_jobs
    if backend is not None:
        cfg["prepare_backend"] = backend
    train_manifest = WallPathManifest(data_root / "train_split.csv", data_root)
    train_samples = list(train_manifest.iter_samples())
    return cfg, train_samples


def test_resolve_prepare_n_jobs_defaults_to_serial():
    assert _resolve_prepare_n_jobs({}) == 1
    assert _resolve_prepare_n_jobs({"prepare_n_jobs": None}) == 1
    assert _resolve_prepare_n_jobs({"prepare_n_jobs": 4}) == 4
    # system fallback and clamping.
    assert _resolve_prepare_n_jobs({"system": {"prepare_n_jobs": 3}}) == 3
    assert _resolve_prepare_n_jobs({"prepare_n_jobs": 0}) == 1
    assert _resolve_prepare_n_jobs({"prepare_n_jobs": "bad"}) == 1


def test_resolve_prepare_backend_default_and_override():
    assert _resolve_prepare_backend({}) == "loky"
    assert _resolve_prepare_backend({"prepare_backend": "threading"}) == "threading"
    assert _resolve_prepare_backend({"system": {"prepare_backend": "threading"}}) == "threading"


def _train_features(cfg, samples):
    """Return the stacked feature matrices a training call produces, via the
    fitted models' inputs. We re-run preparation directly for an exact check."""
    from wallpath_pi.training.pipeline import _prepare_train_sample_rows

    n_jobs = _resolve_prepare_n_jobs(cfg)
    max_points = int(cfg["max_train_points_per_sample"])
    if n_jobs == 1:
        chunks = [_prepare_train_sample_rows(s, cfg, 0.05, 11, max_points) for s in samples]
    else:
        import joblib

        backend = _resolve_prepare_backend(cfg)
        chunks = joblib.Parallel(n_jobs=n_jobs, backend=backend)(
            joblib.delayed(_prepare_train_sample_rows)(s, cfg, 0.05, 11, max_points) for s in samples
        )
    X = np.concatenate([c[0] for c in chunks], axis=0)
    y = np.concatenate([c[1] for c in chunks], axis=0)
    yr = np.concatenate([c[2] for c in chunks], axis=0)
    base = np.concatenate([c[3] for c in chunks], axis=0)
    names = chunks[-1][4]
    return X, y, yr, base, names


def test_serial_and_parallel_feature_prep_identical(tmp_path):
    cfg_serial, samples_serial = _tiny_dataset(tmp_path / "serial", prepare_n_jobs=1)
    cfg_par, samples_par = _tiny_dataset(tmp_path / "par", prepare_n_jobs=2, backend="threading")

    Xs, ys, yrs, bs, ns = _train_features(cfg_serial, samples_serial)
    Xp, yp, yrp, bp, npn = _train_features(cfg_par, samples_par)

    assert ns == npn
    np.testing.assert_array_equal(Xs, Xp)
    np.testing.assert_array_equal(ys, yp)
    np.testing.assert_array_equal(yrs, yrp)
    np.testing.assert_array_equal(bs, bp)


def test_train_models_serial_runs(tmp_path):
    cfg, samples = _tiny_dataset(tmp_path, prepare_n_jobs=1)
    models, fnbm = _train_models_for_rate_seed(samples, cfg, 0.05, 11)
    assert set(models) == set(cfg["methods"])
    for method in cfg["methods"]:
        assert models[method].n_features_in_ == len(fnbm[method])


def test_train_models_parallel_runs_and_matches_serial(tmp_path):
    cfg_s, samples_s = _tiny_dataset(tmp_path / "s", prepare_n_jobs=1)
    cfg_p, samples_p = _tiny_dataset(tmp_path / "p", prepare_n_jobs=2, backend="threading")

    models_s, fnbm_s = _train_models_for_rate_seed(samples_s, cfg_s, 0.05, 11)
    models_p, fnbm_p = _train_models_for_rate_seed(samples_p, cfg_p, 0.05, 11)

    assert set(models_s) == set(models_p)
    # Deterministic feature prep + identical seeds => identical fitted models, so
    # their predictions on a shared probe matrix must match exactly.
    rng = np.random.default_rng(0)
    for method in cfg_s["methods"]:
        assert fnbm_s[method] == fnbm_p[method]
        n_feat = models_s[method].n_features_in_
        probe = rng.normal(size=(32, n_feat)).astype(np.float32)
        np.testing.assert_array_equal(models_s[method].predict(probe), models_p[method].predict(probe))
