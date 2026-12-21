from __future__ import annotations

from pathlib import Path

import numpy as np
from matplotlib.axes import Axes
import pandas as pd

from wallpath_pi.utils.plotter import (
    display_name,
    plot_feature_importance,
    plot_model_comparison,
    plot_prediction_maps,
    plot_region_bars,
    plot_sparse_curves,
)
from wallpath_pi.training.pipeline import _write_npz_payload


def _metrics_csv(tmp_path: Path) -> Path:
    rows = []
    for method in ("multi_wall", "direct_rf", "wallpath_rf"):
        for rate in (0.05, 0.1):
            for seed in (11, 22):
                base = {"multi_wall": 8.0, "direct_rf": 7.5, "wallpath_rf": 6.0}[method]
                rows.append({
                    "method": method, "sparse_rate": rate, "sparse_seed": seed, "sample_id": f"s{seed}",
                    "rmse": base + 0.1 * seed / 11, "mae": base * 0.8,
                    "los_rmse": base - 1.0, "nlos_rmse": base + 1.0, "high_wall_rmse": base + 2.0,
                    "unclipped_rmse": base,
                })
    csv = tmp_path / "per_sample_metrics.csv"
    pd.DataFrame(rows).to_csv(csv, index=False)
    return csv


def _eval_npz(tmp_path: Path, *, with_overlays: bool = True, methods=("multi_wall", "direct_rf", "wallpath_rf")) -> Path:
    h = w = 8
    n = 1
    preds = np.stack([np.full((n, h, w), 40.0, np.float32) for _ in methods], axis=0)
    payload = {
        "methods": np.asarray(list(methods), dtype=str),
        "predictions": preds,
        "targets": np.full((n, h, w), 50.0, np.float32),
        "valid_masks": np.ones((n, h, w), np.uint8),
        "scene_ids": np.asarray(["scene_0"], dtype=str),
        "sample_ids": np.asarray(["scene_0_tx_00"], dtype=str),
    }
    if with_overlays:
        sm = np.zeros((n, h, w), np.uint8)
        sm[0, 2, 3] = 1
        sm[0, 5, 6] = 1
        payload["sparse_masks"] = sm
        payload["tx_positions"] = np.asarray([[1.0, 1.0]], np.float32)
    out = tmp_path / "eval_outputs_primary.npz"
    np.savez_compressed(out, **payload)
    return out


def test_display_names_are_consistent():
    assert display_name("wallpath_extra") == "WallPath-PI"
    assert display_name("wallpath_rf") == "WallPath-RF"
    assert display_name("multi_wall") == "Multi-wall"
    assert display_name("direct_rf") == "Direct RF"
    assert display_name("unknown_method") == "unknown method"
    assert display_name("wallpath_extra", manuscript=True) == "WallPath-PI"
    assert display_name("wallpath_rf", manuscript=True) == "WallPath-RF"
    assert (
        display_name("wallpath_calibrated", manuscript=True)
        == "WallPath-Calibrated"
    )
    assert display_name("direct_rf_all_features", manuscript=True) == "Direct RF"
    assert (
        display_name("direct_extra_all_features", manuscript=True)
        == "Direct ExtraTrees"
    )


def test_sparse_curves_png_and_pdf(tmp_path):
    csv = _metrics_csv(tmp_path)
    out = plot_sparse_curves(csv, tmp_path)
    assert out.exists() and out.suffix == ".png"
    assert out.with_suffix(".pdf").exists()


def test_sparse_curves_no_pdf_when_disabled(tmp_path):
    csv = _metrics_csv(tmp_path)
    out = plot_sparse_curves(csv, tmp_path, save_pdf=False)
    assert out.exists()
    assert not out.with_suffix(".pdf").exists()


def test_model_comparison_and_region_bars(tmp_path):
    csv = _metrics_csv(tmp_path)
    mc = plot_model_comparison(csv, tmp_path, sparse_rate=0.05)
    rb = plot_region_bars(csv, tmp_path / "region_bars", sparse_rate=0.05)
    assert mc.exists()
    assert rb.exists() and rb.name == "region_bars.png"


def test_model_comparison_title_can_be_suppressed(
    tmp_path,
    monkeypatch,
):
    csv = _metrics_csv(tmp_path)
    calls = []
    original = Axes.set_title

    def record_title(self, label, *args, **kwargs):
        calls.append(str(label))
        return original(self, label, *args, **kwargs)

    monkeypatch.setattr(Axes, "set_title", record_title)
    out = plot_model_comparison(
        csv,
        tmp_path,
        sparse_rate=0.05,
        show_title=False,
        save_pdf=False,
    )
    assert out.exists()
    assert calls == []


def test_feature_importance_top_15_and_aggregation(tmp_path):
    rows = []
    for feat in range(25):
        for seed in (11, 22, 33):
            rows.append({"method": "wallpath_rf", "sparse_seed": seed, "feature": f"f{feat:02d}", "importance": float(25 - feat) + seed * 0.0})
        # A non-primary method should be ignored.
        rows.append({"method": "direct_rf", "sparse_seed": 11, "feature": f"f{feat:02d}", "importance": 999.0})
    csv = tmp_path / "feature_importances.csv"
    pd.DataFrame(rows).to_csv(csv, index=False)
    out = plot_feature_importance(csv, tmp_path, top_k=15)
    assert out is not None and out.exists()


def test_feature_importance_missing_csv_returns_none(tmp_path):
    assert plot_feature_importance(tmp_path / "nope.csv", tmp_path) is None


def test_prediction_maps_with_overlays(tmp_path):
    npz = _eval_npz(tmp_path, with_overlays=True)
    out = plot_prediction_maps(npz, tmp_path)
    assert out.exists() and out.with_suffix(".pdf").exists()


def test_prediction_maps_without_overlays_does_not_crash(tmp_path):
    npz = _eval_npz(tmp_path, with_overlays=False)
    out = plot_prediction_maps(npz, tmp_path)
    assert out.exists()


def test_prediction_maps_missing_method_is_skipped(tmp_path):
    # Only multi_wall present; direct_rf and wallpath_rf requested but absent.
    npz = _eval_npz(tmp_path, methods=("multi_wall",))
    out = plot_prediction_maps(npz, tmp_path, methods=["multi_wall", "direct_rf", "wallpath_rf"])
    assert out.exists()  # no crash despite missing methods


def _variable_shape_payload(shape_a=(6, 5), shape_b=(4, 7), methods=("multi_wall", "wallpath_rf")):
    """Two validation samples from buildings with different HxW shapes."""
    rng = np.random.default_rng(0)
    preds = {
        m: [
            (45.0 + rng.normal(size=shape_a)).astype(np.float32),
            (45.0 + rng.normal(size=shape_b)).astype(np.float32),
        ]
        for m in methods
    }
    return {
        "predictions_by_method": preds,
        "targets": [np.full(shape_a, 50.0, np.float32), np.full(shape_b, 55.0, np.float32)],
        "valid_masks": [np.ones(shape_a, np.uint8), np.ones(shape_b, np.uint8)],
        "wall_counts": [np.zeros(shape_a, np.float32), np.zeros(shape_b, np.float32)],
        "los_masks": [np.ones(shape_a, np.float32), np.ones(shape_b, np.float32)],
        "sparse_masks": [np.zeros(shape_a, np.uint8), np.zeros(shape_b, np.uint8)],
        "tx_positions": [np.asarray([1.0, 1.0], np.float32), np.asarray([2.0, 2.0], np.float32)],
        "scene_ids": ["scene_0", "scene_1"],
        "sample_ids": ["scene_0_tx_00", "scene_1_tx_00"],
    }


def test_prediction_maps_variable_shapes_load_without_pickle_error(tmp_path):
    # Variable-shaped exports are object arrays; plotting must load them with
    # allow_pickle=True and not raise "Object arrays cannot be loaded ...".
    out_npz = tmp_path / "eval_outputs_var.npz"
    _write_npz_payload(_variable_shape_payload(), out_npz)
    # Confirm the artifact really is the object-array variable-shape variant.
    raw = np.load(out_npz, allow_pickle=True)
    assert bool(raw["variable_shapes"])

    out0 = plot_prediction_maps(out_npz, tmp_path, sample_index=0, methods=["multi_wall", "wallpath_rf"])
    assert out0.exists()
    # The second sample has a different shape; it must also plot cleanly.
    out1 = plot_prediction_maps(out_npz, tmp_path, sample_index=1, methods=["multi_wall", "wallpath_rf"])
    assert out1.exists()


def test_prediction_maps_fixed_shape_via_exporter_still_works(tmp_path):
    # Same-shape samples take the dense-stacked export path; plotting must keep
    # working after the variable-shape support was added.
    shape = (6, 6)
    payload = {
        "predictions_by_method": {
            "multi_wall": [np.full(shape, 44.0, np.float32), np.full(shape, 46.0, np.float32)],
            "wallpath_rf": [np.full(shape, 43.0, np.float32), np.full(shape, 47.0, np.float32)],
        },
        "targets": [np.full(shape, 50.0, np.float32), np.full(shape, 52.0, np.float32)],
        "valid_masks": [np.ones(shape, np.uint8), np.ones(shape, np.uint8)],
        "wall_counts": [np.zeros(shape, np.float32), np.zeros(shape, np.float32)],
        "los_masks": [np.ones(shape, np.float32), np.ones(shape, np.float32)],
        "sparse_masks": [np.zeros(shape, np.uint8), np.zeros(shape, np.uint8)],
        "tx_positions": [np.asarray([1.0, 1.0], np.float32), np.asarray([2.0, 2.0], np.float32)],
        "scene_ids": ["scene_0", "scene_1"],
        "sample_ids": ["scene_0_tx_00", "scene_1_tx_00"],
    }
    out_npz = tmp_path / "eval_outputs_fixed.npz"
    _write_npz_payload(payload, out_npz)
    raw = np.load(out_npz, allow_pickle=True)
    assert "variable_shapes" not in raw  # dense stacked layout
    out = plot_prediction_maps(out_npz, tmp_path, methods=["multi_wall", "wallpath_rf"])
    assert out.exists()
