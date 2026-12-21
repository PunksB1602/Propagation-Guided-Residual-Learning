from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.analysis.obstruction_breakdown import (
    REGION_ORDER,
    _metrics_from_abs_err,
    compute_breakdown,
    to_markdown,
    wall_bin_labels,
)


def test_wall_bin_labels_caps_at_three_plus():
    labels = wall_bin_labels(np.array([0, 1, 2, 3, 4, 2.51]))
    assert list(labels) == ["walls=0", "walls=1", "walls=2", "walls>=3", "walls>=3", "walls>=3"]


def test_metrics_from_abs_err():
    met = _metrics_from_abs_err(np.array([0.0, 2.0, 0.0, 0.0]))
    assert met["n_pixels"] == 4
    assert np.isclose(met["rmse"], 1.0)
    assert np.isclose(met["mae"], 0.5)
    assert np.isclose(met["p90"], np.percentile([0.0, 2.0, 0.0, 0.0], 90))
    empty = _metrics_from_abs_err(np.array([np.nan, np.inf]))
    assert empty["n_pixels"] == 0
    assert np.isnan(empty["rmse"])


def _tiny_eval_outputs():
    # One sample, 4 valid pixels in a single row.
    target = np.array([[[10.0, 10.0, 10.0, 10.0]]], dtype=np.float32)          # (N,H,W)
    valid = np.array([[[1, 1, 1, 1]]], dtype=np.uint8)
    los = np.array([[[1.0, 1.0, 0.0, 0.0]]], dtype=np.float32)                 # 2 LOS, 2 NLOS
    walls = np.array([[[0.0, 1.0, 2.0, 3.0]]], dtype=np.float32)
    mw_pred = np.array([[[10.0, 12.0, 10.0, 10.0]]], dtype=np.float32)         # abs err [0,2,0,0]
    we_pred = np.array([[[10.0, 10.0, 10.0, 13.0]]], dtype=np.float32)         # abs err [0,0,0,3]
    predictions = np.stack([mw_pred, we_pred], axis=0)                         # (M,N,H,W)
    return {
        "methods": np.array(["multi_wall", "wallpath_extra"], dtype=str),
        "predictions": predictions,
        "targets": target,
        "valid_masks": valid,
        "wall_counts": walls,
        "los_masks": los,
    }


def test_compute_breakdown_regions_and_metrics():
    bd = compute_breakdown(_tiny_eval_outputs())
    # Methods present in stable order; every region produced.
    assert set(bd["region"]) == set(REGION_ORDER)
    assert bd["method"].tolist()[:7] == ["multi_wall"] * 7  # multi_wall ordered first

    def cell(method, region, col):
        row = bd[(bd["method"] == method) & (bd["region"] == region)]
        return float(row.iloc[0][col])

    # multi_wall overall: abs err [0,2,0,0] -> rmse 1.0, mae 0.5
    assert np.isclose(cell("multi_wall", "overall", "rmse"), 1.0)
    assert np.isclose(cell("multi_wall", "overall", "mae"), 0.5)
    # LOS pixels (0,1): abs [0,2]; NLOS pixels (2,3): abs [0,0]
    assert np.isclose(cell("multi_wall", "LOS", "rmse"), np.sqrt(2.0))
    assert np.isclose(cell("multi_wall", "NLOS", "rmse"), 0.0)
    # wall bins isolate the single erroneous pixel for each method.
    assert np.isclose(cell("multi_wall", "walls=1", "mae"), 2.0)
    assert np.isclose(cell("wallpath_extra", "walls>=3", "mae"), 3.0)
    assert cell("multi_wall", "walls=0", "n_pixels") == 1


def test_obstruction_markdown_renders():
    md = to_markdown(compute_breakdown(_tiny_eval_outputs()))
    assert "obstruction breakdown" in md.lower()
    assert "## LOS" in md and "## walls>=3" in md
    assert "WallPath-PI" in md
