from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import numpy as np

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "analysis" / "audit_distance_channel.py"


def _load_module():
    spec = importlib.util.spec_from_file_location("audit_distance_channel", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    assert spec and spec.loader
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _write_npz(path: Path, *, tx_xy=(3.0, 2.0), swapped_storage=False):
    module = _load_module()
    shape = (8, 10)
    resolution = 0.25
    tx = np.asarray(tx_xy, dtype=np.float32)
    source_tx = tx[::-1] if swapped_storage else tx
    distance = module.geometric_distance(
        shape, source_tx, resolution, min_distance_m=0.25
    ).astype(np.float32)
    np.savez_compressed(
        path,
        distance_img=distance,
        tx_xy=tx,
        resolution_m=np.asarray(resolution, dtype=np.float32),
        valid_mask=np.ones(shape, dtype=np.uint8),
        sample_id=np.asarray("sample"),
    )


def test_equivalent_distance_channel(tmp_path):
    module = _load_module()
    path = tmp_path / "sample.npz"
    _write_npz(path)
    per_file, report = module.audit_distance_channels(
        [path], tolerance_m=1e-6, min_distance_m=0.25
    )
    primary = report["summary"]["primary_comparison"]
    assert primary["numerically_equivalent"] is True
    assert primary["mismatched_valid_pixels"] == 0
    assert report["summary"]["axis_ordering_explains_discrepancy"] is False
    assert len(per_file) == 6


def test_axis_swap_is_detected(tmp_path):
    module = _load_module()
    path = tmp_path / "sample.npz"
    _write_npz(path, tx_xy=(6.0, 1.0), swapped_storage=True)
    _, report = module.audit_distance_channels(
        [path], tolerance_m=1e-6, min_distance_m=0.25
    )
    assert report["summary"]["primary_comparison"]["numerically_equivalent"] is False
    assert report["summary"]["axis_ordering_explains_discrepancy"] is True
