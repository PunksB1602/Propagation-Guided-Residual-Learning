from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

AUDIT_PATH = Path(__file__).resolve().parents[1] / "scripts" / "analysis" / "audit_dataset.py"


def _load_audit():
    spec = importlib.util.spec_from_file_location("audit_dataset", AUDIT_PATH)
    mod = importlib.util.module_from_spec(spec)
    assert spec and spec.loader
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def _write_scene(path: Path, *, scene_id, sample_id, tx_xy, h=16, w=16, valid_pixels=None, pl_nonfinite=False):
    yy, xx = np.mgrid[0:h, 0:w]
    distance = np.sqrt((xx - tx_xy[0]) ** 2 + (yy - tx_xy[1]) ** 2).astype(np.float32)
    path_loss = (30.0 + distance).astype(np.float32)
    valid = np.ones((h, w), dtype=bool)
    material = np.zeros((h, w), dtype=np.int32)
    material[:, w // 2] = 2  # a wall column
    valid[:, w // 2] = False
    transmittance = np.ones((h, w), dtype=np.float32)
    reflectance = np.zeros((h, w), dtype=np.float32)
    if valid_pixels is not None:
        valid[:] = False
        flat = valid.reshape(-1)
        flat[:valid_pixels] = True
    if pl_nonfinite:
        path_loss[0, 0] = np.nan
        valid[0, 0] = True
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as handle:
        np.savez(
            handle,
            path_loss=path_loss,
            valid_mask=valid,
            material_map=material,
            wall_mask=material > 0,
            transmittance=transmittance,
            reflectance=reflectance,
            tx_xy=np.asarray(tx_xy, dtype=np.float32),
            frequency_hz=np.asarray(868e6, dtype=np.float64),
            resolution_m=np.asarray(0.25, dtype=np.float64),
            scene_id=np.asarray(scene_id),
            sample_id=np.asarray(sample_id),
        )


def _build_dataset(root: Path, specs):
    """specs: list of dicts with keys passed to _write_scene (minus path)."""
    scenes_dir = root / "scenes"
    rows = []
    for spec in specs:
        sample_id = spec["sample_id"]
        scene_path = scenes_dir / f"{sample_id}.npz"
        _write_scene(scene_path, **spec)
        rows.append(
            {
                "scene_id": spec["scene_id"],
                "sample_id": sample_id,
                "scene_path": f"scenes/{sample_id}.npz",
                "frequency_hz": 868e6,
                "resolution_m": 0.25,
            }
        )
    pd.DataFrame(rows).to_csv(root / "manifest.csv", index=False)
    return root


def _good_specs(n=4):
    return [
        {"scene_id": f"B{i % 2 + 1}", "sample_id": f"s{i}", "tx_xy": (3 + i % 3, 4)}
        for i in range(n)
    ]


def test_audit_passes_and_writes_outputs(tmp_path):
    mod = _load_audit()
    root = _build_dataset(tmp_path / "ds", _good_specs(4))
    out = tmp_path / "audit_out"
    summary = mod.audit_dataset(root, "manifest.csv", out_dir=out, num_samples=3, verbose=False)

    assert summary["total_samples"] == 4
    assert summary["total_scenes"] == 2
    assert summary["missing_transmittance"] == 0
    assert (out / "audit_summary.csv").exists()
    assert (out / "per_sample_audit.csv").exists()
    figs = list((out / "figures").glob("*.png"))
    assert len(figs) == 3

    per_sample = pd.read_csv(out / "per_sample_audit.csv")
    assert len(per_sample) == 4
    assert {"pl_min", "pl_max", "pl_mean", "pl_std", "wall_fraction"} <= set(per_sample.columns)


def test_audit_fails_tx_outside_map(tmp_path):
    mod = _load_audit()
    specs = _good_specs(4)
    specs[0]["tx_xy"] = (999, 4)
    root = _build_dataset(tmp_path / "ds", specs)
    with pytest.raises(mod.AuditError, match="outside"):
        mod.audit_dataset(root, "manifest.csv", out_dir=None, verbose=False, write_outputs=False)


def test_audit_fails_nonfinite_on_valid(tmp_path):
    mod = _load_audit()
    specs = _good_specs(4)
    specs[1]["pl_nonfinite"] = True
    root = _build_dataset(tmp_path / "ds", specs)
    with pytest.raises(mod.AuditError, match="non-finite"):
        mod.audit_dataset(root, "manifest.csv", out_dir=None, verbose=False, write_outputs=False)


def test_audit_fails_too_few_valid_pixels(tmp_path):
    mod = _load_audit()
    specs = _good_specs(4)
    specs[2]["valid_pixels"] = 3
    root = _build_dataset(tmp_path / "ds", specs)
    with pytest.raises(mod.AuditError, match="valid_mask"):
        mod.audit_dataset(root, "manifest.csv", out_dir=None, verbose=False, write_outputs=False, min_valid_pixels=16)


def test_audit_fails_no_scene_diversity(tmp_path):
    mod = _load_audit()
    specs = [{"scene_id": "B1", "sample_id": f"s{i}", "tx_xy": (3, 4)} for i in range(3)]
    root = _build_dataset(tmp_path / "ds", specs)
    with pytest.raises(mod.AuditError, match="scene diversity"):
        mod.audit_dataset(root, "manifest.csv", out_dir=None, verbose=False, write_outputs=False, min_scenes=2)
