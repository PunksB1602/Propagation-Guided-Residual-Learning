"""Regression guards for the final paper configs and method display labels.

These tests pin the agreed cleanup conventions:
- ``direct_extra_all_features`` is present in every final/transfer method set;
- the final Task 1 (and transfer) configs request the non-anchor metrics;
- the proposed method ``wallpath_extra`` displays as "WallPath-PI" and the RF
  variant ``wallpath_rf`` displays as "WallPath-RF".
"""
from __future__ import annotations

from pathlib import Path

import yaml

from wallpath_pi.utils.plotter import display_name

CONFIGS = Path(__file__).resolve().parents[1] / "configs"

FINAL_TASK1 = [
    "config_icassp2025_task1_final_sparse_seed11.yaml",
    "config_icassp2025_task1_final_sparse_seed22.yaml",
    "config_icassp2025_task1_final_sparse_seed33.yaml",
    "config_icassp2025_task1_final_map_export.yaml",
]
TRANSFER = [
    "config_icassp2025_task2_transfer_unseen_buildings.yaml",
    "config_icassp2025_task3_transfer_unseen_buildings.yaml",
]
NON_ANCHOR = [
    "non_anchor_rmse",
    "non_anchor_mae",
    "non_anchor_p90_ae",
    "non_anchor_los_rmse",
    "non_anchor_nlos_rmse",
]


def _raw(name: str) -> dict:
    return yaml.safe_load((CONFIGS / name).read_text(encoding="utf-8"))


def test_direct_extra_in_final_and_transfer_method_lists():
    for name in FINAL_TASK1 + TRANSFER:
        methods = _raw(name)["train"]["methods"]
        assert "direct_extra_all_features" in methods, name
        assert methods.index("direct_extra_all_features") == methods.index("direct_rf_all_features") + 1, name


def test_non_anchor_metrics_in_final_task1_configs():
    for name in FINAL_TASK1:
        metrics = _raw(name)["evaluation"]["metrics"]
        for m in NON_ANCHOR:
            assert m in metrics, f"{name} missing {m}"


def test_wallpath_extra_is_main_label():
    assert display_name("wallpath_extra") == "WallPath-PI"
    assert display_name("wallpath_rf") == "WallPath-RF"
