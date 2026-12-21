from __future__ import annotations

from pathlib import Path

import yaml

REPO = Path(__file__).resolve().parents[1]
EXECUTED = (
    REPO
    / "configs"
    / "executed"
    / "config_icassp2025_task2_transfer_unseen_buildings.executed.yaml"
)
CONVENIENCE = REPO / "configs" / "config_icassp2025_task2_transfer_unseen_buildings.yaml"


def _load(path: Path) -> dict:
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def test_executed_config_is_present():
    assert EXECUTED.is_file()


def test_executed_config_uses_n_jobs_2():
    params = _load(EXECUTED)["train"]["model_params"]
    assert params["random_forest"]["n_jobs"] == 2
    assert params["extra_trees"]["n_jobs"] == 2


def test_convenience_config_uses_n_jobs_4():
    params = _load(CONVENIENCE)["train"]["model_params"]
    assert params["random_forest"]["n_jobs"] == 4
    assert params["extra_trees"]["n_jobs"] == 4


def test_executed_scientific_fields_match_archived_run():
    cfg = _load(EXECUTED)
    rf = cfg["train"]["model_params"]["random_forest"]
    et = cfg["train"]["model_params"]["extra_trees"]
    assert (rf["n_estimators"], rf["max_depth"], rf["min_samples_leaf"]) == (40, 18, 1)
    assert (et["n_estimators"], et["max_depth"], et["min_samples_leaf"]) == (60, 20, 1)
    assert cfg["experiment"]["seed"] == 42
    assert cfg["train"]["sparse_rates"] == [0.01]
    assert cfg["train"]["sparse_seeds"] == [11]


def test_n_jobs_is_the_only_difference():
    """After normalising the runtime-only n_jobs counts the configs are identical."""
    executed = _load(EXECUTED)
    convenience = _load(CONVENIENCE)
    for cfg in (executed, convenience):
        params = cfg["train"]["model_params"]
        params["random_forest"]["n_jobs"] = None
        params["extra_trees"]["n_jobs"] = None
    assert executed == convenience
