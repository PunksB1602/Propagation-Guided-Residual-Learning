from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "analysis" / "summarize_transfer_conditions.py"
STORED = ROOT / "results" / "transfer_condition_summary"


def _load_module():
    spec = importlib.util.spec_from_file_location("summarize_transfer_conditions", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    assert spec and spec.loader
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def test_parse_condition():
    module = _load_module()
    samples = pd.Series([
        "B21_Ant1_f1_S0",
        "B21_Ant1_f2_S0",
        "B21_Ant5_f3_S0",
    ])
    assert module.parse_condition(samples).tolist() == [
        "Ant1-f1 source-like",
        "Ant1-f2/f3 frequency shift",
        "Ant2-Ant5 additional antenna configurations",
    ]


def test_summary_reproduces_stored_files(tmp_path):
    module = _load_module()
    for path in module.summarize(tmp_path):
        assert path.read_text(encoding="utf-8") == (STORED / path.name).read_text(encoding="utf-8")
