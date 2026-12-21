from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts/analysis/generate_summary_tables.py"
STORED = ROOT / "paper_artifacts/table_sources"
NAMES = [
    f"{stem}.{suffix}"
    for stem in ("table2_task1_complete_metrics", "table6_building_sensitivity", "table7_measured_compact")
    for suffix in ("csv", "tex")
]


@pytest.fixture(scope="module")
def generated(tmp_path_factory):
    spec = importlib.util.spec_from_file_location("generate_summary_tables", SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    out = tmp_path_factory.mktemp("summary_tables")
    module.generate(out)
    return out


@pytest.mark.parametrize("name", NAMES)
def test_generator_reproduces_stored_table(generated, name):
    assert (generated / name).read_text(encoding="utf-8") == (STORED / name).read_text(encoding="utf-8")
