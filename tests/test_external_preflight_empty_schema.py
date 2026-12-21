from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pandas as pd

SCRIPT = (
    Path(__file__).resolve().parents[1]
    / "scripts"
    / "analysis"
    / "audit_external_3p5ghz_data.py"
)


def _load_module():
    specification = importlib.util.spec_from_file_location(
        "audit_external_3p5ghz_data_test",
        SCRIPT,
    )
    assert specification is not None
    assert specification.loader is not None

    module = importlib.util.module_from_spec(specification)
    sys.modules[specification.name] = module
    specification.loader.exec_module(module)
    return module


def test_empty_duplicate_table_has_header(tmp_path: Path) -> None:
    module = _load_module()

    table = pd.DataFrame(columns=module.DUPLICATE_COLUMNS)
    output = tmp_path / "duplicate_coord_rows.csv"
    table.to_csv(output, index=False)

    lines = output.read_text(encoding="utf-8").splitlines()

    assert lines == [",".join(module.DUPLICATE_COLUMNS)]
