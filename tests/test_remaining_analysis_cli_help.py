from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]

SCRIPTS = [
    (
        REPO_ROOT
        / "scripts"
        / "analysis"
        / "audit_external_3p5ghz_final_integrity.py"
    ),
    (
        REPO_ROOT
        / "scripts"
        / "analysis"
        / "summarize_task2_task3_transfer.py"
    ),
]


@pytest.mark.parametrize("script", SCRIPTS)
def test_analysis_script_help_has_no_side_effects(
    script: Path,
    tmp_path: Path,
) -> None:
    completed = subprocess.run(
        [sys.executable, str(script), "--help"],
        cwd=tmp_path,
        check=False,
        capture_output=True,
        text=True,
    )

    assert completed.returncode == 0
    assert "usage:" in completed.stdout.lower()
    assert not (tmp_path / "results").exists()
