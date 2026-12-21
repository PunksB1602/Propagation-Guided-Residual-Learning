from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

SCRIPT = (
    Path(__file__).resolve().parents[1]
    / "scripts"
    / "analysis"
    / "make_artifact_manifest.py"
)


def test_manifest_is_idempotent_when_output_is_inside_root(
    tmp_path: Path,
) -> None:
    payload = tmp_path / "payload.txt"
    payload.write_text("stable payload\n", encoding="utf-8")

    output = tmp_path / "artifact_manifest.json"
    command = [
        sys.executable,
        str(SCRIPT),
        "--root",
        str(tmp_path),
        "--out",
        str(output),
    ]

    subprocess.run(
        command,
        check=True,
        capture_output=True,
        text=True,
    )
    first_bytes = output.read_bytes()

    subprocess.run(
        command,
        check=True,
        capture_output=True,
        text=True,
    )
    second_bytes = output.read_bytes()

    assert first_bytes == second_bytes

    manifest = json.loads(second_bytes)
    assert manifest["num_files"] == 1
    assert [row["path"] for row in manifest["files"]] == [
        "payload.txt"
    ]
    assert all(
        row["path"] != "artifact_manifest.json"
        for row in manifest["files"]
    )
