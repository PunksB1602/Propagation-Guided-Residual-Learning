"""Unpacking the raw ICASSP 2025 archive with per-file CRC checks."""
import sys
import zipfile
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.converters.unpack_icassp2025_raw import main

TOP = "ICASSP2025_Dataset/"
FILES = {
    "Inputs/Task_1_ICASSP/B1_Ant1_f1_S0.png": (b"\x89PNG" + bytes(range(200)), zipfile.ZIP_STORED),
    "Outputs/Task_1_ICASSP/B1_Ant1_f1_S0.png": (b"\x89PNG" + bytes(range(100, 250)), zipfile.ZIP_STORED),
    "Positions/Positions_B1_Ant1_f1.csv": (b"X,Y\n1,2\n" * 50, zipfile.ZIP_DEFLATED),
}


def _archive(tmp_path, extra=None):
    path = tmp_path / "ICASSP2025_Dataset.zip"
    with zipfile.ZipFile(path, "w") as z:
        z.writestr(TOP, b"")
        for name, (data, method) in {**FILES, **(extra or {})}.items():
            z.writestr(TOP + name if not name.startswith("/") else name.lstrip("/"), data, compress_type=method)
    return path


def test_unpack_then_verify_and_rerun(tmp_path):
    archive, out = _archive(tmp_path), tmp_path / "raw"
    assert main(["--zip", str(archive), "--out", str(out), "--verify-only"]) == 1
    assert not any(out.rglob("*.png")) if out.exists() else True
    assert main(["--zip", str(archive), "--out", str(out)]) == 0
    for name, (data, _) in FILES.items():
        assert (out / name).read_bytes() == data
    assert not list(out.rglob("*.part"))
    assert main(["--zip", str(archive), "--out", str(out)]) == 0
    assert main(["--zip", str(archive), "--out", str(out), "--verify-only"]) == 0


def test_changed_or_extra_files_are_reported_and_never_overwritten(tmp_path):
    archive, out = _archive(tmp_path), tmp_path / "raw"
    assert main(["--zip", str(archive), "--out", str(out)]) == 0
    target = out / "Positions/Positions_B1_Ant1_f1.csv"
    target.write_bytes(b"changed")
    assert main(["--zip", str(archive), "--out", str(out), "--verify-only"]) == 1
    assert main(["--zip", str(archive), "--out", str(out)]) == 1
    assert target.read_bytes() == b"changed"
    target.write_bytes(FILES["Positions/Positions_B1_Ant1_f1.csv"][0])
    (out / "Inputs/stray.txt").write_bytes(b"x")
    assert main(["--zip", str(archive), "--out", str(out), "--verify-only"]) == 1


def test_refuses_unsafe_or_foreign_members(tmp_path):
    unsafe = _archive(tmp_path, {"../escape.txt": (b"x", zipfile.ZIP_STORED)})
    with pytest.raises(SystemExit, match="Unsafe"):
        main(["--zip", str(unsafe), "--out", str(tmp_path / "raw")])
    assert not (tmp_path / "escape.txt").exists()
    foreign_dir = tmp_path / "foreign"
    foreign_dir.mkdir()
    foreign = _archive(foreign_dir, {"/Other/file.txt": (b"x", zipfile.ZIP_STORED)})
    with pytest.raises(SystemExit, match="outside"):
        main(["--zip", str(foreign), "--out", str(tmp_path / "raw2")])
