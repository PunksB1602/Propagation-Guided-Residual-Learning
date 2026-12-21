from __future__ import annotations

import hashlib
import importlib.util
import json
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

SCRIPT = (
    Path(__file__).resolve().parents[1]
    / "scripts"
    / "analysis"
    / "verify_final_run_source_provenance.py"
)


def _load_module():
    spec = importlib.util.spec_from_file_location("verify_final_run_source_provenance", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    assert spec and spec.loader
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _write_summary(path: Path, manifest) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {"experiment_name": path.parent.name}
    if manifest is not _NO_MANIFEST:
        payload["source_manifest"] = manifest
    path.write_text(json.dumps(payload), encoding="utf-8")
    return path


_NO_MANIFEST = object()


def _entry(path: str, data: bytes) -> dict:
    return {
        "path": path,
        "md5": hashlib.md5(data).hexdigest(),
        "sha256": hashlib.sha256(data).hexdigest(),
        "bytes": len(data),
    }


# --------------------------------------------------------------------------- #
# Line-ending-robust hashing
# --------------------------------------------------------------------------- #
def test_sha256_line_ending_variants():
    module = _load_module()
    lf = b"alpha\nbeta\n"
    variants = module.sha256_line_ending_variants(lf)
    # The data is already LF, so raw == lf and crlf is the expanded form.
    assert variants["raw"] == variants["lf"] == hashlib.sha256(lf).hexdigest()
    assert variants["crlf"] == hashlib.sha256(b"alpha\r\nbeta\r\n").hexdigest()


def test_matching_variant_detects_crlf_hash_against_lf_bytes():
    module = _load_module()
    lf = b"one\ntwo\nthree\n"
    crlf_hash = hashlib.sha256(b"one\r\ntwo\r\nthree\r\n").hexdigest()
    # A CRLF-computed manifest hash matches LF working-tree bytes via the variant.
    assert module.matching_variant(crlf_hash, lf) == "crlf"
    assert module.matching_variant(hashlib.sha256(lf).hexdigest(), lf) in {"raw", "lf"}
    assert module.matching_variant("0" * 64, lf) is None


# --------------------------------------------------------------------------- #
# Manifest parsing
# --------------------------------------------------------------------------- #
def test_find_module_record_matches_backslash_and_suffix():
    module = _load_module()
    data = b"x = 1\n"
    modules = {
        "wallpath_pi/training/pipeline.py": module.ModuleRecord(
            "wallpath_pi/training/pipeline.py", _entry("x", data)["sha256"], 6
        ),
    }
    # Exact match.
    assert module.find_module_record(modules, "wallpath_pi/training/pipeline.py") is not None
    # Suffix match with a backslash-form query.
    assert module.find_module_record(modules, "training\\pipeline.py") is not None
    # Non-member.
    assert module.find_module_record(modules, "utils/plotter.py") is None


def test_load_run_provenance_wellformed(tmp_path):
    module = _load_module()
    data = b"def f():\n    return 1\n"
    manifest = [
        _entry("wallpath_pi\\training\\pipeline.py", data),
        _entry("wallpath_pi\\utils\\plotter.py", b"# plot\n"),
    ]
    summary = _write_summary(tmp_path / "run" / "run_summary.json", manifest)
    prov = module.load_run_provenance(summary)
    assert prov.in_scope and not prov.malformed and prov.error is None
    # Backslash paths are normalised to POSIX and looked up by suffix.
    rec = module.find_module_record(prov.modules, "wallpath_pi/training/pipeline.py")
    assert rec is not None and rec.sha256 == hashlib.sha256(data).hexdigest()


def test_load_run_provenance_out_of_scope(tmp_path):
    module = _load_module()
    summary = _write_summary(tmp_path / "ext" / "run_summary.json", _NO_MANIFEST)
    prov = module.load_run_provenance(summary)
    assert not prov.in_scope and not prov.malformed and prov.error is None


def test_load_run_provenance_malformed_not_a_list(tmp_path):
    module = _load_module()
    summary = _write_summary(tmp_path / "bad" / "run_summary.json", {"oops": True})
    prov = module.load_run_provenance(summary)
    assert prov.in_scope and prov.malformed and prov.error


def test_load_run_provenance_malformed_missing_fields(tmp_path):
    module = _load_module()
    manifest = [{"path": "wallpath_pi/x.py"}]  # missing sha256
    summary = _write_summary(tmp_path / "bad2" / "run_summary.json", manifest)
    prov = module.load_run_provenance(summary)
    assert prov.in_scope and prov.malformed and "required" in prov.error


def test_load_run_provenance_unreadable_json(tmp_path):
    module = _load_module()
    path = tmp_path / "broken" / "run_summary.json"
    path.parent.mkdir(parents=True)
    path.write_text("{not json", encoding="utf-8")
    prov = module.load_run_provenance(path)
    assert prov.in_scope and prov.malformed and "unreadable" in prov.error


# --------------------------------------------------------------------------- #
# Grouping and discovery
# --------------------------------------------------------------------------- #
def test_group_runs_by_fingerprint(tmp_path):
    module = _load_module()
    pipe_a = b"A\n"
    pipe_b = b"B\n"
    plot = b"P\n"

    def manifest(pipe: bytes) -> list:
        return [
            _entry("wallpath_pi\\training\\pipeline.py", pipe),
            _entry("wallpath_pi\\utils\\plotter.py", plot),
        ]

    r1 = module.load_run_provenance(_write_summary(tmp_path / "r1" / "run_summary.json", manifest(pipe_a)))
    r2 = module.load_run_provenance(_write_summary(tmp_path / "r2" / "run_summary.json", manifest(pipe_a)))
    r3 = module.load_run_provenance(_write_summary(tmp_path / "r3" / "run_summary.json", manifest(pipe_b)))
    out_of_scope = module.load_run_provenance(_write_summary(tmp_path / "ext" / "run_summary.json", _NO_MANIFEST))

    suffixes = ["wallpath_pi/training/pipeline.py", "wallpath_pi/utils/plotter.py"]
    groups = module.group_runs_by_fingerprint([r1, r2, r3, out_of_scope], suffixes)
    # r1 and r2 share a fingerprint; r3 differs; out-of-scope is excluded.
    sizes = sorted(len(v) for v in groups.values())
    assert sizes == [1, 2]
    assert sum(len(v) for v in groups.values()) == 3


def test_discover_run_summaries(tmp_path):
    module = _load_module()
    (tmp_path / "a").mkdir()
    (tmp_path / "b" / "run_1").mkdir(parents=True)
    (tmp_path / "a" / "run_summary.json").write_text("{}", encoding="utf-8")
    (tmp_path / "b" / "run_1" / "run_summary.json").write_text("{}", encoding="utf-8")
    (tmp_path / "b" / "other.json").write_text("{}", encoding="utf-8")
    found = module.discover_run_summaries(tmp_path)
    assert len(found) == 2
    assert all(p.name == "run_summary.json" for p in found)


# --------------------------------------------------------------------------- #
# Exit-code contract
# --------------------------------------------------------------------------- #
def test_main_exit_zero_for_wellformed_and_out_of_scope(tmp_path, capsys):
    module = _load_module()
    good = [_entry("wallpath_pi\\training\\pipeline.py", b"x\n"),
            _entry("wallpath_pi\\utils\\plotter.py", b"y\n")]
    _write_summary(tmp_path / "results" / "good" / "run_summary.json", good)
    _write_summary(tmp_path / "results" / "ext" / "run_summary.json", _NO_MANIFEST)
    code = module.main([
        "--repo-root", str(tmp_path),
        "--results-dir", str(tmp_path / "results"),
        "--no-git",
    ])
    assert code == 0


def test_main_exit_nonzero_only_for_malformed(tmp_path):
    module = _load_module()
    _write_summary(tmp_path / "results" / "bad" / "run_summary.json", {"oops": 1})
    code = module.main([
        "--repo-root", str(tmp_path),
        "--results-dir", str(tmp_path / "results"),
        "--no-git",
    ])
    assert code == 1


# --------------------------------------------------------------------------- #
# Git-history resolution with CRLF handling (end-to-end)
# --------------------------------------------------------------------------- #
@pytest.mark.skipif(shutil.which("git") is None, reason="git not available")
def test_resolve_recorded_version_handles_crlf(tmp_path):
    module = _load_module()
    repo = tmp_path / "repo"
    repo.mkdir()

    def git(*args: str) -> None:
        subprocess.run(
            ["git", "-C", str(repo), "-c", "user.email=t@e.st", "-c", "user.name=Test",
             "-c", "commit.gpgsign=false", "-c", "core.autocrlf=false", *args],
            check=True, capture_output=True,
        )

    git("init")
    target = repo / "src" / "pkg" / "mod.py"
    target.parent.mkdir(parents=True)
    # Commit v1 with LF content (as Git normally stores it).
    v1 = b"value = 1\nother = 2\n"
    target.write_bytes(v1)
    git("add", "-A")
    git("commit", "-m", "add mod v1")
    # Commit v2 to make v1 historical.
    target.write_bytes(b"value = 99\nother = 2\n")
    git("add", "-A")
    git("commit", "-m", "change mod v2")

    # A Windows run would have recorded the CRLF hash of v1.
    recorded_crlf = hashlib.sha256(b"value = 1\r\nother = 2\r\n").hexdigest()
    resolution = module.resolve_recorded_version(repo, "src/pkg/mod.py", recorded_crlf)
    assert resolution.recoverable
    assert resolution.variant == "crlf"
    assert resolution.introduced_subject == "add mod v1"


# --------------------------------------------------------------------------- #
# Malformed-provenance validation
# --------------------------------------------------------------------------- #
def test_load_run_provenance_rejects_malformed_sha256(tmp_path):
    module = _load_module()
    manifest = [{"path": "wallpath_pi/x.py", "sha256": "not-a-64-hex-hash", "bytes": 3}]
    summary = _write_summary(tmp_path / "bad" / "run_summary.json", manifest)
    prov = module.load_run_provenance(summary)
    assert prov.in_scope and prov.malformed and "sha256" in prov.error


def test_load_run_provenance_rejects_conflicting_duplicate_paths(tmp_path):
    module = _load_module()
    manifest = [
        {"path": "wallpath_pi/x.py", "sha256": "a" * 64, "bytes": 3},
        {"path": "wallpath_pi\\x.py", "sha256": "b" * 64, "bytes": 3},  # same path, different hash
    ]
    summary = _write_summary(tmp_path / "dup" / "run_summary.json", manifest)
    prov = module.load_run_provenance(summary)
    assert prov.in_scope and prov.malformed and "conflicting" in prov.error


def test_load_run_provenance_allows_identical_duplicate_paths(tmp_path):
    module = _load_module()
    digest = "c" * 64
    manifest = [
        {"path": "wallpath_pi/x.py", "sha256": digest, "bytes": 3},
        {"path": "wallpath_pi/x.py", "sha256": digest, "bytes": 3},
    ]
    summary = _write_summary(tmp_path / "ok" / "run_summary.json", manifest)
    prov = module.load_run_provenance(summary)
    assert prov.in_scope and not prov.malformed


# --------------------------------------------------------------------------- #
# Ancestry-restricted history resolution
# --------------------------------------------------------------------------- #
@pytest.mark.skipif(shutil.which("git") is None, reason="git not available")
def test_resolve_recorded_version_restricts_to_ref_ancestry(tmp_path):
    module = _load_module()
    repo = tmp_path / "repo"
    repo.mkdir()

    def git(*args: str):
        return subprocess.run(
            ["git", "-C", str(repo), "-c", "user.email=t@e.st", "-c", "user.name=Test",
             "-c", "commit.gpgsign=false", "-c", "core.autocrlf=false", *args],
            check=True, capture_output=True, text=True,
        )

    git("init")
    target = repo / "src" / "pkg" / "mod.py"
    target.parent.mkdir(parents=True)
    content = b"value = 1\nother = 2\n"
    target.write_bytes(content)
    git("add", "-A")
    git("commit", "-m", "main v1")
    main_branch = git("rev-parse", "--abbrev-ref", "HEAD").stdout.strip()
    main_commit = git("rev-parse", "--short", "HEAD").stdout.strip()

    # An unrelated (orphan) branch carrying the identical blob.
    git("checkout", "--orphan", "other")
    git("rm", "-rf", "--cached", ".")
    target.write_bytes(content)
    git("add", "-A")
    git("commit", "-m", "unrelated same blob")
    other_commit = git("rev-parse", "--short", "HEAD").stdout.strip()
    git("checkout", main_branch)

    recorded = hashlib.sha256(content).hexdigest()

    # Restricting to the main branch selects the main commit, not the unrelated one.
    res_main = module.resolve_recorded_version(repo, "src/pkg/mod.py", recorded, ref=main_branch)
    assert res_main.recoverable
    assert res_main.introduced_commit == main_commit
    assert res_main.introduced_commit != other_commit
    assert res_main.is_ancestor_of_ref is True

    # The same blob is resolvable from the unrelated branch when that is the ref.
    res_other = module.resolve_recorded_version(repo, "src/pkg/mod.py", recorded, ref="other")
    assert res_other.recoverable
    assert res_other.introduced_commit == other_commit


@pytest.mark.skipif(shutil.which("git") is None, reason="git not available")
def test_main_rejects_invalid_ref(tmp_path):
    module = _load_module()
    repo = tmp_path / "repo"
    repo.mkdir()

    def git(*args: str) -> None:
        subprocess.run(
            ["git", "-C", str(repo), "-c", "user.email=t@e.st", "-c", "user.name=Test",
             "-c", "commit.gpgsign=false", *args],
            check=True, capture_output=True,
        )

    git("init")
    (repo / "src").mkdir()
    (repo / "src" / "f.py").write_text("x = 1\n", encoding="utf-8")
    git("add", "-A")
    git("commit", "-m", "c1")
    (repo / "results").mkdir()

    # An invalid ref terminates with a clear nonzero error.
    code = module.main([
        "--repo-root", str(repo),
        "--results-dir", str(repo / "results"),
        "--ref", "no-such-ref",
    ])
    assert code == 2

    # A valid ref with no in-scope runs still exits cleanly.
    code_ok = module.main([
        "--repo-root", str(repo),
        "--results-dir", str(repo / "results"),
        "--ref", "HEAD",
    ])
    assert code_ok == 0
