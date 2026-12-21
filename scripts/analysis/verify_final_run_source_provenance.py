#!/usr/bin/env python3
"""Verify the recorded source provenance of the final WallPath-PI runs.

Every locally generated run writes a ``run_summary.json`` whose
``source_manifest`` records a per-file MD5/SHA-256 of every module under
``src/`` at execution time. This script re-reads those manifests for the
archived final runs and answers, for each scientifically relevant module,
three questions:

1. Does the recorded hash match the module in the current working tree?
2. If not, is the recorded version still recoverable from Git history, and at
   which commit was it introduced?
3. How do the runs group by their recorded source fingerprint?

Line-ending caveat. The archived hashes were computed on Windows over the
on-disk bytes, which used CRLF newlines, whereas Git normalises ``*.py`` to LF
via ``.gitattributes``. Every comparison therefore tests the raw bytes as well
as their LF- and CRLF-normalised variants, so a match is reported regardless of
the newline convention of the working tree or the stored blob.

The tool is read-only and offline. It never contacts the network and never
mutates the repository. It exits non-zero when embedded provenance is malformed
(unreadable JSON, a manifest that is not a non-empty list, or an entry missing or
malformed ``path``/``sha256`` fields) or when a requested Git reference does not
resolve to a commit. Source drift and historical source versions that cannot be
recovered are reported without causing failure: a later edit of the
documentation or comments in a module is expected to make that module drift from
the archived numeric-run source without changing any result.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import subprocess
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

# Modules whose byte-for-byte identity most directly governs the numeric
# results (compute path) plus the plotting module, which governs only figures.
DEFAULT_MODULE_SUFFIXES: Tuple[str, ...] = (
    "wallpath_pi/training/pipeline.py",
    "wallpath_pi/utils/plotter.py",
)

REQUIRED_ENTRY_FIELDS = ("path", "sha256")

# A well-formed SHA-256 hex digest is exactly 64 hexadecimal characters.
_SHA256_RE = re.compile(r"[0-9a-fA-F]{64}")


# --------------------------------------------------------------------------- #
# Line-ending-robust hashing
# --------------------------------------------------------------------------- #
def sha256_line_ending_variants(data: bytes) -> Dict[str, str]:
    """Return SHA-256 of *data* as raw bytes and as LF- and CRLF-normalised text.

    Normalisation first collapses CRLF to LF, then (for the CRLF variant)
    expands every LF back to CRLF. This makes the result independent of the
    incoming newline convention.
    """
    lf = data.replace(b"\r\n", b"\n")
    crlf = lf.replace(b"\n", b"\r\n")
    return {
        "raw": hashlib.sha256(data).hexdigest(),
        "lf": hashlib.sha256(lf).hexdigest(),
        "crlf": hashlib.sha256(crlf).hexdigest(),
    }


def matching_variant(recorded_sha: str, data: bytes) -> Optional[str]:
    """Return the newline variant (``raw``/``lf``/``crlf``) matching *recorded_sha*.

    Returns ``None`` when none of the variants of *data* hash to the recorded
    value.
    """
    recorded = recorded_sha.strip().lower()
    for kind, digest in sha256_line_ending_variants(data).items():
        if digest == recorded:
            return kind
    return None


# --------------------------------------------------------------------------- #
# Run-summary parsing
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class ModuleRecord:
    """A single ``source_manifest`` entry, path normalised to POSIX form."""

    path: str
    sha256: str
    size_bytes: Optional[int]


@dataclass
class RunProvenance:
    """Parsed provenance for one ``run_summary.json``."""

    summary_path: Path
    in_scope: bool
    malformed: bool
    error: Optional[str]
    modules: Dict[str, ModuleRecord] = field(default_factory=dict)


def discover_run_summaries(results_dir: Path) -> List[Path]:
    """Return every ``run_summary.json`` under *results_dir*, sorted."""
    return sorted(Path(results_dir).rglob("run_summary.json"))


def load_run_provenance(summary_path: Path) -> RunProvenance:
    """Parse one run summary into a :class:`RunProvenance`.

    A summary without a ``source_manifest`` key is out of scope (for example the
    external measured-validation runs, which record dataset fingerprints under a
    different schema) and is neither malformed nor an error.
    """
    summary_path = Path(summary_path)
    try:
        data = json.loads(summary_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        return RunProvenance(summary_path, in_scope=True, malformed=True,
                             error=f"unreadable run summary: {exc}")

    if not isinstance(data, dict) or "source_manifest" not in data:
        return RunProvenance(summary_path, in_scope=False, malformed=False, error=None)

    manifest = data["source_manifest"]
    if not isinstance(manifest, list) or not manifest:
        return RunProvenance(summary_path, in_scope=True, malformed=True,
                             error="source_manifest is present but not a non-empty list")

    modules: Dict[str, ModuleRecord] = {}
    for entry in manifest:
        if not isinstance(entry, dict) or not all(k in entry for k in REQUIRED_ENTRY_FIELDS):
            return RunProvenance(
                summary_path, in_scope=True, malformed=True,
                error="source_manifest entry missing required 'path'/'sha256' fields",
            )
        posix = str(entry["path"]).replace("\\", "/")
        sha256 = str(entry["sha256"]).strip()
        if not _SHA256_RE.fullmatch(sha256):
            return RunProvenance(
                summary_path, in_scope=True, malformed=True,
                error=f"malformed sha256 for {posix!r} "
                      f"(expected 64 hex characters): {sha256!r}",
            )
        existing = modules.get(posix)
        if existing is not None and existing.sha256.lower() != sha256.lower():
            return RunProvenance(
                summary_path, in_scope=True, malformed=True,
                error=f"conflicting duplicate source_manifest records for "
                      f"{posix!r}: {existing.sha256} != {sha256}",
            )
        modules[posix] = ModuleRecord(path=posix, sha256=sha256, size_bytes=entry.get("bytes"))
    return RunProvenance(summary_path, in_scope=True, malformed=False, error=None, modules=modules)


def find_module_record(modules: Dict[str, ModuleRecord], suffix: str) -> Optional[ModuleRecord]:
    """Return the manifest record whose POSIX path matches *suffix*.

    Matches either the exact recorded path or any record ending in
    ``/<suffix>``, so ``wallpath_pi/training/pipeline.py`` is found regardless of
    any leading directory the manifest happened to record.
    """
    suffix = suffix.replace("\\", "/")
    if suffix in modules:
        return modules[suffix]
    for posix, record in modules.items():
        if posix.endswith("/" + suffix):
            return record
    return None


def group_runs_by_fingerprint(
    runs: Sequence[RunProvenance], module_suffixes: Sequence[str]
) -> Dict[Tuple[Tuple[str, Optional[str]], ...], List[Path]]:
    """Group in-scope, well-formed runs by their recorded module fingerprint."""
    groups: Dict[Tuple[Tuple[str, Optional[str]], ...], List[Path]] = {}
    for run in runs:
        if not run.in_scope or run.malformed:
            continue
        fingerprint = tuple(
            (suffix, (rec.sha256 if (rec := find_module_record(run.modules, suffix)) else None))
            for suffix in module_suffixes
        )
        groups.setdefault(fingerprint, []).append(run.summary_path)
    return groups


# --------------------------------------------------------------------------- #
# Git history resolution (offline)
# --------------------------------------------------------------------------- #
@dataclass
class GitResolution:
    recoverable: bool
    introduced_commit: Optional[str] = None
    introduced_subject: Optional[str] = None
    introduced_date: Optional[str] = None
    last_commit: Optional[str] = None
    variant: Optional[str] = None
    num_matching_commits: int = 0
    is_ancestor_of_ref: Optional[bool] = None


def _git(repo_root: Path, *args: str) -> Tuple[int, bytes]:
    proc = subprocess.run(
        ["git", "-C", str(repo_root), *args],
        capture_output=True, check=False,
    )
    return proc.returncode, proc.stdout


def git_available(repo_root: Path) -> bool:
    try:
        code, _ = _git(repo_root, "rev-parse", "--is-inside-work-tree")
    except (OSError, FileNotFoundError):
        return False
    return code == 0


def _is_ancestor(repo_root: Path, commit: str, ref: str) -> bool:
    """Return True if *commit* is an ancestor of (or equal to) *ref*."""
    code, _ = _git(repo_root, "merge-base", "--is-ancestor", commit, ref)
    return code == 0


def _ref_exists(repo_root: Path, ref: str) -> bool:
    """Return True if *ref* resolves to a commit object."""
    code, _ = _git(repo_root, "rev-parse", "--verify", "--quiet", f"{ref}^{{commit}}")
    return code == 0


def _commit_meta(repo_root: Path, commit: str) -> Tuple[str, str, int]:
    code, out = _git(repo_root, "show", "-s", "--format=%h%x00%s%x00%ct", "--date=short", commit)
    if code != 0:
        return commit[:12], "", 0
    parts = out.decode("utf-8", "replace").strip().split("\x00")
    short = parts[0] if parts else commit[:12]
    subject = parts[1] if len(parts) > 1 else ""
    ts = int(parts[2]) if len(parts) > 2 and parts[2].isdigit() else 0
    return short, subject, ts


def resolve_recorded_version(
    repo_root: Path, rel_path: str, recorded_sha: str, ref: str = "HEAD"
) -> GitResolution:
    """Find the commit in *ref*'s ancestry whose blob for *rel_path* matches.

    History is restricted to commits reachable from *ref* (its ancestry), walked
    oldest-first in topological order, so a matching blob on an unrelated branch
    that is not an ancestor of *ref* is never selected. Each candidate blob is
    compared through all newline variants; the introducing commit is the first
    (earliest) ancestor whose blob matches, and it is confirmed to be an ancestor
    of *ref*.
    """
    code, out = _git(repo_root, "rev-list", "--reverse", "--topo-order", ref, "--", rel_path)
    if code != 0:
        return GitResolution(recoverable=False)
    commits = out.decode("utf-8", "replace").split()

    matches: List[Tuple[str, str]] = []  # (commit, variant), oldest-first
    for commit in commits:
        blob_code, blob = _git(repo_root, "cat-file", "blob", f"{commit}:{rel_path}")
        if blob_code != 0:
            continue
        variant = matching_variant(recorded_sha, blob)
        if variant is not None:
            matches.append((commit, variant))

    if not matches:
        return GitResolution(recoverable=False)

    intro_commit, variant = matches[0]
    last_commit = matches[-1][0]
    short, subject, ts = _commit_meta(repo_root, intro_commit)
    from datetime import datetime, timezone

    intro_date = (
        datetime.fromtimestamp(ts, tz=timezone.utc).strftime("%Y-%m-%d") if ts else None
    )
    return GitResolution(
        recoverable=True,
        introduced_commit=short,
        introduced_subject=subject,
        introduced_date=intro_date,
        last_commit=_commit_meta(repo_root, last_commit)[0],
        variant=variant,
        num_matching_commits=len(matches),
        is_ancestor_of_ref=_is_ancestor(repo_root, intro_commit, ref),
    )


# --------------------------------------------------------------------------- #
# Reporting
# --------------------------------------------------------------------------- #
def _current_tree_status(repo_root: Path, suffix: str, recorded_sha: str) -> str:
    module_path = repo_root / "src" / suffix
    if not module_path.is_file():
        return "absent from working tree"
    variant = matching_variant(recorded_sha, module_path.read_bytes())
    if variant is None:
        return "differs from working tree"
    return f"matches working tree ({variant})"


def build_report(
    repo_root: Path,
    results_dir: Path,
    module_suffixes: Sequence[str],
    use_git: bool,
    ref: str = "HEAD",
) -> dict:
    summaries = discover_run_summaries(results_dir)
    runs = [load_run_provenance(path) for path in summaries]

    in_scope = [r for r in runs if r.in_scope and not r.malformed]
    out_of_scope = [r for r in runs if not r.in_scope]
    malformed = [r for r in runs if r.malformed]

    groups = group_runs_by_fingerprint(in_scope, module_suffixes)

    ref_short, ref_subject, _ = _commit_meta(repo_root, ref) if use_git else ("", "", 0)

    report_groups = []
    for fingerprint, run_paths in sorted(groups.items(), key=lambda kv: -len(kv[1])):
        module_reports = []
        for suffix, recorded_sha in fingerprint:
            rel_path = f"src/{suffix}"
            current = (
                _current_tree_status(repo_root, suffix, recorded_sha)
                if recorded_sha
                else "not present in manifest"
            )
            resolution = None
            if recorded_sha and use_git:
                resolution = resolve_recorded_version(repo_root, rel_path, recorded_sha, ref=ref)
            module_reports.append(
                {
                    "module": suffix,
                    "recorded_sha256": recorded_sha,
                    "current_tree": current,
                    "git": resolution.__dict__ if resolution else None,
                }
            )
        report_groups.append(
            {
                "num_runs": len(run_paths),
                "runs": [str(p) for p in sorted(run_paths)],
                "modules": module_reports,
            }
        )

    return {
        "repo_root": str(repo_root),
        "results_dir": str(results_dir),
        "ref": ref,
        "ref_commit": ref_short,
        "ref_subject": ref_subject,
        "num_summaries": len(summaries),
        "num_in_scope": len(in_scope),
        "num_out_of_scope": len(out_of_scope),
        "num_malformed": len(malformed),
        "malformed": [
            {"run": str(r.summary_path), "error": r.error} for r in malformed
        ],
        "out_of_scope": [str(r.summary_path) for r in out_of_scope],
        "groups": report_groups,
    }


def print_human(report: dict) -> None:
    print("WallPath-PI final-run source provenance")
    print("=" * 60)
    if report.get("ref_commit"):
        print(f"Reference {report['ref']} : {report['ref_commit']}  {report['ref_subject']}")
    print(f"Results directory : {report['results_dir']}")
    print(
        f"Run summaries     : {report['num_summaries']} "
        f"({report['num_in_scope']} in scope, "
        f"{report['num_out_of_scope']} out of scope, "
        f"{report['num_malformed']} malformed)"
    )
    if report["out_of_scope"]:
        print("\nOut-of-scope runs (no embedded source_manifest):")
        for path in report["out_of_scope"]:
            print(f"  - {path}")
    if report["malformed"]:
        print("\nMALFORMED provenance (causes non-zero exit):")
        for item in report["malformed"]:
            print(f"  - {item['run']}: {item['error']}")

    for index, group in enumerate(report["groups"], 1):
        print(f"\nGroup {index}: {group['num_runs']} run(s)")
        for module in group["modules"]:
            print(f"  {module['module']}")
            print(f"    recorded sha256 : {module['recorded_sha256']}")
            print(f"    current tree    : {module['current_tree']}")
            git = module["git"]
            if git is None:
                print("    git history     : (not searched)")
            elif git["recoverable"]:
                intro = git["introduced_commit"]
                subj = git["introduced_subject"]
                date = git["introduced_date"] or "?"
                anc = "ancestor" if git.get("is_ancestor_of_ref") else "NOT an ancestor"
                print(
                    f"    git history     : recoverable, introduced at {intro} "
                    f"({date}) \u201c{subj}\u201d [matched {git['variant']} variant; "
                    f"{anc} of ref]"
                )
            else:
                print("    git history     : NOT recoverable from tracked history")
        for run in group["runs"]:
            print(f"    - {run}")


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def _default_repo_root() -> Path:
    here = Path(__file__).resolve()
    for parent in here.parents:
        if (parent / ".git").exists() or (parent / "pyproject.toml").exists():
            return parent
    return here.parents[2]


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo-root", type=Path, default=None,
                        help="Repository root (default: auto-detected).")
    parser.add_argument("--results-dir", type=Path, default=None,
                        help="Directory scanned for run_summary.json (default: <repo>/results).")
    parser.add_argument("--module", dest="modules", action="append", default=None,
                        help="src-relative POSIX module suffix to check; repeatable. "
                             "Defaults to pipeline.py and plotter.py.")
    parser.add_argument("--ref", default="HEAD",
                        help="Git reference whose ancestry is searched for recorded "
                             "source blobs (default: HEAD).")
    parser.add_argument("--no-git", action="store_true",
                        help="Skip Git-history resolution (compare only against the working tree).")
    parser.add_argument("--json", action="store_true", help="Emit a machine-readable JSON report.")
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    repo_root = (args.repo_root or _default_repo_root()).resolve()
    results_dir = (args.results_dir or (repo_root / "results")).resolve()
    modules = tuple(args.modules) if args.modules else DEFAULT_MODULE_SUFFIXES

    use_git = not args.no_git and git_available(repo_root)

    if use_git and not _ref_exists(repo_root, args.ref):
        print(
            f"error: --ref {args.ref!r} is not a valid Git commit reference",
            file=sys.stderr,
        )
        return 2

    report = build_report(repo_root, results_dir, modules, use_git, ref=args.ref)

    if args.json:
        print(json.dumps(report, indent=2))
    else:
        print_human(report)
        if not use_git and not args.no_git:
            print("\nNote: Git was unavailable; history resolution was skipped.")

    # Malformed provenance returns 1; invalid Git references return 2 earlier.
    return 1 if report["num_malformed"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
