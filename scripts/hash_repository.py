from __future__ import annotations

import argparse
import hashlib
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

EXCLUDE_PARTS = {".git", ".venv", "__pycache__", ".pytest_cache"}
EXCLUDE_SUFFIXES = {".pyc", ".pyo"}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def iter_files(root: Path):
    for path in sorted(root.rglob("*")):
        if not path.is_file():
            continue
        rel = path.relative_to(root)
        if any(part in EXCLUDE_PARTS for part in rel.parts):
            continue
        if path.suffix in EXCLUDE_SUFFIXES:
            continue
        yield path


def main() -> int:
    parser = argparse.ArgumentParser(description="Write a SHA256SUMS manifest for reproducibility.")
    parser.add_argument("--root", type=Path, default=REPO_ROOT)
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()
    root = args.root.expanduser().resolve()
    out = args.out if args.out is not None else root / "SHA256SUMS.txt"
    rows = []
    for path in iter_files(root):
        rel = path.relative_to(root).as_posix()
        try:
            out_rel = out.resolve().relative_to(root).as_posix()
        except ValueError:
            out_rel = None
        if rel == out_rel:
            continue
        rows.append(f"{sha256_file(path)}  {rel}")
    out.write_text("\n".join(rows) + "\n", encoding="utf-8")
    print(f"Saved {len(rows)} file hashes to {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
