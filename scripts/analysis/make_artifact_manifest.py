from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Sequence

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "src"))

from wallpath_pi.utils.hashing import tree_manifest


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Create a SHA256/MD5 JSON manifest for a repository "
            "or run directory."
        )
    )
    parser.add_argument("--root", type=Path, default=Path("."))
    parser.add_argument("--out", type=Path, required=True)
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)

    root = args.root.expanduser().resolve()
    out = args.out.expanduser().resolve()

    manifest = tree_manifest(
        root,
        exclude_paths=(out,),
    )

    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(
        json.dumps(manifest, indent=2) + "\n",
        encoding="utf-8",
    )

    print(out)
    print("manifest_sha256", manifest["manifest_sha256"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
