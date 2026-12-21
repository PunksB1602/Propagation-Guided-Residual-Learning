#!/usr/bin/env python
"""Unpack the official ICASSP 2025 indoor dataset archive and check every file against it.

The archive's top folder (``ICASSP2025_Dataset/``) is stripped, so the files land
where the converter expects them (``data/icassp2025_indoor_raw/Inputs``, ``Outputs``,
``Positions``, ...). Each file is written under a temporary name and renamed when
complete; zipfile checks the CRC-32 of every member while reading it. A file that
already exists is kept only if its size and CRC-32 equal the archive member; it is
never overwritten. With ``--verify-only`` nothing is written.
"""
from __future__ import annotations

import argparse
import shutil
import sys
import zipfile
import zlib
from collections import Counter
from pathlib import Path, PurePosixPath

from tqdm import tqdm


def crc32_file(path: Path) -> int:
    crc = 0
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            crc = zlib.crc32(block, crc)
    return crc & 0xFFFFFFFF


def member_targets(members, out: Path, strip: str) -> dict[Path, zipfile.ZipInfo]:
    targets: dict[Path, zipfile.ZipInfo] = {}
    for info in members:
        if not info.filename.startswith(strip):
            raise SystemExit(f"Archive member outside {strip!r}: {info.filename}")
        parts = PurePosixPath(info.filename[len(strip):]).parts
        if not parts or any(p in ("", ".", "..") or ":" in p or "\\" in p for p in parts):
            raise SystemExit(f"Unsafe archive member path: {info.filename}")
        targets[out.joinpath(*parts)] = info
    return targets


def _group(info: zipfile.ZipInfo, strip: str) -> str:
    parts = PurePosixPath(info.filename[len(strip):]).parts
    return "/".join(parts[:2]) if len(parts) > 2 else parts[0]


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--zip", type=Path, required=True, help="ICASSP2025_Dataset.zip")
    parser.add_argument("--out", type=Path, required=True, help="Raw data folder, e.g. data/icassp2025_indoor_raw")
    parser.add_argument("--strip", default="ICASSP2025_Dataset/", help="Top folder inside the archive to strip.")
    parser.add_argument("--verify-only", action="store_true", help="Only compare existing files with the archive.")
    args = parser.parse_args(argv)
    out = args.out.resolve()
    written = kept = 0
    problems: list[str] = []
    with zipfile.ZipFile(args.zip) as archive:
        targets = member_targets([i for i in archive.infolist() if not i.is_dir()], out, args.strip)
        for target, info in tqdm(targets.items(), desc="raw files", dynamic_ncols=True, mininterval=2.0):
            if target.exists():
                if target.stat().st_size == info.file_size and crc32_file(target) == info.CRC:
                    kept += 1
                else:
                    problems.append(f"differs from the archive (not overwritten): {target}")
                continue
            if args.verify_only:
                problems.append(f"missing: {target}")
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            partial = target.with_name(target.name + ".part")
            with archive.open(info) as source, partial.open("wb") as sink:
                shutil.copyfileobj(source, sink, 1 << 20)
            if partial.stat().st_size != info.file_size:
                problems.append(f"size mismatch after extraction: {target}")
                continue
            partial.replace(target)
            written += 1
    expected = {str(p).lower() for p in targets}
    extras = [p for p in out.rglob("*") if p.is_file() and str(p).lower() not in expected] if out.exists() else []
    groups = Counter(_group(info, args.strip) for info in targets.values())
    for name, count in sorted(groups.items()):
        print(f"  {name}: {count} files")
    print(f"archive files: {len(targets)}; written: {written}; already present and identical: {kept}")
    for line in problems[:20]:
        print(line)
    for path in extras[:20]:
        print(f"file not in the archive: {path}")
    if problems or extras:
        print(f"FAILED: {len(problems)} problem(s), {len(extras)} file(s) not in the archive")
        return 1
    print("RAW DATA COMPLETE: every file equals its archive member (size and CRC-32)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
