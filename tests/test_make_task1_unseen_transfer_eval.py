from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.make_task1_unseen_transfer_eval import (
    OUTPUT_NAME,
    UNSEEN_BUILDINGS,
    filter_unseen,
    main,
    write_unseen_eval,
)

MANIFEST_COLUMNS = [
    "scene_id", "sample_id", "scene_path", "frequency_hz", "resolution_m",
    "height", "width", "task_id", "building_id", "antenna_id", "frequency_id", "sample_index",
]


def _make_manifest(path: Path, counts: dict[int, int]) -> pd.DataFrame:
    """Synthetic manifest: building B{k} contributes ``counts[k]`` rows."""
    rows = []
    for k in range(1, 26):
        for i in range(counts.get(k, 0)):
            rows.append({
                "scene_id": f"B{k}",
                "sample_id": f"B{k}_Ant1_f1_S{i}",
                "scene_path": f"scenes/B{k}_Ant1_f1_S{i}.npz",
                "frequency_hz": 868000000.0,
                "resolution_m": 0.25,
                "height": 100,
                "width": 120,
                "task_id": 2,
                "building_id": k,
                "antenna_id": 1,
                "frequency_id": 1,
                "sample_index": i,
            })
    df = pd.DataFrame(rows, columns=MANIFEST_COLUMNS)
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)
    return df


# B1-B20 have 3 rows each; B21-B25 have 2 rows each.
_COUNTS = {**{k: 3 for k in range(1, 21)}, **{k: 2 for k in range(21, 26)}}


def test_unseen_buildings_constant_is_b21_b25():
    assert UNSEEN_BUILDINGS == ("B21", "B22", "B23", "B24", "B25")


def test_filter_unseen_keeps_only_b21_b25():
    df = pd.DataFrame({"scene_id": ["B1", "B20", "B21", "B23", "B25"], "x": [1, 2, 3, 4, 5]})
    out = filter_unseen(df, UNSEEN_BUILDINGS)
    assert sorted(out["scene_id"]) == ["B21", "B23", "B25"]


def test_filter_unseen_missing_column_raises():
    with pytest.raises(KeyError, match="scene_id"):
        filter_unseen(pd.DataFrame({"building_id": [21]}), UNSEEN_BUILDINGS)


def test_write_unseen_eval_filtering_and_counts(tmp_path):
    data_root = tmp_path / "converted"
    _make_manifest(data_root / "manifest.csv", _COUNTS)

    out_path, filtered = write_unseen_eval(data_root)

    # Default output path created next to the manifest.
    assert out_path == data_root / OUTPUT_NAME
    assert out_path.exists()

    written = pd.read_csv(out_path)
    scenes = set(written["scene_id"].astype(str))
    # Correct B21-B25 filtering, no leakage from B1-B20.
    assert scenes == {"B21", "B22", "B23", "B24", "B25"}
    assert not (scenes & {f"B{k}" for k in range(1, 21)})
    # Correct row counts: 5 buildings x 2 rows = 10.
    assert len(written) == 10
    per_scene = written["scene_id"].value_counts().to_dict()
    assert all(per_scene[b] == 2 for b in ("B21", "B22", "B23", "B24", "B25"))
    # Columns and order preserved.
    assert list(written.columns) == MANIFEST_COLUMNS


def test_write_unseen_eval_creates_missing_output_dirs(tmp_path):
    data_root = tmp_path / "converted"
    _make_manifest(data_root / "manifest.csv", _COUNTS)
    nested_out = tmp_path / "made" / "up" / "dirs" / OUTPUT_NAME

    out_path, _ = write_unseen_eval(data_root, out_path=nested_out)
    assert out_path == nested_out
    assert nested_out.exists()


def test_write_unseen_eval_no_match_raises(tmp_path):
    data_root = tmp_path / "converted"
    # Only B1-B20 present -> nothing unseen to keep.
    _make_manifest(data_root / "manifest.csv", {k: 1 for k in range(1, 21)})
    with pytest.raises(ValueError, match="No rows matched"):
        write_unseen_eval(data_root)


def test_write_unseen_eval_missing_manifest_raises(tmp_path):
    with pytest.raises(FileNotFoundError, match="Missing manifest"):
        write_unseen_eval(tmp_path / "does_not_exist")


def test_main_cli_smoke(tmp_path):
    data_root = tmp_path / "converted"
    _make_manifest(data_root / "manifest.csv", _COUNTS)
    rc = main(["--data-root", str(data_root)])
    assert rc == 0
    assert (data_root / OUTPUT_NAME).exists()


def test_main_custom_buildings(tmp_path):
    data_root = tmp_path / "converted"
    _make_manifest(data_root / "manifest.csv", _COUNTS)
    rc = main(["--data-root", str(data_root), "--buildings", "B24", "B25"])
    assert rc == 0
    written = pd.read_csv(data_root / OUTPUT_NAME)
    assert set(written["scene_id"].astype(str)) == {"B24", "B25"}
    assert len(written) == 4  # 2 buildings x 2 rows
