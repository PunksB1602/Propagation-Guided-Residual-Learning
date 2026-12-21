"""Shared helpers for the retrospective log-distance controls.

The helpers only read repository results and configurations. Scripts that use
them write to ``data/smoke_r3/`` (git-ignored) or to new result folders that
must not exist yet; nothing here modifies archived runs.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Sequence

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[2]
for _p in (str(REPO_ROOT), str(REPO_ROOT / "src")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from wallpath_pi.utils.config import load_config  # noqa: E402
from wallpath_pi.utils.paths import (  # noqa: E402
    resolve_cache_root,
    resolve_csv_path,
    resolve_data_root,
)

SEEDS = (11, 22, 33)
RATE = 0.01
BUILDINGS = tuple(f"B{i}" for i in range(21, 26))
TRAIN_BUILDINGS = tuple(f"B{i}" for i in range(1, 21))
SMOKE_ROOT = REPO_ROOT / "data" / "smoke_r3"
ANALYTIC_BASELINES = ("log_distance", "multi_wall", "idw", "multi_wall_residual_idw")

# Columns that identify a row or record provenance/derived deltas. Every other
# shared numeric column of two per-map tables is compared.
NON_METRIC_COLUMNS = frozenset({
    "method", "sparse_rate", "sparse_seed", "scene_id", "sample_id",
    "rmse_delta_vs_multi_wall", "rmse_delta_vs_direct_rf",
    "source_model_method", "train_source", "target_dataset", "retrained",
    "source_sparse_rate", "calibration_bias_db", "calibration_anchor_count",
})

_SAMPLE_ID = re.compile(r"^B(\d+)_Ant(\d+)_f(\d+)_S(\d+)$")


@dataclass(frozen=True)
class TaskSpec:
    task: int
    folder: str
    manifest_maps: int
    maps_per_building: int
    train_maps: int
    eval_maps: int
    # Configuration with the evaluation settings of the archived runs.
    config: str
    # Archived per-map records that contain the four analytic baselines.
    canonical_run: str
    # Archived per-map records of the log-distance residual control.
    logdistance_run: str

    @property
    def data_root(self) -> Path:
        return REPO_ROOT / "data" / self.folder

    def canonical_per_sample(self, seed: int) -> Path:
        return REPO_ROOT / self.canonical_run.format(seed=seed) / "per_sample_metrics.csv"

    def canonical_summary(self, seed: int) -> Path:
        return REPO_ROOT / self.canonical_run.format(seed=seed) / "run_summary.json"

    def logdistance_per_sample(self, seed: int) -> Path:
        return REPO_ROOT / self.logdistance_run.format(seed=seed) / "per_sample_metrics.csv"


TASKS: Dict[int, TaskSpec] = {
    1: TaskSpec(
        task=1, folder="icassp2025_indoor_converted_task1_full",
        manifest_maps=1250, maps_per_building=50, train_maps=1000, eval_maps=250,
        config="configs/config_phycom_logdistance_residual_seed11_r001.yaml",
        canonical_run="results/wallpath_pi_task1_final_seed{seed}_r001/run_1",
        logdistance_run="results/phycom_logdistance_residual_seed{seed}_r001/run_1",
    ),
    2: TaskSpec(
        task=2, folder="icassp2025_indoor_converted_task2_full",
        manifest_maps=3750, maps_per_building=150, train_maps=3000, eval_maps=750,
        config="configs/config_phycom_logdistance_task2_transfer.yaml",
        canonical_run="results/transfer_task1_to_task2_final_seed{seed}_r001",
        logdistance_run="results/phycom_logdistance_transfer_task2_seed{seed}_r001",
    ),
    3: TaskSpec(
        task=3, folder="icassp2025_indoor_converted_task3_full",
        manifest_maps=27750, maps_per_building=1110, train_maps=22200, eval_maps=5550,
        config="configs/config_phycom_logdistance_task3_transfer.yaml",
        canonical_run="results/transfer_task1_to_task3_final_seed{seed}_r001",
        logdistance_run="results/phycom_logdistance_transfer_task3_seed{seed}_r001",
    ),
}

# Settings that determine anchors, analytic baselines, features and metrics.
_SETTING_KEYS = (
    "material_ids", "min_distance_m", "baseline", "baseline_ridge_alpha",
    "min_anchors", "clip_min_db", "clip_max_db", "treat_clip_max_as_clipped",
    "feature_set",
)
_EVAL_SETTING_KEYS = ("high_wall_count_threshold", "min_region_pixels", "eval_chunk_size")


def ensure_no_path_overrides() -> None:
    """Refuse to run when environment variables would redirect data or results."""
    active = [k for k in ("WALLPATH_DATA_ROOT", "WALLPATH_RESULTS_ROOT") if os.environ.get(k)]
    if active:
        raise SystemExit(f"Unset {', '.join(active)} first; they redirect data or results.")


def rel(path: Path | str) -> str:
    """Repository-relative POSIX path for reports (absolute if outside)."""
    p = Path(path).resolve()
    try:
        return p.relative_to(REPO_ROOT).as_posix()
    except ValueError:
        return str(p)


def sha256_file(path: Path | str) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=False, default=_json_default) + "\n", encoding="utf-8")


def _json_default(value: Any) -> Any:
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, (np.bool_,)):
        return bool(value)
    if isinstance(value, Path):
        return str(value)
    raise TypeError(f"Not JSON serializable: {type(value)!r}")


def require_new_dir(path: Path, label: str) -> Path:
    """Create ``path``; refuse if it already exists (never overwrite outputs)."""
    path = Path(path)
    if path.exists():
        raise SystemExit(f"{label} already exists, refusing to overwrite: {path}")
    path.mkdir(parents=True)
    return path


def git_head() -> str:
    try:
        out = subprocess.run(["git", "rev-parse", "HEAD"], cwd=REPO_ROOT, capture_output=True, text=True, check=True)
        dirty = subprocess.run(["git", "status", "--porcelain"], cwd=REPO_ROOT, capture_output=True, text=True, check=True)
        return out.stdout.strip() + (" (uncommitted changes present)" if dirty.stdout.strip() else "")
    except Exception as exc:  # git is optional for the checks themselves
        return f"unavailable: {exc}"


def environment_record() -> Dict[str, str]:
    import joblib
    import sklearn
    return {
        "python": sys.version.split()[0],
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "scikit_learn": sklearn.__version__,
        "joblib": joblib.__version__,
        "git_head": git_head(),
    }


def load_run_config(config_path: Path | str) -> Dict[str, Any]:
    """Load a config and resolve paths exactly as ``run_experiment`` does."""
    config_path = (REPO_ROOT / config_path) if not Path(config_path).is_absolute() else Path(config_path)
    cfg = load_config(config_path)
    cfg["repo_root"] = str(REPO_ROOT)
    data_root = resolve_data_root(cfg["data_root"], repo_root=REPO_ROOT)
    cfg["_resolved_data_root"] = str(data_root)
    for key in ("train_csv", "val_csv"):
        cfg[f"_resolved_{key}"] = str(resolve_csv_path(data_root, cfg[key]))
    cfg["_resolved_eval_csv"] = str(resolve_csv_path(data_root, cfg.get("eval_csv", cfg["val_csv"])))
    if bool(cfg.get("cache_features", False)):
        cache_root = resolve_cache_root(cfg.get("cache_root"), repo_root=REPO_ROOT)
        cache_root.mkdir(parents=True, exist_ok=True)
        cfg["_resolved_cache_root"] = str(cache_root)
    return cfg


def relevant_settings(cfg: Dict[str, Any]) -> Dict[str, Any]:
    """Settings that fix anchors, priors, features and metric definitions."""
    eval_cfg = cfg.get("evaluation", {}) or {}
    out = {k: cfg.get(k) for k in _SETTING_KEYS}
    out.update({f"evaluation.{k}": eval_cfg.get(k) for k in _EVAL_SETTING_KEYS})
    return json.loads(json.dumps(out, sort_keys=True, default=str))


def parse_sample_id(sample_id: str) -> tuple[int, int, int, int]:
    match = _SAMPLE_ID.match(str(sample_id))
    if not match:
        raise ValueError(f"Unexpected sample id: {sample_id!r}")
    b, ant, f, s = (int(x) for x in match.groups())
    return b, ant, f, s


def positions_subset(sample_ids: Iterable[str], positions: Sequence[int]) -> List[str]:
    """Maps at the given transmitter positions in every building/antenna/frequency group.

    The rule is fixed in advance and does not look at any result. Each group
    must contribute exactly one map per requested position.
    """
    ids = sorted({str(s) for s in sample_ids})
    groups: Dict[tuple[int, int, int], List[str]] = {}
    for sid in ids:
        b, ant, f, s = parse_sample_id(sid)
        if s in positions:
            groups.setdefault((b, ant, f), []).append(sid)
    all_groups = {parse_sample_id(sid)[:3] for sid in ids}
    missing = sorted(g for g in all_groups if len(groups.get(g, [])) != len(positions))
    if missing:
        raise ValueError(f"Groups without every requested position: {missing[:5]}")
    return sorted(sid for members in groups.values() for sid in members)


def read_per_sample(path: Path, *, methods: Sequence[str] | None = None,
                    seed: int | None = None, rate: float = RATE) -> pd.DataFrame:
    if not Path(path).is_file():
        raise FileNotFoundError(path)
    df = pd.read_csv(path)
    keep = np.isclose(df["sparse_rate"].astype(float), float(rate))
    if seed is not None:
        keep &= df["sparse_seed"].astype(int) == int(seed)
    if methods is not None:
        keep &= df["method"].isin(list(methods))
    return df.loc[keep].copy()


def compare_metric_tables(
    archived: pd.DataFrame,
    rebuilt: pd.DataFrame,
    keys: Sequence[str],
    *,
    float_tolerance: float,
) -> Dict[str, Any]:
    """Compare every shared numeric metric column of two per-map tables.

    Count-like integer columns must match exactly; floating columns must agree
    within ``float_tolerance`` (NaN only matches NaN).
    """
    keys = list(keys)
    a = archived.set_index(keys).sort_index()
    b = rebuilt.set_index(keys).sort_index()
    result: Dict[str, Any] = {
        "archived_rows": int(len(a)),
        "rebuilt_rows": int(len(b)),
        "duplicate_keys": int(a.index.duplicated().sum() + b.index.duplicated().sum()),
    }
    missing_in_rebuilt = a.index.difference(b.index)
    missing_in_archived = b.index.difference(a.index)
    result["keys_missing_in_rebuilt"] = int(len(missing_in_rebuilt))
    result["keys_missing_in_archived"] = int(len(missing_in_archived))
    common = a.index.intersection(b.index)
    columns = [
        c for c in a.columns
        if c in b.columns and c not in NON_METRIC_COLUMNS
        and pd.api.types.is_numeric_dtype(a[c]) and pd.api.types.is_numeric_dtype(b[c])
    ]
    result["compared_columns"] = columns
    worst: Dict[str, float] = {}
    bad_cells = 0
    examples: List[Dict[str, Any]] = []
    for c in columns:
        x = a.loc[common, c].to_numpy(dtype=float)
        y = b.loc[common, c].to_numpy(dtype=float)
        both_nan = np.isnan(x) & np.isnan(y)
        diff = np.where(both_nan, 0.0, np.abs(x - y))
        diff = np.where(np.isnan(diff), np.inf, diff)
        integer_like = (pd.api.types.is_integer_dtype(a[c]) or c.endswith("_count")
                        or c in {"count", "unclipped_count", "mw_design_rank"})
        limit = 0.0 if integer_like else float(float_tolerance)
        worst[c] = float(diff.max()) if diff.size else 0.0
        bad = np.flatnonzero(diff > limit)
        bad_cells += int(bad.size)
        for i in bad[: max(0, 10 - len(examples))]:
            examples.append({"key": [str(v) for v in np.atleast_1d(common[i])], "column": c,
                             "archived": float(x[i]), "rebuilt": float(y[i])})
    result["max_abs_difference_by_column"] = worst
    result["max_abs_difference"] = max(worst.values()) if worst else 0.0
    result["cells_outside_tolerance"] = bad_cells
    result["examples"] = examples
    result["ok"] = bool(
        len(a) == len(b) and result["duplicate_keys"] == 0
        and result["keys_missing_in_rebuilt"] == 0 and result["keys_missing_in_archived"] == 0
        and bad_cells == 0 and columns
    )
    return result


DEFAULT_PLAN = REPO_ROOT / "scripts" / "phycom_r3_run_plan.json"
_TRAIN_KEYS = {"id", "kind", "method", "seed", "task", "config", "experiment_dir", "comparator", "comparator_method"}
_TRANSFER_KEYS = {"id", "kind", "method", "seed", "task", "source_run", "target_config", "out_dir",
                  "comparator", "comparator_method"}


def load_plan(path: Path | str = DEFAULT_PLAN) -> List[Dict[str, Any]]:
    """Load and validate a run plan (the committed plan or a smoke plan)."""
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    runs = list(payload["runs"])
    ids = [r["id"] for r in runs]
    if len(set(ids)) != len(ids):
        raise ValueError("Duplicate run ids in plan")
    sources = set()
    for r in runs:
        expected = _TRAIN_KEYS if r["kind"] == "train" else _TRANSFER_KEYS if r["kind"] == "transfer" else None
        if expected is None or set(r) - {"smoke"} != expected:
            raise ValueError(f"Malformed plan entry: {r.get('id')}")
        if r["kind"] == "train":
            sources.add(f"{r['experiment_dir']}/run_1")
        elif r["source_run"] not in sources:
            raise ValueError(f"{r['id']}: source run is not trained earlier in the plan")
    return runs

