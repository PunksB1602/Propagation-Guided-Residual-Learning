#!/usr/bin/env python
"""Verify the rebuilt ICASSP 2025 maps against the archived records.

Run after re-extracting the raw dataset and re-running the documented
conversion and split commands (docs/RUN_COMMANDS.md). Checks:

1. structure: map counts per task and building, sample ids equal to the 32,750
   archived maps, files present;
2. split files: SHA-256 of every split CSV against all hashes recorded in the
   archived run summaries, plus the B1-B20 / B21-B25 membership;
3. map identifiers: evaluation maps equal those of the archived per-map records;
4. map files: SHA-256 of every map file against the archived distance-channel audit
   table (the converter writes deterministic files), and the per-file statistics of
   that audit (shape, transmitter, resolution, valid pixels, distance differences);
5. anchor masks: anchor and valid-pixel counts of every evaluation map for anchor
   seeds 11, 22 and 33 at 1%, against the archived per-map records;
6. evaluation: the four analytic baselines (log-distance, multi-wall, IDW,
   multi-wall residual IDW) recomputed with the pipeline's own evaluation function
   for the three seeds and compared metric by metric with the archived records,
   on the maps at positions S0 and S25 of every building/antenna/frequency group
   (``--baseline-maps all`` uses every evaluation map). IDW interpolates the anchor
   observations, so equal IDW metrics also confirm anchor positions and values.

Outputs go to ``--out-dir`` (default under the git-ignored ``data/smoke_r3``).
The base-map cache under the configured ``cache_root`` is filled as a side
effect, with the same files the experiment runs would write.
"""
from __future__ import annotations

import argparse
import contextlib
import io
import json
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List

_REPO = Path(__file__).resolve().parents[2]
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))

import joblib  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from tqdm import tqdm  # noqa: E402

from scripts.analysis.phycom_r3_common import (  # noqa: E402
    ANALYTIC_BASELINES,
    BUILDINGS,
    RATE,
    REPO_ROOT,
    SEEDS,
    SMOKE_ROOT,
    TASKS,
    TRAIN_BUILDINGS,
    compare_metric_tables,
    ensure_no_path_overrides,
    environment_record,
    load_run_config,
    positions_subset,
    read_per_sample,
    rel,
    relevant_settings,
    require_new_dir,
    sha256_file,
    write_json,
)

AUDIT_CSV = REPO_ROOT / "results/distance_channel_audit/distance_channel_per_file.csv"
AUDIT_FIELDS = (
    "height", "width", "tx_x", "tx_y", "resolution_m", "valid_pixels",
    "max_absolute_difference_m", "mean_absolute_difference_m",
    "mismatched_valid_pixels", "mismatch_fraction",
)
# The archived CSV stores floats in decimal text; allow only last-digit rounding.
AUDIT_FLOAT_TOLERANCE = 1.0e-12


# ---------------------------------------------------------------- workers
def _audit_one(folder: str, scene_path: str, min_distance_m: float, tolerance_m: float) -> Dict[str, Any]:
    """Per-file statistics as in scripts/analysis/audit_distance_channel.py (canonical candidate)."""
    from scripts.analysis.audit_distance_channel import geometric_distance, mismatch_metrics
    from scripts.analysis.phycom_r3_common import sha256_file as file_sha256

    path = Path(scene_path)
    with np.load(path, allow_pickle=False) as payload:
        stored = np.asarray(payload["distance_img"], dtype=np.float64)
        valid = np.asarray(payload["valid_mask"], dtype=bool)
        tx_xy = np.asarray(payload["tx_xy"], dtype=np.float64).reshape(-1)[:2]
        resolution_m = float(np.asarray(payload["resolution_m"]).reshape(-1)[0])
        sample_id = (str(np.asarray(payload["sample_id"]).reshape(-1)[0])
                     if "sample_id" in payload else path.stem)
    recomputed = geometric_distance(stored.shape, tx_xy, resolution_m, min_distance_m=min_distance_m)
    metrics = mismatch_metrics(stored, recomputed, valid, tolerance_m)
    return {
        "folder": folder, "sample_id": sample_id, "npz_sha256": file_sha256(path),
        "height": int(stored.shape[0]), "width": int(stored.shape[1]),
        "tx_x": float(tx_xy[0]), "tx_y": float(tx_xy[1]), "resolution_m": resolution_m,
        **metrics,
    }


def _baselines_one(row: Dict[str, Any], data_root: str, config: Dict[str, Any],
                   rate: float, seeds: List[int]) -> List[Dict[str, Any]]:
    """Analytic-baseline rows from the pipeline's own evaluation function."""
    from wallpath_pi.data.dataset import load_scene_npz, resolve_scene_path
    from wallpath_pi.training.pipeline import _evaluate_samples

    sample = load_scene_npz(resolve_scene_path(Path(data_root), str(row["scene_path"])), row=row)
    rows: List[Dict[str, Any]] = []
    for seed in seeds:
        sink = io.StringIO()
        with contextlib.redirect_stdout(sink), contextlib.redirect_stderr(sink):
            out, _payload = _evaluate_samples([sample], config, float(rate), int(seed), models={})
        rows.extend(out)
    return rows


def _anchor_counts_one(row: Dict[str, Any], data_root: str, min_anchors: int,
                       rate: float, seeds: List[int]) -> List[Dict[str, Any]]:
    """Anchor and valid-pixel counts exactly as in ``_prepare_sample``."""
    from wallpath_pi.data.dataset import load_scene_npz, resolve_scene_path
    from wallpath_pi.data.sparse import check_sparse_mask_validity, make_sparse_mask

    sample = load_scene_npz(resolve_scene_path(Path(data_root), str(row["scene_path"])), row=row)
    out: List[Dict[str, Any]] = []
    for seed in seeds:
        mask = make_sparse_mask(sample.valid_mask, sampling_rate=float(rate), seed=int(seed),
                                sample_id=sample.sample_id, min_points=int(min_anchors))
        check_sparse_mask_validity(mask, sample.valid_mask)
        fit = mask & sample.valid_mask & np.isfinite(sample.path_loss)
        out.append({"sample_id": sample.sample_id, "sparse_seed": int(seed),
                    "anchor_count": int(fit.sum()), "valid_count": int(sample.valid_mask.sum())})
    return out


def _parallel(fn, items, jobs: int, desc: str) -> list:
    tasks = (joblib.delayed(fn)(*args) for args in items)
    runner = joblib.Parallel(n_jobs=jobs, backend="loky", return_as="generator")
    return list(tqdm(runner(tasks), total=len(items), desc=desc, dynamic_ncols=True, mininterval=2.0))


# ---------------------------------------------------------------- checks
def archived_ids_by_folder() -> Dict[str, set]:
    """Sample ids of all 32,750 archived maps, per converted-data folder."""
    audit = pd.read_csv(AUDIT_CSV, usecols=["sample_id", "npz_path", "candidate"])
    audit = audit.loc[audit["candidate"] == "canonical_direct_pipeline"]
    folders = audit["npz_path"].map(lambda p: Path(str(p)).parent.parent.name)
    return {f: set(g.astype(str)) for f, g in audit["sample_id"].groupby(folders)}


def check_structure(spec, archived_ids: Dict[str, set]) -> Dict[str, Any]:
    root = spec.data_root
    out: Dict[str, Any] = {"data_root": rel(root)}
    manifest = root / "manifest.csv"
    if not manifest.is_file():
        out.update(ok=False, error="manifest.csv missing")
        return out
    df = pd.read_csv(manifest)
    scenes = sorted((root / "scenes").glob("*.npz"))
    per_building = Counter(df["scene_id"].astype(str))
    expected_buildings = {f"B{i}": spec.maps_per_building for i in range(1, 26)}
    paths = [Path(p) if Path(p).is_absolute() else (root / p) for p in df["scene_path"].astype(str)]
    missing = [str(p) for p in paths if not p.is_file()]
    out.update(
        manifest_rows=int(len(df)), expected_rows=spec.manifest_maps,
        npz_files=int(len(scenes)), unique_sample_ids=int(df["sample_id"].nunique()),
        maps_per_building_ok=dict(per_building) == expected_buildings,
        sample_ids_match_archived=set(df["sample_id"].astype(str)) == archived_ids.get(spec.folder, set()),
        missing_scene_files=len(missing),
    )
    out["ok"] = bool(
        len(df) == spec.manifest_maps == len(scenes) == df["sample_id"].nunique()
        and out["maps_per_building_ok"] and out["sample_ids_match_archived"] and not missing
    )
    return out


def recorded_split_hashes() -> Dict[tuple, Dict[str, List[str]]]:
    """{(folder, csv name): {sha256: [runs that recorded it]}} from all run summaries."""
    found: Dict[tuple, Dict[str, List[str]]] = {}
    for summary in sorted((REPO_ROOT / "results").rglob("run_summary.json")):
        try:
            fp = json.loads(summary.read_text(encoding="utf-8")).get("data_fingerprint") or {}
        except (OSError, json.JSONDecodeError):
            continue
        if not fp.get("data_root"):
            continue
        folder = Path(fp["data_root"]).name
        for key in ("train_csv", "val_csv", "eval_csv"):
            if fp.get(key) and fp.get(f"{key}_sha256"):
                name = Path(fp[key]).name
                runs = found.setdefault((folder, name), {}).setdefault(fp[f"{key}_sha256"], [])
                if rel(summary.parent) not in runs:
                    runs.append(rel(summary.parent))
    return found


def check_splits(spec, recorded) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    ok = True
    for name, buildings, n_expected in (("train_split.csv", TRAIN_BUILDINGS, spec.train_maps),
                                        ("val_split.csv", BUILDINGS, spec.eval_maps)):
        path = spec.data_root / name
        entry: Dict[str, Any] = {"path": rel(path)}
        if not path.is_file():
            entry.update(ok=False, error="missing")
            out[name] = entry
            ok = False
            continue
        df = pd.read_csv(path)
        digest = sha256_file(path)
        hashes = recorded.get((spec.folder, name), {})
        entry.update(
            sha256=digest, rows=int(len(df)), expected_rows=n_expected,
            buildings_ok=sorted(set(df["scene_id"].astype(str))) == sorted(buildings),
            recorded_hashes=len(hashes),
            recording_runs=sum(len(v) for v in hashes.values()),
        )
        # Task 2/3 training splits are never read by an archived run, so no hash exists.
        entry["matches_all_recorded"] = (set(hashes) == {digest}) if hashes else None
        entry["ok"] = bool(entry["rows"] == n_expected and entry["buildings_ok"]
                           and entry["matches_all_recorded"] is not False)
        ok &= entry["ok"]
        out[name] = entry
    out["ok"] = bool(ok)
    return out


def check_identifiers(spec, seeds) -> Dict[str, Any]:
    val = pd.read_csv(spec.data_root / "val_split.csv")
    ids = set(val["sample_id"].astype(str))
    out: Dict[str, Any] = {"rebuilt_eval_maps": len(ids)}
    ok = len(ids) == spec.eval_maps
    for seed in seeds:
        for label, path, methods in (
            ("canonical", spec.canonical_per_sample(seed), ANALYTIC_BASELINES),
            ("logdistance", spec.logdistance_per_sample(seed), ["logdistance_residual_extra"]),
        ):
            df = read_per_sample(path, methods=methods, seed=seed)
            archived = set(df["sample_id"].astype(str))
            same = archived == ids
            out[f"seed{seed}_{label}"] = {"archived_maps": len(archived), "identical": same, "source": rel(path)}
            ok &= same
    out["ok"] = bool(ok)
    return out


def check_distance_audit(task_ids, jobs: int) -> Dict[str, Any]:
    archived = pd.read_csv(AUDIT_CSV, usecols=["sample_id", "npz_path", "npz_sha256", "candidate", *AUDIT_FIELDS])
    archived = archived.loc[archived["candidate"] == "canonical_direct_pipeline"].copy()
    archived["folder"] = archived["npz_path"].map(lambda p: Path(str(p)).parent.parent.name)
    folders = {TASKS[t].folder for t in task_ids}
    archived = archived.loc[archived["folder"].isin(folders)]
    items = []
    for t in task_ids:
        spec = TASKS[t]
        manifest = pd.read_csv(spec.data_root / "manifest.csv")
        for value in manifest["scene_path"].astype(str):
            p = Path(value) if Path(value).is_absolute() else spec.data_root / value
            items.append((spec.folder, str(p.resolve()), 0.25, 1.0e-6))
    rebuilt = pd.DataFrame(_parallel(_audit_one, items, jobs, "distance-channel audit"))
    result = compare_metric_tables(
        archived[["folder", "sample_id", *AUDIT_FIELDS]],
        rebuilt[["folder", "sample_id", *AUDIT_FIELDS]],
        keys=["folder", "sample_id"], float_tolerance=AUDIT_FLOAT_TOLERANCE,
    )
    merged = archived.merge(rebuilt[["folder", "sample_id", "npz_sha256"]], on=["folder", "sample_id"],
                            suffixes=("_archived", "_rebuilt"))
    identical = int((merged["npz_sha256_archived"] == merged["npz_sha256_rebuilt"]).sum())
    result["files_with_identical_bytes"] = identical
    result["all_files_byte_identical"] = identical == len(archived) == len(rebuilt)
    result["ok"] = bool(result["ok"] and result["all_files_byte_identical"])
    return result


def check_anchor_counts(spec, seeds, jobs: int) -> Dict[str, Any]:
    config = load_run_config(spec.config)
    rows = pd.read_csv(config["_resolved_eval_csv"]).to_dict("records")
    items = [(row, config["_resolved_data_root"], int(config.get("min_anchors", 1)), RATE, list(seeds)) for row in rows]
    rebuilt = pd.DataFrame([r for chunk in _parallel(_anchor_counts_one, items, jobs, f"task {spec.task} anchor masks")
                            for r in chunk])
    out: Dict[str, Any] = {"maps": len(rows)}
    ok = True
    cols = ["sample_id", "anchor_count", "valid_count"]
    for seed in seeds:
        mine = rebuilt.loc[rebuilt["sparse_seed"] == seed, cols]
        for label, path, method in (("canonical", spec.canonical_per_sample(seed), "log_distance"),
                                    ("logdistance_control", spec.logdistance_per_sample(seed), "logdistance_residual_extra")):
            ref = read_per_sample(path, methods=[method], seed=seed)[cols]
            cmp = compare_metric_tables(ref, mine, keys=["sample_id"], float_tolerance=0.0)
            out[f"seed{seed}_vs_{label}"] = cmp
            ok &= cmp["ok"]
    out["ok"] = bool(ok)
    return out


def check_baselines(spec, seeds, jobs: int, tolerance: float, positions=None) -> Dict[str, Any]:
    config = load_run_config(spec.config)
    settings = relevant_settings(config)
    out: Dict[str, Any] = {"config": spec.config}
    settings_ok = True
    for seed in seeds:
        recorded = json.loads(spec.canonical_summary(seed).read_text(encoding="utf-8"))["config"]
        same = relevant_settings(recorded) == settings
        out[f"seed{seed}_settings_match_archived_run"] = same
        settings_ok &= same
    config["methods"] = list(ANALYTIC_BASELINES)
    eval_rows = pd.read_csv(config["_resolved_eval_csv"])
    if positions is not None:
        keep = set(positions_subset(eval_rows["sample_id"].astype(str), positions))
        eval_rows = eval_rows.loc[eval_rows["sample_id"].astype(str).isin(keep)]
    out["maps"] = int(len(eval_rows))
    out["map_rule"] = "all evaluation maps" if positions is None else f"positions {list(positions)} of every group"
    rows = eval_rows.to_dict("records")
    items = [(row, config["_resolved_data_root"], config, RATE, list(seeds)) for row in rows]
    rebuilt = pd.DataFrame([r for chunk in _parallel(_baselines_one, items, jobs, f"task {spec.task} baselines")
                            for r in chunk])
    ok = settings_ok
    for seed in seeds:
        archived = read_per_sample(spec.canonical_per_sample(seed), methods=ANALYTIC_BASELINES, seed=seed)
        archived = archived.loc[archived["sample_id"].astype(str).isin(set(eval_rows["sample_id"].astype(str)))]
        mine = rebuilt.loc[rebuilt["sparse_seed"] == seed]
        cmp = compare_metric_tables(archived, mine, keys=["sample_id", "method"], float_tolerance=tolerance)
        out[f"seed{seed}_vs_canonical"] = cmp
        ok &= cmp["ok"]
        # The log-distance residual control was evaluated on the same anchor masks.
        count_cols = ["sample_id", "anchor_count", "valid_count", "non_anchor_count"]
        ld = read_per_sample(spec.logdistance_per_sample(seed), methods=["logdistance_residual_extra"], seed=seed)
        ld = ld.loc[ld["sample_id"].astype(str).isin(set(eval_rows["sample_id"].astype(str)))]
        mine_ld = mine.loc[mine["method"] == "log_distance", count_cols]
        cmp_ld = compare_metric_tables(ld[count_cols], mine_ld, keys=["sample_id"], float_tolerance=0.0)
        out[f"seed{seed}_anchor_counts_vs_logdistance_control"] = cmp_ld
        ok &= cmp_ld["ok"]
    out["ok"] = bool(ok)
    return out


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Verify rebuilt ICASSP 2025 maps against archived records.")
    parser.add_argument("--out-dir", type=Path, default=SMOKE_ROOT / "verification" / "rebuilt_data")
    parser.add_argument("--tasks", type=int, nargs="+", default=[1, 2, 3], choices=[1, 2, 3])
    parser.add_argument("--seeds", type=int, nargs="+", default=list(SEEDS))
    parser.add_argument("--jobs", type=int, default=4)
    parser.add_argument("--tolerance-db", type=float, default=1.0e-6,
                        help="Largest accepted absolute difference of floating metrics (dB).")
    parser.add_argument("--skip-distance-audit", action="store_true")
    parser.add_argument("--skip-baselines", action="store_true")
    parser.add_argument("--baseline-maps", choices=["subset", "all"], default="subset",
                        help="Analytic baselines on positions S0 and S25 of every group (default) or on every map.")
    args = parser.parse_args(argv)
    ensure_no_path_overrides()
    if args.out_dir.exists():
        raise SystemExit(f"Output folder already exists, refusing to overwrite: {args.out_dir}")
    started = time.time()
    report: Dict[str, Any] = {
        "purpose": "rebuilt ICASSP 2025 data versus archived records",
        "environment": environment_record(),
        "tasks": args.tasks, "seeds": args.seeds, "rate": RATE,
        "tolerance_db": args.tolerance_db,
        "baseline_maps": args.baseline_maps,
    }
    recorded = recorded_split_hashes()
    archived_ids = archived_ids_by_folder()
    all_ok = True
    for t in args.tasks:
        spec = TASKS[t]
        section: Dict[str, Any] = {"structure": check_structure(spec, archived_ids)}
        if section["structure"]["ok"]:
            section["splits"] = check_splits(spec, recorded)
            section["identifiers"] = check_identifiers(spec, args.seeds)
        report[f"task{t}"] = section
        all_ok &= all(v.get("ok", False) for v in section.values())
        print(f"[task {t}] " + ", ".join(f"{k}={'OK' if v.get('ok') else 'FAIL'}" for k, v in section.items()), flush=True)
    if not all_ok:
        print(json.dumps({k: v for k, v in report.items() if k.startswith("task")}, indent=2, default=str))
        print("Structural checks failed; nothing was written and the content checks were not started.")
        return 1
    out_dir = require_new_dir(args.out_dir, "Output folder")
    write_json(out_dir / "report.json", report)
    if not args.skip_distance_audit:
        audit = check_distance_audit(args.tasks, args.jobs)
        report["distance_channel_audit"] = audit
        all_ok &= audit["ok"]
        print(f"[map files] {'OK' if audit['ok'] else 'FAIL'}: {audit['files_with_identical_bytes']} of "
              f"{audit['rebuilt_rows']} files byte-identical to the originals; audit statistics max difference "
              f"{audit['max_abs_difference']:.3g}", flush=True)
        write_json(out_dir / "report.json", report)
    for t in args.tasks:
        counts = check_anchor_counts(TASKS[t], args.seeds, args.jobs)
        report[f"task{t}"]["anchor_counts"] = counts
        all_ok &= counts["ok"]
        print(f"[task {t}] anchor and valid-pixel counts, {counts['maps']} maps x {len(args.seeds)} seeds: "
              f"{'OK' if counts['ok'] else 'FAIL'}", flush=True)
        write_json(out_dir / "report.json", report)
    if not args.skip_baselines:
        positions = None if args.baseline_maps == "all" else (0, 25)
        for t in args.tasks:
            res = check_baselines(TASKS[t], args.seeds, args.jobs, args.tolerance_db, positions)
            report[f"task{t}"]["analytic_baselines"] = res
            all_ok &= res["ok"]
            worst = max(v["max_abs_difference"] for v in res.values() if isinstance(v, dict))
            print(f"[task {t}] analytic baselines on {res['maps']} maps: {'OK' if res['ok'] else 'FAIL'} "
                  f"(max difference {worst:.3g} dB)", flush=True)
            write_json(out_dir / "report.json", report)
    report["all_ok"] = bool(all_ok)
    report["duration_minutes"] = round((time.time() - started) / 60.0, 1)
    write_json(out_dir / "report.json", report)
    print(("ALL CHECKS PASSED" if all_ok else "SOME CHECKS FAILED") + f"  -> {rel(out_dir / 'report.json')}")
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
