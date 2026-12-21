#!/usr/bin/env python
"""Post-run checks for the retrospective log-distance controls.

For every run of the plan whose output exists, confirm that it was produced as
frozen in the protocol and that the matched comparison is like for like:

* frozen inputs: configuration file hash, all ``src/`` file hashes and split-file
  hashes recorded by the run equal the current files and the archived runs;
* training runs: exactly ``run_1``; one saved model with the expected method,
  rate, seed, feature schema (taken from the archived feature-importance files),
  ExtraTrees settings and random state; per-map anchor, valid-pixel and
  log-distance baseline values equal those of the matched archived run;
  optionally the root node of every tree against the rebuilt-row fingerprint and
  against archived models trained on the same rows;
* transfer runs: frozen source model (``retrained`` false), no anchor overwrite,
  the planned source run and target config, one method, the expected maps and
  anchor counts equal to the matched archived transfer.
"""
from __future__ import annotations

import argparse
import json
import sys
import warnings
from pathlib import Path
from typing import Any, Dict, List

_REPO = Path(__file__).resolve().parents[2]
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))

import joblib  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from scripts.analysis.phycom_r3_common import (  # noqa: E402
    DEFAULT_PLAN,
    RATE,
    REPO_ROOT,
    compare_metric_tables,
    environment_record,
    load_plan,
    read_per_sample,
    rel,
    write_json,
)
from wallpath_pi.utils.config import load_config  # noqa: E402
from wallpath_pi.utils.hashing import directory_file_hashes  # noqa: E402

FEATURE_SOURCES = {
    "logdistance_direct_extra": ("results/phycom_logdistance_residual_seed11_r001/run_1/feature_importances.csv",
                                 "logdistance_residual_extra"),
    "logdistance_residual_extra_no_wall": ("results/phycom_logdistance_no_wall_seed11_r001/run_1/feature_importances.csv",
                                           "logdistance_residual_extra_no_wall"),
}
TARGET_OF = {"logdistance_direct_extra": "observed_path_loss",
             "logdistance_residual_extra_no_wall": "logdistance_residual"}
# Archived models grown on the same rows and target as the new model.
SAME_ROWS_AND_TARGET = {
    ("logdistance_direct_extra", 22): "seed22/wallpath_pi_task1_final_seed22_r001/run_1/models/direct_extra_all_features_rate_0p01_seed_22.joblib",
    ("logdistance_residual_extra_no_wall", 22): "seed22/phycom_logdistance_residual_seed22_r001/run_1/models/logdistance_residual_extra_rate_0p01_seed_22.joblib",
}
TOL_DB = 1.0e-6


def _abs(path: str) -> Path:
    p = Path(path)
    return p if p.is_absolute() else (REPO_ROOT / p)


def _load_model(path: Path):
    from sklearn.exceptions import InconsistentVersionWarning
    with warnings.catch_warnings():
        warnings.simplefilter("error", InconsistentVersionWarning)
        return joblib.load(path)


def _content_hashes(path: Path) -> set:
    """SHA-256 of the file with LF and with CRLF line endings (same content)."""
    import hashlib
    lf = Path(path).read_bytes().replace(b"\r\n", b"\n")
    return {hashlib.sha256(lf).hexdigest(), hashlib.sha256(lf.replace(b"\n", b"\r\n")).hexdigest()}


def _source_manifest_matches(summary: Dict[str, Any]) -> bool:
    """Every src file recorded by the run has the same content now, and no file was added."""
    src = REPO_ROOT / "src"
    recorded = {r["path"]: r["sha256"] for r in summary.get("source_manifest", [])}
    current = {r["path"] for r in directory_file_hashes(src)}
    return bool(recorded) and set(recorded) == current and all(
        sha in _content_hashes(src / p) for p, sha in recorded.items())


def _expected_rows(config_path: Path) -> int:
    cfg = load_config(config_path)
    data_root = Path(cfg["data_root"])
    data_root = data_root if data_root.is_absolute() else (REPO_ROOT / data_root)
    eval_csv = Path(cfg.get("eval_csv", cfg["val_csv"]))
    eval_csv = eval_csv if eval_csv.is_absolute() else data_root / eval_csv
    return int(len(pd.read_csv(eval_csv)))


def _matched_counts(entry, rows: pd.DataFrame, comparator_csv: Path) -> Dict[str, Any]:
    cols = ["sample_id", "anchor_count", "valid_count", "non_anchor_count"]
    ref = read_per_sample(comparator_csv, methods=[entry["comparator_method"]], seed=entry["seed"])
    ref = ref.loc[ref["sample_id"].isin(set(rows["sample_id"]))]
    return compare_metric_tables(ref[cols], rows[cols], keys=["sample_id"], float_tolerance=0.0)


def check_train(entry, fingerprints: Path | None, archived: Path | None) -> Dict[str, Any]:
    exp = _abs(entry["experiment_dir"])
    runs = sorted(p.name for p in exp.glob("run_*")) if exp.exists() else []
    if not runs:
        return {"status": "not run"}
    c: Dict[str, Any] = {"only_run_1": runs == ["run_1"]}
    run = exp / "run_1"
    summary = json.loads((run / "run_summary.json").read_text(encoding="utf-8"))
    cfg_path = _abs(entry["config"])
    c["completed"] = summary.get("status") == "completed"
    c["config_hash"] = summary["config_fingerprint"].get("config_sha256") in _content_hashes(cfg_path)
    c["source_files_frozen"] = _source_manifest_matches(summary)
    cmp_summary = json.loads((_abs(entry["comparator"]) / "run_summary.json").read_text(encoding="utf-8"))
    if not entry.get("smoke"):
        for key in ("train_csv_sha256", "val_csv_sha256", "eval_csv_sha256"):
            c[f"split_{key}"] = summary["data_fingerprint"].get(key) == cmp_summary["data_fingerprint"].get(key)
    method, seed = entry["method"], int(entry["seed"])
    models = sorted((run / "models").glob("*.joblib"))
    expected_name = f"{method}_rate_{str(RATE).replace('.', 'p')}_seed_{seed}.joblib"
    c["one_model_file"] = [m.name for m in models] == [expected_name]
    out: Dict[str, Any] = {"run": rel(run)}
    if c["one_model_file"]:
        payload = _load_model(models[0])
        model = payload["model"]
        fi_path, fi_method = FEATURE_SOURCES[method]
        fi = pd.read_csv(REPO_ROOT / fi_path)
        expected_features = fi.loc[fi["method"] == fi_method, "feature"].tolist()
        cfg = load_config(cfg_path)
        params = (cfg.get("model_params") or {}).get("extra_trees") or {}
        c["payload_metadata"] = (payload.get("method") == method and int(payload.get("sparse_seed")) == seed
                                 and bool(np.isclose(float(payload.get("sparse_rate")), RATE)))
        c["feature_schema"] = list(payload.get("feature_names") or []) == expected_features
        c["random_state"] = model.random_state == int(cfg.get("seed", 42)) + seed + 31
        c["tree_settings"] = (model.n_estimators == int(params["n_estimators"])
                              and model.max_depth == int(params["max_depth"])
                              and model.min_samples_leaf == int(params["min_samples_leaf"])
                              and model.bootstrap is False)
        roots = [(int(t.tree_.n_node_samples[0]), float(t.tree_.value[0, 0, 0])) for t in model.estimators_]
        out["root_rows"], out["root_mean_db"] = roots[0]
        # Smoke runs use a few maps, so their rows differ from the full fingerprints.
        fp_path = (fingerprints / f"training_rows_seed{seed}.json") if fingerprints and not entry.get("smoke") else None
        if fp_path is not None and fp_path.is_file():
            target = json.loads(fp_path.read_text(encoding="utf-8"))["targets"][TARGET_OF[method]]
            c["roots_match_rebuilt_rows"] = all(n == target["rows"] and abs(v - target["mean"]) <= TOL_DB
                                                for n, v in roots)
        ref_rel = None if entry.get("smoke") else SAME_ROWS_AND_TARGET.get((method, seed))
        if archived is not None and ref_rel and (archived / ref_rel).is_file():
            ref = _load_model(archived / ref_rel)["model"].estimators_[0].tree_
            c["root_matches_archived_same_rows_model"] = all(
                n == int(ref.n_node_samples[0]) and abs(v - float(ref.value[0, 0, 0])) <= TOL_DB for n, v in roots)
            out["archived_same_rows_model"] = ref_rel
    per = read_per_sample(run / "per_sample_metrics.csv")
    c["methods"] = sorted(per["method"].unique()) == sorted(["log_distance", method])
    rows = per.loc[per["method"] == method]
    c["maps"] = len(rows) == _expected_rows(cfg_path) and rows["sample_id"].is_unique
    comparator_csv = _abs(entry["comparator"]) / "per_sample_metrics.csv"
    counts = _matched_counts(entry, rows, comparator_csv)
    c["anchor_counts_match_comparator"] = counts["ok"]
    ld_new = per.loc[per["method"] == "log_distance"]
    ld_ref = read_per_sample(comparator_csv, methods=["log_distance"], seed=seed)
    ld_ref = ld_ref.loc[ld_ref["sample_id"].isin(set(ld_new["sample_id"]))]
    ld_cmp = compare_metric_tables(ld_ref, ld_new, keys=["sample_id"], float_tolerance=TOL_DB)
    c["log_distance_baseline_matches_comparator"] = ld_cmp["ok"]
    out["log_distance_max_difference_db"] = ld_cmp["max_abs_difference"]
    out.update(status="ok" if all(c.values()) else "FAIL", checks=c)
    return out


def check_transfer(entry) -> Dict[str, Any]:
    out_dir = _abs(entry["out_dir"])
    if not (out_dir / "run_summary.json").is_file():
        return {"status": "not run" if not out_dir.exists() else "FAIL (incomplete output folder)"}
    summary = json.loads((out_dir / "run_summary.json").read_text(encoding="utf-8"))
    extra, info = summary.get("extra", {}), summary.get("dataset_info", {})
    seed, method = int(entry["seed"]), entry["method"]
    target_cfg = _abs(entry["target_config"])
    c: Dict[str, Any] = {
        "completed": summary.get("status") == "completed",
        "frozen_source_model": extra.get("retrained") is False,
        "no_anchor_overwrite": (extra.get("bias_calibration") or {}).get("anchor_prediction_overwrite") is False,
        "planned_source_run": Path(extra.get("train_source_run", "")).resolve() == _abs(entry["source_run"]).resolve(),
        "planned_target_config": Path(extra.get("target_config", "")).resolve() == target_cfg.resolve(),
        "config_hash": summary["config_fingerprint"].get("config_sha256") in _content_hashes(target_cfg),
        "source_files_frozen": _source_manifest_matches(summary),
        "rate_and_seed": (extra.get("evaluated_sparse_rates") == [RATE] and extra.get("evaluated_sparse_seeds") == [seed]
                          and extra.get("source_model_sparse_rate") == RATE),
        "one_method": info.get("methods") == [method],
        "no_models_written": not (out_dir / "models").exists(),
    }
    comparator = _abs(entry["comparator"])
    if not entry.get("smoke"):
        cmp_summary = json.loads((comparator / "run_summary.json").read_text(encoding="utf-8"))
        c["split_eval_csv_sha256"] = (summary["data_fingerprint"].get("eval_csv_sha256")
                                      == cmp_summary["data_fingerprint"].get("eval_csv_sha256"))
    per = read_per_sample(out_dir / "per_sample_metrics.csv")
    rows = per.loc[per["method"] == method]
    c["only_planned_method_rows"] = len(rows) == len(per)
    c["maps"] = len(rows) == _expected_rows(target_cfg) == int(info.get("eval_samples", -1)) and rows["sample_id"].is_unique
    c["anchor_counts_match_comparator"] = _matched_counts(entry, rows, comparator / "per_sample_metrics.csv")["ok"]
    return {"run": rel(out_dir), "status": "ok" if all(c.values()) else "FAIL", "checks": c}


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Post-run checks of the log-distance control runs.")
    parser.add_argument("--plan", type=Path, default=DEFAULT_PLAN)
    parser.add_argument("--fingerprint-dir", type=Path, default=None,
                        help="Folder with training_rows_seed{S}.json written by verify_training_rows.py.")
    parser.add_argument("--archived-models", type=Path, default=None,
                        help="Folder with the extracted archived models (seedNN/... layout).")
    parser.add_argument("--report", type=Path, default=None, help="Optional JSON report (must not exist).")
    parser.add_argument("--require-all", action="store_true", help="Fail when a planned run has not been run.")
    args = parser.parse_args(argv)
    if args.report and args.report.exists():
        raise SystemExit(f"Report exists, refusing to overwrite: {args.report}")
    results: List[Dict[str, Any]] = []
    for entry in load_plan(args.plan):
        res = (check_train(entry, args.fingerprint_dir, args.archived_models) if entry["kind"] == "train"
               else check_transfer(entry))
        res["id"] = entry["id"]
        results.append(res)
        failed = [k for k, v in res.get("checks", {}).items() if not v]
        print(f"{entry['id']:<24} {res['status']}" + (f"  failed: {', '.join(failed)}" if failed else ""), flush=True)
    done = [r for r in results if r["status"] != "not run"]
    ok = bool(done) and all(r["status"] == "ok" for r in done) and (
        not args.require_all or len(done) == len(results))
    if args.report:
        write_json(args.report, {"plan": rel(args.plan), "runs": results, "all_ok": ok,
                                 "environment": environment_record()})
    print(f"{len(done)}/{len(results)} runs present; " + ("ALL PRESENT RUNS PASS" if ok else "CHECKS FAILED"))
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
