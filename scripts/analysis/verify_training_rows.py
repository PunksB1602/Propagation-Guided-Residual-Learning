#!/usr/bin/env python
"""Rebuild the Task 1 source training rows and check them against saved ExtraTrees models.

The ExtraTrees estimators of this project use ``bootstrap=False``, so every tree
is grown on all training rows. For each checked tree the rebuilt rows are routed
through the stored splits, and the number of rows and the mean target in every
node must equal the stored node statistics. Equal statistics confirm the sampled
source pixels, the feature values that the splits use and the regression targets,
without retraining anything. The root node of every tree is checked as well.

Two modes:

* rebuild (default): rebuild the rows from the converted maps with the pipeline's
  own row builder, write a fingerprint JSON and check every ``--model``;
* ``--fingerprint``: skip the rebuild and check models against a fingerprint
  written earlier (metadata, hyperparameters and the root of every tree).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
import warnings
from pathlib import Path
from typing import Any, Dict, List

_REPO = Path(__file__).resolve().parents[2]
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))

import joblib  # noqa: E402
import numpy as np  # noqa: E402
from tqdm import tqdm  # noqa: E402

from scripts.analysis.phycom_r3_common import (  # noqa: E402
    ensure_no_path_overrides,
    environment_record,
    load_run_config,
    rel,
    write_json,
)
from wallpath_pi.training.pipeline import (  # noqa: E402
    _resolve_prepare_backend,
    _resolve_prepare_n_jobs,
    logdistance_no_wall_feature_names,
)
from wallpath_pi.utils.seed import seed_everything  # noqa: E402

# method -> (matrix, target, random-state offset); see _train_models_for_rate_seed.
METHODS = {
    "direct_extra_all_features": ("full", "observed_path_loss", 23),
    "wallpath_extra": ("full", "multiwall_residual", 31),
    "logdistance_residual_extra": ("log", "logdistance_residual", 31),
    "logdistance_residual_extra_no_wall": ("log_no_wall", "logdistance_residual", 31),
    "logdistance_direct_extra": ("log", "observed_path_loss", 31),
}
NODE_MEAN_TOLERANCE_DB = 1.0e-6
ROOT_MEAN_TOLERANCE_DB = 1.0e-6


def _rows_one(train_csv: str, data_root: str, index: int, config: Dict[str, Any],
              rate: float, seed: int, max_points: int):
    from wallpath_pi.data.dataset import WallPathManifest
    from wallpath_pi.training.pipeline import _prepare_train_sample_rows

    sample = WallPathManifest(train_csv, data_root).sample(index)
    return _prepare_train_sample_rows(sample, config, rate, seed, max_points)


def _array_digest(arr: np.ndarray) -> str:
    arr = np.ascontiguousarray(arr)
    head = f"{arr.dtype.str}|{arr.shape}|".encode("utf-8")
    return hashlib.sha256(head + arr.tobytes()).hexdigest()


def _target_stats(y: np.ndarray) -> Dict[str, float]:
    y64 = np.asarray(y, dtype=np.float64)
    return {"rows": int(y64.size), "mean": float(y64.mean()), "sum": float(y64.sum()),
            "min": float(y64.min()), "max": float(y64.max())}


def rebuild_rows(config: Dict[str, Any], jobs: int | None):
    rates = [float(r) for r in config.get("sparse_rates", [])]
    seeds = [int(s) for s in config.get("sparse_seeds", [])]
    if len(rates) != 1 or len(seeds) != 1:
        raise SystemExit("The config must contain exactly one sparse rate and one sparse seed.")
    rate, seed = rates[0], seeds[0]
    # The log-distance table methods make the row builder return both tables and
    # assert that the direct target equals the observed path loss.
    config = dict(config, methods=["logdistance_residual_extra", "logdistance_direct_extra"])
    max_points = int(config.get("max_train_points_per_sample", 1500))
    from wallpath_pi.data.dataset import WallPathManifest
    manifest = WallPathManifest(config["_resolved_train_csv"], config["_resolved_data_root"])
    n_jobs = int(jobs) if jobs else _resolve_prepare_n_jobs(config)
    calls = (joblib.delayed(_rows_one)(config["_resolved_train_csv"], config["_resolved_data_root"], i,
                                       config, rate, seed, max_points) for i in range(len(manifest)))
    parallel = joblib.Parallel(n_jobs=n_jobs, backend=_resolve_prepare_backend(config), return_as="generator")
    chunks = list(tqdm(parallel(calls), total=len(manifest), desc=f"rows seed={seed}", dynamic_ncols=True, mininterval=2.0))
    names = list(chunks[0][4])
    log_names = list(chunks[0][7])
    if any(list(c[4]) != names or list(c[7]) != log_names for c in chunks):
        raise SystemExit("Feature schema differs across source maps.")
    rows = {
        "full": np.concatenate([c[0] for c in chunks]),
        "observed_path_loss": np.concatenate([c[1] for c in chunks]),
        "multiwall_residual": np.concatenate([c[2] for c in chunks]),
        "log": np.concatenate([c[5] for c in chunks]),
        "logdistance_residual": np.concatenate([c[6] for c in chunks]),
    }
    no_wall = logdistance_no_wall_feature_names(log_names)
    rows["log_no_wall"] = rows["log"][:, [log_names.index(n) for n in no_wall]]
    schema = {"full": names, "log": log_names, "log_no_wall": no_wall}
    meta = {"sparse_rate": rate, "sparse_seed": seed, "train_maps": len(manifest),
            "max_train_points_per_sample": max_points, "seed": int(config.get("seed", 42))}
    return rows, schema, meta


def _load_model(path: Path):
    from sklearn.exceptions import InconsistentVersionWarning
    with warnings.catch_warnings():
        warnings.simplefilter("error", InconsistentVersionWarning)
        payload = joblib.load(path)
    if not isinstance(payload, dict) or "model" not in payload:
        raise SystemExit(f"{path} is not a WallPath-PI model payload.")
    return payload


def check_model(path: Path, *, schema, meta, params, targets, rows=None, trees="10") -> Dict[str, Any]:
    from sklearn.ensemble import ExtraTreesRegressor

    payload = _load_model(path)
    method = str(payload.get("method"))
    out: Dict[str, Any] = {"path": rel(path), "method": method}
    if method not in METHODS:
        out.update(ok=False, error=f"unsupported method {method}")
        return out
    matrix_key, target_key, offset = METHODS[method]
    model = payload["model"]
    names = [str(n) for n in payload.get("feature_names") or []]
    et = params.get("extra_trees", {}) or {}
    checks = {
        "is_extratrees": isinstance(model, ExtraTreesRegressor),
        "sparse_rate": bool(np.isclose(float(payload.get("sparse_rate")), meta["sparse_rate"])),
        "sparse_seed": int(payload.get("sparse_seed")) == meta["sparse_seed"],
        "feature_names": names == list(schema[matrix_key]),
        "no_multiwall_channels": (matrix_key == "full")
        or not ({"multi_wall_pred_db", "multi_wall_residual_idw_pred_db"} & set(names)),
        "random_state": model.random_state == meta["seed"] + meta["sparse_seed"] + offset,
        "n_estimators": model.n_estimators == int(et.get("n_estimators")),
        "max_depth": model.max_depth == int(et.get("max_depth")),
        "min_samples_leaf": model.min_samples_leaf == int(et.get("min_samples_leaf")),
        "bootstrap_false": model.bootstrap is False,
        "n_features_in": int(model.n_features_in_) == len(schema[matrix_key]),
    }
    expected = targets[target_key]
    root_counts = np.array([t.tree_.n_node_samples[0] for t in model.estimators_])
    root_means = np.array([t.tree_.value[0, 0, 0] for t in model.estimators_])
    checks["root_rows_all_trees"] = bool((root_counts == expected["rows"]).all())
    checks["root_mean_all_trees"] = bool(np.abs(root_means - expected["mean"]).max() <= ROOT_MEAN_TOLERANCE_DB)
    out["root_rows"] = int(root_counts[0])
    out["root_mean_db"] = float(root_means[0])
    out["expected_target"] = {"name": target_key, **expected}
    if rows is not None:
        X = rows[matrix_key]
        y = np.asarray(rows[target_key], dtype=np.float64)
        n_trees = len(model.estimators_)
        picked = list(range(n_trees)) if str(trees) == "all" else sorted(
            {int(round(i)) for i in np.linspace(0, n_trees - 1, min(int(trees), n_trees))})
        worst_mean, count_ok = 0.0, True
        for i in tqdm(picked, desc=f"nodes {method}", dynamic_ncols=True, leave=False):
            tree = model.estimators_[i]
            n_nodes = int(tree.tree_.node_count)
            indicator = tree.decision_path(X)  # CSR: row -> nodes on its path
            node_ids = indicator.indices
            counts = np.bincount(node_ids, minlength=n_nodes)
            sums = np.bincount(node_ids, weights=np.repeat(y, np.diff(indicator.indptr)), minlength=n_nodes)
            count_ok &= bool(np.array_equal(counts, tree.tree_.n_node_samples))
            means = sums / np.maximum(counts, 1)
            worst_mean = max(worst_mean, float(np.abs(means - tree.tree_.value[:, 0, 0]).max()))
        checks["node_counts_checked_trees"] = count_ok
        checks["node_means_checked_trees"] = worst_mean <= NODE_MEAN_TOLERANCE_DB
        out["checked_trees"] = picked
        out["max_node_mean_difference_db"] = worst_mean
    out["checks"] = checks
    out["ok"] = all(checks.values())
    return out


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Check saved ExtraTrees models against rebuilt training rows.")
    parser.add_argument("--config", type=Path, required=True, help="Task 1 source config with one rate and one seed.")
    parser.add_argument("--model", type=Path, action="append", default=[], help="Saved model payload (repeatable).")
    parser.add_argument("--trees", default="10", help="Trees with full node checks: a number or 'all'.")
    parser.add_argument("--fingerprint-out", type=Path, help="Write the rebuilt-row fingerprint here (rebuild mode).")
    parser.add_argument("--fingerprint", type=Path, help="Check models against this fingerprint instead of rebuilding.")
    parser.add_argument("--report", type=Path, required=True, help="JSON report (must not exist).")
    parser.add_argument("--jobs", type=int, default=None, help="Preparation workers (default: config prepare_n_jobs).")
    args = parser.parse_args(argv)
    ensure_no_path_overrides()
    if args.report.exists():
        raise SystemExit(f"Report exists, refusing to overwrite: {args.report}")
    if args.fingerprint_out and args.fingerprint_out.exists():
        raise SystemExit(f"Fingerprint exists, refusing to overwrite: {args.fingerprint_out}")
    if bool(args.fingerprint) == bool(args.fingerprint_out):
        raise SystemExit("Use exactly one of --fingerprint-out (rebuild) or --fingerprint (no rebuild).")
    started = time.time()
    config = load_run_config(args.config)
    seed_everything(int(config.get("seed", 42)), deterministic=bool(config.get("deterministic", True)),
                    num_threads=config.get("num_threads"))
    params = config.get("model_params", {}) or {}
    rows = None
    if args.fingerprint:
        fp = json.loads(args.fingerprint.read_text(encoding="utf-8"))
        if fp["config_settings"]["sparse_seed"] != int(config["sparse_seeds"][0]):
            raise SystemExit("Fingerprint seed differs from the config seed.")
        schema, meta, targets = fp["schema"], fp["config_settings"], fp["targets"]
    else:
        rows, schema, meta = rebuild_rows(config, args.jobs)
        targets = {k: _target_stats(rows[k]) for k in ("observed_path_loss", "multiwall_residual", "logdistance_residual")}
        fingerprint = {
            "purpose": "Task 1 source training rows rebuilt from the converted maps",
            "config": rel(args.config),
            "config_settings": meta,
            "schema": schema,
            "targets": targets,
            "array_sha256": {k: _array_digest(v) for k, v in rows.items()},
            "environment": environment_record(),
        }
        write_json(args.fingerprint_out, fingerprint)
        print(f"[rows] {targets['observed_path_loss']['rows']:,} rows from {meta['train_maps']} maps "
              f"-> {rel(args.fingerprint_out)}", flush=True)
    results: List[Dict[str, Any]] = []
    for path in args.model:
        res = check_model(path, schema=schema, meta=meta, params=params, targets=targets, rows=rows, trees=args.trees)
        results.append(res)
        failed = [k for k, v in res.get("checks", {}).items() if not v]
        print(f"[model] {res['method']}: {'OK' if res['ok'] else 'FAIL'}"
              + (f" (failed: {', '.join(failed)})" if failed else ""), flush=True)
    ok = all(r["ok"] for r in results)
    write_json(args.report, {
        "config": rel(args.config), "mode": "fingerprint" if args.fingerprint else "rebuild",
        "fingerprint": rel(args.fingerprint or args.fingerprint_out),
        "models": results, "all_ok": ok,
        "duration_minutes": round((time.time() - started) / 60.0, 1),
        "environment": environment_record(),
    })
    print(("ALL MODEL CHECKS PASSED" if ok else "SOME MODEL CHECKS FAILED") if results else "No models given.")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
