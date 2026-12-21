#!/usr/bin/env python
"""Zero-parameter cross-task transfer evaluation for WallPath-PI.

Evaluate models that were *already trained* in a completed source run on a
different converted target dataset, without any retraining or fine-tuning. This
answers "how well do Task-1-trained models reconstruct Task-2 / Task-3 radio
maps from sparse anchors?".

Transfer protocol
-----------------
* The frozen source models live under ``<source-run>/models/*.joblib``; each
  artifact stores the fitted estimator, the exact ``feature_names`` it consumes,
  and the ``(method, sparse_rate, sparse_seed)`` it was trained at.
* The target dataset (``--target-config``) is loaded through the *same* feature
  pipeline. Target sparse anchors are simulated from the target dense path-loss
  map (sparse radio-map reconstruction is the task, so anchor observations are
  legitimate inputs); the dense target map is used only to score metrics.
* Non-trained analytic baselines (``log_distance``, ``multi_wall``, ``idw``,
  ``multi_wall_residual_idw``) are recomputed directly on the target data.
* Nothing is retrained. ``run_summary.json`` records ``retrained = false`` and
  the train source / target dataset for unambiguous provenance.

CLI
---
python scripts/analysis/evaluate_transfer.py \
    --source-run <run-dir-containing-models> \
    --target-config configs/config_icassp2025_task2_transfer_unseen_buildings.yaml \
    --out-dir results/transfer/task1_to_task2

``<run-dir-containing-models>`` must be a locally generated run directory that
contains ``models/*.joblib``; the compact tracked evidence runs do not carry
them. See ``docs/RUN_COMMANDS.md`` for a command that locates such a run
automatically.

Optional ``--methods``, ``--sparse-rates`` and ``--sparse-seeds`` override the
defaults (source ML methods + baselines; rates/seeds present in the source
models). By default, model and target sparse rates are matched, preserving the
submitted protocol; a missing model is skipped with a warning.

``--source-sparse-rate`` selects one saved source-training rate for every target
rate in ``--sparse-rates``. This enables fixed-source anchor-rate sensitivity.
In this explicit mode, every requested learned model must exist at the source
rate for every target seed; otherwise the run fails before evaluation.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import joblib
import numpy as np
import pandas as pd
import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "src"))

from wallpath_pi.data.dataset import WallPathManifest
from wallpath_pi.evaluation.metrics import aggregate_metric_rows
from wallpath_pi.training.pipeline import (
    CALIBRATED_RESIDUAL_METHODS,
    BIAS_CALIBRATED_DIRECT_METHODS,
    BIAS_CROSSFIT_DIRECT_METHODS,
    GEOMETRY_DIRECT_METHODS,
    SPARSE_ANCHOR_DIRECT_METHODS,
    _evaluate_samples,
    _prepare_sample,
    _logdistance_residual_table,
    LOGDISTANCE_DIRECT_METHODS,
    LOGDISTANCE_TABLE_METHODS,
    logdistance_no_wall_feature_names,
    calibration_feature_names,
    feature_group_columns,
    geometry_feature_names,
    is_ablation_method,
    sparse_anchor_feature_names,
)
from wallpath_pi.utils.config import load_config
from wallpath_pi.utils.paths import resolve_cache_root, resolve_csv_path, resolve_data_root
from wallpath_pi.utils.plotter import plot_model_comparison, plot_sparse_curves
from wallpath_pi.utils.run_summary import create_run_summary
from wallpath_pi.utils.seed import seed_everything

# Analytic baselines recomputed on the target data (no joblib artifact needed).
NON_TRAINED_BASELINES: Tuple[str, ...] = (
    "log_distance",
    "multi_wall",
    "idw",
    "multi_wall_residual_idw",
)

# Presentation order for learned (transferred) methods.
ML_METHOD_ORDER: Tuple[str, ...] = (
    "direct_rf_geometry",
    "direct_rf_sparse_anchor",
    "direct_rf_all_features",
    "direct_extra_all_features",
    "direct_rf_all_features_bias_calibrated",
    "direct_extra_all_features_bias_calibrated",
    "direct_rf_all_features_bias_crossfit",
    "direct_extra_all_features_bias_crossfit",
    "wallpath_rf",
    "wallpath_extra",
    "wallpath_extra_no_mw_channels",
    "logdistance_residual_extra",
    "logdistance_residual_extra_no_wall",
    "logdistance_direct_extra",
    "wallpath_calibrated",
)


def _round_rate(rate: float) -> float:
    return round(float(rate), 9)


def model_filename(method: str, rate: float, seed: int) -> str:
    """Source-run model filename for a ``(method, rate, seed)`` (inverse of training)."""
    return f"{method}_rate_{str(rate).replace('.', 'p')}_seed_{int(seed)}.joblib"


def parse_model_filename(stem: str) -> Optional[Tuple[str, float, int]]:
    """Parse a ``<method>_rate_<rate>_seed_<seed>`` stem into ``(method, rate, seed)``.

    Method names may contain underscores; the ``_rate_`` / ``_seed_`` separators
    are unambiguous because no built-in method name contains them. Returns
    ``None`` when the stem does not match the expected pattern.
    """
    s = str(stem)
    if "_rate_" not in s or "_seed_" not in s:
        return None
    method, _, rest = s.partition("_rate_")
    ratep, _, seedp = rest.partition("_seed_")
    if not method or not ratep or not seedp:
        return None
    try:
        rate = float(ratep.replace("p", "."))
        seed = int(seedp)
    except ValueError:
        return None
    return method, rate, seed


def discover_source_models(models_dir: Path) -> Dict[Tuple[str, float, int], Path]:
    """Index ``models_dir`` as ``{(method, rate, seed): path}`` from filenames."""
    index: Dict[Tuple[str, float, int], Path] = {}
    for path in sorted(Path(models_dir).glob("*.joblib")):
        parsed = parse_model_filename(path.stem)
        if parsed is None:
            continue
        method, rate, seed = parsed
        index[(method, _round_rate(rate), int(seed))] = path
    return index


def resolve_feature_names(
    meta_names: Optional[Sequence[str]],
    method: str,
    full_names: Sequence[str],
    feature_groups_by_method: Optional[Dict[str, Sequence[str]]] = None,
) -> List[str]:
    """Feature columns a source model expects, preferring the saved names.

    When the artifact stored ``feature_names`` they are authoritative. Otherwise
    the exact per-method selection used during training is reproduced from the
    target table's full feature names, so the transferred model receives the same
    columns it was fit on.
    """
    if meta_names:
        return [str(n) for n in meta_names]
    m = str(method)
    full = [str(n) for n in full_names]
    if m in GEOMETRY_DIRECT_METHODS:
        return geometry_feature_names(full)
    if m in SPARSE_ANCHOR_DIRECT_METHODS:
        return sparse_anchor_feature_names(full)
    if m in CALIBRATED_RESIDUAL_METHODS:
        return calibration_feature_names(full)
    if is_ablation_method(m):
        groups = (feature_groups_by_method or {}).get(m)
        return feature_group_columns(full, groups) if groups else list(full)
    # All-feature direct (RF / Extra Trees) and residual learners use everything.
    return list(full)


def load_source_config(source_run: Path) -> Tuple[Optional[Dict], str]:
    """Best-effort load of the source run's config for labelling/metadata.

    Prefers ``resolved_config.yaml`` (a nested snapshot, loadable like any
    config), then falls back to the flattened ``config`` block inside
    ``run_summary.json``. Returns ``(config_or_none, origin)``.
    """
    source_run = Path(source_run)
    rc = source_run / "resolved_config.yaml"
    if rc.exists():
        try:
            return load_config(rc), "resolved_config.yaml"
        except Exception:
            try:
                raw = yaml.safe_load(rc.read_text(encoding="utf-8")) or {}
                exp = (raw.get("experiment", {}) or {}).get("experiment_name")
                return {"_full_config": raw, "experiment_name": exp}, "resolved_config.yaml(raw)"
            except Exception:
                pass
    rs = source_run / "run_summary.json"
    if rs.exists():
        try:
            data = json.loads(rs.read_text(encoding="utf-8"))
            cfg = dict(data.get("config") or {})
            cfg.setdefault("experiment_name", data.get("experiment_name"))
            return cfg, "run_summary.json"
        except Exception:
            pass
    return None, "none"


def _ordered_ml(methods) -> List[str]:
    return sorted(
        {str(m) for m in methods},
        key=lambda m: (ML_METHOD_ORDER.index(m) if m in ML_METHOD_ORDER else len(ML_METHOD_ORDER), m),
    )


def evaluate_transfer(
    source_run: Path,
    target_config: Path,
    out_dir: Path,
    methods: Optional[Sequence[str]] = None,
    sparse_rates: Optional[Sequence[float]] = None,
    sparse_seeds: Optional[Sequence[int]] = None,
    source_sparse_rate: Optional[float] = None,
    bias_crossfit_folds: int = 3,
    anchor_noise_sigma_db: Optional[float] = None,
    anchor_noise_realization_seed: int = 0,
) -> Path:
    """Run frozen learned-model transfer and write the result artifacts. Target-map sparse anchors may fit analytic baseline and anchor-derived components, but learned estimator weights are not updated."""
    started = time.time()
    started_at = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    source_run = Path(source_run).expanduser().resolve()
    target_config = Path(target_config).expanduser().resolve()
    out_dir = Path(out_dir).expanduser().resolve()

    if anchor_noise_sigma_db is not None:
        sigma = float(anchor_noise_sigma_db)
        if not np.isfinite(sigma) or sigma < 0:
            raise ValueError("Anchor-noise sigma must be finite and nonnegative")
        if int(anchor_noise_realization_seed) < 0:
            raise ValueError("Noise realization seed must be nonnegative")
        if methods is None or [str(m) for m in methods] != ["wallpath_extra"]:
            raise ValueError(
                "Anchor-noise transfer currently requires --methods wallpath_extra"
            )
        if out_dir.exists() and any(out_dir.iterdir()):
            raise FileExistsError(
                f"Refusing to overwrite noise experiment artifacts: {out_dir}"
            )
    elif int(anchor_noise_realization_seed) != 0:
        raise ValueError(
            "A noise realization seed requires --anchor-noise-sigma-db"
        )

    models_dir = source_run / "models"
    if not models_dir.is_dir():
        raise FileNotFoundError(f"Source run has no models directory: {models_dir}")
    index = discover_source_models(models_dir)
    if not index:
        raise FileNotFoundError(f"No '*.joblib' source models found under {models_dir}")
    source_cfg, source_origin = load_source_config(source_run)

    # Resolve the target config and dataset through the standard pipeline paths.
    config = load_config(target_config)
    config["repo_root"] = str(REPO_ROOT)
    seed_everything(
        int(config.get("seed", 42)),
        deterministic=bool(config.get("deterministic", True)),
        num_threads=config.get("num_threads"),
    )
    data_root = resolve_data_root(config["data_root"], repo_root=REPO_ROOT)
    config["_resolved_data_root"] = str(data_root)
    eval_csv = resolve_csv_path(data_root, config.get("eval_csv", config.get("val_csv")))
    config["_resolved_eval_csv"] = str(eval_csv)
    if bool(config.get("cache_features", False)):
        cache_root = resolve_cache_root(config.get("cache_root"), repo_root=REPO_ROOT)
        cache_root.mkdir(parents=True, exist_ok=True)
        config["_resolved_cache_root"] = str(cache_root)
    target_samples = list(WallPathManifest(eval_csv, data_root).iter_samples())
    if not target_samples:
        raise ValueError(f"No target samples loaded from {eval_csv}")

    # Resolve which rates/seeds/methods to evaluate (defaults come from the
    # discovered source models).
    disc_rates = sorted({r for (_m, r, _s) in index})
    disc_seeds = sorted({s for (_m, _r, s) in index})
    rates = [_round_rate(r) for r in sparse_rates] if sparse_rates else disc_rates
    seeds = [int(s) for s in sparse_seeds] if sparse_seeds else disc_seeds
    avail_ml = _ordered_ml({m for (m, _r, _s) in index})
    if methods:
        requested = [str(m) for m in methods]
    else:
        requested = list(NON_TRAINED_BASELINES) + avail_ml
    requested_baselines = [m for m in requested if m in NON_TRAINED_BASELINES]
    requested_ml = [m for m in requested if m not in NON_TRAINED_BASELINES]
    if any(m in BIAS_CROSSFIT_DIRECT_METHODS for m in requested_ml):
        if int(bias_crossfit_folds) != bias_crossfit_folds or int(bias_crossfit_folds) < 2:
            raise ValueError("--bias-crossfit-folds must be an integer >= 2")
        config.setdefault("evaluation", {})["bias_crossfit_folds"] = int(bias_crossfit_folds)

    # A calibrated direct method is an evaluation-only view of its existing
    # frozen source model, never an independently trained model artifact.
    def _source_method(method: str) -> str:
        return BIAS_CROSSFIT_DIRECT_METHODS.get(
            method, BIAS_CALIBRATED_DIRECT_METHODS.get(method, method)
        )

    # Default behavior matches source-training and target-anchor rates. In the
    # explicit fixed-source mode, the source rate stays constant while target
    # anchor masks and anchor-derived features vary with the evaluation rate.
    fixed_source_rate = None if source_sparse_rate is None else _round_rate(source_sparse_rate)
    if fixed_source_rate is not None:
        if not np.isfinite(fixed_source_rate) or not (0.0 < fixed_source_rate <= 1.0):
            raise ValueError(f"--source-sparse-rate must be within (0, 1], got {source_sparse_rate!r}")
        if not requested_ml:
            raise ValueError("--source-sparse-rate requires at least one learned method")
        # Fail closed so a nominal fixed-source curve cannot silently contain
        # only analytic baselines or omit an essential comparator.
        missing = [
            (m, fixed_source_rate, int(seed))
            for seed in seeds for m in requested_ml
            if (_source_method(m), fixed_source_rate, int(seed)) not in index
        ]
        if missing:
            details = ", ".join(f"{m}@source_rate={r:g},seed={seed}" for m, r, seed in missing)
            raise FileNotFoundError(f"Required frozen source model(s) missing: {details}")

    out_dir.mkdir(parents=True, exist_ok=True)
    all_rows: List[dict] = []
    ml_by_cell: Dict[str, List[str]] = {}
    source_rates_by_cell: Dict[str, float] = {}

    for rate in rates:
        for seed in seeds:
            source_rate = fixed_source_rate if fixed_source_rate is not None else _round_rate(rate)
            source_rates_by_cell[f"rate={rate:g},seed={seed}"] = float(source_rate)
            models: Dict[str, object] = {}
            fnbm: Dict[str, Optional[List[str]]] = {}
            cell_ml: List[str] = []
            for m in requested_ml:
                source_method = _source_method(m)
                path = index.get((source_method, source_rate, int(seed)))
                if path is None:
                    # Backward-compatible skip in matched-rate mode only.
                    print(f"[warn] no source model for method={m} rate={rate:g} seed={seed}; skipping", file=sys.stderr)
                    continue
                if source_method not in models:
                    # One fitted estimator shared by ordinary and calibrated
                    # method names; no duplicate joblib load or model clone.
                    payload = joblib.load(path)
                    if isinstance(payload, dict) and "model" in payload:
                        if fixed_source_rate is not None:
                            if "sparse_rate" in payload and _round_rate(payload["sparse_rate"]) != source_rate:
                                raise ValueError(f"Source model metadata rate mismatch for {path}")
                            if "sparse_seed" in payload and int(payload["sparse_seed"]) != int(seed):
                                raise ValueError(f"Source model metadata seed mismatch for {path}")
                        if "method" in payload and str(payload["method"]) != source_method:
                            raise ValueError(f"Source model metadata method mismatch for {path}")
                        models[source_method] = payload["model"]
                        fnbm[source_method] = payload.get("feature_names")
                    else:
                        models[source_method] = payload
                        fnbm[source_method] = None
                cell_ml.append(m)

            # Validate each *source estimator's* features against the target
            # table, including when only the calibrated alias was requested.
            if cell_ml:
                prep0 = _prepare_sample(target_samples[0], config, float(rate), int(seed))
                full_names = list(prep0.feature_table.feature_names)
                full_set = set(full_names)
                log_names = None
                if any(_source_method(m) in LOGDISTANCE_TABLE_METHODS for m in cell_ml):
                    log_names = list(_logdistance_residual_table(prep0, config).feature_names)
                kept: List[str] = []
                rejected_source_methods: set[str] = set()
                for m in cell_ml:
                    source_method = _source_method(m)
                    if source_method in rejected_source_methods:
                        continue
                    candidates = log_names if source_method in LOGDISTANCE_TABLE_METHODS else full_names
                    names = resolve_feature_names(
                        fnbm.get(source_method), source_method, candidates,
                        config.get("feature_groups_by_method"),
                    )
                    if source_method in LOGDISTANCE_TABLE_METHODS:
                        forbidden = {"multi_wall_pred_db", "multi_wall_residual_idw_pred_db"}
                        if forbidden.intersection(names):
                            raise ValueError("Frozen log-distance model requests multi-wall prediction features")
                        if source_method == "logdistance_residual_extra_no_wall":
                            expected_names = logdistance_no_wall_feature_names(candidates)
                            if names != expected_names:
                                raise ValueError("Frozen no-wall log-distance model feature schema differs from the prescribed ablation")
                        if source_method in LOGDISTANCE_DIRECT_METHODS and names != list(candidates):
                            raise ValueError("Frozen log-distance direct model feature schema differs from the log-distance feature table")
                    missing = [n for n in names if n not in set(candidates)]
                    if missing:
                        if fixed_source_rate is not None:
                            raise ValueError(
                                f"Frozen source model {source_method} expects {len(missing)} absent target "
                                f"feature(s), e.g. {missing[:3]}; refusing partial fixed-source run"
                            )
                        print(
                            f"[warn] method={source_method}: target feature table is missing "
                            f"{len(missing)} expected column(s) (e.g. {missing[:3]}); "
                            "skipping this method (feature mismatch)",
                            file=sys.stderr,
                        )
                        rejected_source_methods.add(source_method)
                        models.pop(source_method, None)
                        continue
                    fnbm[source_method] = names
                    kept.append(m)
                cell_ml = kept

            cell_methods = list(requested_baselines) + cell_ml
            if not cell_methods:
                print(f"[warn] no evaluable methods for rate={rate:g} seed={seed}; skipping cell", file=sys.stderr)
                continue

            config["methods"] = cell_methods
            print(f"[transfer] eval rate={rate:g} seed={seed} methods={cell_methods}", flush=True)
            rows, _payload = _evaluate_samples(
                target_samples, config, float(rate), int(seed), models,
                feature_names_by_method=fnbm,
                anchor_noise_sigma_db=anchor_noise_sigma_db,
                anchor_noise_realization_seed=anchor_noise_realization_seed,
            )
            all_rows.extend(rows)
            ml_by_cell[f"rate={rate:g},seed={seed}"] = cell_ml

    if not all_rows:
        raise RuntimeError(
            "Transfer evaluation produced no rows: no requested method was evaluable "
            "for any rate/seed (check --methods, --sparse-rates/-seeds, and that the "
            "source models exist)."
        )

    # Labels for unambiguous provenance.
    source_exp = ""
    if source_cfg:
        source_exp = str(source_cfg.get("experiment_name") or "")
    train_source = source_exp or source_run.name
    target_dataset = str(config.get("experiment_name") or Path(str(config["data_root"]).rstrip("/\\")).name)

    per_sample_df = pd.DataFrame(all_rows)
    # Identify both the presented method and underlying source model in the
    # retained per-sample provenance; calibrated aliases reuse the same model.
    per_sample_df["source_model_method"] = per_sample_df["method"].map(_source_method)
    final_rows = aggregate_metric_rows(all_rows, group_keys=["method", "sparse_rate", "sparse_seed"])
    final_df = pd.DataFrame(final_rows).sort_values(["sparse_rate", "rmse"]).reset_index(drop=True)
    final_df["source_model_method"] = final_df["method"].map(_source_method)
    for df in (per_sample_df, final_df):
        df["train_source"] = train_source
        df["target_dataset"] = target_dataset
        df["retrained"] = False
        # Explicit source-rate provenance in each output row lets analyses
        # distinguish 1%->10% from 10%->10% without relying on a directory name.
        if fixed_source_rate is not None:
            df["source_sparse_rate"] = float(fixed_source_rate)
        if anchor_noise_sigma_db is not None:
            df["anchor_noise_sigma_db"] = float(anchor_noise_sigma_db)
            df["anchor_noise_realization_seed"] = int(anchor_noise_realization_seed)

    per_sample_csv = out_dir / "per_sample_metrics.csv"
    final_csv = out_dir / "final_evaluation_results.csv"
    per_sample_df.to_csv(per_sample_csv, index=False)
    final_df.to_csv(final_csv, index=False)

    # Method-comparison / sparse-curve plots reuse the standard plotters.
    plots_dir = out_dir / "plots"
    plots_dir.mkdir(exist_ok=True)
    eval_cfg = dict(config.get("evaluation", {}) or {})
    # The config's primary cell can name a rate/seed this run never evaluated
    # (--sparse-rates / --sparse-seeds override it), so fall back to what ran.
    cfg_rate = eval_cfg.get("primary_sparse_rate")
    cfg_seed = eval_cfg.get("primary_sparse_seed")
    if cfg_rate is None or not any(np.isclose(float(cfg_rate), r) for r in rates):
        primary_rate = float(rates[0])
    else:
        primary_rate = float(cfg_rate)
    if cfg_seed is None or int(cfg_seed) not in [int(s) for s in seeds]:
        primary_seed = int(seeds[0])
    else:
        primary_seed = int(cfg_seed)
    plot_paths: Dict[str, str] = {}
    try:
        plot_paths["sparse_curves_png"] = str(plot_sparse_curves(per_sample_csv, plots_dir))
        plot_paths["model_comparison_png"] = str(plot_model_comparison(per_sample_csv, plots_dir, sparse_rate=primary_rate))
    except Exception as exc:  # plotting is best-effort, never fatal
        plot_paths["plot_error"] = repr(exc)

    primary_method = str(config.get("primary_method", "wallpath_extra"))
    metrics: Dict[str, object] = {}
    prim = final_df[
        (final_df["method"] == primary_method)
        & np.isclose(final_df["sparse_rate"].astype(float), primary_rate)
        & (final_df["sparse_seed"].astype(int) == primary_seed)
    ]
    if not prim.empty:
        best = prim.iloc[0].to_dict()
        metrics = {f"primary_{k}": v for k, v in best.items() if isinstance(v, (int, float, np.number)) or k == "method"}

    extra = {
        "transfer_evaluation": True,
        "retrained": False,
        "train_source": train_source,
        "train_source_run": str(source_run),
        "train_source_config_origin": source_origin,
        "target_dataset": target_dataset,
        "target_data_root": str(data_root),
        "target_config": str(target_config),
        "evaluated_sparse_rates": [float(r) for r in rates],
        "evaluated_sparse_seeds": [int(s) for s in seeds],
        "source_model_sparse_rate": float(fixed_source_rate) if fixed_source_rate is not None else None,
        "source_model_rates_by_cell": source_rates_by_cell,
        "non_trained_baselines": list(requested_baselines),
        "ml_methods_by_cell": ml_by_cell,
        "bias_calibration": {
            "formula": "mean(anchor_observation_db - frozen_raw_direct_prediction_db)",
            "anchor_features_cross_fitted": False,  # simple-bias aliases only
            "crossfit_methods_to_source_models": BIAS_CROSSFIT_DIRECT_METHODS,
            "crossfit_folds": int(bias_crossfit_folds) if any(
                m in BIAS_CROSSFIT_DIRECT_METHODS for m in requested_ml
            ) else None,
            "crossfit_fold_predictions_exclude_heldout_anchor_observations": True,
            "anchor_prediction_overwrite": False,
            "calibrated_methods_to_source_models": BIAS_CALIBRATED_DIRECT_METHODS,
        },
    }
    if anchor_noise_sigma_db is not None:
        extra["anchor_noise"] = {
            "sigma_db": float(anchor_noise_sigma_db),
            "realization_seed": int(anchor_noise_realization_seed),
            "distribution": "independent_zero_mean_gaussian_db",
            "observation_scope": "target_sparse_anchors_only",
            "non_anchor_observations_hidden": True,
            "clean_ground_truth_used_for_scoring": True,
            "matched_noise_across_sigma": True,
            "source_estimator_frozen": True,
        }

    dataset_info = {
        "eval_samples": int(len(target_samples)),
        "target_data_root": str(data_root),
        "source_run": str(source_run),
        "methods": requested,
        "sparse_rates": [float(r) for r in rates],
        "sparse_seeds": [int(s) for s in seeds],
        "source_model_sparse_rate": float(fixed_source_rate) if fixed_source_rate is not None else None,
    }
    if anchor_noise_sigma_db is not None:
        dataset_info["anchor_noise_sigma_db"] = float(anchor_noise_sigma_db)
        dataset_info["anchor_noise_realization_seed"] = int(
            anchor_noise_realization_seed
        )

    artifacts = {
        "final_evaluation_results_csv": str(final_csv.resolve()),
        "per_sample_metrics_csv": str(per_sample_csv.resolve()),
        "source_models_dir": str(models_dir.resolve()),
    }
    artifacts.update(plot_paths)

    # Snapshot what this run actually evaluated, not the target config's own
    # defaults, so run_summary.json and resolved_config.yaml agree with the CSVs.
    eval_rates = [float(r) for r in rates]
    eval_seeds = [int(s) for s in seeds]
    eval_cfg["primary_sparse_rate"] = primary_rate
    eval_cfg["primary_sparse_seed"] = primary_seed
    if fixed_source_rate is not None:
        eval_cfg["source_model_sparse_rate"] = float(fixed_source_rate)
    if anchor_noise_sigma_db is not None:
        eval_cfg["anchor_noise_sigma_db"] = float(anchor_noise_sigma_db)
        eval_cfg["anchor_noise_realization_seed"] = int(anchor_noise_realization_seed)
    config["methods"] = requested
    config["sparse_rates"] = eval_rates
    config["sparse_seeds"] = eval_seeds
    config["evaluation"] = eval_cfg
    full_cfg = config.get("_full_config")
    if isinstance(full_cfg, dict):
        full_cfg["train"] = {**(full_cfg.get("train") or {}), "sparse_rates": eval_rates, "sparse_seeds": eval_seeds}
        full_cfg["evaluation"] = dict(eval_cfg)
    create_run_summary(
        experiment_name=f"transfer_{train_source}_to_{target_dataset}",
        output_dir=out_dir,
        config=config,
        metrics=metrics,
        artifacts=artifacts,
        dataset_info=dataset_info,
        timing_info={
            "start_time": started_at,
            "end_time": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "duration_seconds": round(time.time() - started, 3),
        },
        extra=extra,
    )

    print(f"[transfer] train_source={train_source} -> target_dataset={target_dataset} (retrained=false)")
    print(f"[transfer] wrote {final_csv}")
    print(f"[transfer] wrote {per_sample_csv}")
    print(f"[transfer] wrote {out_dir / 'run_summary.json'}")
    return out_dir


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Cross-task transfer evaluation of frozen WallPath-PI models.")
    parser.add_argument("--source-run", type=Path, required=True, help="Completed source run folder (contains models/*.joblib).")
    parser.add_argument("--target-config", type=Path, required=True, help="Config for the target (converted) dataset.")
    parser.add_argument("--out-dir", type=Path, required=True, help="Output directory for transfer results.")
    parser.add_argument("--methods", type=str, nargs="*", default=None, help="Methods to evaluate (default: source ML methods + non-trained baselines).")
    parser.add_argument("--sparse-rates", type=float, nargs="*", default=None, help="Sparse rates (default: those present in the source models).")
    parser.add_argument("--sparse-seeds", type=int, nargs="*", default=None, help="Sparse seeds (default: those present in the source models).")
    parser.add_argument("--source-sparse-rate", type=float, default=None, help="Keep source-trained model rate fixed at this value while sweeping target --sparse-rates; missing models are fatal.")
    parser.add_argument("--bias-crossfit-folds", type=int, default=3, help="Number of deterministic target-anchor folds for *_bias_crossfit evaluation methods (default: 3).")
    parser.add_argument(
        "--anchor-noise-sigma-db", type=float, default=None,
        help="Gaussian noise standard deviation in dB at target anchors only; "
             "omit to retain the original evaluation path. Explicit 0 uses "
             "the anchor-only observation path.",
    )
    parser.add_argument(
        "--anchor-noise-realization-seed", type=int, default=0,
        help="Deterministic noise realization identifier (default: 0).",
    )
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    evaluate_transfer(
        source_run=args.source_run,
        target_config=args.target_config,
        out_dir=args.out_dir,
        methods=args.methods,
        sparse_rates=args.sparse_rates,
        sparse_seeds=args.sparse_seeds,
        source_sparse_rate=args.source_sparse_rate,
        bias_crossfit_folds=args.bias_crossfit_folds,
        anchor_noise_sigma_db=args.anchor_noise_sigma_db,
        anchor_noise_realization_seed=args.anchor_noise_realization_seed,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
