#!/usr/bin/env python
"""Opt-in diagnostic for anchor self-influence in frozen direct-model bias fitting.

For each selected calibration anchor, remove that *one* measurement from every
anchor-derived feature and fitted analytic prior, then predict the held-out
anchor with the ORIGINAL frozen direct estimator. Compare the held-out anchor
residual to its ordinary (self-influenced) residual on precisely the same
subset of anchors. No dense non-anchor labels are exposed to feature creation.

This is a diagnostic, NOT a production calibrated baseline: if --max-anchors is
below the total number of anchors, it estimates a subset comparison rather than
an all-anchor cross-fitted bias. It does not alter the existing evaluation.
"""
from __future__ import annotations

import argparse
import gc
import sys
from dataclasses import replace
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "src"))

from wallpath_pi.data.dataset import WallPathManifest, SceneSample
from wallpath_pi.data.sparse import make_sparse_mask
from wallpath_pi.training.pipeline import _prepare_sample, _select_feature_columns
from wallpath_pi.utils.config import load_config
from wallpath_pi.utils.paths import resolve_cache_root, resolve_csv_path, resolve_data_root

DIRECT_METHODS = ("direct_rf_all_features", "direct_extra_all_features")


def _prepare_anchor_features(
    sample: SceneSample,
    config: dict,
    rate: float,
    seed: int,
    query_index: int,
    observed_mask: np.ndarray,
):
    # Non-anchor labels, and any held-out calibration anchor, are inaccessible
    # even to internal feature builders. Preserve the real valid-mask geometry.
    only_observed = np.full(sample.path_loss.shape, np.nan, dtype=np.float32)
    only_observed[observed_mask] = sample.path_loss[observed_mask]
    withheld_sample = replace(sample, path_loss=only_observed)
    prep = _prepare_sample(
        withheld_sample, config, rate, seed,
        query_indices=np.asarray([query_index], dtype=np.intp),
    )
    if not np.array_equal(prep.sparse_mask, observed_mask):
        raise AssertionError("Feature preparation changed the declared observed-anchor set")
    return prep.feature_table


def _predict_at_anchor(model, feature_table, saved_features: list[str]) -> float:
    X = _select_feature_columns(
        feature_table.X, feature_table.feature_names, saved_features
    )
    prediction = np.asarray(model.predict(X), dtype=np.float64).reshape(-1)
    if prediction.size != 1 or not np.isfinite(prediction[0]):
        raise ValueError("Nonfinite or incorrectly shaped frozen anchor prediction")
    return float(prediction[0])


def audit_sample(
    sample: SceneSample,
    config: dict,
    model,
    saved_features: list[str],
    *,
    sparse_rate: float,
    sparse_seed: int,
    max_anchors: int = 12,
) -> dict:
    """Compare ordinary and leave-one-out residuals at paired selected anchors.

    Positive mean prediction shift is not necessarily a better correction; this
    diagnostic measures self-influence rather than final prediction quality.
    """
    if max_anchors < 0:
        raise ValueError("max_anchors must be >= 0 (0 selects every anchor)")
    anchors = make_sparse_mask(
        sample.valid_mask, sampling_rate=sparse_rate, seed=sparse_seed,
        sample_id=sample.sample_id, min_points=int(config.get("min_anchors", 1)),
    ) & sample.valid_mask & np.isfinite(sample.path_loss)
    flat_anchor_idx = np.flatnonzero(anchors)
    if len(flat_anchor_idx) < 2:
        raise ValueError("At least two finite anchors required for leave-one-anchor-out fitting")
    # Deterministically spread the checks through the sorted anchor positions.
    if max_anchors and len(flat_anchor_idx) > max_anchors:
        chosen = flat_anchor_idx[np.linspace(0, len(flat_anchor_idx) - 1, max_anchors, dtype=int)]
    else:
        chosen = flat_anchor_idx
    valid_flat_idx = np.flatnonzero(sample.valid_mask)
    row_positions = np.searchsorted(valid_flat_idx, chosen)
    if not np.array_equal(valid_flat_idx[row_positions], chosen):
        raise AssertionError("Calibration anchors are outside the feature-table valid mask")

    standard = []
    crossfit = []
    observations = []
    for flat_idx, row_index in zip(chosen, row_positions):
        y, x = np.unravel_index(int(flat_idx), sample.path_loss.shape)
        observed = anchors.copy()
        normal_table = _prepare_anchor_features(
            sample, config, sparse_rate, sparse_seed, int(row_index), observed,
        )
        raw_normal = _predict_at_anchor(model, normal_table, saved_features)
        observed[y, x] = False
        loo_table = _prepare_anchor_features(
            sample, config, sparse_rate, sparse_seed, int(row_index), observed,
        )
        raw_loo = _predict_at_anchor(model, loo_table, saved_features)
        standard.append(raw_normal)
        crossfit.append(raw_loo)
        observations.append(float(sample.path_loss[y, x]))

    std = np.asarray(standard, dtype=np.float64)
    loo = np.asarray(crossfit, dtype=np.float64)
    truth = np.asarray(observations, dtype=np.float64)
    return {
        "scene_id": str(sample.scene_id),
        "sample_id": str(sample.sample_id),
        "source_sparse_rate": np.nan,  # populated by the CLI
        "target_sparse_rate": float(sparse_rate),
        "sparse_seed": int(sparse_seed),
        "total_anchor_count": int(len(flat_anchor_idx)),
        "checked_anchor_count": int(len(chosen)),
        "ordinary_bias_checked_db": float(np.mean(truth - std)),
        "leave_one_out_bias_checked_db": float(np.mean(truth - loo)),
        "bias_difference_loo_minus_ordinary_db": float(np.mean(std - loo)),
        "mean_abs_prediction_shift_db": float(np.mean(np.abs(std - loo))),
        "max_abs_prediction_shift_db": float(np.max(np.abs(std - loo))),
    }


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-run", required=True, type=Path)
    parser.add_argument("--target-config", required=True, type=Path)
    parser.add_argument("--out-csv", required=True, type=Path)
    parser.add_argument("--methods", nargs="+", default=list(DIRECT_METHODS), choices=DIRECT_METHODS)
    parser.add_argument("--source-sparse-rate", type=float, default=0.01)
    parser.add_argument("--sparse-rate", type=float, default=0.01)
    parser.add_argument("--sparse-seed", type=int, default=11)
    parser.add_argument("--max-maps", type=int, default=2)
    parser.add_argument("--max-anchors", type=int, default=12,
                        help="Checks per map; 0 checks every anchor (potentially very slow)")
    args = parser.parse_args(argv)
    if args.max_maps < 1 or args.max_anchors < 0:
        parser.error("max-maps must be >= 1 and max-anchors must be >= 0")
    config = load_config(args.target_config)
    config["repo_root"] = str(REPO_ROOT)
    data_root = resolve_data_root(config["data_root"], repo_root=REPO_ROOT)
    config["_resolved_data_root"] = str(data_root)
    csv_path = resolve_csv_path(data_root, config.get("eval_csv", config.get("val_csv")))
    if config.get("cache_features", False):
        cache_root = resolve_cache_root(config.get("cache_root"), repo_root=REPO_ROOT)
        cache_root.mkdir(parents=True, exist_ok=True)
        config["_resolved_cache_root"] = str(cache_root)
    samples = [sample for i, sample in enumerate(WallPathManifest(csv_path, data_root).iter_samples()) if i < args.max_maps]
    if not samples:
        raise ValueError("Evaluation manifest contains no maps")
    rows = []
    for method in args.methods:
        model_file = args.source_run / "models" / (
            f"{method}_rate_{str(args.source_sparse_rate).replace('.', 'p')}_seed_{args.sparse_seed}.joblib"
        )
        if not model_file.exists():
            raise FileNotFoundError(model_file)
        print(f"[self-influence] loading frozen source estimator {method}", flush=True)
        payload = joblib.load(model_file)
        if not isinstance(payload, dict) or "model" not in payload or not payload.get("feature_names"):
            raise ValueError(f"Model artifact requires model and saved feature_names: {model_file}")
        if payload.get("method", method) != method:
            raise ValueError(f"Saved source model method mismatch: {model_file}")
        if "sparse_rate" in payload and abs(float(payload["sparse_rate"]) - args.source_sparse_rate) > 1e-9:
            raise ValueError(f"Saved source training rate mismatch: {model_file}")
        if "sparse_seed" in payload and int(payload["sparse_seed"]) != args.sparse_seed:
            raise ValueError(f"Saved source seed mismatch: {model_file}")
        for sample in samples:
            print(f"[self-influence] {method} map={sample.sample_id}", flush=True)
            row = audit_sample(
                sample, config, payload["model"], list(payload["feature_names"]),
                sparse_rate=args.sparse_rate, sparse_seed=args.sparse_seed,
                max_anchors=args.max_anchors,
            )
            row["method"] = method
            row["source_sparse_rate"] = float(args.source_sparse_rate)
            rows.append(row)
            print(f"  ordinary={row['ordinary_bias_checked_db']:+.4f} dB; "
                  f"LOO={row['leave_one_out_bias_checked_db']:+.4f} dB; "
                  f"checked {row['checked_anchor_count']}/{row['total_anchor_count']} anchors", flush=True)
        del payload
        gc.collect()
    args.out_csv.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(args.out_csv, index=False)
    print(f"[self-influence] wrote {args.out_csv}", flush=True)


if __name__ == "__main__":
    main()
