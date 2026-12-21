"""End-to-end training and evaluation pipeline.

``run_experiment`` and ``evaluate_saved_run`` are the entry points used by
``scripts/train.py`` and ``scripts/evaluate.py``.
``wallpath_pi.experiments.pipeline`` re-exports them for backward compatibility.
"""

import json
import time
from dataclasses import dataclass, replace
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Iterable, List, Sequence, Tuple

import joblib
import numpy as np
import pandas as pd
from tqdm import tqdm

from wallpath_pi.baselines.idw import idw_map_from_mask
from wallpath_pi.baselines.propagation import fit_log_distance, fit_multi_wall
from wallpath_pi.data.dataset import SceneSample, WallPathManifest
from wallpath_pi.data.sparse import check_sparse_mask_validity, make_sparse_mask
from wallpath_pi.evaluation.metrics import aggregate_metric_rows, compute_metrics
from wallpath_pi.geometry.cache import load_or_compute_base_maps_for_sample
from wallpath_pi.geometry.features import FeatureTable, build_feature_table
from wallpath_pi.models.registry import feature_importance, make_regressor
from wallpath_pi.utils.paths import get_next_run_dir, resolve_cache_root, resolve_csv_path, resolve_data_root, resolve_results_root
from wallpath_pi.utils.plotter import plot_feature_importance, plot_model_comparison, plot_prediction_maps, plot_sparse_curves
from wallpath_pi.utils.run_summary import create_run_summary
from wallpath_pi.utils.seed import seed_everything
from wallpath_pi.utils.hashing import stable_int_hash


# Method registry.
# Direct (non-residual) random-forest baselines regress path loss directly from
# the feature table. ``all-feature`` variants use every feature (including the
# physics/baseline-prediction and residual-prior features); the ``geometry``
# variant is restricted to features that carry no path-loss target information,
# so it is a fair "plain ML on geometry" control. The residual learners
# (WallPath-PI) instead predict the residual over the multi-wall baseline and
# are left numerically unchanged.
ALL_FEATURE_DIRECT_METHODS = ("direct_rf", "direct_rf_all_features", "all_feature_rf")
GEOMETRY_DIRECT_METHODS = ("direct_rf_geometry",)
# Fair sparse-anchor direct baseline. Like the geometry control it regresses
# path loss directly, but it is additionally allowed to see sparse-anchor
# observation features (the anchor-fitted physics predictions, nearest-anchor
# distances, and anchor density). It is forbidden the WallPath residual shortcut
# features (``multi_wall_residual_idw_pred_db`` and the ``anchor_residual_*``
# features), so it stays a non-WallPath baseline rather than a residual learner.
SPARSE_ANCHOR_DIRECT_METHODS = ("direct_rf_sparse_anchor",)
DIRECT_RF_METHODS = ALL_FEATURE_DIRECT_METHODS + GEOMETRY_DIRECT_METHODS + SPARSE_ANCHOR_DIRECT_METHODS
# All-feature *Extra Trees* direct baseline. Identical setup to
# ``direct_rf_all_features`` (full feature table, direct path-loss target) but
# with an Extra Trees estimator instead of a random forest. It completes the
# direct-vs-residual / RF-vs-ExtraTrees 2x2 alongside ``direct_rf_all_features``
# (RF/direct), ``wallpath_rf`` (RF/residual) and ``wallpath_extra``
# (ExtraTrees/residual), all sharing the same feature access for a fair contrast.
ALL_FEATURE_DIRECT_EXTRA_METHODS = ("direct_extra_all_features", "all_feature_extra")
# Direct learners that score path loss directly (RF and Extra Trees families).
DIRECT_METHODS = DIRECT_RF_METHODS + ALL_FEATURE_DIRECT_EXTRA_METHODS
# Evaluation-only controls: the same frozen direct source estimators with an
# additive per-target-map offset fitted solely from the observed sparse anchors.
# These names are *not* trainable methods and have no separate joblib artifacts.
BIAS_CALIBRATED_DIRECT_METHODS = {
    "direct_rf_all_features_bias_calibrated": "direct_rf_all_features",
    "direct_extra_all_features_bias_calibrated": "direct_extra_all_features",
}
# Out-of-fold correction uses the same pretrained source regressor and the
# same total anchor budget; it is an evaluation-only comparator, not a trained
# method. Each calibration prediction excludes the withheld anchor's label.
BIAS_CROSSFIT_DIRECT_METHODS = {
    "direct_rf_all_features_bias_crossfit": "direct_rf_all_features",
    "direct_extra_all_features_bias_crossfit": "direct_extra_all_features",
}
RESIDUAL_RF_METHODS = ("wallpath_rf", "wallpath_extra", "wallpath_extra_no_mw_channels")
# The controlled 25-feature multi-wall variant differs from wallpath_extra
# ONLY in these two input channels; it retains the same multi-wall base,
# anchor-relative residual target, remaining features and ExtraTrees RNG.
_MW_CHANNELS_TO_DROP = frozenset({
    "multi_wall_pred_db", "multi_wall_residual_idw_pred_db",
})


def mw_reduced_feature_names(feature_names: Sequence[str]) -> list[str]:
    names = [str(name) for name in feature_names]
    if not _MW_CHANNELS_TO_DROP.issubset(set(names)):
        raise ValueError("Expected both multi-wall channels in original feature table")
    kept = [name for name in names if name not in _MW_CHANNELS_TO_DROP]
    if len(kept) != len(names) - 2:
        raise ValueError("Unexpected duplicate multi-wall channel in feature table")
    return kept

# A separately trained source control. It predicts
# residuals around an anchor-fitted log-distance prior, not a multi-wall prior.
# Keep it out of RESIDUAL_RF_METHODS because that family adds multi-wall bases.
# Controlled 2x2, holding the learner, source pixel budget,
# sparse mask and RNG equal to the original wallpath_extra.
# Factor 1: fixed prediction base (multi-wall vs multi-wall+anchor-residual IDW).
# Factor 2: learner access to six anchor-residual-valued input channels.
# The original wallpath_extra is the multi-wall/full cell. Three new source
# estimators fill the other cells without changing any historical method.
FACTORIAL_RESIDUAL_METHODS = (
    "ablation_mw_no_residual_context",
    "ablation_mwidw_full",
    "ablation_mwidw_no_residual_context",
)


def factorial_uses_residual_idw_base(method: str) -> bool:
    if method not in FACTORIAL_RESIDUAL_METHODS:
        raise ValueError(f"Unsupported controlled factorial method: {method}")
    return method.startswith("ablation_mwidw_")


def factorial_feature_names(method: str, full_feature_names: Sequence[str]) -> list[str]:
    if method not in FACTORIAL_RESIDUAL_METHODS:
        raise ValueError(f"Unsupported controlled factorial method: {method}")
    names = [str(name) for name in full_feature_names]
    if len(set(names)) != len(names):
        raise ValueError("Duplicate feature names in factorial ablation")
    if method.endswith("_full"):
        return names
    # Removing only anchor_residual_* is insufficient: the IDW-corrected
    # prediction channel also carries sparse-anchor residual values.
    dropped = {n for n in names if n == "anchor_residual_idw"
               or n.startswith("anchor_residual_nn_")
               or n == "multi_wall_residual_idw_pred_db"}
    expected = {"anchor_residual_idw", "multi_wall_residual_idw_pred_db"} | {
        f"anchor_residual_nn_{i}" for i in range(1, 5)
    }
    if dropped != expected:
        raise ValueError(f"Unexpected sparse-residual feature schema: {sorted(dropped)}")
    return [n for n in names if n not in dropped]


LOGDISTANCE_RESIDUAL_METHODS = (
    "logdistance_residual_extra",
    "logdistance_residual_extra_no_wall",
)

# Matched direct counterpart of ``logdistance_residual_extra``. Source maps,
# sampled pixels, anchor masks, the 25 log-distance feature columns, ExtraTrees
# settings and random state are identical; only the regression target (the
# observed path loss instead of its log-distance residual) differs, and no
# prior is added back at prediction time.
LOGDISTANCE_DIRECT_METHODS = ("logdistance_direct_extra",)
# Every method whose rows come from the log-distance feature table.
LOGDISTANCE_TABLE_METHODS = LOGDISTANCE_RESIDUAL_METHODS + LOGDISTANCE_DIRECT_METHODS

# A feature-only ablation of the log-distance residual learner. The analytic
# prior, source pixels, residual targets and anchor-residual context are unchanged.
# Removed channels encode explicit wall crossings, LOS and material summaries.
# Sparse-anchor residuals remain, so this does not remove all indirect
# information about the wall-dependent propagation environment.
_LOG_NO_WALL_GROUPS = frozenset({"los", "wall_count", "material"})


def logdistance_no_wall_feature_names(feature_names: Sequence[str]) -> list[str]:
    names = [str(n) for n in feature_names]
    if len(set(names)) != len(names):
        raise ValueError("Duplicate log-distance feature names")
    expected = [n for n in names if feature_group_of(n) in _LOG_NO_WALL_GROUPS]
    if not expected:
        raise ValueError("Log-distance feature table has no explicit wall/material columns")
    selected = [n for n in names if feature_group_of(n) not in _LOG_NO_WALL_GROUPS]
    if not selected or any(feature_group_of(n) == "other" for n in selected):
        raise ValueError("Unrecognised or empty log-distance no-wall feature schema")
    forbidden = {"multi_wall_pred_db", "multi_wall_residual_idw_pred_db"}
    if forbidden.intersection(selected):
        raise AssertionError("No-wall log-distance model accessed multi-wall prior features")
    return selected

# Prefix marking config-declared feature-ablation variants. A method named
# ``ablation_*`` is trained exactly like ``wallpath_extra`` (Extra Trees on the
# multi-wall residual target) but its input columns are restricted to the named
# feature groups declared in ``train.feature_groups_by_method``. The prefix is
# reserved: no built-in method uses it, so the convention is additive and
# backward compatible.
ABLATION_METHOD_PREFIX = "ablation_"
# Physics-informed calibrated residual learner. It keeps the multi-wall
# residual-IDW reconstruction as a fixed base prediction and learns an additive
# correction whose target is ``true_path_loss - multi_wall_residual_idw_pred_db``.
# The correction model is an Extra Trees regressor restricted to a curated,
# inference-safe feature subset (geometry/material/anchor-distance features plus
# the analytic/fitted baseline-prediction maps); it never consumes the
# anchor-residual label features used by the other residual learners.
CALIBRATED_RESIDUAL_METHODS = ("wallpath_calibrated",)

# Base prediction map that the calibrated learner corrects.
_CALIBRATION_BASE_FEATURE = "multi_wall_residual_idw_pred_db"

# Exact feature names allowed as inputs to the calibrated correction model.
_CALIBRATION_ALLOWED_EXACT = frozenset({
    "x_norm", "y_norm",
    "distance_m", "log10_distance_m", "fspl_db",
    "wall_count", "wall_fraction", "los",
    "reflectance_sum", "transmittance_sum",
    "anchor_density",
    "fspl_pred_db", "log_distance_pred_db",
    "multi_wall_pred_db", "multi_wall_residual_idw_pred_db",
})


def _is_calibration_feature(name: str) -> bool:
    """Return True for features allowed in the calibrated correction model.

    The allowlist covers coordinate, distance, wall, material-count,
    transmittance/reflectance, anchor-density, nearest-anchor *distance*, and
    baseline-prediction features. It deliberately excludes the anchor-residual
    label features (``anchor_residual_idw`` and ``anchor_residual_nn_*``), which
    encode interpolated path-loss residuals rather than pure geometry.
    """
    n = str(name)
    if n in _CALIBRATION_ALLOWED_EXACT:
        return True
    if n.startswith("mat_") and n.endswith("_count"):
        return True
    if n.startswith("anchor_dist_px_nn_"):
        return True
    return False


def calibration_feature_names(feature_names: Sequence[str]) -> list[str]:
    """Subset of ``feature_names`` allowed for ``wallpath_calibrated`` (order preserved)."""
    return [str(n) for n in feature_names if _is_calibration_feature(str(n))]


# Named feature groups for the WallPath-PI feature-ablation study. Every
# canonical feature produced by ``build_feature_table`` maps to exactly one
# group, so the union of all groups reproduces the full feature table. Unknown
# future features map to ``"other"`` and are simply excluded from any restricted
# subset, which keeps the ablation safe by construction.
FEATURE_GROUP_NAMES = (
    "distance",
    "coordinates",
    "los",
    "wall_count",
    "material",
    "sparse_anchor",
    "sparse_residual",
    "baseline_prediction",
)


def feature_group_of(name: str) -> str:
    """Return the ablation feature group a single feature name belongs to.

    The mapping mirrors the blocks assembled by
    :func:`wallpath_pi.geometry.features.build_feature_table`. ``fspl_db`` is a
    closed-form distance feature and belongs to ``distance``; the fitted/analytic
    ``*_pred_db`` maps belong to ``baseline_prediction``.
    """
    n = str(name)
    if n in ("x_norm", "y_norm"):
        return "coordinates"
    if n in ("distance_m", "log10_distance_m", "fspl_db"):
        return "distance"
    if n == "los":
        return "los"
    if n in ("wall_count", "wall_fraction"):
        return "wall_count"
    if (n.startswith("mat_") and n.endswith("_count")) or n in ("transmittance_sum", "reflectance_sum"):
        return "material"
    if n.endswith("_pred_db"):
        return "baseline_prediction"
    if n.startswith("anchor_dist_px_nn_") or n == "anchor_density":
        return "sparse_anchor"
    if n == "anchor_residual_idw" or n.startswith("anchor_residual_nn_"):
        return "sparse_residual"
    return "other"


def feature_group_columns(feature_names: Sequence[str], enabled_groups: Iterable[str]) -> list[str]:
    """Subset of ``feature_names`` whose group is in ``enabled_groups`` (order preserved)."""
    enabled = {str(g) for g in enabled_groups}
    return [str(n) for n in feature_names if feature_group_of(str(n)) in enabled]


def is_ablation_method(name: str) -> bool:
    """Return True for config-declared feature-ablation variants (``ablation_*``)."""
    return str(name).startswith(ABLATION_METHOD_PREFIX)


def _is_geometry_feature(name: str) -> bool:
    """Return True for features safe to use in the geometry-only baseline.

    Excludes any feature that encodes a path-loss value or a baseline-corrected
    prediction: baseline-prediction features (``*_pred_db``) and residual-label
    features (``anchor_residual_idw`` and ``anchor_residual_nn_*``). Pure
    geometry/material/anchor-distance features (e.g. ``fspl_db`` which is a
    closed-form function of distance and frequency, ``anchor_dist_px_nn_*``,
    ``anchor_density``) are kept.
    """
    n = str(name).lower()
    if "pred" in n:
        return False
    if "residual" in n:
        return False
    return True


def geometry_feature_names(feature_names: Sequence[str]) -> list[str]:
    """Subset of ``feature_names`` allowed for ``direct_rf_geometry``."""
    return [str(n) for n in feature_names if _is_geometry_feature(str(n))]


# Residual shortcut features forbidden to the sparse-anchor direct baseline.
# These encode an interpolated path-loss residual over the multi-wall baseline
# (the WallPath shortcut); a fair non-WallPath baseline must not consume them.
_SPARSE_ANCHOR_FORBIDDEN_EXACT = frozenset({"multi_wall_residual_idw_pred_db"})


def _is_sparse_anchor_feature(name: str) -> bool:
    """Return True for features allowed in ``direct_rf_sparse_anchor``.

    The baseline keeps every geometry/material/ray feature, the anchor-fitted
    physics predictions (``fspl_pred_db``, ``log_distance_pred_db``,
    ``multi_wall_pred_db``), nearest-anchor *distances* (``anchor_dist_px_nn_*``)
    and ``anchor_density``. It excludes the residual shortcut features:
    ``multi_wall_residual_idw_pred_db`` and the anchor-residual labels
    (``anchor_residual_idw`` and ``anchor_residual_nn_*``).
    """
    n = str(name)
    if n in _SPARSE_ANCHOR_FORBIDDEN_EXACT:
        return False
    if n.startswith("anchor_residual"):
        return False
    return True


def sparse_anchor_feature_names(feature_names: Sequence[str]) -> list[str]:
    """Subset of ``feature_names`` allowed for ``direct_rf_sparse_anchor`` (order preserved)."""
    return [str(n) for n in feature_names if _is_sparse_anchor_feature(str(n))]


def _select_feature_columns(X: np.ndarray, full_names: Sequence[str], wanted_names: Sequence[str]) -> np.ndarray:
    """Slice the columns of ``X`` to ``wanted_names`` (order preserved).

    Returns ``X`` unchanged when the wanted names match the full set, so the
    all-feature methods never pay a copy cost and stay numerically identical.
    """
    full = [str(n) for n in full_names]
    wanted = [str(n) for n in wanted_names]
    if wanted == full:
        return X
    index = {n: i for i, n in enumerate(full)}
    cols = [index[n] for n in wanted]
    return X[:, cols]


@dataclass
class SamplePrepared:
    sample: SceneSample
    sparse_mask: np.ndarray
    base_maps: Any
    fspl_pred: np.ndarray
    log_distance_pred: np.ndarray
    multi_wall_pred: np.ndarray
    idw_pred: np.ndarray
    multi_wall_residual_idw_pred: np.ndarray
    feature_table: FeatureTable
    log_distance_info: Any
    multi_wall_info: Any
    observed_anchor_values: np.ndarray | None = None


def _prepare_sample(sample: SceneSample, config: Dict[str, Any], sparse_rate: float, sparse_seed: int, query_indices: np.ndarray | None = None) -> SamplePrepared:
    material_ids = [int(x) for x in config.get("material_ids", [1, 2, 3])]
    min_distance_m = float(config.get("min_distance_m", 0.25))
    base_cfg = config.get("baseline", {}) or {}
    feature_cfg = config.get("feature_set", {}) or {}
    eval_cfg = config.get("evaluation", {}) or {}
    min_anchors = int(config.get("min_anchors", 1))
    sparse_mask = make_sparse_mask(sample.valid_mask, sampling_rate=sparse_rate, seed=sparse_seed, sample_id=sample.sample_id, min_points=min_anchors)
    check_sparse_mask_validity(sparse_mask, sample.valid_mask)
    cache_enabled = bool(config.get("cache_features", False))
    cache_root = config.get("_resolved_cache_root") if cache_enabled else None
    base_maps = load_or_compute_base_maps_for_sample(
        sample,
        material_ids=material_ids,
        min_distance_m=min_distance_m,
        cache_root=cache_root,
        enabled=cache_enabled,
    )
    target = sample.path_loss
    fit_mask = sparse_mask & sample.valid_mask & np.isfinite(target)
    alpha = float(config.get("baseline_ridge_alpha", 1.0e-6))
    d0_m = float(base_cfg.get("d0_m", 1.0))
    log_pred, ld_info = fit_log_distance(base_maps.distance_m, target, fit_mask, d0_m=d0_m, min_distance_m=min_distance_m, alpha=alpha)
    mw_pred, mw_info = fit_multi_wall(
        base_maps.distance_m,
        base_maps.material_counts,
        target,
        fit_mask,
        material_ids=material_ids,
        d0_m=d0_m,
        min_distance_m=min_distance_m,
        alpha=alpha,
    )
    idw_power = float(base_cfg.get("idw_power", 2.0))
    idw_eps = float(base_cfg.get("idw_eps", 1.0e-6))
    # ``None``/"auto"/missing -> adaptive IDW chunking; an integer fixes the chunk.
    idw_query_chunk = base_cfg.get("idw_query_chunk_size", None)
    # Training-safe fallback for the degenerate empty-anchor case: the fitted
    # multi-wall baseline (a function of anchors + geometry), never the dense
    # evaluation target. With anchors present, IDW uses anchor-only fills.
    mw_valid = mw_pred[sample.valid_mask]
    idw_empty_fallback = float(np.nanmean(mw_valid)) if (sample.valid_mask.any() and np.isfinite(mw_valid).any()) else 0.0
    idw_pred = idw_map_from_mask(target, fit_mask, sample.valid_mask, power=idw_power, eps=idw_eps, empty_constant=idw_empty_fallback, query_chunk_size=idw_query_chunk)
    residual_map = target - mw_pred
    residual_idw = idw_map_from_mask(residual_map, fit_mask, sample.valid_mask, power=idw_power, eps=idw_eps, default_value=0.0, query_chunk_size=idw_query_chunk)
    mw_resid_idw = (mw_pred + residual_idw).astype(np.float32)
    baseline_pred_maps = {
        "fspl_pred_db": base_maps.fspl,
        "log_distance_pred_db": log_pred,
        "multi_wall_pred_db": mw_pred,
        "multi_wall_residual_idw_pred_db": mw_resid_idw,
    }
    table = build_feature_table(sample, base_maps, sparse_mask=fit_mask, multiwall_pred=mw_pred, material_ids=material_ids, feature_cfg=feature_cfg, baseline_pred_maps=baseline_pred_maps, query_indices=query_indices)
    return SamplePrepared(
        sample=sample,
        sparse_mask=fit_mask,
        base_maps=base_maps,
        fspl_pred=base_maps.fspl,
        log_distance_pred=log_pred,
        multi_wall_pred=mw_pred,
        idw_pred=idw_pred,
        multi_wall_residual_idw_pred=mw_resid_idw,
        feature_table=table,
        log_distance_info=ld_info,
        multi_wall_info=mw_info,
        observed_anchor_values=target[fit_mask].copy(),
    )


def _logdistance_residual_table(
    prep: SamplePrepared,
    config: Dict[str, Any],
    query_indices: np.ndarray | None = None,
) -> FeatureTable:
    """Features and log-distance residual targets for the controlled prior swap.

    Shares the source sampling, ExtraTrees family, and non-prior features with
    WallPath-PI. The only fitted propagation base is log-distance, and all
    sparse anchor residual features are regenerated relative to that base.
    In particular, no multi-wall prediction or multi-wall residual-IDW channel
    is offered to the new estimator, even as an unused candidate column.
    Wall/geometry descriptors remain intentionally available: this isolates
    the benefit of the wall-*dependent prior*, not the use of walls in general.
    """
    table = build_feature_table(
        prep.sample,
        prep.base_maps,
        sparse_mask=prep.sparse_mask,
        multiwall_pred=prep.log_distance_pred,
        material_ids=[int(x) for x in config.get("material_ids", [1, 2, 3])],
        feature_cfg=config.get("feature_set", {}) or {},
        baseline_pred_maps={
            "fspl_pred_db": prep.fspl_pred,
            "log_distance_pred_db": prep.log_distance_pred,
        },
        query_indices=query_indices,
    )
    forbidden = {"multi_wall_pred_db", "multi_wall_residual_idw_pred_db"}
    if forbidden.intersection(table.feature_names):
        raise AssertionError("Log-distance control accessed a multi-wall prediction channel")
    if not np.all(np.isfinite(table.X)):
        raise ValueError("Log-distance control has non-finite feature values")
    return table


def _select_training_indices(n_valid: int, max_points: int, seed: int, sample_id: str) -> np.ndarray | None:
    """Deterministically choose which valid pixels become training rows.

    Returns ``None`` to indicate "use every valid pixel" (the caller then builds
    the full dense table); otherwise a sorted index array into the row-major
    valid-pixel ordering. The selection is identical to the previous post-hoc
    row subsampling, so training data is unchanged.
    """
    n_valid = int(n_valid)
    max_points = int(max_points)
    if max_points <= 0 or n_valid <= max_points:
        return None
    from wallpath_pi.utils.hashing import stable_int_hash
    rng = np.random.default_rng(stable_int_hash("train_points", sample_id, seed))
    return np.sort(rng.choice(np.arange(n_valid), size=max_points, replace=False))


def _resolve_prepare_n_jobs(config: Dict[str, Any]) -> int:
    """Number of workers for sample-level feature preparation (default 1).

    Reads ``prepare_n_jobs`` from the flattened config (``train.prepare_n_jobs``)
    and falls back to ``system.prepare_n_jobs``. Defaults to 1 so behavior is
    serial and bit-for-bit unchanged unless the option is explicitly set.
    """
    val = config.get("prepare_n_jobs")
    if val is None:
        val = (config.get("system") or {}).get("prepare_n_jobs")
    try:
        n = int(val) if val is not None else 1
    except (TypeError, ValueError):
        n = 1
    return max(1, n)


def _resolve_prepare_backend(config: Dict[str, Any]) -> str:
    """joblib backend for parallel preparation (default ``loky`` process pool).

    Set ``train.prepare_backend`` (or ``system.prepare_backend``) to
    ``threading`` to avoid per-worker pickling/memory overhead on Windows.
    """
    val = config.get("prepare_backend")
    if val is None:
        val = (config.get("system") or {}).get("prepare_backend")
    return str(val) if val else "loky"


def _prepare_train_sample_rows(
    sample: SceneSample,
    config: Dict[str, Any],
    sparse_rate: float,
    sparse_seed: int,
    max_points: int,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, list[str]]:
    """Build the per-sample training rows (feature matrix, targets, base map).

    Top-level and picklable so it can run under a process-based joblib backend
    on Windows. The selected training pixels come from
    :func:`_select_training_indices`, which is seeded only by the global/sparse
    seed and the stable ``sample_id`` hash, so the rows are independent of worker
    order and identical to the serial path.
    """
    n_valid = int(np.asarray(sample.valid_mask, dtype=bool).sum())
    query_indices = _select_training_indices(n_valid, max_points=max_points, seed=sparse_seed, sample_id=sample.sample_id)
    prep = _prepare_sample(sample, config, sparse_rate, sparse_seed, query_indices=query_indices)
    table = prep.feature_table
    # Per-row multi-wall residual-IDW base prediction, in the same row order as
    # the feature table (the query mask nonzero order is row-major and matches
    # the feature rows). It never uses any dense evaluation label.
    base_resid_idw = prep.multi_wall_residual_idw_pred[table.valid_mask].astype(np.float32)
    original = (table.X, table.y, table.y - table.baseline_values,
                base_resid_idw, list(table.feature_names))
    methods = config.get("methods", [])
    if any(m in LOGDISTANCE_TABLE_METHODS for m in methods):
        log_table = _logdistance_residual_table(prep, config, query_indices=query_indices)
        if not np.array_equal(log_table.valid_mask, table.valid_mask):
            raise AssertionError("Log-distance training and original sampled pixels differ")
        # The direct control is trained on ``table.y``; it must be the same
        # observed path loss as the log-distance table's own rows.
        if (any(m in LOGDISTANCE_DIRECT_METHODS for m in methods)
                and not np.array_equal(log_table.y, table.y)):
            raise AssertionError("Log-distance direct target differs from the observed path-loss rows")
        return original + (
            log_table.X,
            log_table.y - log_table.baseline_values,
            list(log_table.feature_names),
        )
    return original



def _train_with_log(model: Any, X: np.ndarray, y: np.ndarray, *, method: str, sparse_rate: float, sparse_seed: int):
    """Train a model with terminal-visible progress logging."""
    rows = getattr(X, "shape", ["?"])[0]
    cols = getattr(X, "shape", ["?", "?"])[1] if len(getattr(X, "shape", [])) > 1 else "?"
    print(
        f"[train] start method={method} rate={sparse_rate:g} seed={sparse_seed} rows={rows:,} features={cols}",
        flush=True,
    )
    t0 = time.perf_counter()
    model.fit(X, y)
    dt = time.perf_counter() - t0
    print(
        f"[train] done  method={method} rate={sparse_rate:g} seed={sparse_seed} time={dt:.1f}s",
        flush=True,
    )
    return model


def _train_models_for_rate_seed(train_samples: List[SceneSample], config: Dict[str, Any], sparse_rate: float, sparse_seed: int) -> Tuple[Dict[str, Any], dict[str, list[str]]]:
    methods = [str(m) for m in config.get("methods", [])]
    max_points = int(config.get("max_train_points_per_sample", 1500))
    n_jobs = _resolve_prepare_n_jobs(config)
    desc = f"prep r={sparse_rate:g} s={sparse_seed}"
    # Sample preparation is independent and order-deterministic, so it can run in
    # parallel without changing any feature value. joblib.Parallel preserves the
    # input order, so the stacked matrices below are identical to serial mode.
    if n_jobs == 1:
        chunks = [
            _prepare_train_sample_rows(sample, config, sparse_rate, sparse_seed, max_points)
            for sample in tqdm(train_samples, desc=desc, leave=False, dynamic_ncols=True, mininterval=1.0)
        ]
    else:
        backend = _resolve_prepare_backend(config)
        chunks = joblib.Parallel(n_jobs=n_jobs, backend=backend)(
            joblib.delayed(_prepare_train_sample_rows)(sample, config, sparse_rate, sparse_seed, max_points)
            for sample in tqdm(train_samples, desc=desc, leave=False, dynamic_ncols=True, mininterval=1.0)
        )
    X_rows = [c[0] for c in chunks]
    y_direct = [c[1] for c in chunks]
    y_residual = [c[2] for c in chunks]
    base_resid_idw_rows = [c[3] for c in chunks]
    feature_names = chunks[-1][4] if chunks else None
    X = np.concatenate(X_rows, axis=0)
    yd = np.concatenate(y_direct, axis=0)
    yr = np.concatenate(y_residual, axis=0)
    base_resid_idw = np.concatenate(base_resid_idw_rows, axis=0)
    full_names = list(feature_names or [])
    geo_names = geometry_feature_names(full_names)
    X_geo = _select_feature_columns(X, full_names, geo_names)
    sa_names = sparse_anchor_feature_names(full_names)
    cal_names = calibration_feature_names(full_names)
    # Constructed only when the new method is requested; legacy training
    # matrices and all previously submitted estimators remain unchanged.
    has_log_table = any(m in LOGDISTANCE_TABLE_METHODS for m in methods)
    if has_log_table:
        log_X = np.concatenate([c[5] for c in chunks], axis=0)
        log_y_residual = np.concatenate([c[6] for c in chunks], axis=0)
        log_names = list(chunks[-1][7])
        if any(list(c[7]) != log_names for c in chunks):
            raise ValueError("Log-distance feature schema differs across source maps")
        if len(log_y_residual) != len(yr):
            raise AssertionError("Log-distance training row budget changed")
    params = config.get("model_params", {}) or {}
    # Optional feature-ablation declarations: {ablation_method_name: [group, ...]}.
    # Only consulted for ``ablation_*`` methods; absent/empty leaves every
    # built-in method numerically unchanged.
    feature_groups_by_method = config.get("feature_groups_by_method", {}) or {}
    models: Dict[str, Any] = {}
    feature_names_by_method: dict[str, list[str]] = {}
    base_seed = int(config.get("seed", 42)) + int(sparse_seed)
    print(
        f"[train] prepared rate={sparse_rate:g} seed={sparse_seed} rows={X.shape[0]:,} full_features={X.shape[1]} methods={len(methods)}",
        flush=True,
    )
    for method in methods:
        if method in ALL_FEATURE_DIRECT_METHODS:
            # All-feature direct RF (the historical ``direct_rf`` control):
            # full feature table, direct path-loss target, original seed.
            m = make_regressor(method, params=params, seed=base_seed)
            _train_with_log(m, X, yd, method=method, sparse_rate=sparse_rate, sparse_seed=sparse_seed)
            models[method] = m
            feature_names_by_method[method] = list(full_names)
        elif method in ALL_FEATURE_DIRECT_EXTRA_METHODS:
            # All-feature direct Extra Trees: identical setup to
            # ``direct_rf_all_features`` (full feature table, direct path-loss
            # target) but an Extra Trees estimator. Distinct seed offset.
            m = make_regressor(method, params=params, seed=base_seed + 23)
            _train_with_log(m, X, yd, method=method, sparse_rate=sparse_rate, sparse_seed=sparse_seed)
            models[method] = m
            feature_names_by_method[method] = list(full_names)
        elif method in GEOMETRY_DIRECT_METHODS:
            # Geometry-only direct RF: excludes baseline-prediction and
            # residual-prior features so it is a fair plain-ML control.
            m = make_regressor(method, params=params, seed=base_seed + 47)
            _train_with_log(m, X_geo, yd, method=method, sparse_rate=sparse_rate, sparse_seed=sparse_seed)
            models[method] = m
            feature_names_by_method[method] = list(geo_names)
        elif method in SPARSE_ANCHOR_DIRECT_METHODS:
            # Sparse-anchor direct RF: geometry features plus the anchor-fitted
            # physics predictions and anchor-distance/density features, but none
            # of the residual shortcut features. Direct path-loss target.
            m = make_regressor(method, params=params, seed=base_seed + 71)
            X_sa = _select_feature_columns(X, full_names, sa_names)
            _train_with_log(m, X_sa, yd, method=method, sparse_rate=sparse_rate, sparse_seed=sparse_seed)
            models[method] = m
            feature_names_by_method[method] = list(sa_names)
        elif method == "wallpath_rf":
            m = make_regressor("wallpath_rf", params=params, seed=base_seed + 17)
            _train_with_log(m, X, yr, method=method, sparse_rate=sparse_rate, sparse_seed=sparse_seed)
            models["wallpath_rf"] = m
            feature_names_by_method["wallpath_rf"] = list(full_names)
        elif method == "wallpath_extra":
            m = make_regressor("wallpath_extra", params=params, seed=base_seed + 31)
            _train_with_log(m, X, yr, method=method, sparse_rate=sparse_rate, sparse_seed=sparse_seed)
            models["wallpath_extra"] = m
            feature_names_by_method["wallpath_extra"] = list(full_names)
        elif method == "wallpath_extra_no_mw_channels":
            # One-factor ablation: original multi-wall residual target and
            # original ExtraTrees random state; drop only two input channels.
            selected = mw_reduced_feature_names(full_names)
            selected_X = _select_feature_columns(X, full_names, selected)
            m = make_regressor("wallpath_extra", params=params, seed=base_seed + 31)
            _train_with_log(
                m, selected_X, yr,
                method=method, sparse_rate=sparse_rate, sparse_seed=sparse_seed,
            )
            models[method] = m
            feature_names_by_method[method] = selected
        elif method in LOGDISTANCE_RESIDUAL_METHODS:
            # Same log-distance residual labels, sampled pixels, tree parameters
            # and random state for both variants. Only the explicit wall feature
            # columns are removed in the no-wall control.
            names = (logdistance_no_wall_feature_names(log_names)
                     if method == "logdistance_residual_extra_no_wall"
                     else list(log_names))
            X_selected = _select_feature_columns(log_X, log_names, names)
            m = make_regressor("wallpath_extra", params=params, seed=base_seed + 31)
            _train_with_log(
                m, X_selected, log_y_residual,
                method=method, sparse_rate=sparse_rate, sparse_seed=sparse_seed,
            )
            models[method] = m
            feature_names_by_method[method] = names
        elif method in LOGDISTANCE_DIRECT_METHODS:
            # Same rows, feature columns, ExtraTrees settings and random state
            # as ``logdistance_residual_extra``; the target is the observed
            # path loss, so the fitted log-distance prior is only an input.
            m = make_regressor("wallpath_extra", params=params, seed=base_seed + 31)
            _train_with_log(
                m, log_X, yd,
                method=method, sparse_rate=sparse_rate, sparse_seed=sparse_seed,
            )
            models[method] = m
            feature_names_by_method[method] = list(log_names)
        elif method in FACTORIAL_RESIDUAL_METHODS:
            names = factorial_feature_names(method, full_names)
            X_selected = _select_feature_columns(X, full_names, names)
            residual_target = (yd - base_resid_idw if factorial_uses_residual_idw_base(method) else yr)
            m = make_regressor("wallpath_extra", params=params, seed=base_seed + 31)
            _train_with_log(
                m, X_selected, residual_target,
                method=method, sparse_rate=sparse_rate, sparse_seed=sparse_seed,
            )
            models[method] = m
            feature_names_by_method[method] = names
        elif is_ablation_method(method):
            # Feature-ablation variant of WallPath-PI: Extra Trees on the
            # multi-wall residual target, with inputs restricted to the named
            # feature groups from ``feature_groups_by_method`` (full table when
            # unspecified). A deterministic per-name seed keeps each variant
            # reproducible and mutually distinct.
            from wallpath_pi.utils.hashing import stable_int_hash
            groups = feature_groups_by_method.get(method)
            abl_names = feature_group_columns(full_names, groups) if groups else list(full_names)
            X_abl = _select_feature_columns(X, full_names, abl_names)
            abl_seed = base_seed + 90 + int(stable_int_hash("feature_ablation", method) % 10000)
            m = make_regressor("wallpath_extra", params=params, seed=abl_seed)
            _train_with_log(m, X_abl, yr, method=method, sparse_rate=sparse_rate, sparse_seed=sparse_seed)
            models[method] = m
            feature_names_by_method[method] = list(abl_names)
        elif method in CALIBRATED_RESIDUAL_METHODS:
            # Calibrated correction: Extra Trees regressing the residual of the
            # multi-wall residual-IDW base (``true - base``) on the curated,
            # inference-safe feature subset.
            cal_target = yd - base_resid_idw
            m = make_regressor("wallpath_calibrated", params=params, seed=base_seed + 53)
            X_cal = _select_feature_columns(X, full_names, cal_names)
            _train_with_log(m, X_cal, cal_target, method=method, sparse_rate=sparse_rate, sparse_seed=sparse_seed)
            models[method] = m
            feature_names_by_method[method] = list(cal_names)
    return models, feature_names_by_method


def _chunked_predict(model: Any, X: np.ndarray, chunk_size: int) -> np.ndarray:
    """Predict over dense feature rows in bounded-size chunks.

    Numerically identical to ``model.predict(X)`` (rows are independent); the
    chunking only caps peak memory when scoring full-map feature tables.
    """
    n = int(X.shape[0])
    chunk_size = int(chunk_size)
    if chunk_size <= 0 or n <= chunk_size:
        return model.predict(X).astype(np.float32)
    out = np.empty(n, dtype=np.float32)
    for start in range(0, n, chunk_size):
        stop = min(start + chunk_size, n)
        out[start:stop] = model.predict(X[start:stop]).astype(np.float32)
    return out


def fit_anchor_additive_bias(
    raw_prediction: np.ndarray,
    observed_path_loss: np.ndarray,
    anchor_mask: np.ndarray,
    valid_mask: np.ndarray,
) -> tuple[float, int]:
    """Fit a scalar additive offset using *only* declared target anchors.

    ``raw_prediction`` must be the estimator's prediction before any anchor
    overwrite or clipping. ``observed_path_loss`` is read exclusively at the
    intersection of the supplied anchor and valid masks. A missing or invalid
    calibration set is fatal rather than silently using non-anchor labels.

    Note: full-feature direct models already use anchor-derived context, so
    in-sample anchor prediction can have self-influence. This is the explicit
    simple-bias control, not a leave-one-anchor-out or cross-fitted estimate.
    """
    raw = np.asarray(raw_prediction)
    obs = np.asarray(observed_path_loss)
    anchors = np.asarray(anchor_mask, dtype=bool)
    valid = np.asarray(valid_mask, dtype=bool)
    if not (raw.shape == obs.shape == anchors.shape == valid.shape):
        raise ValueError("Calibration predictions, observations and masks must have identical shapes")
    mask = anchors & valid & np.isfinite(raw) & np.isfinite(obs)
    count = int(mask.sum())
    if not count:
        raise ValueError("Cannot calibrate frozen direct estimator: no finite valid anchors")
    bias = float(np.mean(obs[mask].astype(np.float64) - raw[mask].astype(np.float64)))
    if not np.isfinite(bias):
        raise ValueError("Non-finite anchor-fitted calibration bias")
    return bias, count


def fit_crossfit_anchor_bias(
    prep: SamplePrepared,
    model: Any,
    config: Dict[str, Any],
    sparse_rate: float,
    sparse_seed: int,
    feature_names: Sequence[str],
    *,
    n_folds: int = 3,
    eval_chunk_size: int = 20000,
) -> tuple[float, int]:
    """Estimate frozen direct-model bias from held-out target anchors.

    Each anchor receives one out-of-fold prediction, with its observation
    hidden from EVERY target-dependent prior and feature. A fold's other
    calibration anchors are also withheld while evaluating that fold. All
    available anchors are still used for the final dense prediction. The
    original source estimator and its feature selection remain unchanged.
    """
    if n_folds < 2:
        raise ValueError("Cross-fitted bias calibration requires at least 2 folds")
    sample = prep.sample
    anchors = np.asarray(prep.sparse_mask, dtype=bool)
    flat_anchor_ids = np.flatnonzero(anchors)
    n = len(flat_anchor_ids)
    if n < n_folds:
        raise ValueError(f"Not enough anchors for {n_folds} crossfit folds: {n}")
    valid_flat_ids = np.flatnonzero(sample.valid_mask)
    anchor_row_ids = np.searchsorted(valid_flat_ids, flat_anchor_ids)
    if (np.any(anchor_row_ids >= len(valid_flat_ids)) or
            not np.array_equal(valid_flat_ids[anchor_row_ids], flat_anchor_ids)):
        raise AssertionError("Some calibration anchors are not valid feature rows")

    rng = np.random.default_rng(stable_int_hash(
        "bias_crossfit", sample.sample_id, int(sparse_seed), float(sparse_rate)
    ))
    shuffled = rng.permutation(n)
    folds = np.array_split(shuffled, n_folds)
    residuals = np.empty(n, dtype=np.float64)
    for fold in folds:
        heldout_flat = flat_anchor_ids[fold]
        observed_mask = anchors.copy()
        observed_mask.flat[heldout_flat] = False
        # Set ALL non-training-anchor labels (including the held-out fold and
        # all dense scoring targets) to NaN BEFORE any fitting or features.
        visible_y = np.full(sample.path_loss.shape, np.nan, dtype=np.float32)
        visible_y[observed_mask] = sample.path_loss[observed_mask]
        censored = replace(sample, path_loss=visible_y)
        fold_prep = _prepare_sample(
            censored, config, sparse_rate, sparse_seed,
            query_indices=np.asarray(anchor_row_ids[fold], dtype=np.intp),
        )
        if not np.array_equal(fold_prep.sparse_mask, observed_mask):
            raise AssertionError("Crossfit preparation changed the observed anchor set")
        if fold_prep.feature_table.X.shape[0] != len(fold):
            raise AssertionError("Crossfit feature table query count mismatch")
        if not np.isnan(fold_prep.feature_table.y).all():
            raise AssertionError("Crossfit held-out target unexpectedly accessible")
        X = _select_feature_columns(
            fold_prep.feature_table.X,
            list(fold_prep.feature_table.feature_names),
            list(feature_names),
        )
        pred = _chunked_predict(model, X, eval_chunk_size).astype(np.float64)
        obs = sample.path_loss.ravel()[heldout_flat].astype(np.float64)
        if not np.isfinite(pred).all() or not np.isfinite(obs).all():
            raise ValueError("Nonfinite out-of-fold calibration values")
        residuals[fold] = obs - pred
    bias = float(np.mean(residuals))
    if not np.isfinite(bias):
        raise ValueError("Nonfinite cross-fitted calibration bias")
    return bias, int(n)


def _predictions_for_prepared(
    prep: SamplePrepared,
    models: Dict[str, Any],
    methods: Iterable[str],
    eval_chunk_size: int = 20000,
    feature_names_by_method: dict[str, list[str]] | None = None,
    calibration_offsets: dict[str, tuple[float, int]] | None = None,
    crossfit_config: Dict[str, Any] | None = None,
    crossfit_sparse_rate: float | None = None,
    crossfit_sparse_seed: int | None = None,
) -> Dict[str, np.ndarray]:
    H, W = prep.sample.path_loss.shape
    valid = prep.feature_table.valid_mask
    names_by_method = feature_names_by_method or {}

    def _model_columns(method: str) -> np.ndarray:
        wanted = names_by_method.get(method)
        if not wanted:
            return prep.feature_table.X
        full_names = list(prep.feature_table.feature_names)
        return _select_feature_columns(prep.feature_table.X, full_names, wanted)

    preds: Dict[str, np.ndarray] = {}
    direct_cache: Dict[str, np.ndarray] = {}

    def _raw_direct_prediction(method: str) -> np.ndarray:
        # Predict the frozen model only once per target map, even if both its
        # ordinary and bias-corrected results are requested.
        if method not in direct_cache:
            if method not in models:
                raise KeyError(f"Missing frozen direct estimator for {method}")
            arr = np.full((H, W), np.nan, dtype=np.float32)
            arr[valid] = _chunked_predict(models[method], _model_columns(method), eval_chunk_size)
            direct_cache[method] = arr
        return direct_cache[method]

    base_map = {
        "fspl": prep.fspl_pred,
        "log_distance": prep.log_distance_pred,
        "multi_wall": prep.multi_wall_pred,
        "idw": prep.idw_pred,
        "multi_wall_residual_idw": prep.multi_wall_residual_idw_pred,
    }
    for method in methods:
        if method in base_map:
            preds[method] = base_map[method].astype(np.float32)
        elif method in BIAS_CROSSFIT_DIRECT_METHODS:
            source_method = BIAS_CROSSFIT_DIRECT_METHODS[method]
            if (crossfit_config is None or crossfit_sparse_rate is None or
                    crossfit_sparse_seed is None):
                raise ValueError("Crossfit methods require sample evaluation context")
            if source_method not in models:
                raise KeyError(f"Missing frozen direct estimator for {source_method}")
            eval_cfg = crossfit_config.get("evaluation", {}) or {}
            n_folds = int(eval_cfg.get("bias_crossfit_folds", 3))
            offset, anchor_count = fit_crossfit_anchor_bias(
                prep, models[source_method], crossfit_config,
                float(crossfit_sparse_rate), int(crossfit_sparse_seed),
                names_by_method.get(source_method) or prep.feature_table.feature_names,
                n_folds=n_folds, eval_chunk_size=eval_chunk_size,
            )
            raw_pred = _raw_direct_prediction(source_method)
            corrected = np.full((H, W), np.nan, dtype=np.float32)
            corrected[valid] = (raw_pred[valid].astype(np.float64) + offset).astype(np.float32)
            preds[method] = corrected
            if calibration_offsets is not None:
                calibration_offsets[method] = (offset, anchor_count)
        elif method in BIAS_CALIBRATED_DIRECT_METHODS:
            source_method = BIAS_CALIBRATED_DIRECT_METHODS[method]
            raw_pred = _raw_direct_prediction(source_method)
            offset, anchor_count = fit_anchor_additive_bias(
                raw_pred, prep.sample.path_loss, prep.sparse_mask, prep.sample.valid_mask
            )
            corrected = np.full((H, W), np.nan, dtype=np.float32)
            corrected[valid] = (raw_pred[valid].astype(np.float64) + offset).astype(np.float32)
            preds[method] = corrected
            if calibration_offsets is not None:
                calibration_offsets[method] = (offset, anchor_count)
        elif method in DIRECT_METHODS and method in models:
            preds[method] = _raw_direct_prediction(method)
        elif method in LOGDISTANCE_RESIDUAL_METHODS and method in models:
            log_table = _logdistance_residual_table(prep, crossfit_config or {})
            if not np.array_equal(log_table.valid_mask, valid):
                raise AssertionError("Log-distance and primary evaluation masks differ")
            wanted = names_by_method.get(method) or log_table.feature_names
            X_log = _select_feature_columns(log_table.X, log_table.feature_names, wanted)
            arr = np.full((H, W), np.nan, dtype=np.float32)
            arr[valid] = (log_table.baseline_values +
                          _chunked_predict(models[method], X_log, eval_chunk_size))
            preds[method] = arr
        elif method in LOGDISTANCE_DIRECT_METHODS and method in models:
            # Direct counterpart: the frozen model output is the prediction;
            # no fitted prior is added back.
            log_table = _logdistance_residual_table(prep, crossfit_config or {})
            if not np.array_equal(log_table.valid_mask, valid):
                raise AssertionError("Log-distance and primary evaluation masks differ")
            wanted = names_by_method.get(method) or log_table.feature_names
            X_log = _select_feature_columns(log_table.X, log_table.feature_names, wanted)
            arr = np.full((H, W), np.nan, dtype=np.float32)
            arr[valid] = _chunked_predict(models[method], X_log, eval_chunk_size)
            preds[method] = arr
        elif method in FACTORIAL_RESIDUAL_METHODS and method in models:
            expected_features = factorial_feature_names(method, prep.feature_table.feature_names)
            if names_by_method.get(method) != expected_features:
                raise ValueError(f"Factorial estimator feature schema mismatch for {method}")
            base = (prep.multi_wall_residual_idw_pred[valid]
                    if factorial_uses_residual_idw_base(method)
                    else prep.feature_table.baseline_values)
            arr = np.full((H, W), np.nan, dtype=np.float32)
            arr[valid] = base.astype(np.float32) + _chunked_predict(
                models[method], _model_columns(method), eval_chunk_size
            )
            preds[method] = arr
        elif (method in RESIDUAL_RF_METHODS or is_ablation_method(method)) and method in models:
            arr = np.full((H, W), np.nan, dtype=np.float32)
            residual = _chunked_predict(models[method], _model_columns(method), eval_chunk_size)
            arr[valid] = prep.feature_table.baseline_values + residual
            preds[method] = arr
        elif method in CALIBRATED_RESIDUAL_METHODS and method in models:
            # Final prediction = multi-wall residual-IDW base + learned correction.
            arr = np.full((H, W), np.nan, dtype=np.float32)
            correction = _chunked_predict(models[method], _model_columns(method), eval_chunk_size)
            arr[valid] = prep.multi_wall_residual_idw_pred[valid].astype(np.float32) + correction
            preds[method] = arr
    return preds


def _evaluate_samples(
    samples: List[SceneSample],
    config: Dict[str, Any],
    sparse_rate: float,
    sparse_seed: int,
    models: Dict[str, Any],
    feature_names_by_method: dict[str, list[str]] | None = None,
    *,
    anchor_noise_sigma_db: float | None = None,
    anchor_noise_realization_seed: int = 0,
) -> Tuple[list[dict], dict[str, np.ndarray]]:
    if anchor_noise_sigma_db is not None:
        sigma = float(anchor_noise_sigma_db)
        if not np.isfinite(sigma) or sigma < 0:
            raise ValueError("Anchor-noise sigma must be finite and nonnegative")
        if [str(m) for m in config.get("methods", [])] != ["wallpath_extra"]:
            raise ValueError(
                "Anchor-noise evaluation currently supports wallpath_extra only"
            )

    methods = [str(m) for m in config.get("methods", [])]
    eval_cfg = config.get("evaluation", {}) or {}
    eval_chunk_size = int(eval_cfg.get("eval_chunk_size", 20000))
    export_npz = bool(eval_cfg.get("export_npz", True))
    rows: list[dict] = []
    primary_rate = float(eval_cfg.get("primary_sparse_rate", sparse_rate))
    primary_seed = int(eval_cfg.get("primary_sparse_seed", sparse_seed))
    # Keep a structurally valid but empty payload when NPZ export is disabled.
    # Dense maps are appended below only when export_npz is true.
    export_payload = {
        "predictions_by_method": {},
        "targets": [],
        "valid_masks": [],
        "wall_counts": [],
        "los_masks": [],
        "sparse_masks": [],
        "tx_positions": [],
        "scene_ids": [],
        "sample_ids": [],
    }
    print(f"[eval] start rate={sparse_rate:g} seed={sparse_seed} samples={len(samples)}", flush=True)
    for sample in tqdm(samples, desc=f"eval r={sparse_rate:g} s={sparse_seed}", leave=False, dynamic_ncols=True, mininterval=1.0):
        if anchor_noise_sigma_db is None:
            prep = _prepare_sample(sample, config, sparse_rate, sparse_seed)
        else:
            from wallpath_pi.evaluation.anchor_noise import make_noisy_anchor_sample

            anchors = make_sparse_mask(
                sample.valid_mask,
                sampling_rate=sparse_rate,
                seed=sparse_seed,
                sample_id=sample.sample_id,
                min_points=int(config.get("min_anchors", 1)),
            )
            anchors = anchors & sample.valid_mask & np.isfinite(sample.path_loss)

            observed_sample = make_noisy_anchor_sample(
                sample,
                anchors,
                sigma_db=float(anchor_noise_sigma_db),
                sparse_seed=sparse_seed,
                realization_seed=anchor_noise_realization_seed,
            )
            prep = _prepare_sample(
                observed_sample, config, sparse_rate, sparse_seed
            )

            if not np.array_equal(prep.sparse_mask, anchors):
                raise AssertionError(
                    "Noise evaluation changed the target anchor mask"
                )
        calibration_offsets: dict[str, tuple[float, int]] = {}
        preds = _predictions_for_prepared(
            prep, models, methods, eval_chunk_size=eval_chunk_size,
            feature_names_by_method=feature_names_by_method,
            calibration_offsets=calibration_offsets,
            crossfit_config=config,
            crossfit_sparse_rate=sparse_rate,
            crossfit_sparse_seed=sparse_seed,
        )
        sample_rows: list[dict] = []
        for method, pred in preds.items():
            met = compute_metrics(
                pred,
                sample.path_loss,
                sample.valid_mask,
                los_mask=prep.base_maps.los,
                wall_count=prep.base_maps.wall_count,
                high_wall_count_threshold=int(eval_cfg.get("high_wall_count_threshold", 2)),
                clip_max_db=float(config.get("clip_max_db", 160.0)),
                clip_min_db=config.get("clip_min_db", None),
                treat_clip_max_as_clipped=bool(config.get("treat_clip_max_as_clipped", True)),
                anchor_count=int(prep.sparse_mask.sum()),
                min_region_pixels=int(eval_cfg.get("min_region_pixels", 5)),
                sparse_mask=prep.sparse_mask,
                wall_mask=sample.wall_mask,
            )
            row = {
                "method": method,
                "sparse_rate": float(sparse_rate),
                "sparse_seed": int(sparse_seed),
                "scene_id": sample.scene_id,
                "sample_id": sample.sample_id,
                "anchor_count": int(prep.sparse_mask.sum()),
                "valid_count": int(sample.valid_mask.sum()),
                "mw_anchor_count": int(prep.multi_wall_info.anchor_count),
                "mw_design_rank": int(prep.multi_wall_info.design_rank),
            }
            row.update(met)
            # Store map-specific offsets in the per-sample CSV; the regular
            # aggregation also reports mean/std of the offsets for each cell.
            if method in calibration_offsets:
                row["calibration_bias_db"] = float(calibration_offsets[method][0])
                row["calibration_anchor_count"] = int(calibration_offsets[method][1])
            row["anchor_count"] = int(prep.sparse_mask.sum())
            row["valid_count"] = int(sample.valid_mask.sum())
            sample_rows.append(row)
        # Paired per-sample deltas against fixed baselines (negative => method is better).
        ref_rmse = {r["method"]: r["rmse"] for r in sample_rows}
        for r in sample_rows:
            mw = ref_rmse.get("multi_wall")
            if mw is not None and np.isfinite(mw) and np.isfinite(r["rmse"]):
                r["rmse_delta_vs_multi_wall"] = float(r["rmse"] - mw)
            else:
                r["rmse_delta_vs_multi_wall"] = float("nan")
            drf = ref_rmse.get("direct_rf")
            if drf is None:
                for _alias in ALL_FEATURE_DIRECT_METHODS:
                    if _alias in ref_rmse:
                        drf = ref_rmse[_alias]
                        break
            if drf is not None and np.isfinite(drf) and np.isfinite(r["rmse"]):
                r["rmse_delta_vs_direct_rf"] = float(r["rmse"] - drf)
            else:
                r["rmse_delta_vs_direct_rf"] = float("nan")
        rows.extend(sample_rows)
        if export_npz and np.isclose(sparse_rate, primary_rate) and int(sparse_seed) == primary_seed:
            export_payload["targets"].append(sample.path_loss.astype(np.float32))
            export_payload["valid_masks"].append(sample.valid_mask.astype(np.uint8))
            export_payload["wall_counts"].append(prep.base_maps.wall_count.astype(np.float32))
            export_payload["los_masks"].append(prep.base_maps.los.astype(np.float32))
            export_payload["sparse_masks"].append(prep.sparse_mask.astype(np.uint8))
            export_payload["tx_positions"].append(np.asarray(sample.tx_xy, dtype=np.float32).reshape(-1)[:2])
            export_payload["scene_ids"].append(sample.scene_id)
            export_payload["sample_ids"].append(sample.sample_id)
            for method, pred in preds.items():
                export_payload["predictions_by_method"].setdefault(method, []).append(pred.astype(np.float32))
    return rows, export_payload


def _object_array(arrays: list) -> np.ndarray:
    """Pack a list of differently shaped arrays into a 1-D object array."""
    obj = np.empty(len(arrays), dtype=object)
    for i, arr in enumerate(arrays):
        obj[i] = arr
    return obj


def _write_npz_payload(payload: dict, out_path: Path) -> None:
    methods = sorted(payload["predictions_by_method"].keys())
    if not methods or not payload["targets"]:
        return

    targets = payload["targets"]
    uniform = all(t.shape == targets[0].shape for t in targets)

    common: dict[str, np.ndarray] = {
        "methods": np.asarray(methods, dtype=str),
        "scene_ids": np.asarray(payload["scene_ids"], dtype=str),
        "sample_ids": np.asarray(payload["sample_ids"], dtype=str),
    }
    if payload.get("tx_positions"):
        # Tx positions are fixed-length (x, y) per sample and stack regardless.
        common["tx_positions"] = np.stack(payload["tx_positions"], axis=0).astype(np.float32)

    if uniform:
        # Same-shape maps keep the original dense layout so existing readers
        # (which load with allow_pickle=False) are unaffected.
        predictions = np.stack(
            [np.stack(payload["predictions_by_method"][m], axis=0) for m in methods], axis=0
        )
        extra: dict[str, np.ndarray] = {}
        if payload.get("sparse_masks"):
            extra["sparse_masks"] = np.stack(payload["sparse_masks"], axis=0).astype(np.uint8)
        np.savez_compressed(
            out_path,
            predictions=predictions.astype(np.float32),
            targets=np.stack(targets, axis=0).astype(np.float32),
            valid_masks=np.stack(payload["valid_masks"], axis=0).astype(np.uint8),
            wall_counts=np.stack(payload["wall_counts"], axis=0).astype(np.float32),
            los_masks=np.stack(payload["los_masks"], axis=0).astype(np.float32),
            **common,
            **extra,
        )
        return

    # Validation samples can come from buildings with different HxW shapes, which
    # cannot be packed into a single dense tensor. Store the per-sample maps as
    # object arrays plus an explicit shape table. Such files must be read with
    # ``np.load(..., allow_pickle=True)``; the ``variable_shapes`` flag signals it.
    n_samples = len(targets)
    predictions = np.empty((len(methods), n_samples), dtype=object)
    for mi, method in enumerate(methods):
        per_method = payload["predictions_by_method"][method]
        for si, arr in enumerate(per_method):
            predictions[mi, si] = arr.astype(np.float32)
    extra = {}
    if payload.get("sparse_masks"):
        extra["sparse_masks"] = _object_array(
            [m.astype(np.uint8) for m in payload["sparse_masks"]]
        )
    np.savez_compressed(
        out_path,
        predictions=predictions,
        targets=_object_array([t.astype(np.float32) for t in targets]),
        valid_masks=_object_array([m.astype(np.uint8) for m in payload["valid_masks"]]),
        wall_counts=_object_array([w.astype(np.float32) for w in payload["wall_counts"]]),
        los_masks=_object_array([l.astype(np.float32) for l in payload["los_masks"]]),
        shapes=np.asarray([t.shape for t in targets], dtype=np.int64),
        variable_shapes=np.asarray(True),
        **common,
        **extra,
    )


def run_experiment(config: Dict[str, Any]) -> Path:
    repo_root = Path(config.get("repo_root", Path.cwd())).resolve()
    data_root = resolve_data_root(config["data_root"], repo_root=repo_root)
    results_root = resolve_results_root(config["results_root"], repo_root=repo_root)
    train_csv = resolve_csv_path(data_root, config["train_csv"])
    val_csv = resolve_csv_path(data_root, config["val_csv"])
    eval_csv = resolve_csv_path(data_root, config.get("eval_csv", config["val_csv"]))
    config["_resolved_data_root"] = str(data_root)
    config["_resolved_train_csv"] = str(train_csv)
    config["_resolved_val_csv"] = str(val_csv)
    config["_resolved_eval_csv"] = str(eval_csv)
    if bool(config.get("cache_features", False)):
        cache_root = resolve_cache_root(config.get("cache_root"), repo_root=repo_root)
        cache_root.mkdir(parents=True, exist_ok=True)
        config["_resolved_cache_root"] = str(cache_root)
    seed_everything(int(config.get("seed", 42)), deterministic=bool(config.get("deterministic", True)), num_threads=config.get("num_threads"))
    run_dir = get_next_run_dir(results_root, str(config.get("experiment_name", "wallpath_pi")))
    (run_dir / "models").mkdir(exist_ok=True)
    (run_dir / "plots").mkdir(exist_ok=True)
    started_at = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    start = time.time()

    train_manifest = WallPathManifest(train_csv, data_root)
    val_manifest = WallPathManifest(val_csv, data_root)
    eval_manifest = WallPathManifest(eval_csv, data_root)
    train_samples = list(train_manifest.iter_samples())
    val_samples = list(val_manifest.iter_samples())
    eval_samples = list(eval_manifest.iter_samples())
    sparse_rates = [float(x) for x in config.get("sparse_rates", [0.05])]
    sparse_seeds = [int(x) for x in config.get("sparse_seeds", [11])]
    all_rows: list[dict] = []
    model_paths = []
    feature_rows = []
    primary_payload = None

    for rate in sparse_rates:
        for sp_seed in sparse_seeds:
            print(f"[stage] rate={rate:g} seed={sp_seed}: train", flush=True)
            models, feature_names_by_method = _train_models_for_rate_seed(train_samples, config, rate, sp_seed)
            for method, model in models.items():
                method_feature_names = feature_names_by_method.get(method, [])
                model_path = run_dir / "models" / f"{method}_rate_{str(rate).replace('.', 'p')}_seed_{sp_seed}.joblib"
                joblib.dump({"model": model, "feature_names": method_feature_names, "method": method, "sparse_rate": rate, "sparse_seed": sp_seed}, model_path)
                model_paths.append(str(model_path.resolve()))
                imp = feature_importance(model, method_feature_names)
                for feat, val in imp.items():
                    feature_rows.append({"method": method, "sparse_rate": rate, "sparse_seed": sp_seed, "feature": feat, "importance": float(val)})
            rows, payload = _evaluate_samples(eval_samples, config, rate, sp_seed, models, feature_names_by_method=feature_names_by_method)
            all_rows.extend(rows)
            eval_cfg = config.get("evaluation", {}) or {}
            if np.isclose(rate, float(eval_cfg.get("primary_sparse_rate", rate))) and int(sp_seed) == int(eval_cfg.get("primary_sparse_seed", sp_seed)):
                primary_payload = payload

    per_sample_csv = run_dir / "per_sample_metrics.csv"
    pd.DataFrame(all_rows).to_csv(per_sample_csv, index=False)
    aggregate_rows = aggregate_metric_rows(all_rows, group_keys=["method", "sparse_rate", "sparse_seed"])
    final_csv = run_dir / "final_evaluation_results.csv"
    pd.DataFrame(aggregate_rows).sort_values(["sparse_rate", "rmse"]).to_csv(final_csv, index=False)
    training_log_csv = run_dir / "training_log.csv"
    pd.DataFrame(aggregate_rows).sort_values(["sparse_rate", "rmse"]).to_csv(training_log_csv, index=False)
    feature_csv = run_dir / "feature_importances.csv"
    pd.DataFrame(feature_rows).to_csv(feature_csv, index=False)
    eval_cfg = config.get("evaluation", {}) or {}
    export_npz = bool(eval_cfg.get("export_npz", True))
    npz_path = run_dir / "eval_outputs_primary.npz"
    # Respect evaluation.export_npz: only write the primary NPZ when enabled.
    # CSV results, feature importances, and run_summary.json are unaffected.
    if export_npz and primary_payload is not None:
        _write_npz_payload(primary_payload, npz_path)

    plot_paths = {}
    try:
        plot_paths["sparse_curves_png"] = str(plot_sparse_curves(per_sample_csv, run_dir / "plots"))
        eval_cfg = config.get("evaluation", {}) or {}
        plot_paths["model_comparison_png"] = str(plot_model_comparison(per_sample_csv, run_dir / "plots", sparse_rate=float(eval_cfg.get("primary_sparse_rate", sparse_rates[0]))))
        if export_npz and npz_path.exists():
            plot_paths["prediction_maps_png"] = str(plot_prediction_maps(npz_path, run_dir / "plots"))
        fi = plot_feature_importance(feature_csv, run_dir / "plots")
        if fi:
            plot_paths["feature_importance_png"] = str(fi)
    except Exception as exc:
        plot_paths["plot_error"] = repr(exc)

    final_df = pd.read_csv(final_csv)
    primary_method = str(config.get("primary_method", "wallpath_rf"))
    primary_rows = final_df[final_df["method"] == primary_method]
    metrics = {}
    if not primary_rows.empty:
        best = primary_rows.sort_values("rmse").iloc[0].to_dict()
        metrics = {f"primary_{k}": v for k, v in best.items() if isinstance(v, (int, float, np.number)) or k in {"method"}}
    dataset_info = {
        "train_samples": int(len(train_samples)),
        "val_samples": int(len(val_samples)),
        "eval_samples": int(len(eval_samples)),
        "train_scenes": int(pd.read_csv(train_csv)[config.get("group_column", "scene_id")].astype(str).nunique()),
        "val_scenes": int(pd.read_csv(val_csv)[config.get("group_column", "scene_id")].astype(str).nunique()),
        "material_ids": [int(x) for x in config.get("material_ids", [1, 2, 3])],
        "sparse_rates": sparse_rates,
        "sparse_seeds": sparse_seeds,
        "methods": [str(m) for m in config.get("methods", [])],
    }
    artifacts = {
        "final_evaluation_results_csv": str(final_csv.resolve()),
        "per_sample_metrics_csv": str(per_sample_csv.resolve()),
        "training_log_csv": str(training_log_csv.resolve()),
        "feature_importances_csv": str(feature_csv.resolve()),
        "eval_outputs_primary_npz": str(npz_path.resolve()) if npz_path.exists() else None,
        "model_paths": model_paths,
    }
    artifacts.update(plot_paths)
    create_run_summary(
        experiment_name=str(config.get("experiment_name", "wallpath_pi")),
        output_dir=run_dir,
        config=config,
        metrics=metrics,
        artifacts=artifacts,
        dataset_info=dataset_info,
        timing_info={
            "start_time": started_at,
            "end_time": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "duration_seconds": round(time.time() - start, 3),
        },
        extra={"primary_method": primary_method},
    )
    return run_dir


def evaluate_saved_run(run_dir: Path, csv_name: str | None = None, sparse_rate: float | None = None, sparse_seed: int | None = None) -> Path:
    run_dir = Path(run_dir).expanduser().resolve()
    if not run_dir.exists():
        raise FileNotFoundError(f"Run directory not found: {run_dir}. Pass an existing run with --run_dir.")
    summary_path = run_dir / "run_summary.json"
    if not summary_path.exists():
        raise FileNotFoundError(
            f"Missing {summary_path.name} in {run_dir}. "
            f"This directory does not look like a completed WallPath-PI run."
        )
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    config = summary["config"]
    config["_full_config"] = yaml_raw = None
    repo_root = Path(config.get("repo_root", run_dir.parents[2] if len(run_dir.parents) > 2 else Path.cwd())).resolve()
    data_root = Path(config.get("_resolved_data_root", config.get("data_root", "data/sample_synthetic"))).resolve()
    eval_csv = resolve_csv_path(data_root, csv_name or config.get("eval_csv", config.get("val_csv", "val_split.csv")))
    eval_cfg = config.get("evaluation", {}) or {}
    rate = float(sparse_rate if sparse_rate is not None else eval_cfg.get("primary_sparse_rate", (config.get("sparse_rates") or [0.05])[0]))
    sp_seed = int(sparse_seed if sparse_seed is not None else eval_cfg.get("primary_sparse_seed", (config.get("sparse_seeds") or [11])[0]))
    manifest = WallPathManifest(eval_csv, data_root)
    samples = list(manifest.iter_samples())
    models = {}
    feature_names_by_method: dict[str, list[str]] = {}
    candidate_methods = list(dict.fromkeys([str(m) for m in (config.get("methods") or [])] + list(DIRECT_RF_METHODS) + list(RESIDUAL_RF_METHODS) + list(CALIBRATED_RESIDUAL_METHODS)))
    for method in candidate_methods:
        path = run_dir / "models" / f"{method}_rate_{str(rate).replace('.', 'p')}_seed_{sp_seed}.joblib"
        if path.exists():
            payload_obj = joblib.load(path)
            models[method] = payload_obj["model"]
            feature_names_by_method[method] = list(payload_obj.get("feature_names") or [])
    rows, payload = _evaluate_samples(samples, config, rate, sp_seed, models, feature_names_by_method=feature_names_by_method)
    tag = f"{Path(eval_csv).stem}_rate_{str(rate).replace('.', 'p')}_seed_{sp_seed}"
    out_csv = run_dir / f"final_evaluation_results_{tag}.csv"
    pd.DataFrame(aggregate_metric_rows(rows, group_keys=["method", "sparse_rate", "sparse_seed"])).sort_values(["sparse_rate", "rmse"]).to_csv(out_csv, index=False)
    out_per = run_dir / f"per_sample_metrics_{tag}.csv"
    pd.DataFrame(rows).to_csv(out_per, index=False)
    out_npz = run_dir / f"eval_outputs_{tag}.npz"
    _write_npz_payload(payload, out_npz)
    return out_csv
