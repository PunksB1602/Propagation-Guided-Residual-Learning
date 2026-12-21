"""Deterministic anchor-only measurement noise for transfer evaluation.

The returned sample is an observation-only view. Never use its path_loss
array as clean evaluation ground truth.
"""
from dataclasses import replace

import numpy as np

from wallpath_pi.utils.hashing import stable_int_hash


def make_noisy_anchor_sample(
    sample,
    anchor_mask: np.ndarray,
    *,
    sigma_db: float,
    sparse_seed: int,
    realization_seed: int = 0,
):
    """Return a new sample exposing only Gaussian-perturbed anchors.

    Noise uses a stable map/seed-specific RNG. For a fixed map, anchor
    mask and realization seed, the standardized draw is identical for
    every sigma_db, enabling matched sensitivity comparisons.
    """
    sigma = float(sigma_db)
    if not np.isfinite(sigma) or sigma < 0:
        raise ValueError("sigma_db must be finite and nonnegative")

    clean = np.asarray(sample.path_loss, dtype=np.float32)
    anchors = np.asarray(anchor_mask, dtype=bool)
    valid = np.asarray(sample.valid_mask, dtype=bool)

    if anchors.shape != clean.shape or valid.shape != clean.shape:
        raise ValueError("Anchor, validity and target shapes must agree")

    if np.any(anchors & ~valid):
        raise ValueError("Anchor mask contains invalid pixels")

    if not np.all(np.isfinite(clean[anchors])):
        raise ValueError("Anchor observations must be finite")

    observed = np.full(clean.shape, np.nan, dtype=np.float32)
    values = clean[anchors].copy()

    if sigma > 0 and values.size:
        rng = np.random.default_rng(
            stable_int_hash(
                "phycom_anchor_noise_v1",
                str(sample.scene_id),
                str(sample.sample_id),
                int(sparse_seed),
                int(realization_seed),
            )
        )
        standardized_noise = rng.standard_normal(
            values.size
        ).astype(np.float32)
        values = values + np.float32(sigma) * standardized_noise

    observed[anchors] = values
    return replace(sample, path_loss=observed)
