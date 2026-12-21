# Research protocol

These are the rules under which the dense-map experiments were run. They were set before the final Task 1 and transfer runs and apply to every result reported from this repository, including the log-distance models, the ablations and the neural models. The methods are described in [METHOD_NOTES.md](METHOD_NOTES.md) and the commands are in [RUN_COMMANDS.md](RUN_COMMANDS.md).

## Methods

The methods are defined in the method tables of `README.md`. They fall into these groups.

- Analytic and interpolation baselines: `log_distance`, `multi_wall`, `idw` and `multi_wall_residual_idw`. Free-space path loss (`fspl`) is computed as a reference and used as a feature; it is not in the final method list.
- Restricted direct models: `direct_rf_geometry` and `direct_rf_sparse_anchor` predict path loss from restricted feature sets, without the anchor-residual features.
- All-feature direct models: `direct_rf_all_features` and `direct_extra_all_features` receive every engineered feature and predict path loss directly. They are the matched-feature competitors of the residual learners.
- Residual learners: `wallpath_rf`, `wallpath_extra` and `wallpath_calibrated` predict a residual over an anchor-fitted baseline. `wallpath_extra` is WallPath-PI.
- Log-distance models: `logdistance_residual_extra` and its direct counterpart `logdistance_direct_extra`, which differ only in the prediction target.
- Ablations: `logdistance_residual_extra_no_wall`, `wallpath_extra_no_mw_channels` and the three `ablation_*` cells of the factorial design.
- Bias-corrected direct models: the `_bias_calibrated` and `_bias_crossfit` variants of the all-feature direct models, computed at evaluation time.
- Neural models: the direct and residual U-Nets and the indoor adaptation of RadioUNet-S.

The central comparison is between a residual learner and the direct learner with the same inputs, which separates the prediction target from the inputs and the learner. The residual learners are also compared with the strong baselines. An improvement over free-space path loss alone does not count as evidence.

## Required experiments

1. The building-disjoint split of [experimental_splits_icassp2025.md](experimental_splits_icassp2025.md) for every method.
2. Anchor rates of 0.5%, 1%, 5% and 10%.
3. Three anchor seeds (11, 22 and 33), reported as mean and standard deviation.
4. Errors over the full grid and over line-of-sight, non-line-of-sight, high-wall-count (wall count of at least 2) and unclipped pixels; non-anchor errors, which exclude the anchor pixels; and free-space and wall-region errors.
5. `multi_wall_residual_idw` as a required strong baseline.
6. Frozen transfer of the Task 1 models trained at 1% anchors to the B21–B25 maps of Tasks 2 and 3, without retraining.

## Leakage rules

For a validation or test map, the only labels available before scoring are those at the anchors selected by the sparse mask; the dense labels are used only after prediction, to compute the metrics. For a given map, anchor rate and seed, every method sees the same anchors, so all comparisons are paired. `scripts/analysis/audit_leakage.py` checks a dense-map configuration in eight steps: the training and validation buildings are disjoint; the anchors lie inside the valid mask; the sparse-anchor features do not depend on the dense labels; the dense labels enter only the metrics; there are no NaN or Inf values on valid pixels; every map has at least `min_anchors` anchors; no evaluation sample appears in training; and the IDW fill for an empty anchor set does not use the dense target mean. The script exits with an error if any check fails. The protocols of the external 3.5 GHz evaluation are given in [external_3p5ghz_validation.md](external_3p5ghz_validation.md).

## Evidence

Synthetic results are used for debugging only. Reported results come from the ICASSP 2025 dense maps and the measured 3.5 GHz dataset. Map-level bootstrap confidence intervals are computed with `scripts/analysis/bootstrap_metric_ci.py`, and building-cluster bootstrap intervals for the transfer results with `scripts/analysis/analyze_transfer_statistics.py`. The paired contrasts of the log-distance models and of the factorial cells are computed with `scripts/analysis/summarize_logdistance_controls.py` and `scripts/analysis/phycom_factorial_summary.py`.
