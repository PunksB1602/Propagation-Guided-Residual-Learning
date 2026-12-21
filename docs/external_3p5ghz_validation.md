# External measured 3.5 GHz validation

This evaluation tests propagation-guided residual learning on independent point measurements at 3.5 GHz. It is separate from the ICASSP 2025 dense-map benchmark and is not a dense radio-map experiment: no dense map is reconstructed, no Task 1 model is loaded and no transfer from Task 1 is tested. The features and evaluation protocols are specific to this dataset.

The evaluation is implemented in [`scripts/analysis/evaluate_external_3p5ghz.py`](../scripts/analysis/evaluate_external_3p5ghz.py).

## Data and cleaning

The data are the six measurement files (Comms, Library and SSE, configurations C1 and C2) of Perdomo-Reyes et al., DOI 10.17605/OSF.IO/T9EDP; the file names, licence and attribution are given in [`THIRD_PARTY_DATA.md`](THIRD_PARTY_DATA.md).

The final integrity audit (`scripts/analysis/audit_external_3p5ghz_final_integrity.py`) ends with:

```text
CANONICAL RAW COUNT: 2293
CANONICAL REMOVALS: 5
CANONICAL CLEANED COUNT: 2288
FINAL INTEGRITY AUDIT: PASS
```

The five removed rows are:

1. Three terminal rows with invalid target or distance values, one each in Comms C1, Comms C2 and Library C1.
2. Comms C2 coordinate `C-36`, whose recorded path loss of -60 dB is physically implausible. The row was removed, not edited or imputed.
3. Comms C2 coordinate `P-19`, whose required glass-wall count is missing. The row was removed, not imputed.

The retained observations are 1,387 Comms rows, 687 Library rows and 214 SSE rows; configuration C1 contributes 1,168 rows and C2 contributes 1,120. Where a whole source file has no `Elevator` column, the elevator count is set to zero. Rows with isolated missing values in required structural fields are removed.

The final integrity audit passed for all ten final runs: three leave-configuration-out seeds, three leave-scenario-out seeds, three random-split seeds and the few-shot run with model seed 11. It checked the source fingerprints, cleaning counts, protocol labels, seed provenance, test-set coverage, finite predictions, unique prediction keys, the exclusion of few-shot anchors from scoring and the separation of the model seed from the anchor-selection seeds.

The file `results/external_3p5ghz_preflight/duplicate_coord_rows.csv` is the output of the preflight run, which found no duplicate coordinates; it contains only a line ending and is not read by the analysis, table, figure or integrity scripts. The preflight script writes a header-only CSV with the duplicate-row schema when there are no duplicates (tested in `tests/test_external_preflight_empty_schema.py`).

## Features

Structural counts are:

- brick walls;
- wood walls;
- glass walls;
- drywall;
- columns;
- elevator obstruction.

| Method | `log10(d)` | Raw distance | Structural counts | Protocol-permitted indicators |
|---|:---:|:---:|:---:|:---:|
| Log-distance | Yes | No | No | No |
| Multi-wall linear | Yes | No | Yes | No |
| Direct RF / ExtraTrees | Yes | Yes | Yes | Yes, protocol-dependent |
| Residual RF / ExtraTrees (WallPath-RF, WallPath-PI) | Yes | Yes | Yes | Yes, protocol-dependent |

The indicators available depend on the protocol:

- random split: scenario and configuration indicators;
- leave-configuration-out: scenario indicators only;
- leave-scenario-out: configuration indicators only;
- few-shot leave-scenario-out: configuration indicators only.

Within every protocol, Direct RF and WallPath-RF receive the same learned-model input columns, and so do Direct ExtraTrees and WallPath-PI. The direct models predict path loss; the residual learners, WallPath-RF and WallPath-PI, predict the residual relative to the multi-wall baseline. The multi-wall model receives no scenario or configuration indicators and is therefore a structural propagation baseline.

The method keys are `log_distance`, `multi_wall_linear`, `direct_rf`, `direct_extra`, `wallpath_residual_rf` (WallPath-RF) and `wallpath_residual_extra` (WallPath-PI). The few-shot protocol uses `log_distance`, `multi_wall_linear`, `bias_calibrated_log_distance`, `bias_calibrated_multi_wall`, `direct_rf_with_anchors`, `direct_extra_with_anchors`, `wallpath_fewshot_residual_rf` and `wallpath_fewshot_residual_extra`.

## Model settings

The external models use:

- Ridge regularization `alpha = 1.0`;
- 200 trees;
- maximum depth 16;
- minimum leaf size 2;
- `n_jobs = 1`;
- random state equal to the declared seed.

The settings were the same for all protocols; there was no tuning per protocol or on held-out folds.

## Protocols and results

### Random 80/20 split

Each seed changes both the random partition and the tree randomness, so the variability is the mean ± standard deviation over partitions and model randomness.

Pooled point-level RMSE:

| Method | RMSE (dB) |
|---|---:|
| Direct RF | 6.3644 ± 0.1951 |
| WallPath-RF | 6.4498 ± 0.1170 |
| WallPath-PI | 6.4933 ± 0.1242 |
| Direct ExtraTrees | 6.6434 ± 0.1737 |
| Multi-wall | 7.0585 ± 0.1190 |
| Log-distance | 9.9970 ± 0.1793 |

Direct RF was best under this in-distribution reference split.

### Leave-configuration-out

Two fixed folds hold out C1 and C2 in turn. Only the model randomness changes across seeds, so the variability is the mean ± standard deviation over model seeds on fixed folds.

Pooled point-level RMSE:

| Method | RMSE (dB) |
|---|---:|
| WallPath-RF | 6.9735 ± 0.0051 |
| WallPath-PI | 7.0395 ± 0.0055 |
| Direct RF | 7.0975 ± 0.0064 |
| Direct ExtraTrees | 7.1477 ± 0.0047 |
| Multi-wall | 7.3825 |
| Log-distance | 10.1488 |

WallPath-RF was about 1.75% better than Direct RF, for all three model seeds and in both held-out directions. The small standard deviations measure the sensitivity to tree randomness on fixed folds, not the uncertainty for new environments.

### Leave-scenario-out

Three fixed folds hold out Comms, Library and SSE; the variability is computed as for leave-configuration-out.

Pooled point-level RMSE:

| Method | RMSE (dB) |
|---|---:|
| Multi-wall | 10.0829 |
| Direct RF | 10.8921 ± 0.0592 |
| WallPath-PI | 10.9569 ± 0.0104 |
| WallPath-RF | 11.1002 ± 0.0496 |
| Direct ExtraTrees | 11.1432 ± 0.0432 |
| Log-distance | 14.9953 |

Macro equal-scenario RMSE:

| Method | RMSE (dB) |
|---|---:|
| Multi-wall | 10.1850 |
| WallPath-PI | 10.8196 ± 0.0050 |
| WallPath-RF | 10.8771 ± 0.0415 |
| Direct ExtraTrees | 10.9322 ± 0.0405 |
| Direct RF | 10.9476 ± 0.0496 |

The multi-wall model was the most robust when a whole environment was unseen. WallPath-PI was better than Direct RF on the Library and SSE folds but not on Comms. Comms holds about 60.6% of the retained observations and dominates the pooled metric, so both the pooled and the macro results are reported.

## Few-shot target-scenario adaptation

The few-shot protocol holds out one scenario, trains on the other two, gives a small fraction of the held-out rows as target anchors and scores only the remaining non-anchor observations. The fractions are 1%, 5% and 10% of the measured rows, not dense-map pixel rates. The model seed is fixed at 11 and the anchor-selection seeds are 11, 22 and 33; the variability is the mean ± standard deviation over target-anchor selections.

The anchor count is

$$
K = \min\bigl(n-1,\max(1,\mathrm{round}(fn))\bigr),
$$

with Python's built-in rounding. The anchor counts are about 14/69/139 for Comms, 7/34/69 for Library and 2/11/21 for SSE at 1%/5%/10%. A 0.5% condition was not run: it would give only about 7, 3 and 1 anchors, and a single SSE anchor is too few for a stable adaptation.

### Adaptation of the residual learners

The few-shot adaptation of the residual learners keeps the propagation baseline fitted on the source scenarios and adapts the learner to the target:

1. The multi-wall propagation baseline is fitted on source-scenario data only.
2. The baseline is then kept fixed.
3. Source and target-anchor residuals are computed relative to the fixed baseline.
4. The residual learner is trained on the source data plus the target anchors.
5. Only the non-anchor target observations are scored.

Neither the multi-wall baseline nor the complete pipeline is refitted on the target anchors. The separate bias-calibrated multi-wall method tests a simpler adaptation of the physical baseline. IDW is not included because the dataset has no reliable numeric receiver coordinates.

For target-anchor set $A$, the bias-calibration offset is

$$
b_A = \frac{1}{|A|}\sum_{i\in A}\left(PL_i-\widehat{PL}^{\mathrm{src}}_i\right),
$$

and for a non-anchor target observation $j$,

$$
\widehat{PL}^{\mathrm{cal}}_j = \widehat{PL}^{\mathrm{src}}_j+b_A.
$$

### Pooled few-shot rankings

| Anchor fraction | Strongest pooled method | RMSE (dB) |
|---|---|---:|
| 1% | Bias-calibrated multi-wall | 9.0358 ± 0.5486 |
| 5% | Direct ExtraTrees | 7.8821 ± 0.2034 |
| 10% | Direct ExtraTrees | 7.4320 ± 0.0622 |

At 1%, bias-calibrated multi-wall was slightly better than Direct ExtraTrees; at 5% and 10%, Direct ExtraTrees was best. The residual learners are not the strongest few-shot methods.

### Matched adaptation analysis

The adapted predictions of each model are compared with its own zero-shot predictions on exactly the same non-anchor observations, joined by `row_uid` and fold.

The matched RMSE improvements of WallPath-PI are 10.03%, 24.62% and 31.24% at 1%, 5% and 10%; those of WallPath-RF are 11.04%, 24.88% and 31.41%. Target anchors therefore improved the residual learners substantially relative to their own zero-shot predictions. These are gains over the zero-shot version of the same model, not wins over Direct ExtraTrees or the other methods.

## Commands and outputs

The commands are in [RUN_COMMANDS.md](RUN_COMMANDS.md). Each run directory, `results/external_3p5ghz_{random,leave_config_out,leave_scenario_out}_seed{11,22,33}/` and `results/external_3p5ghz_fewshot_modelseed11/`, holds the per-point predictions (`per_sample_metrics.csv`), the evaluation tables and the run summary. The summaries are in `results/external_3p5ghz_grouped_summary/`, `results/external_3p5ghz_fewshot_summary/` and `results/external_3p5ghz_random_three_seed_summary.csv`, and the integrity audit in `results/external_3p5ghz_final_integrity/`.

## Interpretation

Propagation-guided residual learning improved generalization across configurations but was not best in every regime. Direct RF was best under the random split, the linear multi-wall baseline was the most robust under a complete scenario shift, and simple bias calibration was very effective with the fewest target anchors. The residual learners gained substantially over their own zero-shot predictions as more target anchors were given.
