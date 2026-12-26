# Propagation-Guided Residual Learning for Indoor Path-Loss Maps

Code and results for the paper *Propagation-Guided Residual Learning from Sparse Measurements for Indoor Path-Loss Maps across Unseen Frequencies and Antennas* by Dinanath Padhya and Pankaj Bhatt, published in *Physical Communication* ([doi:10.1016/j.phycom.2026.103542](https://doi.org/10.1016/j.phycom.2026.103542)).

This work predicts dense indoor path-loss maps from a small number of measured anchor points. For each map, a simple propagation model (the prior) is refitted to the anchors, and a learner trained on other buildings and then kept frozen predicts only the remaining residual. WallPath-PI is the implementation of this formulation with a multi-wall prior and an ExtraTrees residual learner on raster wall features and the anchors. The work compares learners that predict the residual with learners that predict the path loss directly from the same inputs, and asks whether the residual target transfers better to unseen frequencies and antennas. No dense label of an evaluated map is used before prediction. The wall descriptors are material proxies derived from the reflectance and transmittance channels of the input images, not annotated materials. The Python package `wallpath_pi` is named after WallPath-PI and contains all methods of this work.

The dense-map experiments use the ICASSP 2025 Indoor Pathloss dataset: Task 1 for training and evaluation, and Tasks 2 and 3 for frozen cross-task transfer, with buildings B1–B20 for training and B21–B25 for evaluation. A measured 3.5 GHz point dataset is evaluated separately.

## Terms

| Term | Meaning |
|---|---|
| Path loss | Attenuation of the signal between the transmitter and a receiver position, in dB. A map gives it for every pixel of a floor plan. |
| Anchor | A pixel whose path loss is measured and given to the method. The anchor rate is the share of the valid pixels of a map that are anchors (0.5% to 10%). |
| Anchor seed | The random seed that selects the anchors (11, 22 or 33). Results are means over the three seeds. |
| Prior | A simple propagation model fitted to the anchors of one map: the log-distance law or the multi-wall model. |
| Residual | The path loss minus the prior. A residual learner predicts this difference, and the prior is added back. |
| Direct learner | A learner that predicts the path loss itself, with the prior as one of its inputs. |
| Frozen transfer | A model trained on Task 1 is applied to Task 2 or Task 3 without retraining. Only the prior and the anchor-based inputs are recomputed from the anchors of the new map. |
| Full-grid and non-anchor error | The error over all valid pixels, and over the valid pixels that are not anchors. |

## Repository layout

```text
configs/          one YAML file per experiment
docs/             methods, protocol, data format and commands
paper_artifacts/  tables and figures of the paper and the files they are built from
results/          outputs of every run and their summaries: metrics per method and per map, statistics, plots and run records
scripts/          command-line programs; analysis/ holds evaluation, statistics, tables and figures
src/wallpath_pi/  Python package: baselines, features, models, training pipeline and metrics
tests/            test suite
```

Files with `phycom` in their name concern the log-distance models, the ablations and the robustness runs.

## Documentation

| Document | Content |
|---|---|
| [docs/METHOD_NOTES.md](docs/METHOD_NOTES.md) | Residual formulation, priors, features, direct counterparts, ablations and neural models |
| [docs/RESEARCH_PROTOCOL.md](docs/RESEARCH_PROTOCOL.md) | Method groups, required experiments, leakage rules and statistics |
| [docs/DATA_CONTRACT.md](docs/DATA_CONTRACT.md) | Manifest and NPZ format of dense-map data |
| [docs/preprocessing_icassp2025.md](docs/preprocessing_icassp2025.md) | ICASSP conversion: material-proxy classes and transmitter coordinates |
| [docs/experimental_splits_icassp2025.md](docs/experimental_splits_icassp2025.md) | Map counts, building split and cross-task transfer protocol |
| [docs/external_3p5ghz_validation.md](docs/external_3p5ghz_validation.md) | External 3.5 GHz evaluation and its results |
| [docs/RUN_COMMANDS.md](docs/RUN_COMMANDS.md) | Commands |
| [docs/REPRODUCIBILITY.md](docs/REPRODUCIBILITY.md) | Run records, seeds, determinism and caching |
| [docs/THIRD_PARTY_DATA.md](docs/THIRD_PARTY_DATA.md) | Licence and attribution of the measured 3.5 GHz dataset |

## Installation

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\Activate.ps1
pip install -r requirements.txt
pip install -e .
```

`requirements.txt` gives the supported minimum versions, including PyTorch for the neural models. The package versions with which the test suite was run are given in [docs/REPRODUCIBILITY.md](docs/REPRODUCIBILITY.md).

## Data

The raw and converted datasets are not included in the repository (`data/` is not tracked). They are obtained from their publishers:

- The ICASSP 2025 Indoor Pathloss dataset was released for [The First Indoor Pathloss Radio Map Prediction Challenge](https://indoorradiomapchallenge.github.io/) at ICASSP 2025 and is linked from its [dataset page](https://indoorradiomapchallenge.github.io/dataset.html). The archive is unpacked and converted with the commands in [docs/RUN_COMMANDS.md](docs/RUN_COMMANDS.md); the conversion is described in [docs/preprocessing_icassp2025.md](docs/preprocessing_icassp2025.md).
- The measured 3.5 GHz dataset is the [Path Loss Dataset for Fifth Generation of Wireless Communications in Indoor](https://osf.io/t9edp/) on the Open Science Framework (CC BY 4.0, see [docs/THIRD_PARTY_DATA.md](docs/THIRD_PARTY_DATA.md)). Its six CSV files are placed in `data/external/3p5ghz_measured` and read directly.

A synthetic data generator is included for testing the pipeline.

## Running

Three commands work directly after installation, without any dataset:

```bash
# Test suite
python -m pytest
# The whole pipeline on a small synthetic dataset; a check of the code, not a result
bash scripts/run_smoke_pipeline.sh
# The tables of the paper, regenerated from the committed run outputs
python scripts/analysis/make_paper_tables.py
```

The experiments need the datasets. One of the twelve final Task 1 runs, with seed 11 and 1% anchors, is started with:

```bash
python scripts/train.py --config configs/config_icassp2025_task1_final_seed11_r001.yaml
```

The commands for conversion, splits, the final runs, transfer, the neural models, the external evaluation and the tables and figures are in [docs/RUN_COMMANDS.md](docs/RUN_COMMANDS.md), in the order in which a full reproduction runs them. Every script supports `--help`.

## Configurations

Files in `configs/`:

| Configuration | Use |
|---|---|
| `config.yaml` | Small synthetic dataset for testing the pipeline |
| `config_research.yaml` | Larger synthetic configuration (four anchor rates, three seeds, larger forests) |
| `config_icassp2025_task1_final_sparse_seed{11,22,33}.yaml` | Final Task 1 experiment, anchor rates 0.5%, 1%, 5% and 10%, one file per seed |
| `config_icassp2025_task1_final_seed{11,22,33}_r{0005,001,005,010}.yaml` | The same experiment with one file per seed and anchor rate; these produced the committed Task 1 runs |
| `config_icassp2025_task1_final_map_export.yaml` | Final Task 1 settings with dense prediction export (seed 11, 0.5% anchors) |
| `config_icassp2025_task1_full_strong.yaml` | Preliminary Task 1 run |
| `config_icassp2025_task1_feature_ablation.yaml` | Feature-group ablation; not run |
| `config_icassp2025_task{2,3}_full_veryfast.yaml` | Task 2 and Task 3 configurations used to create their splits; no run was made with them |
| `config_icassp2025_task{2,3}_transfer_unseen_buildings.yaml` | Frozen Task 1 → Task 2 and Task 3 transfer on B21–B25 |
| `config_phycom_*.yaml` | Log-distance models, input ablations and factorial cells |
| `config_neural_unet_*.yaml`, `config_neural_radiounet_*.yaml` | Neural models; the commands are listed in `neural_experiment_manifest.json` |
| `executed/` | Configuration files as executed, where they differ from the current files |

The ICASSP configurations prepare features with four workers (`train.prepare_n_jobs: 4`); in early timing runs, six workers gave no meaningful speed-up and identical metrics. For a new dense-map dataset, an ICASSP configuration can be copied with new `paths`, `dataset.material_ids` and split settings.

## Methods

Formulas, fallbacks and features are given in [docs/METHOD_NOTES.md](docs/METHOD_NOTES.md), and the roles of the method groups in [docs/RESEARCH_PROTOCOL.md](docs/RESEARCH_PROTOCOL.md).

| Method | Group | Target and inputs |
|---|---|---|
| `fspl` | Reference | Free-space path loss; computed as a feature and not in the final method list |
| `log_distance` | Baseline | Log-distance law fitted on the anchors of each map |
| `multi_wall` | Baseline | Log-distance term plus the wall counts per material class along the ray, fitted on the anchors of each map |
| `idw` | Baseline | Inverse-distance interpolation of the anchor path loss |
| `multi_wall_residual_idw` | Strong baseline | `multi_wall` plus an inverse-distance interpolation of the anchor residuals |
| `direct_rf_geometry` | Restricted direct | Random forest on path loss, without the baseline predictions (`*_pred_db`) and the anchor-residual features (`anchor_residual_*`) |
| `direct_rf_sparse_anchor` | Restricted direct | Random forest on path loss, with the anchor-fitted baseline predictions but without `multi_wall_residual_idw_pred_db` and the anchor-residual features |
| `direct_rf_all_features` | All-feature direct | Random forest on path loss from the full feature table (aliases `direct_rf`, `all_feature_rf`) |
| `direct_extra_all_features` | All-feature direct | ExtraTrees on path loss from the full feature table (alias `all_feature_extra`) |
| `wallpath_rf` | Residual learner | Random forest on the residual of `multi_wall`, full feature table |
| `wallpath_extra` | Residual learner (WallPath-PI) | ExtraTrees on the residual of `multi_wall`, full feature table |
| `wallpath_calibrated` | Residual learner | ExtraTrees on the residual of `multi_wall_residual_idw`, from the geometry, wall, material, anchor-distance and anchor-density features and the baseline predictions, without the anchor-residual features |

The models added to test the formulation use the log-distance prior or remove inputs ([docs/METHOD_NOTES.md](docs/METHOD_NOTES.md)):

| Method | Group | Target and inputs |
|---|---|---|
| `logdistance_residual_extra` | Residual learner, log-distance prior | ExtraTrees on the residual of `log_distance`; 25 inputs, without the two multi-wall predictions and with the anchor-residual features computed against the log-distance prior |
| `logdistance_direct_extra` | Direct counterpart | ExtraTrees on path loss, with the inputs, source pixels and settings of `logdistance_residual_extra` |
| `logdistance_residual_extra_no_wall` | Input ablation | `logdistance_residual_extra` without the eight line-of-sight, wall and material inputs (17 inputs) |
| `wallpath_extra_no_mw_channels` | Input ablation | `wallpath_extra` without the two multi-wall prediction inputs (25 inputs); run for seed 11 only |
| `ablation_mw_no_residual_context` | Factorial cell | ExtraTrees on the residual of `multi_wall`, without the six inputs that hold residual values (21 inputs) |
| `ablation_mwidw_full` | Factorial cell | ExtraTrees on the residual of `multi_wall_residual_idw`, full feature table |
| `ablation_mwidw_no_residual_context` | Factorial cell | ExtraTrees on the residual of `multi_wall_residual_idw`, without the six inputs that hold residual values |

The evaluation-only controls `direct_rf_all_features_bias_calibrated` and `direct_extra_all_features_bias_calibrated` add a per-map offset, fitted on the anchors, to the frozen direct models; the `_bias_crossfit` versions estimate the offset out of fold, so that no anchor's own label enters the offset applied to it.

The neural models, a direct and a residual U-Net on the same input features and an indoor adaptation of RadioUNet-S, are run by `scripts/analysis/run_neural_unet_selection.py`, `run_neural_unet_final.py` and `run_neural_radiounet.py`, with the network in `src/wallpath_pi/models/unet.py`. They need PyTorch. Their results are in four folders:

| Folder | Content |
|---|---|
| `results/neural_unet/` | Direct and residual U-Net, seeds 11, 22 and 33: per-map metrics on Task 1 and Task 3, and training curves. Task 2 is the Ant1 subset of Task 3. |
| `results/neural_radiounet_seed11/` | RadioUNet-S: epoch selection on B17–B20 and the seed-11 model |
| `results/neural_radiounet_seeds22_33/` | RadioUNet-S: seeds 22 and 33, trained with the selected epochs |
| `results/neural_summary/` | Three-seed summary of the neural models (`FINAL_COMPARISON.csv`, `FINAL_PER_SEED.csv`), from which the neural table of the paper is generated. It also holds seed-11 rows of tree models from an earlier comparison, which the paper does not use. |

The record files inside these folders keep the folder and script names in use when the runs were made.

## Task 1 results

Mean per-map RMSE (dB) on buildings B21–B25, averaged over anchor seeds 11, 22 and 33 ([results/task1_final_3seed_mean_std.csv](results/task1_final_3seed_mean_std.csv)). Rows are ordered by RMSE at 0.5% anchors.

| Method | 0.5% | 1% | 5% | 10% |
|---|--:|--:|--:|--:|
| `direct_extra_all_features` | 3.205 | 2.878 | 2.214 | 1.938 |
| `direct_rf_all_features` | 3.222 | 2.890 | 2.228 | 1.949 |
| `wallpath_extra` | 3.328 | 2.967 | 2.249 | 1.951 |
| `wallpath_calibrated` | 3.341 | 3.019 | 2.408 | 2.179 |
| `wallpath_rf` | 3.342 | 2.998 | 2.291 | 1.986 |
| `multi_wall_residual_idw` | 4.094 | 3.681 | 2.987 | 2.748 |
| `idw` | 4.774 | 4.244 | 3.371 | 3.079 |
| `direct_rf_sparse_anchor` | 5.039 | 5.036 | 5.006 | 4.971 |
| `multi_wall` | 6.059 | 5.954 | 5.870 | 5.861 |
| `direct_rf_geometry` | 6.701 | 6.215 | 7.079 | 6.503 |
| `log_distance` | 7.502 | 7.468 | 7.444 | 7.442 |

- `wallpath_extra` has the lowest RMSE of the three residual learners at every anchor rate.
- Its RMSE is lower than that of `multi_wall_residual_idw` by 0.77, 0.71, 0.74 and 0.80 dB at the four rates, and lower than that of `idw` by 1.45 and 1.28 dB at 0.5% and 1%.
- At 0.5% anchors its non-line-of-sight RMSE is 3.44 dB against 4.17 dB for `multi_wall_residual_idw`, and its high-wall-count RMSE 3.59 dB against 4.32 dB.
- The all-feature direct models are slightly more accurate on Task 1: Direct ExtraTrees has a 0.12 dB lower RMSE at 0.5% and a 0.01 dB lower RMSE at 10%.

## Cross-task transfer results

The Task 1 models trained at 1% anchors (one per seed) were applied without retraining to the B21–B25 maps of Task 2, which adds the frequencies f2 and f3, and of Task 3, which also adds the antennas Ant2–Ant5, at a 1% target anchor rate. Mean per-map RMSE (dB) over the three seeds ([Task 2](results/task1_to_task2_final_3seed_mean_std.csv), [Task 3](results/task1_to_task3_final_3seed_mean_std.csv), [log-distance models](results/phycom_logdistance_controls_summary/method_summary.csv)). Rows are ordered by RMSE on Task 2.

| Method | Task 2 | Task 3 |
|---|--:|--:|
| `logdistance_residual_extra` | 4.292 | 4.501 |
| `logdistance_residual_extra_no_wall` | 4.424 | 4.563 |
| `direct_rf_all_features_bias_crossfit` | 4.797 | 5.402 |
| `wallpath_extra` | 4.819 | 5.320 |
| `direct_extra_all_features_bias_crossfit` | 4.900 | 5.657 |
| `direct_rf_all_features` | 4.927 | 5.871 |
| `wallpath_calibrated` | 5.134 | 6.276 |
| `wallpath_rf` | 5.240 | 6.300 |
| `direct_extra_all_features` | 5.519 | 7.767 |
| `multi_wall_residual_idw` | 5.627 | 5.856 |
| `logdistance_direct_extra` | 6.016 | 10.076 |
| `idw` | 6.161 | 6.296 |

With identical inputs, predicting the residual instead of the path loss lowers the RMSE of ExtraTrees by 12.7% and 31.5% on Tasks 2 and 3 with the multi-wall prior (`wallpath_extra` against `direct_extra_all_features`) and by 28.6% and 55.3% with the log-distance prior (`logdistance_residual_extra` against `logdistance_direct_extra`). For the random forest it raises the RMSE (`wallpath_rf` against `direct_rf_all_features`). The log-distance residual learner is more accurate than `wallpath_extra` on both tasks, so the gain does not depend on the multi-wall prior.

By transfer condition ([results/transfer_condition_summary/transfer_condition_mean_std.csv](results/transfer_condition_summary/transfer_condition_mean_std.csv)), the all-feature Direct RF is slightly more accurate than `wallpath_extra` on the source-like Ant1-f1 maps (2.89 against 2.97 dB), while `wallpath_extra` is more accurate on the frequency-shifted Ant1-f2/f3 maps (5.74 against 5.95 dB) and on the Ant2–Ant5 maps of Task 3 (5.40 against 6.02 dB).

The neural models, from a separate implementation with the same building split and anchor masks, reach the following RMSE on Tasks 2 and 3 ([paper_artifacts/table_sources/table5_neural_reconstruction.csv](paper_artifacts/table_sources/table5_neural_reconstruction.csv), from `results/neural_summary/`): direct U-Net 5.156 and 6.590 dB, residual U-Net 3.725 and 4.077 dB, and RadioUNet-S 4.293 and 4.607 dB. The residual U-Net is the most accurate method of this work.

The results of the external 3.5 GHz evaluation are in [docs/external_3p5ghz_validation.md](docs/external_3p5ghz_validation.md).

## Run outputs

A training run writes to `results/<experiment_name>/run_<N>/`; a transfer run writes to the directory given by `--out-dir`.

```text
final_evaluation_results.csv   metrics per method, anchor rate and seed
training_log.csv               copy of final_evaluation_results.csv
per_sample_metrics.csv         metrics per map, for paired comparisons and bootstrap intervals
feature_importances.csv        feature importances of the tree models
plots/                         figures (PNG and PDF)
run_summary.json               resolved configuration, metrics, fingerprints and source manifest
resolved_config.yaml           resolved configuration
models/*.joblib                trained models (not tracked)
eval_outputs_primary.npz       dense predictions, written only with evaluation.export_npz: true
```

All run outputs except the model files are committed. The contents of `run_summary.json` are described in [docs/REPRODUCIBILITY.md](docs/REPRODUCIBILITY.md).

## Citation

Please cite the article when using this code or its results:

D. Padhya, P. Bhatt, Propagation-guided residual learning from sparse measurements for indoor path-loss maps across unseen frequencies and antennas, *Physical Communication* 82 (2027) 103542. https://doi.org/10.1016/j.phycom.2026.103542

```bibtex
@article{PADHYA2027103542,
  author  = {Dinanath Padhya and Pankaj Bhatt},
  title   = {Propagation-guided residual learning from sparse measurements for indoor path-loss maps across unseen frequencies and antennas},
  journal = {Physical Communication},
  volume  = {82},
  pages   = {103542},
  year    = {2027},
  doi     = {10.1016/j.phycom.2026.103542}
}
```

## Licence

The code is released under the MIT licence ([LICENSE](LICENSE)). The values derived from the measured 3.5 GHz dataset are subject to CC BY 4.0 ([docs/THIRD_PARTY_DATA.md](docs/THIRD_PARTY_DATA.md)).
