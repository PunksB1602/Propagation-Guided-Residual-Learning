# Run commands

Commands for the workflows of this repository, in the order in which a full
reproduction runs them. Only the synthetic test and the tables and figures of the
paper work without the datasets; all other sections need the converted ICASSP 2025
maps or the measured 3.5 GHz files. The commands are run from the repository root.
Every script supports `--help`, and the scripts that take a
configuration accept `--config path/to/config.yaml`. The commands of the preprocessing
audit are given with its description
([preprocessing_icassp2025.md](preprocessing_icassp2025.md)).

## Synthetic test

A small generated dataset for checking that the pipeline runs. Its numbers are not results.

```bash
python scripts/generate_synthetic_data.py --config configs/config.yaml
python scripts/make_internal_split.py     --config configs/config.yaml
python scripts/verify_repo_ready.py       --config configs/config.yaml
python scripts/train.py                    --config configs/config.yaml --sparse_rates 0.05 --sparse_seeds 11
# one-shot equivalent:
bash scripts/run_smoke_pipeline.sh
```

Inspect the latest run:

```bash
RUN_DIR=$(ls -dt results/wallpath_pi_synthetic/run_* | head -1)
python scripts/evaluate.py                         --run_dir "$RUN_DIR" --csv val_split.csv
python scripts/analysis/plot_sparse_curves.py      --run_dir "$RUN_DIR"
python scripts/analysis/plot_model_comparison.py   --run_dir "$RUN_DIR" --sparse_rate 0.05
python scripts/analysis/plot_prediction_maps.py    --run_dir "$RUN_DIR"
python scripts/analysis/plot_feature_importance.py --run_dir "$RUN_DIR"
python scripts/analysis/plot_region_bars.py        --run_dir "$RUN_DIR" --sparse_rate 0.05
python scripts/analysis/bootstrap_metric_ci.py     --run_dir "$RUN_DIR" --metric rmse --n_boot 200
python scripts/analysis/compare_methods.py         --run-dir "$RUN_DIR"
python scripts/analysis/obstruction_breakdown.py   --run-dir "$RUN_DIR"
python scripts/hash_repository.py                  --root .
```

## ICASSP 2025 dense-map experiment

The dataset archive `ICASSP2025_Dataset.zip` is downloaded from the
[dataset page](https://indoorradiomapchallenge.github.io/dataset.html) of the First
Indoor Pathloss Radio Map Prediction Challenge. Convert the dataset (converter options in
[scripts/converters/README.md](../scripts/converters/README.md); transmitter-coordinate
rule in [preprocessing_icassp2025.md](preprocessing_icassp2025.md)):

```bash
# Unpack the official archive (strips ICASSP2025_Dataset/ and checks every file against the archive)
python scripts/converters/unpack_icassp2025_raw.py --zip path/to/ICASSP2025_Dataset.zip --out data/icassp2025_indoor_raw
# Inspect the detected raw structure without writing anything
python scripts/converters/convert_icassp2025_indoor.py --raw-root data/icassp2025_indoor_raw --dry-run
# Task 1 (final configurations), Task 2 and Task 3 (transfer targets)
python scripts/converters/convert_icassp2025_indoor.py --raw-root data/icassp2025_indoor_raw --task 1 --out-root data/icassp2025_indoor_converted_task1_full --overwrite
python scripts/converters/convert_icassp2025_indoor.py --raw-root data/icassp2025_indoor_raw --task 2 --out-root data/icassp2025_indoor_converted_task2_full --overwrite
python scripts/converters/convert_icassp2025_indoor.py --raw-root data/icassp2025_indoor_raw --task 3 --out-root data/icassp2025_indoor_converted_task3_full --overwrite
```

Create the fixed B1-B20 / B21-B25 split of each task, then verify the Task 1 setup:

```bash
python scripts/make_internal_split.py --config configs/config_icassp2025_task1_final_sparse_seed11.yaml
python scripts/make_internal_split.py --config configs/config_icassp2025_task2_full_veryfast.yaml
python scripts/make_internal_split.py --config configs/config_icassp2025_task3_full_veryfast.yaml
python scripts/verify_repo_ready.py   --config configs/config_icassp2025_task1_final_sparse_seed11.yaml
```

Preflight before the final runs (clean working tree, Python version, byte-compilation,
unit tests, converted data, split, readiness check and leakage audit; it trains only
with `-RunTraining`):

```powershell
.\scripts\preflight_final_task1_seed11.ps1 -ConvertIfMissing
```

Final Task 1 benchmark (anchor rates `0.005, 0.01, 0.05, 0.10`; seeds `11, 22, 33`). The combined configuration of each seed covers all four rates in one run:

```bash
python scripts/train.py --config configs/config_icassp2025_task1_final_sparse_seed11.yaml
python scripts/train.py --config configs/config_icassp2025_task1_final_sparse_seed22.yaml
python scripts/train.py --config configs/config_icassp2025_task1_final_sparse_seed33.yaml
```

The committed run directories `results/wallpath_pi_task1_final_seed{11,22,33}_r{0005,001,005,010}/run_1/` were produced with the twelve single-rate configurations:

```bash
for s in 11 22 33; do for r in 0005 001 005 010; do
  python scripts/train.py --config "configs/config_icassp2025_task1_final_seed${s}_r${r}.yaml"
done; done
```

Three-seed summary of the main metrics (mean and standard deviation per method and anchor rate, as CSV and Markdown). The script accepts the twelve single-rate runs or the three combined runs.

```bash
python scripts/analysis/summarize_sparse_seed_runs.py \
  results/wallpath_pi_task1_final_seed*_r*/run_1 \
  --out-dir results/summaries/task1_final
```

Prediction-map figures for the primary rate:

```bash
python scripts/train.py --config configs/config_icassp2025_task1_final_map_export.yaml
```

Inspect a committed run (seed 11, 0.5% anchors):

```powershell
$run = "results\wallpath_pi_task1_final_seed11_r0005\run_1"
Import-Csv "$run\final_evaluation_results.csv" |
  Select-Object method,sparse_rate,rmse,non_anchor_rmse,mae,p90_ae,non_anchor_p90_ae |
  Sort-Object {[double]$_.sparse_rate}, {[double]$_.rmse} | Format-Table -AutoSize
```

Cross-task transfer: a frozen Task 1 model evaluated on the unseen buildings of
Task 2 and Task 3 ([experimental_splits_icassp2025.md](experimental_splits_icassp2025.md)).
The committed transfer runs used `--source-run results/wallpath_pi_task1_final_seed{11,22,33}_r001/run_1`,
`--target-config configs/config_icassp2025_task{2,3}_transfer_unseen_buildings.yaml` and
`--out-dir results/transfer_task1_to_task{2,3}_final_seed{11,22,33}_r001`. The transfer
needs the saved Task 1 model for the 1% anchor rate at `<source-run>/models/*.joblib`.
Model files are not committed: the committed directory
`results/wallpath_pi_task1_final_seed11_r001/run_1` holds the metrics, per-sample
metrics, plots, the resolved configuration and `run_summary.json`, but no `models/`.
From a fresh clone, the source model is therefore trained first and the transfer is
run against the new run directory.

1. Train the Task 1 source model at 1% anchors (this writes `models/*.joblib`
   into a new run directory):

```bash
python scripts/train.py --config configs/config_icassp2025_task1_final_seed11_r001.yaml
```

2. Run the transfer against the newest run directory that contains saved models.
   The commands below find it, whether training produced `run_1`, `run_2` or a
   later run.

PowerShell:

```powershell
$runParent = "results\wallpath_pi_task1_final_seed11_r001"
$source = Get-ChildItem -Path $runParent -Directory |
  Where-Object { Get-ChildItem "$($_.FullName)\models\*.joblib" -ErrorAction SilentlyContinue } |
  Sort-Object LastWriteTime -Descending |
  Select-Object -First 1 -ExpandProperty FullName
if (-not $source) {
  throw "No run under $runParent contains models\*.joblib. Train the Task 1 1% source run first (python scripts/train.py --config configs/config_icassp2025_task1_final_seed11_r001.yaml) and use the run directory it prints."
}
python scripts/analysis/evaluate_transfer.py `
  --source-run $source `
  --target-config configs/config_icassp2025_task2_transfer_unseen_buildings.yaml `
  --out-dir results/transfer/task1_to_task2_unseen_buildings
```

POSIX shell:

```bash
run_parent=results/wallpath_pi_task1_final_seed11_r001
source=$(ls -1dt "$run_parent"/*/ 2>/dev/null | while read -r d; do
  if ls "$d"models/*.joblib >/dev/null 2>&1; then printf '%s\n' "${d%/}"; break; fi
done)
if [ -z "$source" ]; then
  echo "No run under $run_parent contains models/*.joblib. Train the Task 1 1% source run first (python scripts/train.py --config configs/config_icassp2025_task1_final_seed11_r001.yaml) and use the run directory it prints." >&2
  exit 1
fi
python scripts/analysis/evaluate_transfer.py \
  --source-run "$source" \
  --target-config configs/config_icassp2025_task2_transfer_unseen_buildings.yaml \
  --out-dir results/transfer/task1_to_task2_unseen_buildings
```

The run directory that `train.py` prints at the end can also be passed to
`--source-run` directly. For seeds 22 and 33 the source runs come from
`config_icassp2025_task1_final_seed{22,33}_r001.yaml`; for Task 3 the target
configuration is `config_icassp2025_task3_transfer_unseen_buildings.yaml`.

## Log-distance models, ablations and robustness runs

The other source-trained models are run like the Task 1 models: `train.py` with the source configuration, then `evaluate_transfer.py` with the method key, at 1% source and target anchors. For the log-distance direct model with seed 11 and Task 2, where `<run directory>` is the directory that `train.py` prints at the end:

```bash
python scripts/train.py --config configs/config_phycom_logdistance_direct_seed11_r001.yaml
python scripts/analysis/evaluate_transfer.py \
  --source-run <run directory> \
  --target-config configs/config_phycom_logdistance_direct_task2_transfer.yaml \
  --out-dir results/rerun_logdistance_direct_task2_seed11 \
  --methods logdistance_direct_extra --source-sparse-rate 0.01 --sparse-rates 0.01 --sparse-seeds 11
```

| Model | Source configuration in `configs/` | Method key | Target configuration, Task 2 and Task 3 |
|---|---|---|---|
| Log-distance residual | `config_phycom_logdistance_residual_seed{11,22,33}_r001.yaml` | `logdistance_residual_extra` | `config_phycom_logdistance_task{2,3}_transfer.yaml` |
| Log-distance residual without wall inputs | `config_phycom_logdistance_no_wall_seed{11,22,33}_r001.yaml` | `logdistance_residual_extra_no_wall` | `config_phycom_logdistance_task{2,3}_transfer.yaml` |
| Log-distance direct | `config_phycom_logdistance_direct_seed{11,22,33}_r001.yaml` | `logdistance_direct_extra` | `config_phycom_logdistance_direct_task{2,3}_transfer.yaml` |
| Factorial cell: multi-wall prior, reduced inputs | `config_phycom_factorial_ablation_mw_no_residual_context_seed{11,22,33}_r001.yaml` | `ablation_mw_no_residual_context` | `config_icassp2025_task2_transfer_unseen_buildings.yaml`, `config_phycom_logdistance_task3_transfer.yaml` |
| Factorial cell: multi-wall residual-IDW prior, full inputs | `config_phycom_factorial_ablation_mwidw_full_seed{11,22,33}_r001.yaml` | `ablation_mwidw_full` | as in the row above |
| Factorial cell: multi-wall residual-IDW prior, reduced inputs | `config_phycom_factorial_ablation_mwidw_no_residual_context_seed{11,22,33}_r001.yaml` | `ablation_mwidw_no_residual_context` | as in the row above |
| WallPath-PI without the multi-wall prediction inputs (seed 11, Task 2) | `config_phycom_mw_reduced_seed11_r001.yaml` | `wallpath_extra_no_mw_channels` | `config_icassp2025_task2_transfer_unseen_buildings.yaml` |

The target configurations of one task name the same maps and split and differ only in their experiment name and method list. The fourth factorial cell is `wallpath_extra`. The run directories are `results/phycom_*`.

Three further sets of runs evaluate the frozen Task 1 models of the 1% source runs, with `--source-run results/wallpath_pi_task1_final_seed<seed>_r001/<run>`, `--target-config configs/config_icassp2025_task{2,3}_transfer_unseen_buildings.yaml`, `--source-sparse-rate 0.01` and `--sparse-seeds <seed>`:

| Runs | Further options | Tasks and seeds |
|---|---|---|
| Direct models with anchor-based offset correction (`results/phycom_direct*_bias_*`) | `--sparse-rates 0.01 --bias-crossfit-folds 3 --methods direct_rf_all_features direct_rf_all_features_bias_calibrated direct_rf_all_features_bias_crossfit direct_extra_all_features direct_extra_all_features_bias_calibrated direct_extra_all_features_bias_crossfit` | Tasks 2 and 3, seeds 11, 22 and 33; for seed 11 the two learners are in separate runs |
| Target anchor rate (`results/phycom_rate_sweep_*`) | `--methods wallpath_extra --sparse-rates 0.005 0.05` | Task 2: both rates, three seeds; Task 3: 0.5% with three seeds and 5% with seed 11 |
| Noise on the target anchors (`results/phycom_anchor_noise_*`) | `--methods wallpath_extra --sparse-rates 0.01 --anchor-noise-sigma-db <1, 2 or 4> --anchor-noise-realization-seed 0` | Task 2: three seeds; Task 3: seed 11 |

`scripts/phycom_r3_run_plan.json` lists the source configuration, target configuration and method key of every run of the log-distance direct model and of seeds 22 and 33 of the model without wall inputs. `scripts/run_phycom_r3_logdistance_controls.ps1` is the staged runner used for the reported runs. Some of its stages compare new runs with stored model files of earlier runs, which are not distributed, so a rerun uses the two commands above. The paired contrasts and three-seed summaries are written by `scripts/analysis/summarize_logdistance_controls.py` and, for the factorial cells, by `scripts/analysis/phycom_factorial_summary.py`.

## Neural models

The neural models need PyTorch, a CUDA GPU and the converted Task 1 and Task 3 maps. The Task 2 maps are the Ant1 maps of the Task 3 evaluation set, so Task 2 is scored from the Task 3 run. RadioUNet-S also needs the authors' code at the commit pinned in `configs/neural_experiment_manifest.json`, which also lists the commands. A rerun writes to new output folders:

```bash
git clone https://github.com/RonLevie/RadioUNet.git third_party/RadioUNet
git -C third_party/RadioUNet checkout --detach 36ab70663443af615c37051ce97da14d04925c7a
# U-Nets: epoch selection on B17-B20, then final training and frozen evaluation for seeds 11, 22 and 33
python -u scripts/analysis/run_neural_unet_selection.py
python -u scripts/analysis/run_neural_unet_final.py --phase central --out-dir results/neural_unet_rerun
# RadioUNet-S: epoch selection and seed 11, then seeds 22 and 33 with the selected epochs
python -u scripts/analysis/run_neural_radiounet.py --config configs/config_neural_radiounet_seed11.yaml --out-dir results/neural_radiounet_seed11_rerun
python -u scripts/analysis/run_neural_radiounet.py --config configs/config_neural_radiounet_seeds22_33.yaml --out-dir results/neural_radiounet_seeds22_33_rerun --selection-from results/neural_radiounet_seed11_rerun
```

- Each script records its code and settings in its output folder and refuses to continue in a folder written with other code. A rerun therefore cannot write into the committed folders `results/neural_unet`, `results/neural_radiounet_seed11` and `results/neural_radiounet_seeds22_33`, and the committed RadioUNet-S selection cannot be passed to `--selection-from`.
- The final U-Net run reads the selection from `results/neural_unet_selection` (the `selection_directory` entry of `configs/config_neural_unet_final.yaml`) and stops if the selected epochs differ from `selected_epochs` in that file (36 and 45). The file is then set to the epochs of the rerun.
- The RadioUNet-S selection stops if the best epoch of a stage is its last one. It is continued by repeating the command with `--extend-selection 20`, as in the reported run.
- GPU training is not reproducible bit for bit across hardware and PyTorch versions, so a rerun agrees with the committed results only approximately.

## External 3.5 GHz evaluation

Point measurements, evaluated separately from the dense-map experiments
([external_3p5ghz_validation.md](external_3p5ghz_validation.md)). The six CSV files of
the [OSF record](https://osf.io/t9edp/) are placed in `data/external/3p5ghz_measured`.
The reported runs:

```bash
# Data check (writes results/external_3p5ghz_preflight)
python scripts/analysis/audit_external_3p5ghz_data.py --data-root data/external/3p5ghz_measured
# Random, leave-configuration-out and leave-scenario-out splits, model seeds 11, 22 and 33
for split in random leave_config_out leave_scenario_out; do for seed in 11 22 33; do
  python scripts/analysis/evaluate_external_3p5ghz.py \
    --data-root data/external/3p5ghz_measured \
    --out-dir results/external_3p5ghz_${split}_seed${seed} \
    --split $split --random-seed $seed
done; done
# Few-shot target-scenario calibration: model seed 11, anchor seeds 11, 22 and 33
python scripts/analysis/evaluate_external_3p5ghz.py \
  --data-root data/external/3p5ghz_measured \
  --out-dir results/external_3p5ghz_fewshot_modelseed11 \
  --split leave_scenario_fewshot --random-seed 11 \
  --anchor-fractions 0.01 0.05 0.10 --anchor-seeds 11 22 33
# Summaries and integrity audit (results/external_3p5ghz_{grouped_summary,fewshot_summary,final_integrity})
python scripts/analysis/summarize_external_3p5ghz_grouped.py
python scripts/analysis/summarize_external_3p5ghz_fewshot.py
python scripts/analysis/audit_external_3p5ghz_final_integrity.py
```

`--anchor-counts` (for example `5 10 20`) sets fixed numbers of target anchors instead
of fractions; it was not used for the reported results.

## Tables and figures of the paper

The tables and figures are generated from the committed run outputs in `results/`; no data, model file or GPU is needed. They are kept in `paper_artifacts/`:

| Folder | Content |
|---|---|
| `tables/` | LaTeX tables of the paper, and `table_values.csv` with the values printed in them |
| `figures/` | Figures of the paper |
| `figure_sources/` | TikZ source of the overview figure and the data of the transfer-condition figure |
| `table_sources/` | Tables from which `tables/` is assembled: Task 1, factorial, robustness, transfer, neural and external 3.5 GHz tables |
| `qualitative_reproducibility/` | Data and scripts of the qualitative Task 3 figures |

The commands are run from the repository root, in this order:

```bash
# Paired transfer statistics, written to a new folder (stored in results/transfer_statistics_final)
python scripts/analysis/analyze_transfer_statistics.py --output-dir <new folder>
# Transfer errors by condition (results/transfer_condition_summary) and the data of the transfer-condition figure
python scripts/analysis/summarize_transfer_conditions.py
# Summaries of the factorial cells and of the log-distance models (the second refuses to overwrite)
python scripts/analysis/phycom_factorial_summary.py
python scripts/analysis/summarize_logdistance_controls.py --out-dir <new folder>
# Task 1 and external 3.5 GHz tables (paper_artifacts/table_sources)
python scripts/analysis/generate_base_tables.py \
  --task1-source results/task1_final_3seed_mean_std.csv \
  --external-random results/external_3p5ghz_random_three_seed_summary.csv \
  --external-grouped-pooled results/external_3p5ghz_grouped_summary/three_seed_pooled_mean_std.csv \
  --external-grouped-macro results/external_3p5ghz_grouped_summary/three_seed_macro_mean_std.csv \
  --external-fewshot-pooled results/external_3p5ghz_fewshot_summary/fewshot_pooled_ranking.csv \
  --output-dir paper_artifacts/table_sources
# Task 1 MAE and P90, building-sensitivity and compact 3.5 GHz tables (paper_artifacts/table_sources)
python scripts/analysis/generate_summary_tables.py
# Factorial, robustness, transfer and neural tables (paper_artifacts/table_sources)
python scripts/analysis/generate_factorial_table.py
python scripts/analysis/generate_factorial_contrasts.py
python scripts/analysis/generate_robustness_tables.py
python scripts/analysis/generate_transfer_table.py
python scripts/analysis/generate_neural_table.py
# Tables and figures of the paper (paper_artifacts/tables and paper_artifacts/figures); the overview figure needs xelatex
python scripts/analysis/make_paper_tables.py
python scripts/analysis/make_paper_figures.py
# Qualitative Task 3 figures of the paper, written to a new folder
python paper_artifacts/qualitative_reproducibility/scripts/generate_qualitative_figures_publication.py --output-dir <new folder>
```

The table generators reproduce the files in `paper_artifacts/table_sources` and `paper_artifacts/tables` exactly. Regenerated PDF figures differ from the stored ones in their metadata only.

## Archiving

Checksums of the repository and an inventory of its result files:

```bash
python scripts/hash_repository.py --root .
python scripts/analysis/make_artifact_manifest.py --root . --out artifact_manifest.json
```
