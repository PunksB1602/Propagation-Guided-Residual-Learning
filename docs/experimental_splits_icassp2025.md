# ICASSP 2025: dataset sizes, building-disjoint split and transfer protocol

This note gives the map counts, the fixed building-disjoint split and the cross-task transfer protocol used with the ICASSP 2025 Indoor Pathloss dataset. The counts were checked against the converted manifests in `data/icassp2025_indoor_converted_*`. The data format is described in [DATA_CONTRACT.md](DATA_CONTRACT.md) and the commands are in [RUN_COMMANDS.md](RUN_COMMANDS.md).

## Split

All ICASSP 2025 experiments use one fixed building-disjoint split:

- training buildings B1–B20 (20 buildings);
- evaluation buildings B21–B25 (5 buildings);
- the same split for Task 1, Task 2 and Task 3, so that no building appears in both training and evaluation.

The split was fixed before any run on B21–B25: the buildings were ordered by number and the last five were held out. The two groups are given as explicit lists in the configurations. [`scripts/make_internal_split.py`](../scripts/make_internal_split.py) builds the split from the `split.train_scenes` and `split.val_scenes` lists of each configuration, so it does not depend on a random seed.

## Why buildings, not maps

The split groups whole buildings (`group_column: scene_id`). All 50, 150 or 1,110 maps of a building share its floor plan, so a random split by map would put nearly the same geometry in training and evaluation and inflate the scores. With whole buildings held out, the evaluation layouts are not seen in training, and the reported error measures generalization to new building geometries.

## Dataset sizes and split counts

| Task | Antennas      | Frequencies | Maps/building | Total | Train (B1-B20) | Eval (B21-B25) |
|------|---------------|-------------|--------------:|------:|---------------:|---------------:|
| 1    | 1 (Ant1)      | 1 (f1)      | 50            | 1250  | 1000           | 250            |
| 2    | 1 (Ant1)      | 3 (f1-f3)   | 150           | 3750  | 3000           | 750            |
| 3    | 5 (Ant1-Ant5) | 3 (f1-f3)   | 1110          | 27750 | 22200          | 5550           |

Task 3 has 1,110 maps per building: 150 for Ant1 (3 frequencies × 50 samples) and 960 for Ant2–Ant5 (4 antennas × 3 frequencies × 80 samples). Running the split on the converted data gives the counts in the table.

## Producing the split

Each Task 2 and Task 3 configuration contains the scene lists:

```yaml
split:
  group_column: scene_id
  train_scenes: [B1, ..., B20]
  val_scenes:   [B21, B22, B23, B24, B25]
```

With both lists present, `make_internal_split.py` assigns the scenes by the lists and checks that the lists are disjoint, that every listed scene exists in `manifest.csv` and that together they cover every scene in the manifest, so each map is in exactly one split. The final Task 1 configurations contain the same lists. The split files (`train_split.csv`, `val_split.csv`, `split_meta.json`, `split_summary.json`) are written to `data/`, which is not tracked.

## Automatic ratio split

Without the two lists, `make_internal_split.py` splits the scenes by ratio (`val_ratio`, `seed`). This mode is not used for the ICASSP 2025 experiments.

## Cross-task transfer protocol

The transfer experiments take a frozen Task 1 model, trained on B1–B20 at a 1% anchor rate with a final configuration, and evaluate it without retraining on Task 2 and Task 3 maps with [`scripts/analysis/evaluate_transfer.py`](../scripts/analysis/evaluate_transfer.py).

B21–B25 form the `val_split.csv` of every task, so the transfer configurations set `eval_csv: val_split.csv`. The evaluation is therefore:

- cross-task: Task 2 adds the frequencies f2 and f3, and Task 3 also adds the antennas Ant2–Ant5, none of which occur in Task 1; and
- on unseen buildings: the Task 1 model was trained on B1–B20 only.

| Task | Transfer target (`val_split.csv`) | Buildings | Maps |
|------|-----------------------------------|-----------|-----:|
| 2    | B21-B25 x 150 maps/building        | B21-B25   | 750  |
| 3    | B21-B25 x 1110 maps/building       | B21-B25   | 5550 |

The transfer configurations are [`configs/config_icassp2025_task2_transfer_unseen_buildings.yaml`](../configs/config_icassp2025_task2_transfer_unseen_buildings.yaml) and [`configs/config_icassp2025_task3_transfer_unseen_buildings.yaml`](../configs/config_icassp2025_task3_transfer_unseen_buildings.yaml).

The transfer runs are in `results/transfer_task1_to_task2_final_seed{11,22,33}_r001/` and `results/transfer_task1_to_task3_final_seed{11,22,33}_r001/`. For each task, the rows of the three runs are collected in `results/task1_to_task{2,3}_final_3seed_all_results.csv`, and the mean and standard deviation over seeds of the main metrics, per method, in `results/task1_to_task{2,3}_final_3seed_mean_std.csv`.

The learned estimators are not updated. On each target map only the analytic baselines and the anchor-derived features are computed, from the target anchors. `run_summary.json` records `retrained = false`, the source run and the target dataset. The Task 2 and Task 3 `train_split.csv` files (B1–B20) are not used in the transfer.
