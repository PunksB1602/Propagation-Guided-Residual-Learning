# Configurations as executed

This folder keeps configuration files as they were when final runs were made, where the file in `configs/` has changed since. The runnable configurations are those in `configs/` ([docs/RUN_COMMANDS.md](../../docs/RUN_COMMANDS.md)).

## `config_icassp2025_task2_transfer_unseen_buildings.executed.yaml`

The configuration of the three final Task 1 → Task 2 transfer runs (`results/transfer_task1_to_task2_final_seed{11,22,33}_r001`).

The runs read a working copy with CRLF line endings on Windows; the committed file has LF line endings. The content is the same, and both hashes are recorded:

| Form | SHA-256 |
| --- | --- |
| Committed (LF, this file) | `DD83BEF11C77BA8C18873826210B40AF146A2534374CFA84E8D18B8E24A7980D` |
| As executed (CRLF) | `114A9982957257D0CEB6B5040755F2A1F934AB3DC66909D4402CD3E39CCFB1E5` |

The CRLF hash is the `config_sha256` recorded in the `run_summary.json` of all three runs.

The current [`configs/config_icassp2025_task2_transfer_unseen_buildings.yaml`](../config_icassp2025_task2_transfer_unseen_buildings.yaml) differs from this file only in the number of parallel workers of the two forests:

| Setting | Executed | Current |
| --- | --- | --- |
| `train.model_params.random_forest.n_jobs` | `2` | `4` |
| `train.model_params.extra_trees.n_jobs` | `2` | `4` |

`n_jobs` sets only the number of CPU workers; it does not affect the fitted trees, the random state or the predictions. All other fields are identical, including the tree counts (40 and 60), the depths (18 and 20), the minimum leaf size (1), the seed (42), the anchor rate (0.01), the B1–B20 / B21–B25 split and the metric list. The tree settings of this target configuration are not used in a transfer: the loaded Task 1 models keep their own settings (100 and 150 trees). [`tests/test_executed_task2_config.py`](../../tests/test_executed_task2_config.py) checks that `n_jobs` is the only difference.
