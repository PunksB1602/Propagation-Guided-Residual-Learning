# External 3.5 GHz results

This folder holds the generated outputs of the external 3.5 GHz evaluation ([docs/external_3p5ghz_validation.md](../docs/external_3p5ghz_validation.md)):

- `external_3p5ghz_{random,leave_config_out,leave_scenario_out}_seed{11,22,33}/` and `external_3p5ghz_fewshot_modelseed11/`: the ten runs, each with its run summary, evaluation tables and per-point predictions (`per_sample_metrics.csv`);
- `external_3p5ghz_preflight/`, `external_3p5ghz_grouped_summary/`, `external_3p5ghz_fewshot_summary/`, `external_3p5ghz_final_integrity/` and `external_3p5ghz_random_three_seed_summary.csv`: the data check, the summaries and the final integrity audit.

The per-point files contain the source-row identifiers and the measured path loss needed to check the reported errors; the source CSV files are not included. Licence and attribution of the dataset are given in [THIRD_PARTY_DATA.md](../docs/THIRD_PARTY_DATA.md).

## Inventory

[`external_3p5ghz_results_manifest.json`](external_3p5ghz_results_manifest.json) lists the 71 generated files with path, size, SHA-256 and category. The primary size and hash describe the files as committed, with LF line endings after Git normalisation; `source_working_tree_bytes` and `source_working_tree_sha256` describe the files as generated on Windows, with CRLF line endings. The conversion changes only the line endings, not the predictions, metrics or identifiers.
