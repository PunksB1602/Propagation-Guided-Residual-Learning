# Third-party data

## Measured 3.5 GHz dataset

The external 3.5 GHz evaluation ([external_3p5ghz_validation.md](external_3p5ghz_validation.md)) uses a published dataset of indoor path-loss measurements:

- Title: *Path Loss Dataset for Fifth Generation of Wireless Communications in Indoor*
- Creators: Perdomo-Reyes, P.; Galván-Tejada, G. M.; Meneses-Viveros, A.
- Record: Open Science Framework, DOI [10.17605/OSF.IO/T9EDP](https://doi.org/10.17605/OSF.IO/T9EDP)
- Files used: `PL_Comms_C1.csv`, `PL_Comms_C2.csv`, `PL_Library_C1.csv`, `PL_Library_C2.csv`, `PL_SSE_C1.csv` and `PL_SSE_C2.csv`

The source files are not included in this repository; they are obtained from the OSF record.

## Licence

The OSF record is released under the Creative Commons Attribution 4.0 International licence (CC BY 4.0, <https://creativecommons.org/licenses/by/4.0/>). The licence permits copying, redistribution and adaptation, including for commercial purposes, provided that appropriate attribution is given, a link to the licence is provided and changes are indicated. For values taken from this repository, attribution means crediting the creators, citing the OSF record and its DOI, linking to the licence and stating that the values are derived from the dataset.

The related journal article (for example the Scientific Data paper) is a separate work under its own licence, which may be more restrictive (such as CC BY-NC-ND 4.0). This repository uses only the OSF dataset and does not reproduce the article text.

The MIT licence of this repository ([LICENSE](../LICENSE)) covers the code only. It does not cover the dataset or the values derived from it.

## Dataset-derived files in this repository

The following committed files contain values derived from the dataset; their redistribution is subject to CC BY 4.0:

- `results/external_3p5ghz_*/run_summary.json`: the names, MD5 and SHA-256 hashes and row counts of the six source files; the names of the derived feature columns (distance, wall counts per material, scenario and configuration indicators); and, for the five removed rows, row-level fields including the receiver coordinate, the transmitter–receiver distance and the measured path loss (`pl_db`).
- `results/external_3p5ghz_*/per_sample_metrics.csv`: one row per evaluated point, with the source identifiers (`row_uid`, `source_file`), `scenario`, `config`, the receiver coordinate (`coord`), `distance_m`, the measured path loss (`target_pl_db`), the prediction (`pred_pl_db`), the errors (`error_db`, `abs_error_db`), the method and the split information (`split`, `random_seed`, `fold`).
- `results/external_3p5ghz_*/final_evaluation_results.csv` and `pooled_evaluation_results.csv`: metrics computed from the measured path loss.
- `results/external_3p5ghz_grouped_summary/`, `results/external_3p5ghz_fewshot_summary/`, `results/external_3p5ghz_random_three_seed_summary.csv` and the tables `table4_external_3p5ghz_grouped_rmse.*`, `table5_external_3p5ghz_fewshot_rmse.*` and `table7_measured_compact.*` in `paper_artifacts/tables/` and `paper_artifacts/table_sources/`: summary statistics derived from the dataset.
- [`results/external_3p5ghz_results_manifest.json`](../results/external_3p5ghz_results_manifest.json): an inventory of the generated external output files.

The per-point files do not reproduce every source column, but they keep the measured path loss, the coordinates and the identifiers. Anyone redistributing the dataset or these files should give the attribution described above and keep the dataset licence and the article licence apart; in case of doubt about a particular use, the OSF record is the reference.
