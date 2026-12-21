# Task 3 qualitative figures: data and scripts

This folder holds the data and the scripts of the Task 3 qualitative figures
of the paper and its supplement.

## Protocol

- Sparse-anchor rate: 0.01
- Sparse seed: 11
- Transfer protocol: frozen source-trained residual learner
- Target-domain retraining: false
- Compared methods:
  - `direct_rf_all_features`
  - `wallpath_extra`

## Selected cases

- Source-like: `B21_Ant1_f1_S36`
- Frequency shift: `B22_Ant1_f2_S37`
- Additional antenna: `B23_Ant5_f1_S3`

The selected cases were predetermined lower-median paired RMSE-difference
examples within their respective transfer conditions.

## Files

- `scripts/generate_qualitative_figures.py`
  - Entry point: checks the inputs and draws the figures.
- `scripts/generate_qualitative_figures_publication.py`
  - The same figures at 500 dpi with embedded fonts, as used in the paper.
- `scripts/plot_qualitative_final_v4_original.py`
  - Plotting code, called through the two scripts above. Its default paths
    are those of the machine on which the figures were made.
- `scripts/export_selected_task3_cases_original.py`
  - Export of the selected cases from the transfer run.
- `data/selected_task3_cases.npz`
  - Targets, predictions, valid masks, sparse-anchor masks, scene/sample
    identifiers, transmitter positions, LOS masks, and wall-count maps.
- `data/selected_case_validation.csv`
  - Per-case metrics recomputed from the NPZ (`*_recomputed`) next to those
    of the transfer run (`*_canonical`), with protocol metadata.
- `data/selected_case_metadata.json`
  - Case-selection and export metadata.
- `figure_manifest_v4.json`
  - Plotting design, source hashes, and output hashes.
- `publication_figure_manifest.json`
  - Settings and output hashes of the 500 dpi export.

## File names in the paper

The 500 dpi export names its files as on the left; the paper uses the names
on the right.

- `task3_b23_predictions_v4.pdf`
  → `figure_task3_qualitative_predictions.pdf`
- `task3_b23_errors_v4.pdf`
  → `figure_task3_qualitative_errors.pdf`
- `supp_source_like_predictions_v4.pdf`
  → `figure_supp_task3_source_like_predictions.pdf`
- `supp_source_like_errors_v4.pdf`
  → `figure_supp_task3_source_like_errors.pdf`
- `supp_frequency_shift_predictions_v4.pdf`
  → `figure_supp_task3_frequency_shift_predictions.pdf`
- `supp_frequency_shift_errors_v4.pdf`
  → `figure_supp_task3_frequency_shift_errors.pdf`

The six PDFs in `paper_artifacts/figures/` are byte-identical to these outputs
(same size and SHA-256).

## Verification

- RMSE, MAE, 90th-percentile absolute error, valid-pixel and anchor counts,
  the non-anchor metrics and the differences to Direct RF were recomputed from
  the NPZ. All comparable values matched those of the transfer run; the largest
  difference was about `4.44e-16` (floating-point round-off).
- No learned parameter was updated on the target domain.

## Regeneration

```bash
# Figures at the default resolution
python paper_artifacts/qualitative_reproducibility/scripts/generate_qualitative_figures.py --output-dir <new folder>
# Figures of the paper (500 dpi, embedded fonts)
python paper_artifacts/qualitative_reproducibility/scripts/generate_qualitative_figures_publication.py --output-dir <new folder>
```

Both scripts write to a new or empty directory. The PNG files of the first
command have the SHA-256 values listed in `figure_manifest_v4.json`. The PDF
files of the second command are those of the paper; they have the same size as
the stored files and differ from them in the creation metadata only.

Before plotting, the scripts check the SHA-256 of the NPZ and of the plotting
script, and of the validation CSV and the metadata JSON with line endings
normalised to LF. The NPZ holds object arrays and is loaded with
`allow_pickle=True`; it must not be replaced by an untrusted file.

`figure_manifest_v4.json` lists the hashes of the two text files with CRLF line
endings. The `portable_wrapper` hash in `publication_figure_manifest.json` is
that of `generate_qualitative_figures.py` at the export of the paper figures;
the script in this folder differs from that version in the input checks only.
