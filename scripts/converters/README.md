# Dataset converters

Dataset-specific parsing is kept out of the core training code. A converter reads the raw files of a dataset and writes the manifest and NPZ format of [docs/DATA_CONTRACT.md](../../docs/DATA_CONTRACT.md):

```text
data/<dataset_name>/
├── manifest.csv
└── scenes/
    ├── sample_000001.npz
    └── ...
```

`convert_template.py` is a starting point for a new dataset. It checks the output format but does not assume any raw layout.

## ICASSP 2025 Indoor converter

`convert_icassp2025_indoor.py` converts the ICASSP 2025 First Indoor Pathloss Radio Map Prediction Challenge dataset (IEEE DataPort, `indoorradiomapchallenge.github.io`). It expects this layout under `--raw-root`:

```text
Inputs/Task_1_ICASSP/    Outputs/Task_1_ICASSP/
Inputs/Task_2_ICASSP/    Outputs/Task_2_ICASSP/
Inputs/Task_3_ICASSP/    Outputs/Task_3_ICASSP/
Positions/               Building_Details/        Radiation_Patterns/
```

Sample files are named `B#_Ant#_f#_S#.png` (for example `B5_Ant1_f2_S10.png`).

- `--task {1,2,3}` (default `1`) selects the task. The converter reads `Inputs/Task_<task>_ICASSP/*.png` and requires the matching image in `Outputs/Task_<task>_ICASSP/`.
- The RGB input channels are reflectance (channel 0), transmittance (channel 1) and distance (channel 2). Reflectance and transmittance are 0 in free space, so walls are the pixels with non-zero reflectance or transmittance. The material classes and the rule for transmitter coordinates outside the map are described in [docs/preprocessing_icassp2025.md](../../docs/preprocessing_icassp2025.md). The distance channel is stored as `distance_img` and is not used by the models.
- The output image is stored as `path_loss`, and `valid_mask` is `isfinite(path_loss)`; wall pixels are not removed.
- The transmitter position is read from `Positions/Positions_B#_Ant#_f#.csv`, row `S#`.
- The frequencies are f1 = 868 MHz, f2 = 1.8 GHz and f3 = 3.5 GHz. The resolution defaults to 0.25 m per pixel (`--resolution-m`). Images keep their native size. `scene_id` is the building (`B#`) and `sample_id` the file stem.

Converting a few maps tests the pipeline end to end:

```bash
python scripts/converters/convert_icassp2025_indoor.py --raw-root data/icassp2025_indoor_raw --out-root data/icassp2025_indoor_converted --task 1 --limit 6 --overwrite
```

The commands for inspecting the raw data and converting the full tasks are in [docs/RUN_COMMANDS.md](../../docs/RUN_COMMANDS.md). Reading the PNG files requires scikit-image, imageio or Pillow. The converter stops with an error when an input has no matching output, when a positions file or its `X`/`Y` columns are missing, or when a transmitter lies further outside the map than the tolerance. `scripts/analysis/audit_dataset.py` checks a converted dataset.
