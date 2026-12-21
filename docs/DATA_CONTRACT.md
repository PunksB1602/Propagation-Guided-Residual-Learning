# Data contract

The dense-map pipeline reads a CSV manifest and one compressed NPZ file per transmitter map; each NPZ file holds a full `H x W` path-loss raster and the geometry that belongs to it. The same training and evaluation code serves all dense-map datasets, synthetic or public. The measured 3.5 GHz point data are read directly from their source CSV files ([external_3p5ghz_validation.md](external_3p5ghz_validation.md)).

The loader accepts the column and array aliases listed below. Arrays are read with `np.load(..., allow_pickle=False)`.

## Dense-map manifest (CSV)

Each row of the manifest identifies one transmitter map and points to its NPZ file. `scene_id` is the grouping key of the building-disjoint split. The optional columns are used when present; otherwise the values are read from the NPZ file.

| Column | Requirement | Description |
| --- | --- | --- |
| `scene_id` | Required | Building or layout identifier; grouping key for the building-disjoint split. |
| `sample_id` | Required | Unique transmitter or map identifier. |
| `scene_path` | Required | Path to the NPZ file, relative to `paths.data_root`. `map_path` is accepted and renamed to `scene_path` by the loader. |
| `tx_x`, `tx_y` | Recommended | Transmitter pixel coordinates, used when the NPZ file does not contain them. |
| `frequency_hz` | Recommended | Carrier frequency in hertz. |
| `resolution_m`, `cell_size_m` or `pixel_size_m` | Recommended | Metres per pixel. |
| `antenna_id`, `split`, `notes` | Optional | Metadata, passed through unchanged. |

## Scene arrays (NPZ)

All rasters in a file share the same `H x W` grid. Masks are boolean or 0/1 integer arrays; floating-point arrays are in decibels or in the physical units given below. The transmitter position, carrier frequency and resolution can be stored in the NPZ file or given in the manifest row.

| Array | Requirement | Description |
| --- | --- | --- |
| `path_loss` or `path_loss_db` | Required | `H x W` path-loss map in decibels. `target` and `target_db` are also accepted. |
| `valid_mask` | Required | `H x W` mask of valid receiver cells; only valid cells are scored. Aliases `mask` and `receiver_mask`. |
| `material_map` | Required | `H x W` integer material raster, `0` for free space and positive integers for walls and obstacles. Aliases `materials` and `building_map`. |
| `tx_xy`, or scalar `tx_x` and `tx_y` | Required | Transmitter pixel coordinate `(x, y)`, from the NPZ file or the manifest row. |
| `frequency_hz` | Required | Carrier frequency in hertz. |
| `resolution_m`, `cell_size_m` or `pixel_size_m` | Required | Metres per pixel. |
| `wall_mask` | Optional | `H x W` obstacle mask. If absent, the loader uses `material_map > 0`. |
| `transmittance` | Optional | `H x W` channel, summed along the transmitter ray for the line-integral features. |
| `reflectance` | Optional | `H x W` channel, summed along the transmitter ray for the line-integral features. |
| `scene_id`, `sample_id` | Optional | Scalar string metadata, used when the manifest does not give them. |

The ICASSP converter also writes `distance_img`, the third input channel of the dataset, which is stored but not used, and the identifiers `antenna_id`, `task_id`, `building_id` and `frequency_id`.

## Material identifiers

The default material identifiers are `[1, 2, 3]` (`dataset.material_ids`). In the synthetic data they are light, medium and heavy walls, with transmittance 0.65, 0.45 and 0.25. In the converted ICASSP data they are the weak, medium and strong interface-strength classes of the converter ([preprocessing_icassp2025.md](preprocessing_icassp2025.md)). For another dataset, its own material mapping should be kept in a metadata file and `dataset.material_ids` set to match, so that the per-material wall counts keep their meaning.
