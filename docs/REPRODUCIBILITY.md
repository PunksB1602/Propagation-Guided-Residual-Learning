# Reproducibility

Each run directory records what was computed, from which data, with which configuration and with which source code. Every run writes `run_summary.json` and, next to it, `resolved_config.yaml`; trained models are not committed. The run summary contains:

- the resolved configuration with its MD5 and SHA256 digests, and the hash of the source configuration file;
- the MD5 and SHA256 digests of the train, validation and evaluation split files;
- hashes of the critical source files and a manifest of the `src/` tree;
- the Python and platform details;
- the sparse rates and seeds, the method list, and the primary method, rate and seed used for exported maps;
- the paths of the saved models, tables, NPZ outputs and figures, and the wall-clock timing of the run.

The configuration of every committed run can therefore be recovered from its run summary alone.

The workflow runs in this order, each step using only the checked outputs of the previous one:

1. Generate or convert the data.
2. Create the building-disjoint split ([experimental_splits_icassp2025.md](experimental_splits_icassp2025.md)).
3. Verify the repository and the data contract.
4. Train and evaluate.
5. Run the analysis scripts on the saved outputs only.
6. For archiving, write `SHA256SUMS.txt` for the repository or a run directory with `scripts/hash_repository.py --root <dir>`, and an artifact inventory with `scripts/analysis/make_artifact_manifest.py --root . --out artifact_manifest.json`.

## Seeds and determinism

`experiment.seed` sets the model and training randomness, `split.seed` the automatic ratio split (the fixed ICASSP split does not use it), and each value in `train.sparse_seeds` one sparse-anchor draw. All seeds are recorded in the run summary. The sparse-anchor masks come from a stable SHA-256 hash of `(sample_id, sparse_rate, seed)` in `wallpath_pi/data/sparse.py`, so they are reproducible exactly. Every scikit-learn estimator is constructed with an explicit `random_state`, and NumPy's and Python's global generators are seeded at start-up.

`wallpath_pi.utils.seed.seed_everything`, called with the `system.deterministic` and `system.num_threads` settings, seeds `random` and NumPy, assigns `PYTHONHASHSEED` and, when a thread count is set, `OMP_NUM_THREADS`, `OPENBLAS_NUM_THREADS` and `MKL_NUM_THREADS` in the process environment. CPython, however, fixes hash randomization at interpreter start-up, and the BLAS and OpenMP back-ends read their thread-count variables when their pools are first created (often at import). Setting these variables from inside a running process therefore reliably affects only child processes.

To pin hashing and threading for the current process, set the variables before launching Python. PowerShell:

```powershell
$env:PYTHONHASHSEED = "0"; $env:OMP_NUM_THREADS = "1"
$env:OPENBLAS_NUM_THREADS = "1"; $env:MKL_NUM_THREADS = "1"
python scripts/train.py --config configs/config_icassp2025_task1_final_sparse_seed11.yaml
```

POSIX shells:

```bash
PYTHONHASHSEED=0 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
    python scripts/train.py --config configs/config_icassp2025_task1_final_sparse_seed11.yaml
```

Pinning the thread counts to `1` removes one source of run-to-run variation, the nondeterministic reduction order of multi-threaded BLAS, but does not by itself make the results byte-identical across platforms (next section).

## Cross-platform reproducibility

Three levels of agreement are distinguished:

- Scientifically equivalent metrics. The metric tables, per-sample CSV files
  and derived statistics are expected to reproduce within floating-point
  tolerance given the same code, the same package versions and
  single-threaded BLAS. The test suite was run with CPython 3.11.14,
  numpy 2.4.2, pandas 2.3.3, scipy 1.16.3, scikit-learn 1.7.1, joblib 1.5.3
  and matplotlib 3.10.8 on Windows x64. Exact byte or
  bitwise identity is not guaranteed across operating systems, BLAS
  implementations, CPU architectures, Python versions or scikit-learn builds.
- Visual equivalence of figures. Regenerated figures show the same data, but
  their PNG and PDF files are not guaranteed to be byte-identical across
  operating systems, Matplotlib versions or installed fonts. Renderer metadata,
  font rasterization and embedded timestamps change the bytes but not the
  content.
- Byte-identical files. This holds only for the same platform, versions and
  inputs.

Newly generated outputs should therefore be compared by their numerical content
rather than by a byte hash of a rendered figure.

Some paths in the committed run summaries are absolute paths on the machine that
produced the run (for example a `C:\Users\...\WallPath-PI\...` prefix). They are
not needed for reproduction; the repository-relative structure and the recorded
hashes are sufficient. The artifact manifest records repository-relative POSIX
paths, and new outputs use the same form.

## Base-map feature caching

`compute_base_maps` traces a Bresenham ray from the transmitter to every valid
receiver cell. These maps are static for a given sample, yet they are otherwise
recomputed for every sparse rate and seed. For real ICASSP-scale maps this is the
dominant cost, so the static base maps can be cached to disk.

Enable caching in the config:

```yaml
paths:
  cache_root: ./data/processed/cache/base_maps   # optional; this is the default
dataset:
  cache_features: true
```

Caching is disabled by default (the synthetic test configuration keeps `cache_features: false`),
so tests and quick runs do not write cache files; the final configurations enable it.
When enabled, the resolved cache directory is recorded in `run_summary.json`. The
`WALLPATH_CACHE_ROOT` environment variable overrides `paths.cache_root`.

Cached arrays are `distance_m`, `fspl`, `los`, `wall_count`, `wall_fraction`,
`material_counts`, `transmittance_sum`, `reflectance_sum`, and `valid_mask`. They
are stored as compressed, pickle-free NPZ files (`np.load(..., allow_pickle=False)`),
written atomically via a temporary file.

The cache is addressed by file signature, not by content: the
file name is a SHA-256 of the sample id, the scene file's path and its
size/mtime signature, the transmitter position, frequency, resolution, material
ids, minimum distance, and whether transmittance/reflectance layers are present.
Because the scene contribution is a metadata signature (path, byte size, and
modification time) rather than a hash of the scene bytes, editing a scene file
in place without changing its size or modification time would not by itself
invalidate the entry. Any change to the recorded inputs otherwise produces a new
key, so stale maps are not reused. A corrupt or partial cache file is treated as
a miss and recomputed. The cache lives under `data/processed/`,
which is git-ignored, so cached files are not committed.

## Configurations as executed

The final Task 2 transfer runs were made with `n_jobs: 2` for the two forests; the configuration file in `configs/` sets 4, which changes only the number of workers. The configuration as executed, with its hashes, is kept in [configs/executed/](../configs/executed/README.md).

