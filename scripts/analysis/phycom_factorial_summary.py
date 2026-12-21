from pathlib import Path
import json
import numpy as np
import pandas as pd

SEEDS = (11, 22, 33)
TASKS = {1: 250, 2: 750, 3: 5550}
BUILDINGS = ("B21", "B22", "B23", "B24", "B25")
N_BOOT = 20000
BOOT_SEED = 20261021

VARIANTS = {
    "A": ("wallpath_extra", None),
    "B": ("ablation_mw_no_residual_context", "mw_no_residual_context"),
    "C": ("ablation_mwidw_full", "mwidw_full"),
    "D": ("ablation_mwidw_no_residual_context", "mwidw_no_residual_context"),
}

CONTRASTS = {
    "MW_residual_features": {"A": -1, "B": 1},
    "MWIDW_residual_features": {"C": -1, "D": 1},
    "MWIDW_base_full": {"A": 1, "C": -1},
    "MWIDW_base_reduced": {"B": 1, "D": -1},
    "feature_base_interaction": {"A": -1, "B": 1, "C": 1, "D": -1},
}

OUTPUT = Path("results/phycom_factorial_summary")
OUTPUT.mkdir(parents=True, exist_ok=True)
rng = np.random.default_rng(BOOT_SEED)

def source_path(task, seed, variant):
    method, suffix = VARIANTS[variant]

    if suffix is None:
        if task == 1:
            return Path(
                f"results/wallpath_pi_task1_final_seed{seed}_r001/"
                "run_1/per_sample_metrics.csv"
            )
        return Path(
            f"results/transfer_task1_to_task{task}_final_seed{seed}_r001/"
            "per_sample_metrics.csv"
        )

    if task == 1:
        return Path(
            f"results/phycom_factorial_ablation_{suffix}_seed{seed}_r001/"
            "run_1/per_sample_metrics.csv"
        )

    return Path(
        f"results/phycom_factorial_{suffix}_task{task}_seed{seed}_r001/"
        "per_sample_metrics.csv"
    )

seed_rows = []
building_rows = []
contrast_rows = []
manifest = {"bootstrap_replicates": N_BOOT, "bootstrap_seed": BOOT_SEED,
            "source_files": []}

for task, expected in TASKS.items():
    matched = []

    for seed in SEEDS:
        data = {}
        for variant, (method, _) in VARIANTS.items():
            path = source_path(task, seed, variant)
            assert path.is_file(), f"Missing: {path}"

            df = pd.read_csv(path)
            df = df.loc[
                (df["method"] == method)
                & (df["sparse_seed"] == seed)
                & np.isclose(df["sparse_rate"], 0.01)
            ].copy()

            assert len(df) == expected, (task, seed, variant, len(df))
            assert set(df["scene_id"]) == set(BUILDINGS)
            assert not df.duplicated(["scene_id", "sample_id"]).any()

            for metric in ("rmse", "mae", "p90_ae", "non_anchor_rmse"):
                assert np.isfinite(df[metric].to_numpy(dtype=float)).all()

            df = df.set_index(["scene_id", "sample_id"]).sort_index()
            data[variant] = df

            manifest["source_files"].append(str(path))

            row = {
                "task": task, "seed": seed, "variant": variant,
                "maps": len(df)
            }
            for metric in ("rmse", "mae", "p90_ae", "non_anchor_rmse"):
                row[metric] = float(df[metric].mean())
            seed_rows.append(row)

        ref = data["A"]

        for variant in ("B", "C", "D"):
            other = data[variant]
            assert other.index.equals(ref.index), (
                "Sample mismatch", task, seed, variant
            )
            for count_col in ("anchor_count", "valid_count",
                              "non_anchor_count"):
                assert np.array_equal(
                    other[count_col].to_numpy(),
                    ref[count_col].to_numpy()
                ), ("Count mismatch", task, seed, variant, count_col)

        frame = pd.DataFrame({
            variant: data[variant]["rmse"].to_numpy(dtype=float)
            for variant in VARIANTS
        }, index=ref.index).reset_index()

        frame["seed"] = seed
        matched.append(frame)

    all_maps = pd.concat(matched, ignore_index=True)
    assert len(all_maps) == expected * len(SEEDS)

    print(f"\n=== TASK {task} ===")
    print(f"Matched observations: {len(all_maps)}")
    print(f"Distinct buildings: {all_maps.scene_id.nunique()}")

    # Draw whole buildings, never independent maps.
    # The same sampled buildings are retained across all models and seeds.
    building_indices = rng.integers(
        0, len(BUILDINGS), size=(N_BOOT, len(BUILDINGS))
    )

    for name, coefficients in CONTRASTS.items():
        diff = sum(
            weight * all_maps[variant].to_numpy(dtype=float)
            for variant, weight in coefficients.items()
        )

        work = all_maps[["scene_id", "seed"]].copy()
        work["difference"] = diff

        seed_means = (
            work.groupby("seed")["difference"]
            .mean()
            .reindex(SEEDS)
            .to_numpy()
        )

        blocks = (
            work.groupby("scene_id")["difference"]
            .agg(["sum", "count"])
            .reindex(BUILDINGS)
        )

        assert len(blocks) == 5
        assert (blocks["count"] > 0).all()

        sums = blocks["sum"].to_numpy(dtype=float)
        counts = blocks["count"].to_numpy(dtype=float)

        observed = float(diff.mean())

        replicates = (
            sums[building_indices].sum(axis=1)
            / counts[building_indices].sum(axis=1)
        )

        lower, upper = np.quantile(replicates, [0.025, 0.975])

        record = {
            "task": task,
            "contrast": name,
            "mean_gain_db": observed,
            "seed_sd_db": float(np.std(seed_means, ddof=1)),
            "ci95_lower_db": float(lower),
            "ci95_upper_db": float(upper),
            "positive_buildings": int((blocks["sum"] > 0).sum()),
            "buildings": 5,
            "positive_seeds": int((seed_means > 0).sum()),
            "seeds": 3,
        }
        contrast_rows.append(record)

        for building in BUILDINGS:
            part = work.loc[work["scene_id"] == building]
            building_rows.append({
                "task": task,
                "contrast": name,
                "building": building,
                "maps_across_seeds": len(part),
                "mean_gain_db": float(part["difference"].mean()),
            })

        print(
            f"{name:27s} "
            f"{observed:+.6f} dB "
            f"95% CI [{lower:+.6f}, {upper:+.6f}] "
            f"buildings={(blocks['sum'] > 0).sum()}/5"
        )

seed_df = pd.DataFrame(seed_rows)
building_df = pd.DataFrame(building_rows)
contrast_df = pd.DataFrame(contrast_rows)

seed_df.to_csv(OUTPUT / "seed_metrics.csv", index=False)
building_df.to_csv(OUTPUT / "building_effects.csv", index=False)
contrast_df.to_csv(OUTPUT / "contrast_summary.csv", index=False)

summary = (
    seed_df.groupby(["task", "variant"])
    .agg(
        rmse_mean_db=("rmse", "mean"),
        rmse_seed_sd_db=("rmse", "std"),
        mae_mean_db=("mae", "mean"),
        p90_ae_mean_db=("p90_ae", "mean"),
        non_anchor_rmse_mean_db=("non_anchor_rmse", "mean"),
    )
    .reset_index()
)
summary.to_csv(OUTPUT / "factorial_model_summary.csv", index=False)

(OUTPUT / "analysis_manifest.json").write_text(
    json.dumps(manifest, indent=2) + "\n",
    encoding="utf-8"
)

print("\n=== THREE-SEED MODEL SUMMARY ===")
print(summary[[
    "task", "variant", "rmse_mean_db", "rmse_seed_sd_db",
    "non_anchor_rmse_mean_db"
]].round(6).to_string(index=False))

print("\n=== INTERPRETATION CHECKS ===")

for task in TASKS:
    block = contrast_df.loc[contrast_df.task == task]
    for row in block.itertuples():
        excludes_zero = (
            row.ci95_lower_db > 0 or row.ci95_upper_db < 0
        )
        print(
            f"Task {task}, {row.contrast}: "
            f"CI excludes zero={excludes_zero}"
        )

print("\nALL FACTORIAL ANALYSES PASSED")
print("Outputs:", OUTPUT.resolve())
print(
    "Caution: only five independent building clusters; "
    "percentile intervals are descriptive/exploratory."
)
