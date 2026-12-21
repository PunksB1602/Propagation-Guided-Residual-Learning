from __future__ import annotations

import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

REPO_ROOT = Path(r"C:\Users\Pankaj\WallPath-PI").resolve()
OUTPUT_DIR = Path(
    r"C:\Users\Pankaj\WallPath-PI_AEU_qualitative_export_v1"
).resolve()
CACHE_DIR = OUTPUT_DIR / "base_map_cache"

sys.path.insert(0, str(REPO_ROOT / "src"))

from wallpath_pi.data.dataset import WallPathManifest
from wallpath_pi.training.pipeline import (
    _evaluate_samples,
    _write_npz_payload,
)
from wallpath_pi.utils.config import load_config
from wallpath_pi.utils.paths import (
    resolve_csv_path,
    resolve_data_root,
)
from wallpath_pi.utils.seed import seed_everything


CONFIG_PATH = (
    REPO_ROOT
    / "configs"
    / "config_icassp2025_task3_transfer_unseen_buildings.yaml"
)

SOURCE_RUN = (
    REPO_ROOT
    / "results"
    / "wallpath_pi_task1_final_seed11_r001"
    / "run_1"
)

MODEL_DIR = SOURCE_RUN / "models"

CANONICAL_CSV = (
    REPO_ROOT
    / "results"
    / "transfer_task1_to_task3_final_seed11_r001"
    / "per_sample_metrics.csv"
)

SPARSE_RATE = 0.01
SPARSE_SEED = 11
TOLERANCE = 1.0e-6

SELECTED_CASES = [
    {
        "condition": "Source-like",
        "selection_rule": "lower median paired RMSE difference",
        "sample_index": 36,
        "scene_id": "B21",
        "sample_id": "B21_Ant1_f1_S36",
    },
    {
        "condition": "Frequency shift",
        "selection_rule": "lower median paired RMSE difference",
        "sample_index": 1197,
        "scene_id": "B22",
        "sample_id": "B22_Ant1_f2_S37",
    },
    {
        "condition": "Additional antennas",
        "selection_rule": "lower median paired RMSE difference",
        "sample_index": 3093,
        "scene_id": "B23",
        "sample_id": "B23_Ant5_f1_S3",
    },
]

MODEL_FILES = {
    "wallpath_extra":
        "wallpath_extra_rate_0p01_seed_11.joblib",
    "direct_rf_all_features":
        "direct_rf_all_features_rate_0p01_seed_11.joblib",
}


def load_models() -> tuple[dict, dict[str, list[str]], dict]:
    models = {}
    feature_names_by_method: dict[str, list[str]] = {}
    metadata = {}

    for method, filename in MODEL_FILES.items():
        model_path = MODEL_DIR / filename

        if not model_path.exists():
            raise FileNotFoundError(model_path)

        print(f"[load] {method}: {model_path}", flush=True)
        artifact = joblib.load(model_path)

        if not isinstance(artifact, dict):
            raise TypeError(
                f"Model artifact is not a dictionary: {model_path}"
            )

        required = {
            "model",
            "feature_names",
            "method",
            "sparse_rate",
            "sparse_seed",
        }
        missing = sorted(required.difference(artifact))
        if missing:
            raise KeyError(
                f"Missing artifact fields in {model_path}: {missing}"
            )

        if str(artifact["method"]) != method:
            raise RuntimeError(
                f"Method mismatch for {model_path}: "
                f"{artifact['method']!r} != {method!r}"
            )

        if not np.isclose(
            float(artifact["sparse_rate"]),
            SPARSE_RATE,
            rtol=0.0,
            atol=0.0,
        ):
            raise RuntimeError(
                f"Sparse-rate mismatch for {model_path}"
            )

        if int(artifact["sparse_seed"]) != SPARSE_SEED:
            raise RuntimeError(
                f"Sparse-seed mismatch for {model_path}"
            )

        names = [str(x) for x in artifact["feature_names"]]
        if not names:
            raise RuntimeError(
                f"No feature names saved in {model_path}"
            )

        models[method] = artifact["model"]
        feature_names_by_method[method] = names

        metadata[method] = {
            "path": str(model_path),
            "size_bytes": int(model_path.stat().st_size),
            "feature_count": len(names),
            "sparse_rate": float(artifact["sparse_rate"]),
            "sparse_seed": int(artifact["sparse_seed"]),
        }

        print(
            f"[load] {method}: {len(names)} saved features",
            flush=True,
        )

    return models, feature_names_by_method, metadata


def select_samples(
    manifest: WallPathManifest,
):
    samples = []

    for case in SELECTED_CASES:
        sample = manifest.sample(int(case["sample_index"]))

        if sample.sample_id != case["sample_id"]:
            raise RuntimeError(
                "Manifest sample-ID mismatch: "
                f"index={case['sample_index']}, "
                f"expected={case['sample_id']}, "
                f"actual={sample.sample_id}"
            )

        if sample.scene_id != case["scene_id"]:
            raise RuntimeError(
                "Manifest scene-ID mismatch: "
                f"sample={sample.sample_id}, "
                f"expected={case['scene_id']}, "
                f"actual={sample.scene_id}"
            )

        if tuple(sample.path_loss.shape) != tuple(
            sample.valid_mask.shape
        ):
            raise RuntimeError(
                f"Target/mask shape mismatch for {sample.sample_id}"
            )

        samples.append(sample)

    return samples


def compare_with_canonical(
    recomputed: pd.DataFrame,
) -> tuple[pd.DataFrame, dict[str, float]]:
    canonical = pd.read_csv(CANONICAL_CSV)

    selected_ids = {
        case["sample_id"]
        for case in SELECTED_CASES
    }

    canonical = canonical[
        canonical["sample_id"].isin(selected_ids)
        & canonical["method"].isin(MODEL_FILES)
        & np.isclose(
            canonical["sparse_rate"].astype(float),
            SPARSE_RATE,
            rtol=0.0,
            atol=0.0,
        )
        & (
            canonical["sparse_seed"].astype(int)
            == SPARSE_SEED
        )
    ].copy()

    key_columns = [
        "sample_id",
        "scene_id",
        "method",
        "sparse_rate",
        "sparse_seed",
    ]

    if recomputed.duplicated(key_columns).any():
        raise RuntimeError("Duplicate recomputed result rows.")

    if canonical.duplicated(key_columns).any():
        raise RuntimeError("Duplicate canonical result rows.")

    if len(recomputed) != 6:
        raise RuntimeError(
            f"Expected 6 recomputed rows, found {len(recomputed)}"
        )

    if len(canonical) != 6:
        raise RuntimeError(
            f"Expected 6 canonical rows, found {len(canonical)}"
        )

    merged = recomputed.merge(
        canonical,
        on=key_columns,
        how="outer",
        suffixes=("_recomputed", "_canonical"),
        indicator=True,
        validate="one_to_one",
    )

    if not (merged["_merge"] == "both").all():
        raise RuntimeError(
            "Canonical/recomputed row-set mismatch:\n"
            + merged.to_string(index=False)
        )

    excluded_numeric = {
        "sparse_rate",
        "sparse_seed",
    }

    shared_numeric = []

    for column in recomputed.columns:
        # Cross-method delta fields depend on the set of methods evaluated.
        # This selected export intentionally evaluates only WallPath-PI and
        # Direct RF, so deltas against omitted methods (for example,
        # rmse_delta_vs_multi_wall) are not prediction-reproduction fields.
        if (
            column in excluded_numeric
            or column in key_columns
            or "_delta_vs_" in column
        ):
            continue

        if column not in canonical.columns:
            continue

        if (
            pd.api.types.is_numeric_dtype(recomputed[column])
            and pd.api.types.is_numeric_dtype(canonical[column])
        ):
            shared_numeric.append(column)

    if not shared_numeric:
        raise RuntimeError(
            "No shared numeric result columns were found."
        )

    max_differences: dict[str, float] = {}

    for column in shared_numeric:
        left = pd.to_numeric(
            merged[f"{column}_recomputed"],
            errors="coerce",
        ).to_numpy(dtype=float)

        right = pd.to_numeric(
            merged[f"{column}_canonical"],
            errors="coerce",
        ).to_numpy(dtype=float)

        both_nan = np.isnan(left) & np.isnan(right)
        one_nan = np.isnan(left) ^ np.isnan(right)

        if np.any(one_nan):
            raise RuntimeError(
                f"NaN mismatch in column {column}"
            )

        valid = ~both_nan

        if np.any(valid):
            difference = np.abs(left[valid] - right[valid])
            maximum = float(np.max(difference))
        else:
            maximum = 0.0

        max_differences[column] = maximum

        if maximum > TOLERANCE:
            raise RuntimeError(
                f"Column {column} differs by {maximum:.12g}; "
                f"tolerance is {TOLERANCE:.12g}"
            )

    condition_by_sample = {
        case["sample_id"]: case["condition"]
        for case in SELECTED_CASES
    }

    merged.insert(
        0,
        "condition",
        merged["sample_id"].map(condition_by_sample),
    )

    return merged, max_differences


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    CACHE_DIR.mkdir(parents=True, exist_ok=True)

    config = load_config(CONFIG_PATH)
    config["repo_root"] = str(REPO_ROOT)

    seed_everything(
        int(config.get("seed", 42)),
        deterministic=bool(
            config.get("deterministic", True)
        ),
        num_threads=config.get("num_threads"),
    )

    data_root = resolve_data_root(
        config["data_root"],
        repo_root=REPO_ROOT,
    )

    eval_csv = resolve_csv_path(
        data_root,
        config["eval_csv"],
    )

    if not eval_csv.exists():
        raise FileNotFoundError(eval_csv)

    # Preserve the validated configuration values except for:
    # 1. restricting evaluation to two frozen methods,
    # 2. enabling the selected-case NPZ payload in memory, and
    # 3. redirecting cache writes outside the repository.
    config["methods"] = list(MODEL_FILES)
    config["cache_features"] = True
    config["_resolved_cache_root"] = str(CACHE_DIR)

    evaluation = dict(config.get("evaluation", {}) or {})
    evaluation["export_npz"] = True
    evaluation["primary_sparse_rate"] = SPARSE_RATE
    evaluation["primary_sparse_seed"] = SPARSE_SEED
    config["evaluation"] = evaluation

    manifest = WallPathManifest(eval_csv, data_root)
    samples = select_samples(manifest)

    print("\n=== Selected samples ===")
    for sample in samples:
        print(
            sample.scene_id,
            sample.sample_id,
            tuple(sample.path_loss.shape),
            int(sample.valid_mask.sum()),
            tuple(float(x) for x in sample.tx_xy[:2]),
        )

    models, feature_names, model_metadata = load_models()

    print("\n=== Frozen selected-case evaluation ===")
    rows, payload = _evaluate_samples(
        samples,
        config,
        SPARSE_RATE,
        SPARSE_SEED,
        models,
        feature_names_by_method=feature_names,
    )

    recomputed = pd.DataFrame(rows)
    merged, max_differences = compare_with_canonical(
        recomputed
    )

    npz_path = OUTPUT_DIR / "selected_task3_cases.npz"
    _write_npz_payload(payload, npz_path)

    if not npz_path.exists():
        raise RuntimeError(
            f"NPZ writer did not create {npz_path}"
        )

    validation_path = (
        OUTPUT_DIR / "selected_case_validation.csv"
    )
    merged.sort_values(
        ["condition", "sample_id", "method"]
    ).to_csv(validation_path, index=False)

    metadata = {
        "purpose": (
            "AEU qualitative-map generation from frozen "
            "Task-1-trained models"
        ),
        "retrained": False,
        "source_run": str(SOURCE_RUN),
        "target_config": str(CONFIG_PATH),
        "target_csv": str(eval_csv),
        "canonical_metrics": str(CANONICAL_CSV),
        "external_cache": str(CACHE_DIR),
        "sparse_rate": SPARSE_RATE,
        "sparse_seed": SPARSE_SEED,
        "npz_export_overridden_in_memory": True,
        "canonical_config_modified": False,
        "methods": list(MODEL_FILES),
        "models": model_metadata,
        "selection_rule": (
            "Lower median paired RMSE-difference case "
            "within each predefined Task 3 condition"
        ),
        "selected_cases": SELECTED_CASES,
        "variable_shapes": True,
        "sample_shapes": {
            sample.sample_id: list(sample.path_loss.shape)
            for sample in samples
        },
        "metric_tolerance": TOLERANCE,
        "maximum_absolute_differences":
            max_differences,
        "outputs": {
            "npz": str(npz_path),
            "validation_csv": str(validation_path),
        },
    }

    metadata_path = (
        OUTPUT_DIR / "selected_case_metadata.json"
    )
    metadata_path.write_text(
        json.dumps(metadata, indent=2),
        encoding="utf-8",
    )

    print("\n=== Canonical reproduction summary ===")
    display_columns = [
        "condition",
        "scene_id",
        "sample_id",
        "method",
        "rmse_recomputed",
        "rmse_canonical",
        "mae_recomputed",
        "mae_canonical",
        "p90_ae_recomputed",
        "p90_ae_canonical",
    ]

    print(
        merged[display_columns]
        .sort_values(
            ["condition", "sample_id", "method"]
        )
        .to_string(index=False)
    )

    print("\n=== Maximum absolute differences ===")
    for name in sorted(max_differences):
        print(
            f"{name}: "
            f"{max_differences[name]:.12g}"
        )

    print("\n=== Output files ===")
    print(npz_path)
    print(validation_path)
    print(metadata_path)

    print(
        "\nPASS: all selected frozen predictions "
        "reproduce the canonical Task 3 results."
    )


if __name__ == "__main__":
    main()