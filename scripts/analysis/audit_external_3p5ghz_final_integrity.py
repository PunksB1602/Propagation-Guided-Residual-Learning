#!/usr/bin/env python
"""Corrected final integrity audit for the external measured 3.5 GHz study.

This script does not retrain models or modify experiment outputs. It verifies
that all final runs use the canonical 2,288-row cleaned dataset and that their
protocol/seed provenance is consistent.

Corrections relative to the first audit version
------------------------------------------------
1. Optional numeric columns that are intentionally empty (for example,
   heldout_scenario in leave-config-out or anchor_count in fraction-mode
   few-shot runs) are not treated as failed metrics.
2. Random 80/20 runs are expected to contain 458 unique test points, not all
   2,288 cleaned observations.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pandas as pd


EXPECTED_RUNS = {
    "external_3p5ghz_leave_config_out_seed11": {
        "split": "leave_config_out",
        "seed": 11,
        "unique_test_points": 2288,
    },
    "external_3p5ghz_leave_config_out_seed22": {
        "split": "leave_config_out",
        "seed": 22,
        "unique_test_points": 2288,
    },
    "external_3p5ghz_leave_config_out_seed33": {
        "split": "leave_config_out",
        "seed": 33,
        "unique_test_points": 2288,
    },
    "external_3p5ghz_leave_scenario_out_seed11": {
        "split": "leave_scenario_out",
        "seed": 11,
        "unique_test_points": 2288,
    },
    "external_3p5ghz_leave_scenario_out_seed22": {
        "split": "leave_scenario_out",
        "seed": 22,
        "unique_test_points": 2288,
    },
    "external_3p5ghz_leave_scenario_out_seed33": {
        "split": "leave_scenario_out",
        "seed": 33,
        "unique_test_points": 2288,
    },
    "external_3p5ghz_random_seed11": {
        "split": "random",
        "seed": 11,
        "unique_test_points": 458,
    },
    "external_3p5ghz_random_seed22": {
        "split": "random",
        "seed": 22,
        "unique_test_points": 458,
    },
    "external_3p5ghz_random_seed33": {
        "split": "random",
        "seed": 33,
        "unique_test_points": 458,
    },
    "external_3p5ghz_fewshot_modelseed11": {
        "split": "leave_scenario_fewshot",
        "seed": 11,
        "unique_test_points": 2288,
    },
}

REQUIRED_FILES = (
    "final_evaluation_results.csv",
    "per_sample_metrics.csv",
    "pooled_evaluation_results.csv",
    "run_summary.json",
)

FOLD_METRIC_COLUMNS = (
    "rmse",
    "mae",
    "median_ae",
    "p90_ae",
    "p95_ae",
    "bias_db",
    "std_error_db",
    "count",
    "train_count",
    "test_count",
)

SAMPLE_METRIC_COLUMNS = (
    "target_pl_db",
    "pred_pl_db",
    "error_db",
    "abs_error_db",
)

POOLED_METRIC_COLUMNS = (
    "rmse",
    "mae",
    "median_ae",
    "p90_ae",
    "p95_ae",
    "bias_db",
    "std_error_db",
    "count",
    "unique_test_points",
)


def normalized_fingerprints(summary: dict[str, Any]) -> str:
    records = []
    for item in summary.get("file_fingerprints", []):
        records.append(
            {
                "file": str(item.get("file")),
                "md5": str(item.get("md5")),
                "sha256": str(item.get("sha256")),
                "rows": int(item.get("rows")),
            }
        )
    records.sort(key=lambda item: item["file"])
    return json.dumps(records, sort_keys=True, separators=(",", ":"))


def required_columns_present(
    frame: pd.DataFrame,
    columns: tuple[str, ...],
) -> bool:
    return set(columns).issubset(frame.columns)


def columns_finite(
    frame: pd.DataFrame,
    columns: tuple[str, ...],
) -> bool:
    if not required_columns_present(frame, columns):
        return False

    values = frame.loc[:, list(columns)].apply(
        pd.to_numeric,
        errors="coerce",
    )
    return bool(np.isfinite(values.to_numpy(dtype=float)).all())


def parse_args(
    argv: Sequence[str] | None = None,
) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Verify the integrity and provenance of the final external "
            "3.5 GHz result directories without retraining models."
        )
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> None:
    parse_args(argv)

    results_root = Path("results")
    out_dir = results_root / "external_3p5ghz_final_integrity"
    out_dir.mkdir(parents=True, exist_ok=True)

    rows: list[dict[str, Any]] = []
    canonical_fingerprint_signature: str | None = None
    all_passed = True

    for run_name, expected in EXPECTED_RUNS.items():
        root = results_root / run_name
        checks: dict[str, bool] = {
            "run_directory_exists": root.is_dir(),
        }

        for filename in REQUIRED_FILES:
            checks[f"has_{filename}"] = (root / filename).is_file()

        if not all(checks.values()):
            status = "FAIL"
            rows.append(
                {
                    "run": run_name,
                    "expected_split": expected["split"],
                    "expected_seed": expected["seed"],
                    "expected_unique_test_points": expected[
                        "unique_test_points"
                    ],
                    "status": status,
                    **checks,
                }
            )
            all_passed = False
            continue

        summary = json.loads(
            (root / "run_summary.json").read_text(encoding="utf-8")
        )
        folds = pd.read_csv(root / "final_evaluation_results.csv")
        samples = pd.read_csv(root / "per_sample_metrics.csv")
        pooled = pd.read_csv(root / "pooled_evaluation_results.csv")

        fingerprint_signature = normalized_fingerprints(summary)
        if canonical_fingerprint_signature is None:
            canonical_fingerprint_signature = fingerprint_signature

        unique_test_points = int(samples["row_uid"].nunique())

        checks.update(
            {
                "split_correct":
                    summary.get("split") == expected["split"],
                "seed_correct":
                    summary.get("random_seed") == expected["seed"],
                "rows_before_2293":
                    summary.get("rows_before_cleaning") == 2293,
                "rows_removed_5":
                    summary.get("rows_removed_total") == 5,
                "rows_after_2288":
                    summary.get("rows_after_cleaning") == 2288,
                "source_fingerprints_match":
                    fingerprint_signature
                    == canonical_fingerprint_signature,
                "fold_metric_columns_present":
                    required_columns_present(
                        folds,
                        FOLD_METRIC_COLUMNS,
                    ),
                "fold_metrics_finite":
                    columns_finite(
                        folds,
                        FOLD_METRIC_COLUMNS,
                    ),
                "sample_metric_columns_present":
                    required_columns_present(
                        samples,
                        SAMPLE_METRIC_COLUMNS,
                    ),
                "sample_metrics_finite":
                    columns_finite(
                        samples,
                        SAMPLE_METRIC_COLUMNS,
                    ),
                "pooled_metric_columns_present":
                    required_columns_present(
                        pooled,
                        POOLED_METRIC_COLUMNS,
                    ),
                "pooled_metrics_finite":
                    columns_finite(
                        pooled,
                        POOLED_METRIC_COLUMNS,
                    ),
                "unique_test_points_correct":
                    unique_test_points
                    == expected["unique_test_points"],
                "prediction_keys_unique":
                    not samples.duplicated(
                        subset=[
                            column
                            for column in (
                                "row_uid",
                                "method",
                                "fold",
                                "anchor_fraction",
                                "anchor_seed",
                                "model_seed",
                            )
                            if column in samples.columns
                        ]
                    ).any(),
            }
        )

        if expected["split"] == "leave_scenario_fewshot":
            checks.update(
                {
                    "fewshot_model_seed_11":
                        summary.get("fewshot_model_seed") == 11,
                    "anchor_seeds_11_22_33":
                        set(summary.get("anchor_seeds", []))
                        == {11, 22, 33},
                    "seed_separation_recorded":
                        summary.get(
                            "anchor_selection_seed_is_separate_from_model_seed"
                        ) is True,
                    "anchors_excluded_from_scoring":
                        "is_anchor" in samples.columns
                        and samples["is_anchor"].eq(False).all(),
                }
            )

        status = "PASS" if all(checks.values()) else "FAIL"
        all_passed &= status == "PASS"

        failed_checks = [
            name for name, passed in checks.items() if not passed
        ]

        rows.append(
            {
                "run": run_name,
                "expected_split": expected["split"],
                "expected_seed": expected["seed"],
                "expected_unique_test_points": expected[
                    "unique_test_points"
                ],
                "actual_unique_test_points": unique_test_points,
                "fold_rows": int(len(folds)),
                "sample_rows": int(len(samples)),
                "pooled_rows": int(len(pooled)),
                "status": status,
                "failed_checks": ";".join(failed_checks),
                **checks,
            }
        )

    audit = pd.DataFrame(rows)
    audit_path = out_dir / "external_final_integrity_audit.csv"
    audit.to_csv(audit_path, index=False)

    print("=" * 118)
    print("EXTERNAL 3.5 GHz FINAL INTEGRITY AUDIT — CORRECTED")
    print("=" * 118)
    print(
        audit[
            [
                "run",
                "expected_split",
                "expected_seed",
                "expected_unique_test_points",
                "actual_unique_test_points",
                "status",
                "failed_checks",
            ]
        ].to_string(index=False)
    )

    if not all_passed:
        failed = audit.loc[
            audit["status"] == "FAIL",
            ["run", "failed_checks"],
        ]
        print("\nFAILED CHECK DETAILS")
        print(failed.to_string(index=False))
        raise SystemExit("\nFINAL INTEGRITY AUDIT FAILED")

    print("\nCANONICAL RAW COUNT: 2293")
    print("CANONICAL REMOVALS: 5")
    print("CANONICAL CLEANED COUNT: 2288")
    print("FINAL INTEGRITY AUDIT: PASS")
    print(f"Wrote: {audit_path}")


if __name__ == "__main__":
    main()
