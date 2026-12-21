from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


SCENARIOS = ("Comms", "Library", "SSE")
CONFIGS = ("C1", "C2")
EXPECTED_FILES = [
    f"PL_{scenario}_{config}.csv"
    for scenario in SCENARIOS
    for config in CONFIGS
]

WALL_COLUMNS = [
    "num_brick_wall",
    "num_wood_wall",
    "num_glass_wall",
    "num_drywall",
    "num_column",
    "elevator",
]

TX_POWER_DBM = 10.0
KNOWN_ANOMALY_FILE = "PL_Comms_C2.csv"
KNOWN_ANOMALY_COORD = "C-36"

DUPLICATE_COLUMNS = [
    "scenario",
    "config",
    "source_file",
    "_source_row",
    "coord",
    "distance_m",
    "pl_db",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Read-only preflight audit for the measured 3.5 GHz dataset. "
            "Checks file completeness, cleaning counts, missing structural "
            "features, duplicate coordinates, and PL/received-power consistency."
        )
    )
    parser.add_argument(
        "--data-root",
        type=Path,
        default=Path("data/external/3p5ghz_measured"),
        help="Dataset root containing PL_Data/ and Received_power/.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("results/external_3p5ghz_preflight"),
        help="Directory for audit outputs.",
    )
    return parser.parse_args()


def norm(name: str) -> str:
    text = str(name).strip().lower()
    text = (
        text.replace("(", " ")
        .replace(")", " ")
        .replace("/", " ")
        .replace("-", " ")
    )
    text = re.sub(r"\s+", "_", text.strip())
    return text.strip("_")


COLUMN_MAP = {
    "coord": "coord",
    "coord.": "coord",
    "coordinate": "coord",
    "distance_m": "distance_m",
    "distance": "distance_m",
    "num_brick_wall": "num_brick_wall",
    "brick_wall": "num_brick_wall",
    "num_wood_wall": "num_wood_wall",
    "wood_wall": "num_wood_wall",
    "num_glass_wall": "num_glass_wall",
    "glass_wall": "num_glass_wall",
    "num_drywall": "num_drywall",
    "drywall": "num_drywall",
    "num_column": "num_column",
    "column": "num_column",
    "elevator": "elevator",
    "pl_db": "pl_db",
    "pl": "pl_db",
    "path_loss": "pl_db",
    "p_rx_dbm": "p_rx_dbm",
    "p_rx": "p_rx_dbm",
    "prx": "p_rx_dbm",
}


def standardize(df: pd.DataFrame) -> pd.DataFrame:
    rename: dict[str, str] = {}
    for column in df.columns:
        canonical = COLUMN_MAP.get(norm(column))
        if canonical is not None:
            rename[column] = canonical
    return df.rename(columns=rename)


def parse_file_identity(filename: str) -> tuple[str, str]:
    match = re.fullmatch(r"PL_([A-Za-z]+)_(C[12])\.csv", filename)
    if match is None:
        raise ValueError(f"Unexpected PL filename: {filename}")
    return match.group(1), match.group(2)


def json_safe(value: Any) -> Any:
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        if np.isnan(value):
            return None
        return float(value)
    if isinstance(value, (np.bool_,)):
        return bool(value)
    if isinstance(value, Path):
        return str(value)
    raise TypeError(f"Not JSON serializable: {type(value).__name__}")


def main() -> None:
    args = parse_args()
    data_root = args.data_root.resolve()
    pl_dir = data_root / "PL_Data"
    rx_dir = data_root / "Received_power"

    if not pl_dir.is_dir():
        raise FileNotFoundError(f"Missing PL_Data directory: {pl_dir}")
    if not rx_dir.is_dir():
        raise FileNotFoundError(
            f"Missing Received_power directory: {rx_dir}"
        )

    args.output_dir.mkdir(parents=True, exist_ok=True)

    actual_files = sorted(path.name for path in pl_dir.glob("PL_*.csv"))
    missing_files = sorted(set(EXPECTED_FILES) - set(actual_files))
    unexpected_files = sorted(set(actual_files) - set(EXPECTED_FILES))

    file_rows: list[dict[str, Any]] = []
    invalid_rows: list[pd.DataFrame] = []
    missing_wall_rows: list[pd.DataFrame] = []
    duplicate_rows: list[pd.DataFrame] = []
    consistency_rows: list[pd.DataFrame] = []
    anomaly_rows: list[pd.DataFrame] = []
    all_pl_frames: list[pd.DataFrame] = []

    for filename in EXPECTED_FILES:
        path = pl_dir / filename
        if not path.exists():
            continue

        scenario, config = parse_file_identity(filename)
        raw = standardize(pd.read_csv(path))
        raw["scenario"] = scenario
        raw["config"] = config
        raw["source_file"] = filename
        raw["_source_row"] = np.arange(len(raw), dtype=int)

        required = ["coord", "distance_m", "pl_db"]
        missing_required = [
            column for column in required if column not in raw.columns
        ]
        if missing_required:
            raise ValueError(
                f"{filename} is missing required columns: {missing_required}"
            )

        raw["coord"] = raw["coord"].astype("string").str.strip()
        raw["distance_m"] = pd.to_numeric(
            raw["distance_m"], errors="coerce"
        )
        raw["pl_db"] = pd.to_numeric(raw["pl_db"], errors="coerce")

        for column in WALL_COLUMNS:
            if column not in raw.columns:
                raw[column] = np.nan
            raw[column] = pd.to_numeric(raw[column], errors="coerce")

        valid_target_distance = (
            np.isfinite(raw["pl_db"])
            & np.isfinite(raw["distance_m"])
            & (raw["distance_m"] > 0)
        )

        invalid = raw.loc[
            ~valid_target_distance,
            [
                "scenario",
                "config",
                "source_file",
                "_source_row",
                "coord",
                "distance_m",
                "pl_db",
            ],
        ].copy()
        if not invalid.empty:
            invalid["reason"] = "invalid_target_or_distance"
            invalid_rows.append(invalid)

        missing_structural_mask = (
            valid_target_distance
            & raw[WALL_COLUMNS].isna().any(axis=1)
        )
        missing_structural = raw.loc[
            missing_structural_mask,
            [
                "scenario",
                "config",
                "source_file",
                "_source_row",
                "coord",
                "distance_m",
                "pl_db",
                *WALL_COLUMNS,
            ],
        ].copy()
        if not missing_structural.empty:
            missing_structural["missing_wall_columns"] = (
                missing_structural[WALL_COLUMNS]
                .isna()
                .apply(
                    lambda row: ",".join(
                        column
                        for column, missing in row.items()
                        if bool(missing)
                    ),
                    axis=1,
                )
            )
            missing_wall_rows.append(missing_structural)

        duplicate_mask = (
            raw["coord"].notna()
            & raw.duplicated(subset=["coord"], keep=False)
        )
        duplicates = raw.loc[
            duplicate_mask,
            DUPLICATE_COLUMNS,
        ].sort_values("coord")
        if not duplicates.empty:
            duplicate_rows.append(duplicates)

        valid = raw.loc[valid_target_distance].copy()
        all_pl_frames.append(valid)

        file_rows.append(
            {
                "source_file": filename,
                "scenario": scenario,
                "config": config,
                "rows_raw": int(len(raw)),
                "rows_valid_target_distance": int(
                    valid_target_distance.sum()
                ),
                "rows_invalid_target_distance": int(
                    (~valid_target_distance).sum()
                ),
                "rows_valid_with_missing_wall_values": int(
                    missing_structural_mask.sum()
                ),
                "duplicate_coord_rows": int(duplicate_mask.sum()),
                "pl_min_db": float(valid["pl_db"].min()),
                "pl_max_db": float(valid["pl_db"].max()),
                "distance_min_m": float(valid["distance_m"].min()),
                "distance_max_m": float(valid["distance_m"].max()),
            }
        )

        rx_filename = filename.replace("PL_", "Prx_", 1)
        rx_path = rx_dir / rx_filename

        if rx_path.exists():
            rx = standardize(pd.read_csv(rx_path))
            if "coord" not in rx.columns or "p_rx_dbm" not in rx.columns:
                raise ValueError(
                    f"{rx_filename} lacks coord or p_rx_dbm after "
                    "column standardization."
                )

            rx["coord"] = rx["coord"].astype("string").str.strip()
            rx["p_rx_dbm"] = pd.to_numeric(
                rx["p_rx_dbm"], errors="coerce"
            )

            joined = raw.merge(
                rx[["coord", "p_rx_dbm"]],
                on="coord",
                how="left",
                validate="many_to_one",
            )
            joined["derived_pl_db"] = TX_POWER_DBM - joined["p_rx_dbm"]
            joined["pl_minus_derived_db"] = (
                joined["pl_db"] - joined["derived_pl_db"]
            )
            joined["scenario"] = scenario
            joined["config"] = config
            joined["source_file"] = filename

            comparable = joined[
                np.isfinite(joined["pl_db"])
                & np.isfinite(joined["derived_pl_db"])
            ].copy()
            comparable["consistent_with_received_power"] = np.isclose(
                comparable["pl_db"],
                comparable["derived_pl_db"],
                atol=1e-9,
                rtol=0.0,
            )

            consistency_rows.append(
                comparable[
                    [
                        "scenario",
                        "config",
                        "source_file",
                        "coord",
                        "pl_db",
                        "p_rx_dbm",
                        "derived_pl_db",
                        "pl_minus_derived_db",
                        "consistent_with_received_power",
                    ]
                ]
            )

            anomaly = joined[
                (joined["source_file"] == KNOWN_ANOMALY_FILE)
                & (joined["coord"] == KNOWN_ANOMALY_COORD)
            ].copy()
            if not anomaly.empty:
                anomaly_rows.append(
                    anomaly[
                        [
                            "scenario",
                            "config",
                            "source_file",
                            "coord",
                            "distance_m",
                            "pl_db",
                            "p_rx_dbm",
                            "derived_pl_db",
                            "pl_minus_derived_db",
                        ]
                    ]
                )

    file_summary = pd.DataFrame(file_rows)
    invalid_table = (
        pd.concat(invalid_rows, ignore_index=True)
        if invalid_rows
        else pd.DataFrame()
    )
    missing_wall_table = (
        pd.concat(missing_wall_rows, ignore_index=True)
        if missing_wall_rows
        else pd.DataFrame()
    )
    duplicate_table = (
        pd.concat(duplicate_rows, ignore_index=True)
        if duplicate_rows
        else pd.DataFrame(columns=DUPLICATE_COLUMNS)
    )
    consistency_table = (
        pd.concat(consistency_rows, ignore_index=True)
        if consistency_rows
        else pd.DataFrame()
    )
    anomaly_table = (
        pd.concat(anomaly_rows, ignore_index=True)
        if anomaly_rows
        else pd.DataFrame()
    )
    all_valid = (
        pd.concat(all_pl_frames, ignore_index=True)
        if all_pl_frames
        else pd.DataFrame()
    )

    mismatches = (
        consistency_table[
            ~consistency_table["consistent_with_received_power"]
        ].copy()
        if not consistency_table.empty
        else pd.DataFrame()
    )

    total_raw = int(file_summary["rows_raw"].sum())
    total_invalid = int(
        file_summary["rows_invalid_target_distance"].sum()
    )
    anomaly_count = int(
        (
            (all_valid["source_file"] == KNOWN_ANOMALY_FILE)
            & (all_valid["coord"] == KNOWN_ANOMALY_COORD)
        ).sum()
    )
    expected_after_conservative_cleaning = (
        total_raw - total_invalid - anomaly_count
    )

    scenario_counts = (
        all_valid.groupby("scenario").size().to_dict()
        if not all_valid.empty
        else {}
    )
    config_counts = (
        all_valid.groupby("config").size().to_dict()
        if not all_valid.empty
        else {}
    )

    summary = {
        "data_root": str(data_root),
        "expected_files": EXPECTED_FILES,
        "actual_files": actual_files,
        "missing_expected_files": missing_files,
        "unexpected_pl_files": unexpected_files,
        "total_raw_rows": total_raw,
        "invalid_target_or_distance_rows": total_invalid,
        "known_anomaly_rows": anomaly_count,
        "expected_rows_after_invalid_and_anomaly_removal": (
            expected_after_conservative_cleaning
        ),
        "valid_rows_with_missing_wall_values": int(
            file_summary[
                "rows_valid_with_missing_wall_values"
            ].sum()
        ),
        "duplicate_coordinate_rows_within_files": int(
            file_summary["duplicate_coord_rows"].sum()
        ),
        "received_power_comparable_rows": int(
            len(consistency_table)
        ),
        "received_power_mismatches": int(len(mismatches)),
        "scenario_counts_before_anomaly_removal": {
            str(key): int(value)
            for key, value in scenario_counts.items()
        },
        "config_counts_before_anomaly_removal": {
            str(key): int(value)
            for key, value in config_counts.items()
        },
        "preflight_pass": bool(
            not missing_files
            and not unexpected_files
            and len(EXPECTED_FILES) == len(actual_files)
            and anomaly_count == 1
        ),
    }

    output_paths = {
        "summary_json": args.output_dir / "preflight_summary.json",
        "file_summary_csv": args.output_dir / "file_summary.csv",
        "invalid_rows_csv": args.output_dir / "invalid_rows.csv",
        "missing_wall_rows_csv": (
            args.output_dir / "missing_wall_rows.csv"
        ),
        "duplicate_rows_csv": args.output_dir / "duplicate_coord_rows.csv",
        "pl_rx_consistency_csv": (
            args.output_dir / "pl_received_power_consistency.csv"
        ),
        "pl_rx_mismatches_csv": (
            args.output_dir / "pl_received_power_mismatches.csv"
        ),
        "known_anomaly_csv": args.output_dir / "known_anomaly_check.csv",
        "report_md": args.output_dir / "preflight_report.md",
    }

    file_summary.to_csv(output_paths["file_summary_csv"], index=False)
    invalid_table.to_csv(output_paths["invalid_rows_csv"], index=False)
    missing_wall_table.to_csv(
        output_paths["missing_wall_rows_csv"], index=False
    )
    duplicate_table.to_csv(
        output_paths["duplicate_rows_csv"], index=False
    )
    consistency_table.to_csv(
        output_paths["pl_rx_consistency_csv"], index=False
    )
    mismatches.to_csv(
        output_paths["pl_rx_mismatches_csv"], index=False
    )
    anomaly_table.to_csv(
        output_paths["known_anomaly_csv"], index=False
    )
    output_paths["summary_json"].write_text(
        json.dumps(summary, indent=2, default=json_safe),
        encoding="utf-8",
    )

    report_lines = [
        "# Measured 3.5 GHz Dataset Preflight",
        "",
        f"- Dataset root: `{data_root}`",
        f"- Expected PL files present: **{not missing_files}**",
        f"- Raw rows: **{total_raw}**",
        f"- Invalid target/distance rows: **{total_invalid}**",
        f"- Known anomaly rows: **{anomaly_count}**",
        (
            "- Expected rows after conservative invalid/anomaly removal: "
            f"**{expected_after_conservative_cleaning}**"
        ),
        (
            "- Valid rows with missing wall values: "
            f"**{summary['valid_rows_with_missing_wall_values']}**"
        ),
        (
            "- PL/received-power comparable rows: "
            f"**{len(consistency_table)}**"
        ),
        f"- PL/received-power mismatches: **{len(mismatches)}**",
        "",
        "## File summary",
        "",
        file_summary.to_markdown(index=False),
        "",
        "## Known anomaly",
        "",
        (
            anomaly_table.to_markdown(index=False)
            if not anomaly_table.empty
            else "Known anomaly row was not found."
        ),
        "",
        "## Valid rows with missing structural features",
        "",
        (
            missing_wall_table.to_markdown(index=False)
            if not missing_wall_table.empty
            else "None."
        ),
        "",
        "## PL/received-power mismatches",
        "",
        (
            mismatches.to_markdown(index=False)
            if not mismatches.empty
            else "None."
        ),
    ]
    output_paths["report_md"].write_text(
        "\n".join(report_lines) + "\n",
        encoding="utf-8",
    )

    print("=" * 100)
    print("MEASURED 3.5 GHz DATASET PREFLIGHT")
    print("=" * 100)
    print(json.dumps(summary, indent=2, default=json_safe))

    print("\nKNOWN ANOMALY CHECK")
    if anomaly_table.empty:
        print("NOT FOUND")
    else:
        print(anomaly_table.to_string(index=False))

    print("\nVALID ROWS WITH MISSING WALL VALUES")
    if missing_wall_table.empty:
        print("NONE")
    else:
        columns = [
            "source_file",
            "coord",
            "distance_m",
            "pl_db",
            "missing_wall_columns",
        ]
        print(missing_wall_table[columns].to_string(index=False))

    print("\nPL/RECEIVED-POWER MISMATCHES")
    if mismatches.empty:
        print("NONE")
    else:
        print(mismatches.to_string(index=False))

    print("\nWROTE:")
    for path in output_paths.values():
        print(path)


if __name__ == "__main__":
    main()
