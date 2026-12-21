from __future__ import annotations

import hashlib
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


AUDIT_DIR = Path(
    r"C:\Users\Pankaj\WallPath-PI_AEU_qualitative_export_v1"
).resolve()

NPZ_PATH = AUDIT_DIR / "selected_task3_cases.npz"
VALIDATION_PATH = AUDIT_DIR / "selected_case_validation.csv"
METADATA_PATH = AUDIT_DIR / "selected_case_metadata.json"
OUTPUT_DIR = AUDIT_DIR / "figure_previews_v4_final"

DIRECT_METHOD = "direct_rf_all_features"
WALLPATH_METHOD = "wallpath_extra"

EXPECTED_CASES = [
    {
        "sample_id": "B21_Ant1_f1_S36",
        "scene_id": "B21",
        "condition": "source_like",
    },
    {
        "sample_id": "B22_Ant1_f2_S37",
        "scene_id": "B22",
        "condition": "frequency_shift",
    },
    {
        "sample_id": "B23_Ant5_f1_S3",
        "scene_id": "B23",
        "condition": "additional_antenna",
    },
]


def sha256(path: Path) -> str:
    digest = hashlib.sha256()

    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)

    return digest.hexdigest()


def masked(array: np.ndarray, valid: np.ndarray) -> np.ndarray:
    result = np.asarray(array, dtype=float).copy()
    result[~valid] = np.nan
    return result


def finite_values(array: np.ndarray) -> np.ndarray:
    values = np.asarray(array, dtype=float)
    values = values[np.isfinite(values)]

    if values.size == 0:
        raise RuntimeError("Map contains no finite values.")

    return values


def prediction_limits(target: np.ndarray) -> tuple[float, float]:
    values = finite_values(target)

    lower, upper = np.percentile(values, [2.0, 98.0])

    lower = float(lower)
    upper = float(upper)

    if not np.isfinite(lower) or not np.isfinite(upper):
        raise RuntimeError("Invalid path-loss display limits.")

    if upper <= lower:
        upper = lower + 1.0

    return lower, upper


def shared_error_limit(
    direct_error: np.ndarray,
    wallpath_error: np.ndarray,
) -> float:
    values = np.concatenate(
        [
            finite_values(direct_error),
            finite_values(wallpath_error),
        ]
    )

    upper = float(np.percentile(values, 99.0))

    if not np.isfinite(upper) or upper <= 0:
        upper = 1.0

    return upper


def metric_value(
    validation: pd.DataFrame,
    sample_id: str,
    method: str,
) -> float:
    rows = validation[
        validation["sample_id"].eq(sample_id)
        & validation["method"].eq(method)
    ]

    if len(rows) != 1:
        raise RuntimeError(
            f"Expected one metric row for {sample_id}/{method}; "
            f"found {len(rows)}"
        )

    return float(rows.iloc[0]["rmse_canonical"])


def load_cases() -> list[dict]:
    metadata = json.loads(
        METADATA_PATH.read_text(encoding="utf-8")
    )

    required_metadata = {
        "retrained": False,
        "canonical_config_modified": False,
        "npz_export_overridden_in_memory": True,
    }

    for field, expected in required_metadata.items():
        if metadata.get(field) is not expected:
            raise RuntimeError(
                f"Unexpected metadata value for {field}: "
                f"{metadata.get(field)!r}"
            )

    if int(metadata.get("sparse_seed")) != 11:
        raise RuntimeError("Unexpected sparse seed.")

    if not np.isclose(
        float(metadata.get("sparse_rate")),
        0.01,
        rtol=0.0,
        atol=0.0,
    ):
        raise RuntimeError("Unexpected sparse rate.")

    validation = pd.read_csv(VALIDATION_PATH)

    with np.load(NPZ_PATH, allow_pickle=True) as data:
        methods = [str(value) for value in data["methods"].tolist()]
        sample_ids = [
            str(value) for value in data["sample_ids"].tolist()
        ]
        scene_ids = [
            str(value) for value in data["scene_ids"].tolist()
        ]

        expected_ids = [
            specification["sample_id"]
            for specification in EXPECTED_CASES
        ]

        if sample_ids != expected_ids:
            raise RuntimeError(
                f"Unexpected sample order: {sample_ids}"
            )

        if DIRECT_METHOD not in methods:
            raise RuntimeError(f"Missing method: {DIRECT_METHOD}")

        if WALLPATH_METHOD not in methods:
            raise RuntimeError(f"Missing method: {WALLPATH_METHOD}")

        direct_index = methods.index(DIRECT_METHOD)
        wallpath_index = methods.index(WALLPATH_METHOD)

        cases = []

        for index, specification in enumerate(EXPECTED_CASES):
            sample_id = specification["sample_id"]

            if scene_ids[index] != specification["scene_id"]:
                raise RuntimeError(
                    f"Scene mismatch for {sample_id}: "
                    f"{scene_ids[index]}"
                )

            target = np.asarray(
                data["targets"][index],
                dtype=float,
            )

            valid = np.asarray(
                data["valid_masks"][index]
            ).astype(bool)

            direct = np.asarray(
                data["predictions"][direct_index, index],
                dtype=float,
            )

            wallpath = np.asarray(
                data["predictions"][wallpath_index, index],
                dtype=float,
            )

            sparse = np.asarray(
                data["sparse_masks"][index]
            ).astype(bool)

            tx_xy = np.asarray(
                data["tx_positions"][index],
                dtype=float,
            ).reshape(-1)[:2]

            expected_shape = target.shape

            for name, array in [
                ("valid", valid),
                ("direct", direct),
                ("wallpath", wallpath),
                ("sparse", sparse),
            ]:
                if array.shape != expected_shape:
                    raise RuntimeError(
                        f"{sample_id}: {name} shape {array.shape} "
                        f"does not match {expected_shape}"
                    )

            cases.append(
                {
                    "sample_id": sample_id,
                    "scene_id": specification["scene_id"],
                    "condition": specification["condition"],
                    "target": masked(target, valid),
                    "direct": masked(direct, valid),
                    "wallpath": masked(wallpath, valid),
                    "direct_error": masked(
                        np.abs(direct - target),
                        valid,
                    ),
                    "wallpath_error": masked(
                        np.abs(wallpath - target),
                        valid,
                    ),
                    "sparse": sparse,
                    "tx_xy": tx_xy,
                    "direct_rmse": metric_value(
                        validation,
                        sample_id,
                        DIRECT_METHOD,
                    ),
                    "wallpath_rmse": metric_value(
                        validation,
                        sample_id,
                        WALLPATH_METHOD,
                    ),
                }
            )

    return cases


def format_axis(axis) -> None:
    axis.set_xticks([])
    axis.set_yticks([])
    axis.set_aspect("equal")

    for spine in axis.spines.values():
        spine.set_linewidth(0.65)


def overlay_geometry(
    axis,
    case: dict,
    *,
    show_anchors: bool,
    show_transmitter: bool,
) -> None:
    if show_anchors:
        anchor_y, anchor_x = np.nonzero(case["sparse"])

        axis.scatter(
            anchor_x,
            anchor_y,
            s=0.55,
            marker="o",
            c="white",
            alpha=0.28,
            edgecolors="none",
            rasterized=True,
            zorder=3,
        )

    if show_transmitter:
        tx_x, tx_y = case["tx_xy"]

        axis.scatter(
            [float(tx_x)],
            [float(tx_y)],
            s=38,
            marker="*",
            facecolors="#d62728",
            edgecolors="white",
            linewidths=0.60,
            zorder=4,
            clip_on=False,
        )


def save(
    figure,
    filename_stem: str,
) -> tuple[Path, Path]:
    png_path = OUTPUT_DIR / f"{filename_stem}.png"
    pdf_path = OUTPUT_DIR / f"{filename_stem}.pdf"

    figure.savefig(
        png_path,
        dpi=300,
        bbox_inches="tight",
        facecolor="white",
    )

    figure.savefig(
        pdf_path,
        bbox_inches="tight",
        facecolor="white",
    )

    plt.close(figure)

    for path in [png_path, pdf_path]:
        if not path.exists() or path.stat().st_size == 0:
            raise RuntimeError(f"Missing or empty output: {path}")

    return png_path, pdf_path


def plot_predictions(
    case: dict,
    filename_stem: str,
) -> tuple[Path, Path]:
    lower, upper = prediction_limits(case["target"])

    cmap = plt.get_cmap("viridis").copy()
    cmap.set_bad("white")

    figure, axes = plt.subplots(
        1,
        3,
        figsize=(7.25, 2.35),
        constrained_layout=True,
    )

    titles = [
        "(a) Ground truth",
        (
            "(b) Direct RF\n"
            f"RMSE = {case['direct_rmse']:.2f} dB"
        ),
        (
            "(c) WallPath-PI\n"
            f"RMSE = {case['wallpath_rmse']:.2f} dB"
        ),
    ]

    arrays = [
        case["target"],
        case["direct"],
        case["wallpath"],
    ]

    image = None

    for index, (axis, title, array) in enumerate(
        zip(axes, titles, arrays)
    ):
        image = axis.imshow(
            array,
            origin="lower",
            cmap=cmap,
            vmin=lower,
            vmax=upper,
            interpolation="nearest",
        )

        overlay_geometry(
            axis,
            case,
            show_anchors=(index == 0),
            show_transmitter=True,
        )

        format_axis(axis)
        axis.set_title(title, fontsize=8.6, pad=4)

    colorbar = figure.colorbar(
        image,
        ax=axes,
        orientation="horizontal",
        fraction=0.075,
        pad=0.07,
        aspect=42,
        extend="both",
    )

    colorbar.set_label("Path loss (dB)", fontsize=8)
    colorbar.ax.tick_params(labelsize=7)

    return save(figure, filename_stem)


def plot_errors(
    case: dict,
    filename_stem: str,
) -> tuple[Path, Path]:
    upper = shared_error_limit(
        case["direct_error"],
        case["wallpath_error"],
    )

    cmap = plt.get_cmap("magma").copy()
    cmap.set_bad("white")

    figure, axes = plt.subplots(
        1,
        2,
        figsize=(5.15, 2.55),
        constrained_layout=True,
    )

    titles = [
        "(d) Direct RF absolute error",
        "(e) WallPath-PI absolute error",
    ]

    arrays = [
        case["direct_error"],
        case["wallpath_error"],
    ]

    image = None

    for axis, title, array in zip(axes, titles, arrays):
        image = axis.imshow(
            array,
            origin="lower",
            cmap=cmap,
            vmin=0.0,
            vmax=upper,
            interpolation="nearest",
        )

        format_axis(axis)
        axis.set_title(title, fontsize=8.6, pad=4)

    colorbar = figure.colorbar(
        image,
        ax=axes,
        orientation="horizontal",
        fraction=0.095,
        pad=0.075,
        aspect=32,
        extend="max",
    )

    colorbar.set_label("Absolute error (dB)", fontsize=8)
    colorbar.ax.tick_params(labelsize=7)

    return save(figure, filename_stem)


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    cases = load_cases()

    outputs = []

    main_case = next(
        case
        for case in cases
        if case["sample_id"] == "B23_Ant5_f1_S3"
    )

    outputs.extend(
        plot_predictions(
            main_case,
            "task3_b23_predictions_v4",
        )
    )

    outputs.extend(
        plot_errors(
            main_case,
            "task3_b23_errors_v4",
        )
    )

    for case in cases:
        condition = case["condition"]

        outputs.extend(
            plot_predictions(
                case,
                f"supp_{condition}_predictions_v4",
            )
        )

        outputs.extend(
            plot_errors(
                case,
                f"supp_{condition}_errors_v4",
            )
        )

    manifest = {
        "source_npz": str(NPZ_PATH),
        "source_npz_sha256": sha256(NPZ_PATH),
        "source_validation_csv": str(VALIDATION_PATH),
        "source_validation_csv_sha256": sha256(
            VALIDATION_PATH
        ),
        "source_metadata_json": str(METADATA_PATH),
        "source_metadata_json_sha256": sha256(
            METADATA_PATH
        ),
        "design": {
            "main": (
                "separate prediction and error strips under "
                "one manuscript figure caption"
            ),
            "supplement": (
                "separate prediction and error strips for "
                "each transfer condition"
            ),
            "prediction_display_range": (
                "2nd to 98th percentile of valid ground-truth "
                "path-loss values within each case"
            ),
            "prediction_colorbar_extension": "both",
            "error_display_range": (
                "0 to the shared 99th percentile of both methods' "
                "valid absolute errors within each case"
            ),
            "error_colorbar_extension": "max",
            "anchors": (
                "shown only on the ground-truth panel"
            ),
            "transmitter": (
                "shown on ground truth and prediction panels "
                "with clip_on=False"
            ),
            "colorbar_labels": (
                "display-limit explanations moved to captions"
            ),
        },
        "outputs": {
            path.name: {
                "size_bytes": int(path.stat().st_size),
                "sha256": sha256(path),
            }
            for path in outputs
        },
    }

    manifest_path = OUTPUT_DIR / "figure_manifest_v4.json"

    manifest_path.write_text(
        json.dumps(manifest, indent=2),
        encoding="utf-8",
    )

    print("\n=== Final journal-style v4 outputs ===")

    for path in outputs:
        print(
            f"{path.name}: "
            f"{path.stat().st_size / (1024 * 1024):.3f} MB "
            f"sha256={sha256(path)}"
        )

    print(
        f"figure_manifest_v4.json: "
        f"sha256={sha256(manifest_path)}"
    )

    print(
        "\nPASS: final v4 figures generated from "
        "the validated frozen predictions."
    )


if __name__ == "__main__":
    main()