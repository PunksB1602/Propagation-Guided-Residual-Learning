from __future__ import annotations

import argparse
from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parents[2]
SRC_ROOT = REPO_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from wallpath_pi.utils.plotter import display_name


FIGURE_STEM = "figure_transfer_condition_main_metrics"
METHODS = (
    "wallpath_extra",
    "direct_rf_all_features",
    "direct_extra_all_features",
)
CONDITIONS = (
    ("Ant1-f1 source-like", "Source-like"),
    ("Ant1-f2/f3 frequency shift", "Frequency shift"),
    ("Ant2-Ant5 additional antenna configurations", "Additional antennas"),
)
METRICS = (
    ("rmse", "RMSE"),
    ("mae", "MAE"),
    ("p90_ae", "P90 absolute error"),
)
SHARED_CONDITIONS = tuple(condition for condition, _ in CONDITIONS[:2])
EXPECTED_WINNERS = {
    ("Ant1-f1 source-like", "rmse"): "direct_extra_all_features",
    ("Ant1-f1 source-like", "mae"): "direct_rf_all_features",
    ("Ant1-f1 source-like", "p90_ae"): "direct_rf_all_features",
    ("Ant1-f2/f3 frequency shift", "rmse"): "wallpath_extra",
    ("Ant1-f2/f3 frequency shift", "mae"): "wallpath_extra",
    ("Ant1-f2/f3 frequency shift", "p90_ae"): "wallpath_extra",
    ("Ant2-Ant5 additional antenna configurations", "rmse"): "wallpath_extra",
    ("Ant2-Ant5 additional antenna configurations", "mae"): "wallpath_extra",
    ("Ant2-Ant5 additional antenna configurations", "p90_ae"): "wallpath_extra",
}
NUMERIC_COLUMNS = tuple(
    column
    for metric, _ in METRICS
    for column in (f"{metric}_mean", f"{metric}_std")
)


def _one_row(frame, *, task, condition, method):
    rows = frame[
        (frame["task"] == task)
        & (frame["transfer_condition"] == condition)
        & (frame["method"] == method)
    ]
    if len(rows) != 1:
        raise ValueError(
            f"Expected one row for task={task}, condition={condition}, "
            f"method={method}; found {len(rows)}"
        )
    return rows.iloc[0]


def _validate_shared_rows(frame):
    for condition in SHARED_CONDITIONS:
        for method in METHODS:
            task2 = _one_row(frame, task="task2", condition=condition, method=method)
            task3 = _one_row(frame, task="task3", condition=condition, method=method)
            for column in NUMERIC_COLUMNS:
                left = float(task2[column])
                right = float(task3[column])
                if not np.isclose(left, right, rtol=0.0, atol=1e-12):
                    raise ValueError(
                        "Shared Task2/Task3 condition mismatch: "
                        f"condition={condition}, method={method}, "
                        f"column={column}, task2={left}, task3={right}"
                    )


def _validate_winners(frame):
    for condition, _ in CONDITIONS:
        for metric, _ in METRICS:
            rows = pd.DataFrame([
                _one_row(
                    frame,
                    task="task3",
                    condition=condition,
                    method=method,
                )
                for method in METHODS
            ])
            mean_column = f"{metric}_mean"
            minimum = float(rows[mean_column].min())
            winners = rows[
                np.isclose(
                    rows[mean_column].astype(float),
                    minimum,
                    rtol=0.0,
                    atol=1e-12,
                )
            ]["method"].astype(str).tolist()
            expected = EXPECTED_WINNERS[(condition, metric)]
            if winners != [expected]:
                raise ValueError(
                    f"Unexpected winner for condition={condition}, metric={metric}: "
                    f"{winners}; expected {[expected]}"
                )


def load_condition_source(path: Path) -> pd.DataFrame:
    frame = pd.read_csv(path)
    required = {"task", "transfer_condition", "method", *NUMERIC_COLUMNS}
    missing = sorted(required - set(frame.columns))
    if missing:
        raise ValueError(f"Transfer-condition source is missing columns: {missing}")

    selected = frame[
        frame["task"].isin(("task2", "task3"))
        & frame["transfer_condition"].isin([c for c, _ in CONDITIONS])
        & frame["method"].isin(METHODS)
    ].copy()

    for column in NUMERIC_COLUMNS:
        selected[column] = pd.to_numeric(selected[column], errors="raise")
    if not np.isfinite(selected[list(NUMERIC_COLUMNS)].to_numpy()).all():
        raise ValueError("Transfer-condition source contains non-finite values.")
    for metric, _ in METRICS:
        if (selected[f"{metric}_std"] < 0).any():
            raise ValueError(
                f"Transfer-condition source contains negative {metric}_std."
            )

    _validate_shared_rows(selected)
    for method in METHODS:
        _one_row(
            selected,
            task="task3",
            condition=CONDITIONS[2][0],
            method=method,
        )
    _validate_winners(selected)

    rows = []
    for condition_order, (condition, condition_label) in enumerate(CONDITIONS):
        for method_order, method in enumerate(METHODS):
            source = _one_row(
                selected,
                task="task3",
                condition=condition,
                method=method,
            )
            rows.append({
                "condition_order": condition_order,
                "condition_id": condition,
                "condition": condition_label,
                "method_order": method_order,
                "method_id": method,
                "method": display_name(method, manuscript=True),
                **{column: float(source[column]) for column in NUMERIC_COLUMNS},
            })
    return pd.DataFrame(rows)


def create_figure(frame: pd.DataFrame):
    fig, axes = plt.subplots(1, 3, figsize=(11.4, 3.8))
    x = np.arange(len(CONDITIONS), dtype=float)
    width = 0.24
    tick_labels = ["Source-like", "Frequency shift", "Additional\nantennas"]

    for panel_index, (metric, metric_label) in enumerate(METRICS):
        ax = axes[panel_index]
        for method_index, method in enumerate(METHODS):
            rows = (
                frame[frame["method_id"] == method]
                .sort_values("condition_order")
                .reset_index(drop=True)
            )
            offset = (method_index - 1) * width
            ax.bar(
                x + offset,
                rows[f"{metric}_mean"].to_numpy(dtype=float),
                width=width,
                yerr=rows[f"{metric}_std"].to_numpy(dtype=float),
                capsize=2.5,
                label=display_name(method, manuscript=True),
            )
        ax.set_title(f"({chr(97 + panel_index)}) {metric_label}", fontsize=10)
        ax.set_xticks(x)
        ax.set_xticklabels(tick_labels)
        ax.grid(True, axis="y", alpha=0.3)
        ax.set_axisbelow(True)
        if panel_index == 0:
            ax.set_ylabel("Error (dB)")

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 1.02),
        ncol=len(METHODS),
        frameon=False,
    )
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.90))
    return fig, axes


def generate(source: Path, figures_dir: Path, figure_data_dir: Path):
    frame = load_condition_source(source)
    figures_dir.mkdir(parents=True, exist_ok=True)
    figure_data_dir.mkdir(parents=True, exist_ok=True)

    data_path = figure_data_dir / f"{FIGURE_STEM}.csv"
    png_path = figures_dir / f"{FIGURE_STEM}.png"
    pdf_path = figures_dir / f"{FIGURE_STEM}.pdf"

    frame.to_csv(data_path, index=False, float_format="%.15g")
    fig, _ = create_figure(frame)
    fig.savefig(png_path, dpi=300, bbox_inches="tight")
    fig.savefig(pdf_path, bbox_inches="tight")
    plt.close(fig)
    return [data_path, png_path, pdf_path]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--figures-dir", type=Path, required=True)
    parser.add_argument("--figure-data-dir", type=Path, required=True)
    args = parser.parse_args()
    for path in generate(args.source, args.figures_dir, args.figure_data_dir):
        print(path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
