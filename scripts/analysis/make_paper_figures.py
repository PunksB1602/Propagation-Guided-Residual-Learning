#!/usr/bin/env python
"""Figures of the paper, written to ``paper_artifacts/figures``.

Figure 1 is compiled from its TikZ source with XeLaTeX. Figure 2 is drawn from the values of the
residual-effect table, so the table generator must run first. Figure 3 is drawn from the figure data
in ``paper_artifacts/figure_sources`` at the text sizes printed by the qualitative figures, which are
produced by the scripts in ``paper_artifacts/qualitative_reproducibility``.
"""
from __future__ import annotations

import shutil
import subprocess
import tempfile
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
ARTIFACTS = REPO / "paper_artifacts"
FIGURES = ARTIFACTS / "figures"
OVERVIEW_SOURCE = ARTIFACTS / "figure_sources" / "figure_overview.tex"
TRANSFER_DATA = ARTIFACTS / "figure_sources" / "figure_transfer_condition_main_metrics.csv"
# Printed sizes (pt) of panel titles, labels and tick labels in the qualitative figures.
TITLE_PT, LABEL_PT, TICK_PT = 7.6, 7.1, 6.2
TEXT_WIDTH_IN = 6.5
METRICS = (("rmse", "RMSE"), ("mae", "MAE"), ("p90_ae", "P90 absolute error"))
TICK_LABELS = ("Source-like", "Frequency\nshift", "Additional\nantennas")
EFFECT_VALUES = ARTIFACTS / "tables" / "table_values.csv"
# (row of the residual-effect table, tick label)
EFFECT_ROWS = (
    ("ExtraTrees, multi-wall prior", "ExtraTrees,\nmulti-wall prior"),
    ("ExtraTrees, log-distance prior", "ExtraTrees,\nlog-distance prior"),
    ("U-Net, multi-wall prior", "U-Net,\nmulti-wall prior"),
    ("Random forest, multi-wall prior", "Random forest,\nmulti-wall prior"),
)
EFFECT_TASKS = ((1, "Task 1 (no frequency/antenna shift)"), (2, "Task 2 (frequencies)"),
                (3, "Task 3 (frequencies, antennas)"))


def residual_effect_figure(out: Path) -> None:
    frame = pd.read_csv(EFFECT_VALUES)
    frame = frame[(frame["table"] == "residual_effect") & (frame["metric"] == "change_percent")]
    if len(frame) != len(EFFECT_ROWS) * len(EFFECT_TASKS):
        raise SystemExit(f"Unexpected residual-effect values in {EFFECT_VALUES}")
    plt.rcParams.update({"pdf.fonttype": 42, "font.size": 8})
    fig, ax = plt.subplots(figsize=(TEXT_WIDTH_IN, 2.6), layout="constrained")
    x = np.arange(len(EFFECT_ROWS), dtype=float)
    width = 0.26
    for j, (task, label) in enumerate(EFFECT_TASKS):
        # The table gives (residual - direct) / direct; the figure shows the reduction.
        values = [-float(frame[(frame["method"] == key) & (frame["task"] == task)]["mean"].iloc[0])
                  for key, _ in EFFECT_ROWS]
        bars = ax.bar(x + (j - 1) * width, values, width=width, label=label)
        for rect, value in zip(bars, values):
            ax.annotate(f"{value:.1f}".replace("-", "\u2212"), (rect.get_x() + rect.get_width() / 2, value),
                        xytext=(0, 2 if value >= 0 else -2), textcoords="offset points", ha="center",
                        va="bottom" if value >= 0 else "top", fontsize=7)
    ax.axhline(0.0, color="black", linewidth=0.6)
    ax.set_xticks(x, [label for _, label in EFFECT_ROWS])
    ax.set_ylabel("RMSE reduction (%)")
    ax.margins(y=0.14)
    ax.grid(True, axis="y", alpha=0.3)
    ax.set_axisbelow(True)
    fig.legend(loc="outside upper center", ncol=len(EFFECT_TASKS), frameon=False)
    fig.savefig(out)
    plt.close(fig)


def transfer_condition_figure(out: Path) -> None:
    frame = pd.read_csv(TRANSFER_DATA)
    methods = frame.sort_values("method_order").drop_duplicates("method_order")["method"].tolist()
    if len(frame) != 9 or methods != ["WallPath-PI", "Direct RF", "Direct ExtraTrees"]:
        raise SystemExit(f"Unexpected figure data in {TRANSFER_DATA}")
    plt.rcParams.update({"pdf.fonttype": 42, "font.size": LABEL_PT})
    fig, axes = plt.subplots(1, 3, figsize=(TEXT_WIDTH_IN, 2.25), layout="constrained")
    x = np.arange(len(TICK_LABELS), dtype=float)
    width = 0.24
    for i, (metric, label) in enumerate(METRICS):
        ax = axes[i]
        for j, method in enumerate(methods):
            rows = frame[frame["method"] == method].sort_values("condition_order")
            ax.bar(x + (j - 1) * width, rows[f"{metric}_mean"].to_numpy(float), width=width,
                   yerr=rows[f"{metric}_std"].to_numpy(float), capsize=1.5,
                   error_kw={"elinewidth": 0.8, "capthick": 0.8}, label=method)
        ax.set_title(f"({chr(97 + i)}) {label}", fontsize=TITLE_PT)
        ax.set_xticks(x, TICK_LABELS)
        ax.tick_params(labelsize=TICK_PT)
        ax.grid(True, axis="y", alpha=0.3)
        ax.set_axisbelow(True)
    axes[0].set_ylabel("Error (dB)", fontsize=LABEL_PT)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside upper center", ncol=len(methods), frameon=False, fontsize=LABEL_PT)
    # No bbox cropping: the page is exactly the text width, so the figure prints at 100%.
    fig.savefig(out)
    plt.close(fig)


def overview_figure(out: Path) -> None:
    with tempfile.TemporaryDirectory() as tmp:
        result = subprocess.run(
            ["xelatex", "-interaction=nonstopmode", "-halt-on-error", f"-output-directory={tmp}",
             OVERVIEW_SOURCE.name],
            cwd=OVERVIEW_SOURCE.parent, capture_output=True, text=True, errors="replace")
        if result.returncode != 0:
            raise SystemExit("xelatex failed:\n" + result.stdout[-3000:])
        shutil.copyfile(Path(tmp) / f"{OVERVIEW_SOURCE.stem}.pdf", out)


def main() -> int:
    FIGURES.mkdir(parents=True, exist_ok=True)
    overview_figure(FIGURES / "figure_overview.pdf")
    residual_effect_figure(FIGURES / "figure_residual_effect.pdf")
    transfer_condition_figure(FIGURES / "figure_transfer_condition_main_metrics.pdf")
    print(f"Wrote 3 figures to {FIGURES.relative_to(REPO)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
