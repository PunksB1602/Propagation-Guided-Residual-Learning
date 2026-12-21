#!/usr/bin/env python
"""Task 1 MAE and P90 table, building-sensitivity table and compact 3.5 GHz table.

Reads the per-seed Task 1 results, the building-level paired transfer statistics
and the summaries of the external 3.5 GHz evaluation, and writes CSV and LaTeX
files to ``paper_artifacts/table_sources``.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[2]
OUT = REPO_ROOT / "paper_artifacts" / "table_sources"
RESULTS = REPO_ROOT / "results"
TASK1_RESULTS = RESULTS / "task1_final_3seed_all_results.csv"
BUILDING_LEVELS = RESULTS / "transfer_statistics_final" / "building_level_results.csv"
EXTERNAL_RANDOM = RESULTS / "external_3p5ghz_random_three_seed_summary.csv"
EXTERNAL_POOLED = RESULTS / "external_3p5ghz_grouped_summary" / "three_seed_pooled_mean_std.csv"
EXTERNAL_FEWSHOT = RESULTS / "external_3p5ghz_fewshot_summary" / "fewshot_pooled_ranking.csv"

SEEDS = (11, 22, 33)
BUILDINGS = (21, 22, 23, 24, 25)
RATES = ((0.005, "0p005"), (0.01, "0p010"), (0.05, "0p050"), (0.10, "0p100"))
# (method id, label in the CSV file, label in the LaTeX table)
TASK1_METHODS = (
    ("wallpath_extra", "WallPath-PI", "WallPath-PI"),
    ("direct_rf_all_features", "Direct RF", "Direct RF"),
    ("direct_extra_all_features", "Direct ExtraTrees", "Direct ExtraTrees"),
    ("multi_wall_residual_idw", "Multi-wall residual-IDW", "Multi-wall residual IDW"),
    ("idw", "IDW", "IDW"),
    ("multi_wall", "Multi-wall", "Multi-wall"),
    ("log_distance", "Log-distance", "Log-distance"),
)
TASK1_PANELS = (
    ("mae", "Full-grid MAE"),
    ("non_anchor_mae", "Non-anchor MAE"),
    ("p90_ae", "Full-grid P90 absolute error"),
    ("non_anchor_p90_ae", "Non-anchor P90 absolute error"),
)
# (label, method in the split summaries, method in the few-shot summary)
EXTERNAL_METHODS = (
    ("WallPath-PI", "wallpath_residual_extra", "wallpath_fewshot_residual_extra"),
    ("WallPath-RF", "wallpath_residual_rf", "wallpath_fewshot_residual_rf"),
    ("Direct RF", "direct_rf", "direct_rf_with_anchors"),
    ("Direct ExtraTrees", "direct_extra", "direct_extra_with_anchors"),
    ("Multi-wall", "multi_wall_linear", "bias_calibrated_multi_wall"),
    ("Log-distance", "log_distance", "bias_calibrated_log_distance"),
)
EXTERNAL_COLUMNS = ("random", "leave_config", "leave_scenario", "fewshot_1pct", "fewshot_5pct", "fewshot_10pct")
FEWSHOT_FRACTIONS = (("fewshot_1pct", 0.01), ("fewshot_5pct", 0.05), ("fewshot_10pct", 0.10))


def _one(frame: pd.DataFrame, mask: pd.Series, what: str) -> pd.Series:
    rows = frame.loc[mask]
    if len(rows) != 1:
        raise SystemExit(f"Expected one row for {what}, found {len(rows)}")
    return rows.iloc[0]


def _write(path: Path, text: str) -> None:
    path.write_text(text, encoding="utf-8", newline="\n")


def task1_metrics_table(out: Path) -> None:
    runs = pd.read_csv(TASK1_RESULTS)
    stats = {}
    for method, _, _ in TASK1_METHODS:
        for rate, token in RATES:
            rows = runs.loc[(runs["method"] == method) & np.isclose(runs["sparse_rate"], rate)]
            if sorted(rows["sparse_seed"]) != list(SEEDS):
                raise SystemExit(f"Expected seeds {SEEDS} for {method} at {rate}")
            for metric, _ in TASK1_PANELS:
                stats[(metric, method, token)] = (float(rows[metric].mean()), float(rows[metric].std(ddof=1)))
    rows = []
    for metric, title in TASK1_PANELS:
        best = {token: min(stats[(metric, m, token)][0] for m, _, _ in TASK1_METHODS) for _, token in RATES}
        for method, label, _ in TASK1_METHODS:
            row = {"metric_id": metric, "metric": title, "method_id": method, "method": label}
            flags = {}
            for _, token in RATES:
                row[f"mean_{token}"], row[f"std_{token}"] = stats[(metric, method, token)]
                flags[f"best_{token}"] = row[f"mean_{token}"] == best[token]
            rows.append({**row, **flags})
    table = pd.DataFrame(rows)
    table.to_csv(out / "table2_task1_complete_metrics.csv", index=False, float_format="%.15g",
                 lineterminator="\n")

    tex_label = {method: label for method, _, label in TASK1_METHODS}
    lines = [
        r"\begin{table*}[t]", r"\centering",
        r"\caption{Task~1 mean per-map MAE and P90 absolute error (dB) on buildings B21--B25. Columns give the "
        r"anchor fraction $\rho$. Full-grid results include all valid pixels; non-anchor results exclude the "
        r"supplied measurement pixels. Entries show mean $\pm$ sample standard deviation across seeds 11, 22, "
        r"and 33. Bold indicates the lowest error at each rate in each panel.}",
        r"\label{tab:task1-mae-p90}", r"\scriptsize", r"\setlength{\tabcolsep}{4pt}",
        r"\resizebox{\textwidth}{!}{%", r"\begin{tabular}{lcccc}", r"\toprule",
        "Method & " + " & ".join(f"{rate:.3f}" for rate, _ in RATES) + r" \\",
    ]
    for metric, title in TASK1_PANELS:
        lines += [r"\midrule", rf"\multicolumn{{5}}{{l}}{{\textit{{{title}}}}} \\"]
        for _, row in table[table["metric_id"] == metric].iterrows():
            cells = []
            for _, token in RATES:
                cell = f"{row[f'mean_{token}']:.3f} $\\pm$ {row[f'std_{token}']:.3f}"
                cells.append(rf"\textbf{{{cell}}}" if row[f"best_{token}"] else cell)
            lines.append(f"{tex_label[row['method_id']]} & " + " & ".join(cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}", "}", r"\end{table*}"]
    _write(out / "table2_task1_complete_metrics.tex", "\n".join(lines) + "\n")


def _signed(value: float) -> str:
    return f"+{value:.3f}" if value >= 0 else f"$-${-value:.3f}"


def building_sensitivity_table(out: Path) -> None:
    levels = pd.read_csv(BUILDING_LEVELS)
    levels = levels[(levels["scope"] == "overall") & (levels["baseline_method"] == "direct_rf_all_features")
                    & (levels["metric"] == "rmse")]
    rows, gains, ranges = [], {}, []
    for task in ("task2", "task3"):
        frame = levels[levels["task"] == task].set_index("building")
        if sorted(frame.index) != list(BUILDINGS):
            raise SystemExit(f"Expected one row per building for {task}")
        gain, maps = frame["mean_paired_difference"], frame["num_valid_maps"]
        gains[task] = gain
        omit = []
        for building in BUILDINGS:
            # Map-count-weighted mean over the four remaining buildings.
            omit.append(float((gain.drop(building) * maps.drop(building)).sum() / maps.drop(building).sum()))
            rows.append({"task": task, "excluded_building": f"B{building}",
                         "remaining_maps": int(maps.drop(building).sum()), "mean_paired_gain_db": omit[-1]})
        ranges.append(f"[{min(omit):.3f}, {max(omit):.3f}]")
    pd.DataFrame(rows).to_csv(out / "table6_building_sensitivity.csv", index=False, lineterminator="\n")

    lines = [
        r"\begin{table}[t]", r"\centering",
        r"\caption{Building-level frozen-transfer RMSE comparison against uncorrected Direct RF at 1\% target "
        r"anchors. Positive values indicate lower RMSE for WallPath-PI. Each building entry is the mean paired "
        r"per-map RMSE difference across three anchor seeds. The last row reports the range after excluding each "
        r"building in turn and recomputing the map-count-weighted mean. These are evaluation-subset sensitivity "
        r"checks, not leave-one-building-out retraining.}",
        r"\label{tab:building-exclusion-sensitivity}", r"\small", r"\begin{tabular}{lcc}", r"\toprule",
        r"Building & Task 2 (dB) & Task 3 (dB) \\", r"\midrule",
    ]
    for building in BUILDINGS:
        lines.append(f"B{building} & " + " & ".join(_signed(float(gains[t][building])) for t in ("task2", "task3"))
                     + r" \\")
    lines += [r"\midrule", "Omit-one range & " + " & ".join(ranges) + r" \\",
              r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    _write(out / "table6_building_sensitivity.tex", "\n".join(lines) + "\n")


def compact_external_table(out: Path) -> None:
    random = pd.read_csv(EXTERNAL_RANDOM)
    pooled = pd.read_csv(EXTERNAL_POOLED)
    fewshot = pd.read_csv(EXTERNAL_FEWSHOT)
    rows = []
    for label, method, fewshot_method in EXTERNAL_METHODS:
        row = {"method": label, "grouped_method_id": method, "fewshot_method_id": fewshot_method,
               "random": float(_one(random, random["method"] == method, f"random {method}")["rmse_mean"])}
        for column, protocol in (("leave_config", "leave_config_out"), ("leave_scenario", "leave_scenario_out")):
            row[column] = float(_one(pooled, (pooled["protocol"] == protocol) & (pooled["method"] == method),
                                     f"{protocol} {method}")["rmse_mean"])
        for column, fraction in FEWSHOT_FRACTIONS:
            row[column] = float(_one(fewshot, np.isclose(fewshot["anchor_fraction"], fraction)
                                     & (fewshot["method"] == fewshot_method),
                                     f"few-shot {fewshot_method} at {fraction}")["rmse_mean"])
        rows.append(row)
    table = pd.DataFrame(rows)
    table.to_csv(out / "table7_measured_compact.csv", index=False, float_format="%.15g", lineterminator="\n")

    lines = [
        r"\begin{table}[htbp]", r"\centering",
        r"\caption{Compact external measured 3.5~GHz comparison: pooled pointwise RMSE (dB; lower is better), "
        r"averaged over seeds 11, 22, and 33. Random, configuration-held-out, and scenario-held-out columns use "
        r"models fitted on the measured dataset. Few-shot columns use leave-scenario-out evaluation and score "
        r"non-anchor target observations. In the few-shot columns, the learned estimators are refitted with the "
        r"target anchors, while the multi-wall and log-distance models receive additive bias calibration. Thus, "
        r"the few-shot variants are not identical to their grouped counterparts. Bold marks the lowest RMSE in "
        r"each column. Supplementary Sections~S3.6 and~S3.7 report the seed dispersion and additional zero-shot "
        r"controls.}",
        r"\label{tab:external-compact-main}", r"\small", r"\begin{tabular}{lcccccc}", r"\toprule",
        r"& \multicolumn{3}{c}{Measured-data splits} & \multicolumn{3}{c}{Scenario-held-out few-shot} \\",
        r"\cmidrule(lr){2-4}\cmidrule(lr){5-7}",
        r"Method & Random & Config. & Scenario & 1\% & 5\% & 10\% \\", r"\midrule",
    ]
    for _, row in table.iterrows():
        cells = []
        for column in EXTERNAL_COLUMNS:
            cell = f"{row[column]:.3f}"
            cells.append(rf"\textbf{{{cell}}}" if row[column] == table[column].min() else cell)
        lines.append(f"{row['method']} & " + " & ".join(cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    _write(out / "table7_measured_compact.tex", "\n".join(lines) + "\n")


def generate(out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    task1_metrics_table(out)
    building_sensitivity_table(out)
    compact_external_table(out)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=OUT)
    args = parser.parse_args()
    generate(args.output_dir)
    print(f"Wrote 3 tables (CSV and LaTeX) to {args.output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
