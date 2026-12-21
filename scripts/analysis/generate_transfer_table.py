"""Generate the frozen-transfer comparison table from the per-seed results."""
from __future__ import annotations

import math
from pathlib import Path

import pandas as pd

TASKS = (2, 3)
SEEDS = (11, 22, 33)
RATE = 0.01

METHODS = (
    ("wallpath_extra", "WallPath-PI", "original"),
    ("wallpath_rf", "WallPath-RF", "original"),
    ("wallpath_calibrated", "WallPath-Calibrated", "original"),
    ("direct_rf_all_features", "Direct RF", "original"),
    ("direct_extra_all_features", "Direct ExtraTrees", "original"),
    ("multi_wall_residual_idw", "Multi-wall residual IDW", "original"),
    ("direct_rf_all_features_bias_crossfit", "Direct RF + cross-fitted bias", "control"),
    ("direct_extra_all_features_bias_crossfit", "Direct ExtraTrees + cross-fitted bias", "control"),
    ("logdistance_residual_extra", "Log-distance residual ExtraTrees", "control"),
)

METRICS = ("rmse", "non_anchor_rmse")
STEM = "table3_frozen_transfer_main_metrics"


def require_row(frame, method, seed, path):
    selected = frame.loc[
        frame["method"].eq(method)
        & frame["sparse_seed"].eq(seed)
    ]
    if len(selected) != 1:
        raise ValueError(
            f"Expected one row for {method}, seed {seed}: {path}"
        )
    return selected.iloc[0]


def checked_metrics(row, task, seed, path, control):
    expected_maps = 750 if task == 2 else 5550

    if int(row["sparse_seed"]) != seed:
        raise ValueError(f"Seed mismatch: {path}")

    if int(row["num_rows"]) != expected_maps:
        raise ValueError(f"Map-count mismatch: {path}")

    if not math.isclose(
        float(row["sparse_rate"]), RATE, abs_tol=1e-12
    ):
        raise ValueError(f"Target rate mismatch: {path}")

    if str(row["retrained"]).strip().lower() != "false":
        raise ValueError(f"Unexpected target retraining: {path}")

    if control:
        if not math.isclose(
            float(row["source_sparse_rate"]), RATE, abs_tol=1e-12
        ):
            raise ValueError(f"Source rate mismatch: {path}")

        if f"seed{seed}" not in str(row["train_source"]):
            raise ValueError(f"Source seed mismatch: {path}")

        method = str(row["method"])

        if method.startswith("direct_rf_all_features_bias"):
            expected_source = "direct_rf_all_features"
        elif method.startswith("direct_extra_all_features_bias"):
            expected_source = "direct_extra_all_features"
        else:
            expected_source = "logdistance_residual_extra"

        if str(row["source_model_method"]) != expected_source:
            raise ValueError(f"Source model mismatch: {path}")

    values = {m: float(row[m]) for m in METRICS}

    if any(
        not math.isfinite(v) or v < 0
        for v in values.values()
    ):
        raise ValueError(f"Invalid RMSE: {path}")

    return values


def control_path(task, seed, method):
    if method == "logdistance_residual_extra":
        folder = (
            f"phycom_logdistance_transfer_task{task}_"
            f"seed{seed}_r001"
        )
    elif seed == 11:
        family = (
            "rf" if method.startswith("direct_rf")
            else "extra"
        )
        folder = (
            f"phycom_direct_{family}_bias_task{task}_"
            f"seed{seed}_r001"
        )
    else:
        folder = (
            f"phycom_direct_bias_task{task}_"
            f"seed{seed}_r001"
        )

    return Path("results") / folder / "final_evaluation_results.csv"


def collect():
    rows = []

    for task in TASKS:
        folder = Path("results")

        original_path = folder / (
            f"task1_to_task{task}_final_3seed_all_results.csv"
        )
        summary_path = folder / (
            f"task1_to_task{task}_final_3seed_mean_std.csv"
        )

        original = pd.read_csv(original_path)
        published = pd.read_csv(summary_path).set_index("method")

        for method, label, category in METHODS:
            for seed in SEEDS:
                if category == "original":
                    path = original_path
                    frame = original
                else:
                    path = control_path(task, seed, method)
                    frame = pd.read_csv(path)

                row = require_row(frame, method, seed, path)
                values = checked_metrics(
                    row, task, seed, path,
                    control=(category == "control")
                )

                rows.append({
                    "task": task,
                    "sparse_seed": seed,
                    "method_id": method,
                    "method": label,
                    "source_kind": category,
                    **values,
                    "source_csv": path.as_posix(),
                })

            if category == "original":
                sample = [
                    r for r in rows
                    if r["task"] == task
                    and r["method_id"] == method
                ]

                for metric in METRICS:
                    series = pd.Series(
                        [r[metric] for r in sample]
                    )
                    expected = published.loc[method]

                    for actual, column in (
                        (series.mean(), f"{metric}_mean"),
                        (series.std(ddof=1), f"{metric}_std"),
                    ):
                        if not math.isclose(
                            actual,
                            float(expected[column]),
                            rel_tol=0,
                            abs_tol=1e-9,
                        ):
                            raise ValueError(
                                f"Canonical summary mismatch: "
                                f"Task {task}, {method}, {column}"
                            )

    result = pd.DataFrame(rows)

    if len(result) != len(TASKS) * len(SEEDS) * len(METHODS):
        raise ValueError("Incomplete transfer comparison")

    return result


def generate(seed_rows):
    output = Path("paper_artifacts/table_sources")
    output.mkdir(parents=True, exist_ok=True)

    combinations = [
        (task, metric)
        for task in TASKS
        for metric in METRICS
    ]

    records = []

    for method, label, category in METHODS:
        record = {
            "method_id": method,
            "method": label,
            "source_kind": category,
        }

        for task, metric in combinations:
            values = seed_rows.loc[
                seed_rows["task"].eq(task)
                & seed_rows["method_id"].eq(method),
                metric,
            ]

            if len(values) != len(SEEDS):
                raise ValueError(
                    f"Missing seeds: Task {task}, {method}"
                )

            record[f"task{task}_{metric}_mean"] = float(
                values.mean()
            )
            record[f"task{task}_{metric}_std"] = float(
                values.std(ddof=1)
            )

        records.append(record)

    wide = pd.DataFrame(records)

    for task, metric in combinations:
        column = f"task{task}_{metric}_mean"
        winner = wide.loc[wide[column].idxmin(), "method_id"]

        wide[f"task{task}_{metric}_is_best"] = (
            wide["method_id"].eq(winner)
        )

    csv_path = output / f"{STEM}.csv"
    seed_path = output / f"{STEM}_seed_metrics.csv"

    wide.to_csv(
        csv_path, index=False, float_format="%.15g"
    )
    seed_rows.to_csv(
        seed_path, index=False, float_format="%.15g"
    )

    print(csv_path)
    print(seed_path)
    print(
        f"PASS: {len(seed_rows)} seed-level records validated; "
        "original canonical summaries reconciled."
    )


def publication_cell(row, task, metric, latex=False):
    prefix = f"task{task}_{metric}"
    mean = float(row[f"{prefix}_mean"])
    std = float(row[f"{prefix}_std"])
    best = str(row[f"{prefix}_is_best"]).lower() == "true"

    if latex:
        value = f"{mean:.3f} $\\pm$ {std:.3f}"
        return rf"\textbf{{{value}}}" if best else value

    value = f"{mean:.3f} ± {std:.3f}"
    return f"**{value}**" if best else value


def render_publication_table():
    output = Path("paper_artifacts/table_sources")
    wide = pd.read_csv(output / f"{STEM}.csv")

    columns = (
        (2, "rmse"), (2, "non_anchor_rmse"),
        (3, "rmse"), (3, "non_anchor_rmse"),
    )

    if len(wide) != len(METHODS) or not wide["method_id"].is_unique:
        raise ValueError("Unexpected transfer-table method inventory")

    for task, metric in columns:
        prefix = f"task{task}_{metric}"
        winner = wide.loc[
            wide[f"{prefix}_mean"].idxmin(), "method_id"
        ]
        flagged = wide.loc[
            wide[f"{prefix}_is_best"].astype(str).str.lower().eq("true"),
            "method_id",
        ].tolist()

        if flagged != [winner]:
            raise ValueError(f"Invalid winner for {prefix}")

    latex = [
        r"\begin{table*}[t]",
        r"\centering",
        r"\caption{Frozen transfer from Task~1 to Tasks~2 and~3 at "
        r"1\% target anchors. Values are mean per-map RMSE $\pm$ sample "
        r"SD across matched seeds 11, 22, and 33 (dB). "
        r"Non-anchor scoring excludes supplied target measurement pixels. "
        r"Source-trained estimators remain frozen; the target anchors refit "
        r"the priors and bias corrections and regenerate the anchor-derived "
        r"features. Bold marks the lowest error among the methods displayed "
        r"here; neural comparisons are reported separately. For reference, "
        r"the plain multi-wall prior, which is not listed, has mean full-grid "
        r"RMSE of 9.338~dB on Task~2 and 10.152~dB on Task~3.}",
        r"\label{tab:frozen-transfer-main}",
        r"\setlength{\tabcolsep}{4pt}",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{lcccc}",
        r"\toprule",
        r"& \multicolumn{2}{c}{Task 2} & \multicolumn{2}{c}{Task 3} \\",
        r"\cmidrule(lr){2-3}\cmidrule(lr){4-5}",
        r"Method & Full grid & Non-anchor & Full grid & Non-anchor \\",
        r"\midrule",
    ]

    markdown = [
        "# Frozen transfer — full-grid and non-anchor RMSE",
        "",
        "Task 1 source models; Tasks 2/3 target evaluation with 1% anchors. "
        "Mean ± sample SD across seeds 11, 22, 33 (dB). "
        "Bold marks the lowest error among the methods listed, "
        "not including separately reported neural baselines.",
        "",
        "| Method | Task 2 full grid | Task 2 non-anchor | "
        "Task 3 full grid | Task 3 non-anchor |",
        "|---|---:|---:|---:|---:|",
    ]

    for _, row in wide.iterrows():
        cells_tex = [
            publication_cell(row, task, metric, True)
            for task, metric in columns
        ]
        cells_md = [
            publication_cell(row, task, metric)
            for task, metric in columns
        ]

        latex.append(
            str(row["method"]) + " & " + " & ".join(cells_tex) + r" \\"
        )

        markdown.append(
            "| " + str(row["method"]) + " | "
            + " | ".join(cells_md) + " |"
        )

    latex.extend([
        r"\bottomrule",
        r"\end{tabular}",
        r"}",
        r"\end{table*}",
        "",
    ])
    markdown.append("")

    tex_path = output / f"{STEM}.tex"
    md_path = output / f"{STEM}.md"

    tex_path.write_text(
        "\n".join(latex), encoding="utf-8", newline="\n"
    )
    md_path.write_text(
        "\n".join(markdown), encoding="utf-8", newline="\n"
    )

    print(tex_path)
    print(md_path)
    print("PASS: Transfer comparison LaTeX/Markdown generated.")

if __name__ == "__main__":
    generate(collect())
    render_publication_table()
