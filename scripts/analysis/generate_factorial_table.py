"""Generate the controlled 2x2 factorial table from the factorial summary CSVs."""
from pathlib import Path
import math
import pandas as pd

SOURCE = Path("results/phycom_factorial_summary")
OUTPUT = Path("paper_artifacts/table_sources")
STEM = "table4_factorial_ablation"
TASK_MAPS = {1: 250, 2: 750, 3: 5550}
SEEDS = {11, 22, 33}

VARIANTS = {
    "A": ("MW", "Present", 27),
    "B": ("MW", "Omitted", 21),
    "C": ("MW+RIDW", "Present", 27),
    "D": ("MW+RIDW", "Omitted", 21),
}

METRICS = {
    "rmse": ("rmse_mean_db", "rmse_seed_sd_db"),
    "mae": ("mae_mean_db", None),
    "p90_ae": ("p90_ae_mean_db", None),
    "non_anchor_rmse": ("non_anchor_rmse_mean_db", None),
}

CONTRASTS = {
    "MW_residual_features": {"B": 1, "A": -1},
    "MWIDW_residual_features": {"D": 1, "C": -1},
    "MWIDW_base_full": {"A": 1, "C": -1},
    "MWIDW_base_reduced": {"B": 1, "D": -1},
    "feature_base_interaction": {
        "B": 1, "A": -1, "C": 1, "D": -1
    },
}


def prepare():
    seeds = pd.read_csv(SOURCE / "seed_metrics.csv")
    reference = pd.read_csv(
        SOURCE / "factorial_model_summary.csv"
    )
    contrasts = pd.read_csv(
        SOURCE / "contrast_summary.csv"
    )

    expected = {
        (task, seed, variant)
        for task in TASK_MAPS
        for seed in SEEDS
        for variant in VARIANTS
    }

    observed = set(map(
        tuple,
        seeds[["task", "seed", "variant"]].itertuples(
            index=False, name=None
        )
    ))

    if (
        len(seeds) != 36
        or observed != expected
        or seeds.duplicated(
            ["task", "seed", "variant"]
        ).any()
    ):
        raise ValueError("Unexpected seed/variant/task inventory")

    expected_models = {
        (task, variant)
        for task in TASK_MAPS
        for variant in VARIANTS
    }

    observed_models = set(map(
        tuple,
        reference[["task", "variant"]].itertuples(
            index=False, name=None
        )
    ))

    if (
        len(reference) != 12
        or observed_models != expected_models
        or reference.duplicated(
            ["task", "variant"]
        ).any()
    ):
        raise ValueError("Invalid factorial model summary")

    expected_contrasts = {
        (task, name)
        for task in TASK_MAPS
        for name in CONTRASTS
    }

    observed_contrasts = set(map(
        tuple,
        contrasts[["task", "contrast"]].itertuples(
            index=False, name=None
        )
    ))

    if (
        len(contrasts) != 15
        or observed_contrasts != expected_contrasts
        or contrasts.duplicated(
            ["task", "contrast"]
        ).any()
    ):
        raise ValueError("Invalid factorial contrast summary")

    for row in seeds.itertuples():
        if int(row.maps) != TASK_MAPS[int(row.task)]:
            raise ValueError("Incorrect evaluation map count")

    for metric in METRICS:
        values = pd.to_numeric(
            seeds[metric], errors="raise"
        )
        if not values.map(
            lambda x: math.isfinite(x) and x >= 0
        ).all():
            raise ValueError(
                f"Invalid seed values for {metric}"
            )

    records = []

    for variant, (base, context, features) in VARIANTS.items():
        record = {
            "variant": variant,
            "prediction_base": base,
            "residual_context": context,
            "learned_features": features,
        }

        for task in TASK_MAPS:
            selected = seeds.loc[
                seeds.task.eq(task)
                & seeds.variant.eq(variant)
            ].sort_values("seed")

            published = reference.loc[
                reference.task.eq(task)
                & reference.variant.eq(variant)
            ].iloc[0]

            for metric, (mean_key, sd_key) in METRICS.items():
                mean = float(selected[metric].mean())

                if not math.isclose(
                    mean, float(published[mean_key]),
                    rel_tol=0, abs_tol=1e-9
                ):
                    raise ValueError(
                        f"Mean mismatch: {task}/{variant}/{metric}"
                    )

                record[f"task{task}_{metric}_mean"] = mean

                if metric in ("rmse", "non_anchor_rmse"):
                    sd = float(
                        selected[metric].std(ddof=1)
                    )
                    record[f"task{task}_{metric}_std"] = sd

                    if sd_key is not None:
                        if not math.isclose(
                            sd, float(published[sd_key]),
                            rel_tol=0, abs_tol=1e-9
                        ):
                            raise ValueError(
                                f"SD mismatch: {task}/{variant}/{metric}"
                            )

        records.append(record)

    wide = pd.DataFrame(records)

    for task in TASK_MAPS:
        indexed = wide.set_index("variant")

        values = {
            variant: float(
                indexed.loc[
                    variant, f"task{task}_rmse_mean"
                ]
            )
            for variant in VARIANTS
        }

        for contrast, coefficients in CONTRASTS.items():
            expected_gain = sum(
                weight * values[variant]
                for variant, weight in coefficients.items()
            )

            saved = contrasts.loc[
                contrasts.task.eq(task)
                & contrasts.contrast.eq(contrast)
            ].iloc[0]

            if not math.isclose(
                expected_gain,
                float(saved.mean_gain_db),
                rel_tol=0,
                abs_tol=1e-9,
            ):
                raise ValueError(
                    f"Contrast mismatch: {task}/{contrast}"
                )

        minimum = min(values.values())

        wide[f"task{task}_is_best"] = (
            wide[f"task{task}_rmse_mean"].eq(minimum)
        )

        if wide[f"task{task}_is_best"].sum() != 1:
            raise ValueError(
                f"Non-unique winner: Task {task}"
            )

    return wide


def render(wide):
    OUTPUT.mkdir(parents=True, exist_ok=True)

    csv_path = OUTPUT / f"{STEM}.csv"
    tex_path = OUTPUT / f"{STEM}.tex"
    md_path = OUTPUT / f"{STEM}.md"

    wide.to_csv(
        csv_path,
        index=False,
        float_format="%.15g"
    )

    latex = [
        r"\begin{table*}[htbp]",
        r"\centering",
        r"\caption{Controlled $2\times2$ factorial ablation "
        r"at 1\% target anchors. Values are mean per-map "
        r"full-grid RMSE $\pm$ sample SD across seeds "
        r"11, 22, and 33 (dB). MW denotes the multi-wall "
        r"base; RIDW denotes residual IDW added to that base. "
        r"Residual context refers to the six-channel feature "
        r"group, not all anchor-derived information, and "
        r"Features is the number of input features. "
        r"Source estimators are frozen for Tasks~2 and~3; "
        r"bold identifies the best cell within each task.}",
        r"\label{tab:factorial-ablation}",
        r"\small",
        r"\setlength{\tabcolsep}{5pt}",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{cllcccc}",
        r"\toprule",
        r"Cell & Prediction base & Residual context & "
        r"Features & Task 1 & Task 2 & Task 3 \\",
        r"\midrule",
    ]

    markdown = [
        "# Controlled 2x2 factorial ablation (1% anchors)",
        "",
        "Mean per-map full-grid RMSE ± sample SD "
        "across matched seeds 11, 22, 33 (dB).",
        "",
        "| Cell | Prediction base | Residual context "
        "| Features | Task 1 | Task 2 | Task 3 |",
        "|---|---|---|---:|---:|---:|---:|",
    ]

    for _, row in wide.iterrows():
        tex_cells = []
        md_cells = []

        for task in TASK_MAPS:
            mean = float(
                row[f"task{task}_rmse_mean"]
            )
            sd = float(
                row[f"task{task}_rmse_std"]
            )
            bold = bool(
                row[f"task{task}_is_best"]
            )

            tex_value = f"{mean:.3f} $\\pm$ {sd:.3f}"
            md_value = f"{mean:.3f} ± {sd:.3f}"

            if bold:
                tex_value = (
                    r"\textbf{" + tex_value + "}"
                )
                md_value = "**" + md_value + "**"

            tex_cells.append(tex_value)
            md_cells.append(md_value)

        prefix = (
            f"{row['variant']} & "
            f"{row['prediction_base']} & "
            f"{row['residual_context']} & "
            f"{row['learned_features']}"
        )

        latex.append(
            prefix + " & "
            + " & ".join(tex_cells)
            + " " + chr(92) * 2
        )

        md_values = [
            str(row[key])
            for key in (
                "variant",
                "prediction_base",
                "residual_context",
                "learned_features",
            )
        ] + md_cells

        markdown.append(
            "| " + " | ".join(md_values) + " |"
        )

    latex.extend([
        r"\bottomrule",
        r"\end{tabular}",
        r"}",
        r"\end{table*}",
        "",
    ])

    markdown.extend([
        "",
        "Reduced-context models still use anchors "
        "when fitting their prediction base.",
        "",
    ])

    tex_path.write_text(
        "\n".join(latex),
        encoding="utf-8",
        newline="\n",
    )
    md_path.write_text(
        "\n".join(markdown),
        encoding="utf-8",
        newline="\n",
    )

    for path in (csv_path, tex_path, md_path):
        print(path)

    print(
        "PASS: 36 seed rows, 12 saved summaries "
        "and 15 contrast means reconciled."
    )


if __name__ == "__main__":
    render(prepare())
