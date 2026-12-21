"""Generate the building-clustered factorial contrasts table."""
from pathlib import Path
import json
import math
import numpy as np
import pandas as pd

SRC = Path("results/phycom_factorial_summary")
OUT = Path("paper_artifacts/table_sources")
STEM = "tableS_factorial_contrasts"
BUILDINGS = ["B21", "B22", "B23", "B24", "B25"]

CONTRASTS = {
    "MW_residual_features": ("B-A", {"B": 1, "A": -1}),
    "MWIDW_residual_features": ("D-C", {"D": 1, "C": -1}),
    "MWIDW_base_full": ("A-C", {"A": 1, "C": -1}),
    "MWIDW_base_reduced": ("B-D", {"B": 1, "D": -1}),
    "feature_base_interaction": (
        "(B-A)-(D-C)", {"B": 1, "A": -1, "D": -1, "C": 1}
    ),
}


def build():
    seeds = pd.read_csv(SRC / "seed_metrics.csv")
    effects = pd.read_csv(SRC / "building_effects.csv")
    summary = pd.read_csv(SRC / "contrast_summary.csv")
    manifest = json.loads(
        (SRC / "analysis_manifest.json").read_text(encoding="utf-8")
    )

    if (len(seeds), len(effects), len(summary)) != (36, 75, 15):
        raise ValueError("Unexpected factorial inventory")

    if (
        manifest.get("bootstrap_replicates") != 20000
        or manifest.get("bootstrap_seed") != 20261021
        or len(manifest.get("source_files", [])) != 36
    ):
        raise ValueError("Unexpected bootstrap provenance")

    expected = {
        (task, name)
        for task in (1, 2, 3)
        for name in CONTRASTS
    }

    for frame in (summary, effects):
        observed = set(map(
            tuple,
            frame[["task", "contrast"]]
            .drop_duplicates()
            .itertuples(index=False, name=None)
        ))
        if observed != expected:
            raise ValueError("Contrast/task inventory mismatch")

    if (
        summary.duplicated(["task", "contrast"]).any()
        or effects.duplicated(
            ["task", "contrast", "building"]
        ).any()
    ):
        raise ValueError("Duplicate factorial contrasts")

    rng = np.random.default_rng(20261021)
    output = []

    for task in (1, 2, 3):
        draws = rng.integers(0, 5, size=(20000, 5))

        wide = seeds[seeds.task.eq(task)].pivot(
            index="seed", columns="variant", values="rmse"
        )

        if (
            list(wide.index) != [11, 22, 33]
            or set(wide.columns) != {"A", "B", "C", "D"}
        ):
            raise ValueError(f"Seed inventory mismatch: {task}")

        for name, (formula, coefficients) in CONTRASTS.items():
            row = summary.loc[
                summary.task.eq(task)
                & summary.contrast.eq(name)
            ].iloc[0]

            group = (
                effects.loc[
                    effects.task.eq(task)
                    & effects.contrast.eq(name)
                ]
                .set_index("building")
                .reindex(BUILDINGS)
            )

            if (
                group.isna().any().any()
                or not group.maps_across_seeds.eq(
                    {1: 150, 2: 450, 3: 3330}[task]
                ).all()
            ):
                raise ValueError(
                    f"Incomplete building evidence: {task}/{name}"
                )

            per_seed = sum(
                weight * wide[variant]
                for variant, weight in coefficients.items()
            )

            values = group.mean_gain_db.to_numpy(dtype=float)
            counts = group.maps_across_seeds.to_numpy(dtype=float)

            bootstrap = (
                (values[draws] * counts[draws]).sum(axis=1)
                / counts[draws].sum(axis=1)
            )

            lower, upper = np.quantile(
                bootstrap, [0.025, 0.975]
            )

            checks = (
                (float(per_seed.mean()), float(row.mean_gain_db)),
                (
                    float(per_seed.std(ddof=1)),
                    float(row.seed_sd_db),
                ),
                (
                    float(np.average(values, weights=counts)),
                    float(row.mean_gain_db),
                ),
                (float(lower), float(row.ci95_lower_db)),
                (float(upper), float(row.ci95_upper_db)),
            )

            if not all(
                math.isclose(a, b, rel_tol=0, abs_tol=1e-9)
                for a, b in checks
            ):
                raise ValueError(
                    f"Bootstrap mismatch: {task}/{name}"
                )

            if (
                int((values > 0).sum())
                != int(row.positive_buildings)
                or int((per_seed > 0).sum())
                != int(row.positive_seeds)
                or int(row.buildings) != 5
                or int(row.seeds) != 3
            ):
                raise ValueError(
                    f"Building/seed signs mismatch: {task}/{name}"
                )

            output.append({
                "task": task,
                "contrast": name,
                "formula": formula,
                "mean_gain_db": float(row.mean_gain_db),
                "ci95_lower_db": float(lower),
                "ci95_upper_db": float(upper),
                "positive_buildings": int(row.positive_buildings),
                "positive_seeds": int(row.positive_seeds),
            })

    return pd.DataFrame(output)


def signed(value):
    # LaTeX text mode needs a math minus; a bare hyphen prints too short.
    return f"+{value:.3f}" if value >= 0 else f"$-${-value:.3f}"


def render(rows):
    if not OUT.is_dir():
        raise ValueError(f"Missing table directory: {OUT}")

    rows.to_csv(
        OUT / (STEM + ".csv"),
        index=False,
        float_format="%.15g",
    )

    latex = [
        r"\begin{table}[htbp]",
        r"\centering",
        r"\caption{Signed contrasts for the controlled "
        r"$2\times2$ factorial ablation at 1\% anchors. "
        r"A: MW with full context; B: MW with reduced context; "
        r"C: MW plus residual IDW with full context; "
        r"D: MW plus residual IDW with reduced context. "
        r"Values are differences of per-map RMSE averaged "
        r"over matched maps and three seeds (dB). "
        r"The 95\% percentile intervals use 20\,000 "
        r"building-clustered bootstrap resamples of five "
        r"held-out buildings. With only five clusters, "
        r"these intervals are exploratory rather than "
        r"formal significance tests. Positive buildings "
        r"and seeds count those with a positive difference, "
        r"that is, a higher RMSE for the first configuration.}",
        r"\label{tab:supp-factorial-contrasts}",
        r"\small",
        r"\resizebox{\ifdim\width>\textwidth\textwidth\else\width\fi}{!}{%",
        r"\begin{tabular}{clcccc}",
        r"\toprule",
        r"Task & Contrast & Difference (dB) "
        r"& 95\% interval (dB) "
        r"& Positive buildings & Positive seeds "
        + chr(92) * 2,
        r"\midrule",
    ]

    markdown = [
        "# Building-clustered factorial contrasts",
        "",
        "Signed RMSE differences; exploratory 95% building "
        "bootstrap intervals (20,000 resamples, five buildings).",
        "",
        "| Task | Contrast | Difference (dB) | 95% interval "
        "| Positive buildings | Positive seeds |",
        "|---:|---|---:|---|---:|---:|",
    ]

    for row in rows.itertuples(index=False):
        lo = row.ci95_lower_db
        hi = row.ci95_upper_db

        latex.append(
            f"{row.task} & {row.formula.replace('-', '$-$')} & "
            f"{signed(row.mean_gain_db)} & "
            f"$[{lo:.3f}, {hi:.3f}]$ & "
            f"{row.positive_buildings}/5 & "
            f"{row.positive_seeds}/3 "
            + chr(92) * 2
        )

        markdown.append(
            f"| {row.task} | `{row.formula}` | "
            f"{row.mean_gain_db:+.3f} | "
            f"[{lo:.3f}, {hi:.3f}] | "
            f"{row.positive_buildings}/5 | "
            f"{row.positive_seeds}/3 |"
        )

    latex.extend([
        r"\bottomrule",
        r"\end{tabular}",
        r"}",
        r"\end{table}",
        "",
    ])

    (OUT / (STEM + ".tex")).write_text(
        "\n".join(latex),
        encoding="utf-8",
        newline="\n",
    )

    (OUT / (STEM + ".md")).write_text(
        "\n".join(markdown) + "\n",
        encoding="utf-8",
        newline="\n",
    )

    print(
        "PASS: All 15 factorial contrasts and 20,000-draw "
        "building-bootstrap intervals independently reproduced."
    )
    print(
        "PASS: Five-building uncertainty explicitly "
        "marked exploratory."
    )

    for ext in ("csv", "tex", "md"):
        print(OUT / f"{STEM}.{ext}")


if __name__ == "__main__":
    render(build())
