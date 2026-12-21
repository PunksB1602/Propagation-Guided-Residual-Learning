"""Reproduce supplementary robustness tables from frozen-source runs."""
from pathlib import Path
import math
import re
import pandas as pd

SOURCE = Path("results")
OUT = Path("paper_artifacts/table_sources")
SEEDS = (11, 22, 33)
MAPS = {2: 750, 3: 5550}


def prepare():
    records = []
    seen = set()

    for folder in sorted(SOURCE.iterdir()):
        rate_match = re.fullmatch(
            r"phycom_rate_sweep_task([23])_seed(11|22|33)_src001_tgt.*",
            folder.name,
        )
        noise_match = re.fullmatch(
            r"phycom_anchor_noise_task([23])_seed(11|22|33)_sigma([124])_r0",
            folder.name,
        )

        if not folder.is_dir() or not (rate_match or noise_match):
            continue

        task, seed = map(
            int, (rate_match or noise_match).groups()[:2]
        )
        path = folder / "final_evaluation_results.csv"
        frame = pd.read_csv(path)

        if not 1 <= len(frame) <= 2:
            raise ValueError(f"Unexpected method rows: {path}")

        kind = "rate" if rate_match else "noise"

        for r in frame.itertuples(index=False):
            rate = float(r.sparse_rate)
            sigma = (
                0.0 if kind == "rate"
                else float(r.anchor_noise_sigma_db)
            )
            condition = rate if kind == "rate" else sigma

            if (
                kind == "rate"
                and (rate not in (0.005, 0.05) or sigma != 0)
            ) or (
                kind == "noise"
                and (rate != 0.01 or sigma not in (1, 2, 4))
            ):
                raise ValueError(f"Unexpected condition: {path}")

            if (
                str(r.method) != "wallpath_extra"
                or int(r.num_rows) != MAPS[task]
                or int(r.sparse_seed) != seed
                or bool(r.retrained)
                or not math.isclose(
                    float(r.source_sparse_rate),
                    0.01, rel_tol=0, abs_tol=1e-10
                )
                or (
                    kind == "noise"
                    and int(r.anchor_noise_realization_seed) != 0
                )
            ):
                raise ValueError(
                    f"Frozen-source protocol mismatch: {path}"
                )

            key = (kind, task, seed, condition)

            if key in seen:
                raise ValueError(f"Duplicate condition: {key}")

            seen.add(key)
            records.append({
                "kind": kind,
                "task": task,
                "seed": seed,
                "condition": condition,
                "rmse": float(r.rmse),
                "non_anchor_rmse": float(r.non_anchor_rmse),
                "source": str(path),
            })

    expected = set()

    for task in MAPS:
        for rate in (0.005, 0.05):
            available = (
                SEEDS if task == 2 or rate == 0.005
                else (11,)
            )
            for seed in available:
                expected.add(("rate", task, seed, rate))

        for sigma in (1., 2., 4.):
            available = SEEDS if task == 2 else (11,)
            for seed in available:
                expected.add(("noise", task, seed, sigma))

    if seen != expected or len(records) != 22:
        raise ValueError(
            f"Inventory mismatch: missing={expected-seen}; "
            f"extra={seen-expected}"
        )

    for task in MAPS:
        path = Path(
            "results"
        ) / f"task1_to_task{task}_final_3seed_all_results.csv"

        source = pd.read_csv(path)
        baseline = source[
            source.method.eq("wallpath_extra")
            & source.sparse_rate.eq(0.01)
        ]

        if (
            len(baseline) != 3
            or set(baseline.sparse_seed) != set(SEEDS)
            or not baseline.num_rows.eq(MAPS[task]).all()
        ):
            raise ValueError(
                f"Invalid canonical baseline: Task {task}"
            )

        for r in baseline.itertuples(index=False):
            for kind in ("rate", "noise"):
                if (
                    kind == "noise"
                    and task == 3
                    and int(r.sparse_seed) != 11
                ):
                    continue

                records.append({
                    "kind": kind,
                    "task": task,
                    "seed": int(r.sparse_seed),
                    "condition": (
                        0.01 if kind == "rate" else 0.0
                    ),
                    "rmse": float(r.rmse),
                    "non_anchor_rmse": float(
                        r.non_anchor_rmse
                    ),
                    "source": str(path),
                })

    detail = pd.DataFrame(records)

    if (
        len(detail) != 32
        or detail.duplicated(
            ["kind", "task", "seed", "condition"]
        ).any()
    ):
        raise ValueError("Combined inventory invalid")

    summaries = {}

    for kind in ("rate", "noise"):
        rows = []
        subset = detail[detail.kind.eq(kind)]

        for (task, cond), group in subset.groupby(
            ["task", "condition"], sort=True
        ):
            baseline_condition = (
                0.01 if kind == "rate" else 0.0
            )

            ref = subset[
                subset.task.eq(task)
                & subset.condition.eq(baseline_condition)
            ]

            group = group.set_index("seed").sort_index()
            matched = ref[
                ref.seed.isin(group.index)
            ].set_index("seed").sort_index()

            if (
                len(group) != len(matched)
                or not group.index.equals(matched.index)
            ):
                raise ValueError(
                    f"Unmatched baseline: {kind}/{task}/{cond}"
                )

            row = {
                "task": int(task),
                "condition": float(cond),
                "n_seeds": len(group),
                "seeds": ",".join(map(str, group.index)),
            }

            for metric in ("rmse", "non_anchor_rmse"):
                row[metric + "_mean"] = float(
                    group[metric].mean()
                )
                row[metric + "_seed_sd"] = (
                    float(group[metric].std(ddof=1))
                    if len(group) > 1 else float("nan")
                )
                row[metric + "_delta_db"] = float(
                    (group[metric] - matched[metric]).mean()
                )

            rows.append(row)

        summaries[kind] = pd.DataFrame(rows)

    return detail, summaries


def render(detail, summaries):
    if not OUT.is_dir():
        raise RuntimeError(
            f"Missing table directory: {OUT}"
        )

    path = OUT / "robustness_seed_metrics.csv"
    detail.to_csv(
        path, index=False, float_format="%.15g"
    )
    print(path)

    for kind in ("rate", "noise"):
        stem = "tableS_anchor_" + kind
        frame = summaries[kind]

        csv_path = OUT / (stem + ".csv")
        frame.to_csv(
            csv_path, index=False, float_format="%.15g"
        )
        print(csv_path)

        title = (
            "Anchor rate" if kind == "rate"
            else "Anchor noise"
        )

        caption = (
            "Target-anchor-rate sensitivity of the frozen "
            "WallPath-PI estimator, with source "
            "training fixed at 1\\% anchors and no added noise."
            if kind == "rate" else
            "Anchor-noise sensitivity of the frozen WallPath-PI "
            "estimator, with 1\\% source "
            "and target anchors. Anchor noise is the standard "
            "deviation of zero-mean Gaussian noise added to the "
            "anchor path-loss values."
        )

        latex = [
            r"\begin{table}[t]",
            r"\centering",
            r"\caption{" + caption
            + r" Full-grid and non-anchor RMSE in dB; "
            + r"$n$ is the number of seeds, and the "
            + r"sample SD is shown only when $n=3$. "
            + r"$\Delta$ Full is the change in full-grid RMSE "
            + r"from the reference row (ref.), matched to the "
            + r"available seeds.}",
            r"\label{tab:robustness-" + kind + r"}",
            r"\small",
            r"\begin{tabular}{lccccc}",
            r"\toprule",
            r"Task & " + title
            + r" & $n$ & Full RMSE & Non-anchor RMSE "
            + r"& $\Delta$ Full \\",
            r"\midrule",
        ]

        markdown = [
            "# " + title + " sensitivity",
            "",
            "| Task | Condition | n | Full RMSE "
            "| Non-anchor RMSE | Delta full (dB) |",
            "|---|---:|---:|---:|---:|---:|",
        ]

        for row in frame.itertuples(index=False):
            cond = (
                f"{row.condition * 100:g}\\%"
                if kind == "rate"
                else f"{row.condition:g}~dB"
            )
            cond_md = (
                f"{row.condition * 100:g}%"
                if kind == "rate"
                else f"{row.condition:g} dB"
            )

            vals = []
            md_vals = []

            for metric in ("rmse", "non_anchor_rmse"):
                mu = getattr(row, metric + "_mean")
                sd = getattr(row, metric + "_seed_sd")

                if row.n_seeds == 3:
                    vals.append(
                        f"{mu:.3f} $\\pm$ {sd:.3f}"
                    )
                    md_vals.append(
                        f"{mu:.3f} ± {sd:.3f}"
                    )
                else:
                    vals.append(
                        f"{mu:.3f} ($n=1$)"
                    )
                    md_vals.append(
                        f"{mu:.3f} (n=1)"
                    )

            delta = row.rmse_delta_db
            is_ref = abs(
                row.condition - (0.01 if kind == "rate" else 0.0)
            ) < 1e-12
            delta_tex = (
                "ref." if is_ref
                else f"+{delta:.3f}" if delta >= 0
                else f"$-${-delta:.3f}"
            )
            delta_md = "ref." if is_ref else f"{delta:+.3f}"

            latex.append(
                f"{row.task} & {cond} & {row.n_seeds} & "
                + " & ".join(vals)
                + f" & {delta_tex} "
                + chr(92) * 2
            )

            markdown.append(
                f"| {row.task} | {cond_md} | {row.n_seeds} | "
                + " | ".join(md_vals)
                + f" | {delta_md} |"
            )

        latex.extend([
            r"\bottomrule",
            r"\end{tabular}",
            r"\end{table}",
            "",
        ])

        for suffix, content in (
            ("tex", "\n".join(latex)),
            ("md", "\n".join(markdown) + "\n"),
        ):
            path = OUT / (stem + "." + suffix)
            path.write_text(
                content, encoding="utf-8", newline="\n"
            )
            print(path)

    print(
        "PASS: 22 robustness runs and matched "
        "seed references reconciled."
    )
    print(
        "PASS: Single-seed conditions marked "
        "without invented SD."
    )


if __name__ == "__main__":
    render(*prepare())
