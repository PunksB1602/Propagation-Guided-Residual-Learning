"""Generate the neural comparison table from results/neural_summary."""

from io import BytesIO
from pathlib import Path
import json
import math

import pandas as pd

OUT = Path("paper_artifacts/table_sources")
STEM = "table5_neural_reconstruction"

SEEDS = {11, 22, 33}
MAPS = {1: 250, 2: 750, 3: 5550}

METHODS = [
    ("WallPath-PI (canonical)", "wallpath_extra"),
    ("Direct U-Net", "unet_direct"),
    ("Direct U-Net + anchor bias", "unet_direct_anchor_bias"),
    ("Residual U-Net", "unet_residual"),
    ("RadioUNet-S indoor adapter", "RadioUNet_s_indoor_adapter"),
]
# Row labels of the LaTeX table that differ from the CSV labels.
LATEX_LABELS = {
    "WallPath-PI (canonical)": "WallPath-PI",
    "RadioUNet-S indoor adapter": "RadioUNet-S",
}


def read_bytes(path):
    return Path(path).read_bytes()


def prepare():
    summary = pd.read_csv(BytesIO(
        read_bytes("results/neural_summary/FINAL_COMPARISON.csv")
    ))
    seeds = pd.read_csv(BytesIO(
        read_bytes("results/neural_summary/FINAL_PER_SEED.csv")
    ))

    if len(summary) != 45 or len(seeds) != 75:
        raise ValueError("Unexpected neural comparison inventory")

    for task in MAPS:
        for name, method in METHODS[1:]:
            sub = seeds[
                (seeds.task == task)
                & (seeds.method == method)
            ]
            ref = summary[
                (summary.task == task)
                & (summary.method == method)
            ]

            if (
                len(sub) != 3
                or set(sub.seed) != SEEDS
                or len(ref) != 1
                or int(ref.iloc[0].n_seeds) != 3
                or not sub.maps.eq(MAPS[task]).all()
            ):
                raise ValueError(
                    f"Invalid neural seed inventory: {task}/{method}"
                )

            for metric in ("rmse", "non_anchor_rmse"):
                if not math.isclose(
                    sub[metric].mean(),
                    float(ref.iloc[0][metric + "_mean"]),
                    abs_tol=1e-8,
                    rel_tol=0,
                ):
                    raise ValueError("Neural mean mismatch")

                if not math.isclose(
                    sub[metric].std(ddof=1),
                    float(ref.iloc[0][metric + "_std"]),
                    abs_tol=1e-8,
                    rel_tol=0,
                ):
                    raise ValueError("Neural SD mismatch")

    protocol = json.loads(read_bytes(
        "results/neural_unet/protocol.json"
    ))
    radio = json.loads(read_bytes(
        "results/neural_radiounet_seeds22_33/protocol.json"
    ))

    if (
        protocol["settings"]["seeds"] != [11, 22, 33]
        or protocol["settings"]["anchor_rate"] != 0.01
        or radio["settings"]["seeds"] != [22, 33]
        or radio.get("exact_published_dataset_reproduction")
        is not False
    ):
        raise ValueError("Neural protocol mismatch")

    radio_seeds = seeds.loc[
        seeds.method.eq("RadioUNet_s_indoor_adapter"),
        "seed",
    ].unique().tolist()

    if radio_seeds != [11, 22, 33]:
        raise ValueError("RadioUNet seed mixture changed")

    classical = {}

    for task in MAPS:
        if task == 1:
            path = Path(
                "results/task1_final_3seed_all_results.csv"
            )
        else:
            path = Path(
                "results/"
                f"task1_to_task{task}_final_3seed_all_results.csv"
            )

        data = pd.read_csv(path)
        data = data[
            data.method.eq("wallpath_extra")
            & data.sparse_rate.eq(0.01)
        ].copy()

        if (
            len(data) != 3
            or set(data.sparse_seed) != SEEDS
            or not data.num_rows.eq(MAPS[task]).all()
        ):
            raise ValueError(
                f"Canonical WallPath inventory invalid: Task {task}"
            )

        classical[task] = data

    rows = []

    for label, method in METHODS:
        row = {
            "method": label,
            "source": (
                "canonical_three_seed"
                if method == "wallpath_extra"
                else "results/neural_summary"
            ),
            "n_seeds": 3,
        }

        for task in MAPS:
            if method == "wallpath_extra":
                data = classical[task]
            else:
                data = seeds[
                    (seeds.task == task)
                    & (seeds.method == method)
                ]

            for metric in ("rmse", "non_anchor_rmse"):
                row[f"task{task}_{metric}_mean"] = float(
                    data[metric].mean()
                )
                row[f"task{task}_{metric}_sd"] = float(
                    data[metric].std(ddof=1)
                )

        rows.append(row)

    table = pd.DataFrame(rows)

    for task in MAPS:
        best = table[f"task{task}_rmse_mean"].idxmin()

        if table.at[best, "method"] != "Residual U-Net":
            raise ValueError("Unexpected winning method")

    return table


def render(table):
    if not OUT.is_dir():
        raise RuntimeError(
            f"Missing table directory: {OUT}"
        )

    latex = [
        r"\begin{table*}[t]",
        r"\centering",
        r"\caption{Neural reconstruction comparison with "
        r"1\% target anchors. Values are mean per-map RMSE "
        r"$\pm$ sample SD over seeds 11, 22, and 33 (dB). "
        r"Full denotes the valid full grid; Non-anchor "
        r"excludes target anchors. WallPath-PI "
        r"and neural results come from separate "
        r"implementations and are not strictly paired. "
        r"RadioUNet-S is an indoor "
        r"adaptation of the published model, not a "
        r"reproduction of its original results. "
        r"Bold indicates the lowest reported "
        r"RMSE within each task and scoring protocol.}",
        r"\label{tab:neural-reconstruction}",
        r"\small",
        r"\setlength{\tabcolsep}{5pt}",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{lcccccc}",
        r"\toprule",
        r" & \multicolumn{2}{c}{Task 1} "
        r"& \multicolumn{2}{c}{Task 2} "
        r"& \multicolumn{2}{c}{Task 3} \\",
        r"Method & Full & Non-anchor "
        r"& Full & Non-anchor "
        r"& Full & Non-anchor \\",
        r"\midrule",
    ]

    markdown = [
        "# Neural reconstruction comparison (1% anchors)",
        "",
        "Mean per-map RMSE ± sample SD across seeds "
        "11, 22, 33 (dB).",
        "",
        "| Method | T1 Full | T1 Non-anchor "
        "| T2 Full | T2 Non-anchor "
        "| T3 Full | T3 Non-anchor |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]

    for _, row in table.iterrows():
        tex_cells = []
        md_cells = []

        for task in MAPS:
            for metric in ("rmse", "non_anchor_rmse"):
                mean = float(
                    row[f"task{task}_{metric}_mean"]
                )
                sd = float(
                    row[f"task{task}_{metric}_sd"]
                )

                tex_value = f"{mean:.3f} $\\pm$ {sd:.3f}"
                md_value = f"{mean:.3f} ± {sd:.3f}"

                if mean == table[
                    f"task{task}_{metric}_mean"
                ].min():
                    tex_value = (
                        r"\textbf{" + tex_value + "}"
                    )
                    md_value = (
                        "**" + md_value + "**"
                    )

                tex_cells.append(tex_value)
                md_cells.append(md_value)

        latex.append(
            LATEX_LABELS.get(row["method"], row["method"])
            + " & "
            + " & ".join(tex_cells)
            + " "
            + chr(92) * 2
        )

        markdown.append(
            "| " + row["method"] + " | "
            + " | ".join(md_cells) + " |"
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
        "Neural source: results/neural_summary.",
        "WallPath-PI source: canonical three-seed benchmark.",
        "The two evaluation pipelines are not strictly paired.",
        "",
    ])

    outputs = {
        "csv": None,
        "tex": "\n".join(latex),
        "md": "\n".join(markdown),
    }

    for ext, content in outputs.items():
        path = OUT / f"{STEM}.{ext}"

        if ext == "csv":
            table.to_csv(
                path,
                index=False,
                float_format="%.15g",
            )
        else:
            path.write_text(
                content,
                encoding="utf-8",
                newline="\n",
            )

        print(path)

    print(
        "PASS: Neural three-seed summaries agree "
        "with results/neural_summary."
    )
    print(
        "PASS: Canonical WallPath statistics kept separate."
    )


if __name__ == "__main__":
    render(prepare())
