from __future__ import annotations

import importlib.util
import math
import sys
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts/analysis/generate_transfer_table.py"
OUT = ROOT / "paper_artifacts/table_sources"
STEM = "table3_frozen_transfer_main_metrics"


def load_generator():
    spec = importlib.util.spec_from_file_location(
        "generate_transfer_table", SCRIPT
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def test_source_inventory_and_provenance():
    module = load_generator()
    seeds = module.collect()

    assert len(seeds) == 54
    assert not seeds.duplicated(
        ["task", "method_id", "sparse_seed"]
    ).any()

    assert set(seeds["task"]) == {2, 3}
    assert set(seeds["sparse_seed"]) == {11, 22, 33}
    assert len(seeds["method_id"].unique()) == 9

    for (task, method), group in seeds.groupby(
        ["task", "method_id"]
    ):
        assert set(group["sparse_seed"]) == {11, 22, 33}

    for path in seeds["source_csv"].unique():
        assert (ROOT / path).is_file(), path


def test_all_aggregates_and_winners():
    table = pd.read_csv(OUT / f"{STEM}.csv")
    seeds = pd.read_csv(OUT / f"{STEM}_seed_metrics.csv")

    assert len(table) == 9
    assert len(seeds) == 54
    assert table["method_id"].is_unique

    checks = 0

    for task in (2, 3):
        for metric in ("rmse", "non_anchor_rmse"):
            prefix = f"task{task}_{metric}"

            for row in table.itertuples(index=False):
                sample = seeds.loc[
                    seeds["task"].eq(task)
                    & seeds["method_id"].eq(row.method_id),
                    metric,
                ]

                assert len(sample) == 3

                for observed, expected in (
                    (
                        getattr(row, f"{prefix}_mean"),
                        sample.mean(),
                    ),
                    (
                        getattr(row, f"{prefix}_std"),
                        sample.std(ddof=1),
                    ),
                ):
                    assert math.isclose(
                        observed, expected,
                        rel_tol=0, abs_tol=1e-10
                    )
                    checks += 1

            winner = table.loc[
                table[f"{prefix}_mean"].idxmin(), "method_id"
            ]
            flagged = table.loc[
                table[f"{prefix}_is_best"], "method_id"
            ].tolist()

            assert flagged == [winner]
            assert winner == "logdistance_residual_extra"

    assert checks == 72


def test_all_publication_cells_and_labels():
    table = pd.read_csv(OUT / f"{STEM}.csv")
    tex = (OUT / f"{STEM}.tex").read_text(encoding="utf-8")
    md = (OUT / f"{STEM}.md").read_text(encoding="utf-8")

    columns = (
        (2, "rmse"), (2, "non_anchor_rmse"),
        (3, "rmse"), (3, "non_anchor_rmse"),
    )

    checks = 0

    for _, row in table.iterrows():
        tex_cells = []
        md_cells = []

        for task, metric in columns:
            prefix = f"task{task}_{metric}"
            mean = float(row[f"{prefix}_mean"])
            std = float(row[f"{prefix}_std"])
            best = bool(row[f"{prefix}_is_best"])

            tex_value = f"{mean:.3f} $\\pm$ {std:.3f}"
            md_value = f"{mean:.3f} ± {std:.3f}"

            if best:
                tex_value = r"\textbf{" + tex_value + "}"
                md_value = "**" + md_value + "**"

            tex_cells.append(tex_value)
            md_cells.append(md_value)
            checks += 1

        expected_tex = (
            row["method"] + " & "
            + " & ".join(tex_cells) + r" \\"
        )
        expected_md = (
            "| " + row["method"] + " | "
            + " | ".join(md_cells) + " |"
        )

        assert expected_tex in tex.splitlines()
        assert expected_md in md.splitlines()

    assert checks == 36
    assert r"\label{tab:frozen-transfer-main}" in tex
    assert tex.count(r"\textbf{") == 4
    assert md.count("**") == 8
    assert r"\begin{table*}" in tex
    assert r"\end{table*}" in tex


@pytest.mark.parametrize(
    "field,bad_value",
    [
        ("num_rows", 749),
        ("source_model_method", "direct_rf_all_features"),
        ("non_anchor_rmse", float("nan")),
    ],
)
def test_invalid_control_metadata_is_rejected(field, bad_value):
    module = load_generator()
    method = "logdistance_residual_extra"
    path = ROOT / module.control_path(2, 11, method)

    frame = pd.read_csv(path)
    row = frame.loc[frame["method"].eq(method)].iloc[0].copy()
    row[field] = bad_value

    with pytest.raises(ValueError):
        module.checked_metrics(
            row, task=2, seed=11, path=path, control=True
        )
