from __future__ import annotations

import importlib.util
import math
import shutil
import sys
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts/analysis/generate_factorial_table.py"
SOURCE = ROOT / "results/phycom_factorial_summary"


def load_generator():
    spec = importlib.util.spec_from_file_location(
        "generate_factorial_table", SCRIPT
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def test_all_factorial_aggregates_and_winners():
    module = load_generator()
    wide = module.prepare()
    seeds = pd.read_csv(SOURCE / "seed_metrics.csv")

    assert len(seeds) == 36
    assert len(wide) == 4
    assert list(wide["variant"]) == ["A", "B", "C", "D"]

    checks = 0

    for row in wide.itertuples(index=False):
        for task in (1, 2, 3):
            subset = seeds.loc[
                seeds["task"].eq(task)
                & seeds["variant"].eq(row.variant)
            ]

            assert len(subset) == 3
            assert set(subset["seed"]) == {11, 22, 33}

            for metric in (
                "rmse", "non_anchor_rmse", "mae", "p90_ae"
            ):
                observed = getattr(
                    row, f"task{task}_{metric}_mean"
                )
                expected = subset[metric].mean()

                assert math.isclose(
                    observed, expected,
                    rel_tol=0, abs_tol=1e-10
                )
                checks += 1

                if metric in ("rmse", "non_anchor_rmse"):
                    observed_sd = getattr(
                        row, f"task{task}_{metric}_std"
                    )
                    expected_sd = subset[metric].std(ddof=1)

                    assert math.isclose(
                        observed_sd, expected_sd,
                        rel_tol=0, abs_tol=1e-10
                    )
                    checks += 1

    assert checks == 72

    for task, winner in ((1, "C"), (2, "C"), (3, "A")):
        flagged = wide.loc[
            wide[f"task{task}_is_best"], "variant"
        ].tolist()

        assert flagged == [winner]


def test_generated_publication_table(tmp_path, monkeypatch):
    module = load_generator()
    monkeypatch.setattr(module, "OUTPUT", tmp_path)

    module.render(module.prepare())

    csv_path = tmp_path / "table4_factorial_ablation.csv"
    tex_path = tmp_path / "table4_factorial_ablation.tex"
    md_path = tmp_path / "table4_factorial_ablation.md"

    assert csv_path.is_file()
    assert tex_path.is_file()
    assert md_path.is_file()

    wide = pd.read_csv(csv_path)
    tex = tex_path.read_text(encoding="utf-8")
    md = md_path.read_text(encoding="utf-8")

    assert r"\label{tab:factorial-ablation}" in tex
    assert tex.count(r"\textbf{") == 3
    assert r"\begin{table*}" in tex
    assert r"\end{table*}" in tex

    checks = 0

    for _, row in wide.iterrows():
        cells = []

        for task in (1, 2, 3):
            mean = float(row[f"task{task}_rmse_mean"])
            sd = float(row[f"task{task}_rmse_std"])
            best = bool(row[f"task{task}_is_best"])

            value = f"{mean:.3f} $\\pm$ {sd:.3f}"

            if best:
                value = r"\textbf{" + value + "}"

            cells.append(value)
            checks += 1

        expected = (
            f"{row['variant']} & "
            f"{row['prediction_base']} & "
            f"{row['residual_context']} & "
            f"{row['learned_features']} & "
            + " & ".join(cells) + r" \\"
        )

        assert expected in tex.splitlines()

    assert checks == 12
    assert "Task 1" in md
    assert "Task 2" in md
    assert "Task 3" in md


@pytest.mark.parametrize(
    "filename,column,error",
    [
        ("factorial_model_summary.csv", "rmse_mean_db",
         "Mean mismatch"),
        ("contrast_summary.csv", "mean_gain_db",
         "Contrast mismatch"),
        ("seed_metrics.csv", "rmse", "Mean mismatch"),
    ],
)
def test_corrupted_sources_are_rejected(
    tmp_path, monkeypatch, filename, column, error
):
    module = load_generator()

    for name in (
        "seed_metrics.csv",
        "factorial_model_summary.csv",
        "contrast_summary.csv",
    ):
        shutil.copyfile(SOURCE / name, tmp_path / name)

    path = tmp_path / filename
    frame = pd.read_csv(path)
    frame.loc[0, column] = float(frame.loc[0, column]) + 0.1
    frame.to_csv(path, index=False)

    monkeypatch.setattr(module, "SOURCE", tmp_path)

    with pytest.raises(ValueError, match=error):
        module.prepare()


def test_missing_seed_is_rejected(tmp_path, monkeypatch):
    module = load_generator()

    for name in (
        "seed_metrics.csv",
        "factorial_model_summary.csv",
        "contrast_summary.csv",
    ):
        shutil.copyfile(SOURCE / name, tmp_path / name)

    path = tmp_path / "seed_metrics.csv"
    frame = pd.read_csv(path).iloc[1:]
    frame.to_csv(path, index=False)

    monkeypatch.setattr(module, "SOURCE", tmp_path)

    with pytest.raises(ValueError, match="inventory"):
        module.prepare()
