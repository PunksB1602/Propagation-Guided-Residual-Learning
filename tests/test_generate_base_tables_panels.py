from __future__ import annotations

import importlib.util
import math
import sys
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts/analysis/generate_base_tables.py"
CANONICAL = ROOT / "results/task1_final_3seed_mean_std.csv"


def load_script(path: Path):
    name = path.stem
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def synthetic_data(module):
    rows = []
    for i, rate in enumerate(module.RATES):
        for j, method in enumerate(module.METHODS):
            rows.append({
                "sparse_rate": rate,
                "method": method,
                "rmse_mean": (
                    1 + i / 10
                    if method == module.TABLE1_EXPECTED_WINNER else 8 + j
                ),
                "rmse_std": 0.01 + j / 1000,
                "non_anchor_rmse_mean": (
                    2 + i / 10
                    if method == "direct_rf_all_features" else 12 + j
                ),
                "non_anchor_rmse_std": 0.02 + j / 1000,
                "mae_mean": (
                    1 + i / 10
                    if method == module.TABLE2_EXPECTED_WINNERS["mae"][rate]
                    else 8 + j
                ),
                "mae_std": 0.03 + j / 1000,
                "p90_ae_mean": (
                    1 + i / 10
                    if method == module.TABLE2_EXPECTED_WINNERS["p90_ae"][rate]
                    else 8 + j
                ),
                "p90_ae_std": 0.04 + j / 1000,
            })
    return pd.DataFrame(rows)


def test_two_panels_and_independent_winners(tmp_path):
    module = load_script(SCRIPT)
    source = tmp_path / "source.csv"
    synthetic_data(module).to_csv(source, index=False)

    csv_path, tex_path, md_path = module.generate_table1(
        source, tmp_path / "out"
    )

    table = pd.read_csv(csv_path)
    assert len(table) == len(module.METHODS)

    for rate in module.RATES:
        token = module.rate_token(rate)

        assert table.loc[
            table[f"is_best_{token}"], "method_id"
        ].tolist() == ["direct_extra_all_features"]

        assert table.loc[
            table[f"non_anchor_is_best_{token}"], "method_id"
        ].tolist() == ["direct_rf_all_features"]

        assert table[f"non_anchor_rmse_std_{token}"].notna().all()

    latex = tex_path.read_text(encoding="utf-8")
    markdown = md_path.read_text(encoding="utf-8")

    assert r"\label{tab:task1-rmse}" in latex
    assert latex.count(r"\textbf{") == 2 * len(module.RATES)
    assert latex.count(r"\multicolumn{5}{l}{\textit{") == 2
    assert "## Panel A" in markdown
    assert "## Panel B" in markdown


@pytest.mark.parametrize("fault,expected", [
    ("missing", "missing required columns"),
    ("negative", "negative value"),
    ("infinite", "non-finite"),
])
def test_bad_non_anchor_sources_are_rejected(tmp_path, fault, expected):
    module = load_script(SCRIPT)
    frame = synthetic_data(module)

    if fault == "missing":
        frame = frame.drop(columns=["non_anchor_rmse_mean"])
    elif fault == "negative":
        frame.loc[0, "non_anchor_rmse_std"] = -1
    else:
        frame.loc[0, "non_anchor_rmse_mean"] = float("inf")

    source = tmp_path / "bad.csv"
    frame.to_csv(source, index=False)

    with pytest.raises(ValueError, match=expected):
        module.generate_table1(source, tmp_path / "out")


def test_canonical_task1_values_are_preserved(tmp_path):
    module = load_script(SCRIPT)
    source = pd.read_csv(CANONICAL)

    generated = pd.read_csv(
        module.generate_table1(CANONICAL, tmp_path / "out")[0]
    )

    checks = 0

    for rate in module.RATES:
        token = module.rate_token(rate)
        rows = source[
            source["sparse_rate"].sub(rate).abs() < 1e-12
        ].set_index("method")

        for metric, winner_flag in [
            ("rmse", "is_best"),
            ("non_anchor_rmse", "non_anchor_is_best"),
        ]:
            expected_winner = rows.loc[
                list(module.METHODS), f"{metric}_mean"
            ].idxmin()

            assert generated.loc[
                generated[f"{winner_flag}_{token}"], "method_id"
            ].tolist() == [expected_winner]

            for output in generated.itertuples(index=False):
                for suffix in ["mean", "std"]:
                    key = f"{metric}_{suffix}"
                    observed = getattr(output, f"{key}_{token}")
                    expected = rows.at[output.method_id, key]

                    assert math.isclose(
                        observed, expected,
                        rel_tol=0, abs_tol=1e-10
                    )
                    checks += 1

    assert checks == 112
