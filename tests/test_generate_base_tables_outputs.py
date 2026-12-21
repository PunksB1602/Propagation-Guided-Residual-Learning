from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pandas as pd
import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "analysis" / "generate_base_tables.py"


def _load_module():
    spec = importlib.util.spec_from_file_location("generate_base_tables", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    assert spec and spec.loader
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _source_frame(module):
    rows = []
    for rate_index, rate in enumerate(module.RATES):
        for method_index, method in enumerate(module.METHODS):
            row = {
                "sparse_rate": rate,
                "method": method,
                "rmse_mean": 4.0 + rate_index * 0.2 + method_index * 0.1,
                "rmse_std": 0.01 + method_index * 0.001,
                "mae_mean": 3.0 + rate_index * 0.2 + method_index * 0.1,
                "mae_std": 0.02 + method_index * 0.001,
                "p90_ae_mean": 6.0 + rate_index * 0.2 + method_index * 0.1,
                "p90_ae_std": 0.03 + method_index * 0.001,
            }
            if method == module.TABLE1_EXPECTED_WINNER:
                row["rmse_mean"] = 1.0 + rate_index * 0.1
            if method == module.TABLE2_EXPECTED_WINNERS["mae"][rate]:
                row["mae_mean"] = 1.2 + rate_index * 0.1
            if method == module.TABLE2_EXPECTED_WINNERS["p90_ae"][rate]:
                row["p90_ae_mean"] = 2.0 + rate_index * 0.1
            row["non_anchor_rmse_mean"] = row["rmse_mean"] + 0.5
            row["non_anchor_rmse_std"] = row["rmse_std"]
            rows.append(row)
    return pd.DataFrame(rows)


def _transfer_summary_frame(module, *, include_rate: bool):
    rows = []
    for method_index, method in enumerate(module.TRANSFER_METHODS):
        row = {
            "method": method,
            "rmse_mean": 5.0 + method_index * 0.2,
            "rmse_std": 0.01 + method_index * 0.001,
            "mae_mean": 4.0 + method_index * 0.2,
            "mae_std": 0.02 + method_index * 0.001,
            "p90_ae_mean": 8.0 + method_index * 0.2,
            "p90_ae_std": 0.03 + method_index * 0.001,
        }
        if include_rate:
            row["sparse_rate"] = module.TRANSFER_RATE
        if method == module.TABLE3_EXPECTED_WINNER:
            row["rmse_mean"] = 3.0
            row["mae_mean"] = 2.0
            row["p90_ae_mean"] = 6.0
        rows.append(row)
    return pd.DataFrame(rows)


def _write_transfer_sources(module, tmp_path):
    task2_summary = tmp_path / "task2_summary.csv"
    task3_summary = tmp_path / "task3_summary.csv"
    task2_all = tmp_path / "task2_all.csv"
    task3_all = tmp_path / "task3_all.csv"

    _transfer_summary_frame(module, include_rate=False).to_csv(
        task2_summary, index=False
    )
    _transfer_summary_frame(module, include_rate=True).to_csv(
        task3_summary, index=False
    )
    pd.DataFrame(
        {
            "method": list(module.TRANSFER_METHODS),
            "sparse_rate": [module.TRANSFER_RATE] * len(module.TRANSFER_METHODS),
        }
    ).to_csv(task2_all, index=False)
    pd.DataFrame(
        {
            "method": list(module.TRANSFER_METHODS),
            "sparse_rate": [module.TRANSFER_RATE] * len(module.TRANSFER_METHODS),
        }
    ).to_csv(task3_all, index=False)
    return task2_summary, task3_summary, task2_all, task3_all


def test_generate_table1_outputs_and_bolds_only_expected_winner(tmp_path):
    module = _load_module()
    source = tmp_path / "task1.csv"
    _source_frame(module).to_csv(source, index=False)

    outputs = module.generate_table1(source, tmp_path / "tables")
    assert [path.suffix for path in outputs] == [".csv", ".tex", ".md"]
    assert all(path.exists() for path in outputs)

    table = pd.read_csv(outputs[0])
    assert table["method_id"].tolist() == list(module.METHODS)
    for rate in module.RATES:
        token = module.rate_token(rate)
        winners = table.loc[table[f"is_best_{token}"], "method_id"].tolist()
        assert winners == [module.TABLE1_EXPECTED_WINNER]

    latex = outputs[1].read_text(encoding="utf-8")
    markdown = outputs[2].read_text(encoding="utf-8")
    assert latex.count(r"\textbf{") == 2 * len(module.RATES)
    assert r"\begin{table*}[htbp]" in latex
    assert r"\end{table*}" in latex
    assert markdown.count("**") == 2 * (2 * len(module.RATES))
    assert "mean per-map RMSE" in markdown


def test_generate_table2_outputs_and_validates_metric_specific_winners(tmp_path):
    module = _load_module()
    source = tmp_path / "task1.csv"
    _source_frame(module).to_csv(source, index=False)

    outputs = module.generate_table2(source, tmp_path / "tables")
    assert [path.suffix for path in outputs] == [".csv", ".tex", ".md"]
    assert all(path.exists() for path in outputs)

    table = pd.read_csv(outputs[0])
    assert len(table) == 2 * len(module.METHODS)
    assert table["metric_id"].tolist() == [
        *("mae" for _ in module.METHODS),
        *("p90_ae" for _ in module.METHODS),
    ]
    for metric in ("mae", "p90_ae"):
        panel = table[table["metric_id"] == metric]
        for rate in module.RATES:
            token = module.rate_token(rate)
            winners = panel.loc[panel[f"is_best_{token}"], "method_id"].tolist()
            assert winners == [module.TABLE2_EXPECTED_WINNERS[metric][rate]]

    latex = outputs[1].read_text(encoding="utf-8")
    markdown = outputs[2].read_text(encoding="utf-8")
    assert latex.count(r"\textbf{") == 2 * len(module.RATES)
    assert r"\begin{table*}[t]" in latex
    assert r"\resizebox{\textwidth}{!}{%" in latex
    assert r"\end{table*}" in latex
    assert markdown.count("**") == 2 * (2 * len(module.RATES)) + 2
    assert "Panel A — MAE" in markdown
    assert "Panel B — P90 absolute error" in markdown
    assert "mean per-map MAE and P90" in markdown


def test_generate_all_writes_six_outputs(tmp_path):
    module = _load_module()
    source = tmp_path / "task1.csv"
    _source_frame(module).to_csv(source, index=False)
    outputs = module.generate_all(source, tmp_path / "tables")
    assert len(outputs) == 6
    assert all(path.exists() for path in outputs)


def test_table_source_rejects_missing_method_rate_pair(tmp_path):
    module = _load_module()
    source = tmp_path / "task1.csv"
    _source_frame(module).iloc[:-1].to_csv(source, index=False)
    with pytest.raises(ValueError, match="source contract failed"):
        module.generate_all(source, tmp_path / "tables")


def test_table1_rejects_wrong_winner(tmp_path):
    module = _load_module()
    source = tmp_path / "task1.csv"
    frame = _source_frame(module)
    mask = (
        (frame["sparse_rate"] == module.RATES[0])
        & (frame["method"] == "wallpath_extra")
    )
    frame.loc[mask, "rmse_mean"] = 0.1
    frame.to_csv(source, index=False)
    with pytest.raises(ValueError, match="Unexpected Task1 RMSE winner"):
        module.generate_table1(source, tmp_path / "tables")


def test_table2_rejects_wrong_mae_winner(tmp_path):
    module = _load_module()
    source = tmp_path / "task1.csv"
    frame = _source_frame(module)
    rate = module.RATES[0]
    mask = (frame["sparse_rate"] == rate) & (frame["method"] == "wallpath_extra")
    frame.loc[mask, "mae_mean"] = 0.1
    frame.to_csv(source, index=False)
    with pytest.raises(ValueError, match="Unexpected Task1 mae winner"):
        module.generate_table2(source, tmp_path / "tables")


def test_table2_rejects_wrong_p90_winner(tmp_path):
    module = _load_module()
    source = tmp_path / "task1.csv"
    frame = _source_frame(module)
    rate = module.RATES[1]
    mask = (
        (frame["sparse_rate"] == rate)
        & (frame["method"] == "direct_extra_all_features")
    )
    frame.loc[mask, "p90_ae_mean"] = 0.1
    frame.to_csv(source, index=False)
    with pytest.raises(ValueError, match="Unexpected Task1 p90_ae winner"):
        module.generate_table2(source, tmp_path / "tables")


def test_tables_reject_duplicate_pair(tmp_path):
    module = _load_module()
    source = tmp_path / "task1.csv"
    frame = _source_frame(module)
    pd.concat([frame, frame.iloc[[0]]], ignore_index=True).to_csv(source, index=False)
    with pytest.raises(ValueError, match="Duplicate Task1 table row"):
        module.generate_all(source, tmp_path / "tables")


def test_generate_table3_outputs_and_preserves_wallpath_variant_names(tmp_path):
    module = _load_module()
    sources = _write_transfer_sources(module, tmp_path)

    outputs = module.generate_table3(*sources, tmp_path / "tables")
    assert [path.suffix for path in outputs] == [".csv", ".tex", ".md"]
    assert all(path.exists() for path in outputs)

    table = pd.read_csv(outputs[0])
    assert table["method_id"].tolist() == list(module.TRANSFER_METHODS)
    assert table["method"].tolist()[:3] == [
        "WallPath-PI",
        "WallPath-RF",
        "WallPath-Calibrated",
    ]
    for task in module.TRANSFER_TASKS:
        for metric in module.TRANSFER_METRICS:
            winners = table.loc[
                table[f"{task}_{metric}_is_best"], "method_id"
            ].tolist()
            assert winners == [module.TABLE3_EXPECTED_WINNER]

    latex = outputs[1].read_text(encoding="utf-8")
    markdown = outputs[2].read_text(encoding="utf-8")
    assert latex.count(r"\textbf{") == 6
    assert r"\resizebox{\textwidth}{!}{%" in latex
    assert "WallPath-PI" in latex
    assert "WallPath-RF" in latex
    assert "WallPath-Calibrated" in latex
    assert "Frozen transfer at 1% sparse anchors" in markdown


def test_generate_all_with_transfer_sources_writes_nine_outputs(tmp_path):
    module = _load_module()
    task1_source = tmp_path / "task1.csv"
    _source_frame(module).to_csv(task1_source, index=False)
    task2_summary, task3_summary, task2_all, task3_all = (
        _write_transfer_sources(module, tmp_path)
    )

    outputs = module.generate_all(
        task1_source,
        tmp_path / "tables",
        task2_summary=task2_summary,
        task3_summary=task3_summary,
        task2_all_results=task2_all,
        task3_all_results=task3_all,
    )
    assert len(outputs) == 9
    assert all(path.exists() for path in outputs)


def test_table3_rejects_wrong_winner(tmp_path):
    module = _load_module()
    task2_summary, task3_summary, task2_all, task3_all = (
        _write_transfer_sources(module, tmp_path)
    )
    frame = pd.read_csv(task3_summary)
    frame.loc[
        frame["method"] == "direct_rf_all_features", "rmse_mean"
    ] = 0.1
    frame.to_csv(task3_summary, index=False)

    with pytest.raises(ValueError, match="Unexpected task3 rmse winner"):
        module.generate_table3(
            task2_summary,
            task3_summary,
            task2_all,
            task3_all,
            tmp_path / "tables",
        )


def test_table3_rejects_noncanonical_sparse_rate(tmp_path):
    module = _load_module()
    task2_summary, task3_summary, task2_all, task3_all = (
        _write_transfer_sources(module, tmp_path)
    )
    frame = pd.read_csv(task2_all)
    frame["sparse_rate"] = 0.05
    frame.to_csv(task2_all, index=False)

    with pytest.raises(ValueError, match="must contain only sparse_rate=0.01"):
        module.generate_table3(
            task2_summary,
            task3_summary,
            task2_all,
            task3_all,
            tmp_path / "tables",
        )


def test_generated_latex_has_no_trailing_whitespace(tmp_path):
    module = _load_module()
    source = tmp_path / "task1.csv"
    _source_frame(module).to_csv(source, index=False)
    transfer_sources = _write_transfer_sources(module, tmp_path)

    outputs = module.generate_all(
        source,
        tmp_path / "tables",
        task2_summary=transfer_sources[0],
        task3_summary=transfer_sources[1],
        task2_all_results=transfer_sources[2],
        task3_all_results=transfer_sources[3],
    )

    latex_outputs = [path for path in outputs if path.suffix == ".tex"]
    assert latex_outputs
    for path in latex_outputs:
        for line_number, line in enumerate(
            path.read_text(encoding="utf-8").splitlines(), start=1
        ):
            assert line == line.rstrip(), (
                f"Trailing whitespace in {path.name} at line {line_number}"
            )
def _canonical_external_sources():
    root = Path(__file__).resolve().parents[1] / "results"
    return {
        "random": root / "external_3p5ghz_random_three_seed_summary.csv",
        "grouped_pooled": (
            root
            / "external_3p5ghz_grouped_summary"
            / "three_seed_pooled_mean_std.csv"
        ),
        "grouped_macro": (
            root
            / "external_3p5ghz_grouped_summary"
            / "three_seed_macro_mean_std.csv"
        ),
        "fewshot": (
            root
            / "external_3p5ghz_fewshot_summary"
            / "fewshot_pooled_ranking.csv"
        ),
    }


def test_external_table4_outputs_and_expected_winners(tmp_path):
    module = _load_module()
    sources = _canonical_external_sources()

    outputs = module.generate_table4(
        sources["random"],
        sources["grouped_pooled"],
        sources["grouped_macro"],
        tmp_path / "tables",
    )

    assert [path.suffix for path in outputs] == [".csv", ".tex", ".md"]
    assert all(path.exists() for path in outputs)

    table = pd.read_csv(outputs[0])
    assert table["method_id"].tolist() == list(module.EXTERNAL_METHODS)

    for condition, expected in module.TABLE4_EXPECTED_WINNERS.items():
        winners = table.loc[
            table[f"{condition}_is_best"],
            "method_id",
        ].tolist()
        assert winners == [expected]

    direct_rf = table.loc[
        table["method_id"] == "direct_rf"
    ].iloc[0]
    assert direct_rf["random_pooled_mean"] == pytest.approx(
        6.364357579617017
    )

    latex = outputs[1].read_text(encoding="utf-8")
    markdown = outputs[2].read_text(encoding="utf-8")

    assert r"\label{tab:external-grouped-rmse}" in latex
    assert latex.count(r"\textbf{") == 4
    assert "External measured 3.5 GHz grouped evaluation" in markdown


def test_external_table5_outputs_and_expected_winners(tmp_path):
    module = _load_module()
    sources = _canonical_external_sources()

    outputs = module.generate_table5(
        sources["fewshot"],
        tmp_path / "tables",
    )

    assert [path.suffix for path in outputs] == [".csv", ".tex", ".md"]
    assert all(path.exists() for path in outputs)

    table = pd.read_csv(outputs[0])
    assert table["method_id"].tolist() == list(module.FEWSHOT_METHODS)

    for rate, expected in module.TABLE5_EXPECTED_WINNERS.items():
        token = module.rate_token(rate)
        winners = table.loc[
            table[f"is_best_{token}"],
            "method_id",
        ].tolist()
        assert winners == [expected]

    bias_multi_wall = table.loc[
        table["method_id"] == "bias_calibrated_multi_wall"
    ].iloc[0]
    assert bias_multi_wall["rmse_mean_0p010"] == pytest.approx(
        9.035797504091565
    )

    latex = outputs[1].read_text(encoding="utf-8")
    markdown = outputs[2].read_text(encoding="utf-8")

    assert r"\label{tab:external-fewshot-rmse}" in latex
    assert latex.count(r"\textbf{") == 3
    assert "few-shot adaptation" in markdown


def test_external_table4_rejects_wrong_winner(tmp_path):
    module = _load_module()
    sources = _canonical_external_sources()

    altered_random = tmp_path / "random.csv"
    frame = pd.read_csv(sources["random"])
    frame.loc[
        frame["method"] == "wallpath_residual_extra",
        "rmse_mean",
    ] = 0.1
    frame.to_csv(altered_random, index=False)

    with pytest.raises(
        ValueError,
        match="Unexpected external RMSE winner",
    ):
        module.generate_table4(
            altered_random,
            sources["grouped_pooled"],
            sources["grouped_macro"],
            tmp_path / "tables",
        )


def test_external_table5_rejects_noncanonical_fraction(tmp_path):
    module = _load_module()
    sources = _canonical_external_sources()

    altered_fewshot = tmp_path / "fewshot.csv"
    frame = pd.read_csv(sources["fewshot"])
    frame.loc[
        frame["anchor_fraction"] == 0.10,
        "anchor_fraction",
    ] = 0.20
    frame.to_csv(altered_fewshot, index=False)

    with pytest.raises(
        ValueError,
        match="anchor-fraction contract failed",
    ):
        module.generate_table5(
            altered_fewshot,
            tmp_path / "tables",
        )


def test_generate_all_with_external_sources_writes_fifteen_outputs(
    tmp_path,
):
    module = _load_module()
    task1_source = tmp_path / "task1.csv"
    _source_frame(module).to_csv(task1_source, index=False)

    transfer_sources = _write_transfer_sources(module, tmp_path)
    external = _canonical_external_sources()

    outputs = module.generate_all(
        task1_source,
        tmp_path / "tables",
        task2_summary=transfer_sources[0],
        task3_summary=transfer_sources[1],
        task2_all_results=transfer_sources[2],
        task3_all_results=transfer_sources[3],
        external_random=external["random"],
        external_grouped_pooled=external["grouped_pooled"],
        external_grouped_macro=external["grouped_macro"],
        external_fewshot_pooled=external["fewshot"],
    )

    assert len(outputs) == 15
    assert all(path.exists() for path in outputs)


def test_external_generated_latex_has_no_trailing_whitespace(tmp_path):
    module = _load_module()
    sources = _canonical_external_sources()

    outputs = [
        *module.generate_table4(
            sources["random"],
            sources["grouped_pooled"],
            sources["grouped_macro"],
            tmp_path / "tables",
        ),
        *module.generate_table5(
            sources["fewshot"],
            tmp_path / "tables",
        ),
    ]

    for path in [item for item in outputs if item.suffix == ".tex"]:
        for line_number, line in enumerate(
            path.read_text(encoding="utf-8").splitlines(),
            start=1,
        ):
            assert line == line.rstrip(), (
                f"Trailing whitespace in {path.name} "
                f"at line {line_number}"
            )
