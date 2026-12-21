#!/usr/bin/env python
"""Main-text and supplementary tables of the paper (frozen transfer at 1% anchors).

Per-map results of the committed runs (anchor seeds 11, 22 and 33) are read with the
loading rules of ``summarize_logdistance_controls.py``. The cross-fitted bias controls,
the neural models and the robustness sweeps are read from ``paper_artifacts/table_sources``,
and the WallPath-PI versus Direct RF bootstrap intervals from
``results/transfer_statistics_final``. The supplementary control tables are read from
``results/phycom_logdistance_controls_summary``.
Writes LaTeX and CSV files to ``paper_artifacts/tables``.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

_REPO = Path(__file__).resolve().parents[2]
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))

from scripts.analysis.phycom_r3_common import BUILDINGS, REPO_ROOT, SEEDS  # noqa: E402
from scripts.analysis.summarize_logdistance_controls import (  # noqa: E402
    BOOT_SEED,
    CANONICAL,
    N_BOOT,
    SOURCES,
    load_method,
    paired_contrast,
)

OUT = REPO_ROOT / "paper_artifacts" / "tables"
BASE = REPO_ROOT / "paper_artifacts" / "table_sources"
SUMMARY = REPO_ROOT / "results" / "phycom_logdistance_controls_summary"
TRANSFER_STATS = REPO_ROOT / "results" / "transfer_statistics_final" / "building_cluster_bootstrap.csv"
TASKS = (1, 2, 3)
# Tables taken from ``table_sources``, copied with the listed edits (old, new).
REUSED = {
    "table1_task1_mean_per_map_rmse.tex": [],
    "table2_task1_complete_metrics.tex": [],
    "table4_factorial_ablation.tex": [],
    "table7_measured_compact.tex": [],
    "table4_external_3p5ghz_grouped_rmse.tex": [],
    "table5_external_3p5ghz_fewshot_rmse.tex": [("\\begin{table*}[t]", "\\begin{table*}[htbp]")],
    "tableS_factorial_contrasts.tex": [],
}
# Captions of the copied tables.
CAPTIONS = {
    "table1_task1_mean_per_map_rmse.tex":
        r"Task~1 mean per-map RMSE (dB) on B21--B25 by anchor rate $\rho$, under full-grid and non-anchor scoring, "
        r"as mean $\pm$ SD over the three anchor seeds. Bold marks the lowest value among these methods at each "
        r"rate in each panel.",
    "table2_task1_complete_metrics.tex":
        r"Task~1 mean per-map MAE and P90 absolute error (dB) on B21--B25 by anchor rate $\rho$, under full-grid "
        r"and non-anchor scoring, as mean $\pm$ SD over the three anchor seeds. Bold marks the lowest value among "
        r"these methods at each rate in each panel.",
    "table4_factorial_ablation.tex":
        r"$2\times2$ ablation of the prediction base and the residual context at 1\% anchors: mean per-map "
        r"full-grid RMSE (dB), as mean $\pm$ SD over the three anchor seeds. MW is the multi-wall prior and RIDW "
        r"the residual IDW added to it. Features is the number of input features. Bold marks the lowest value in "
        r"each task.",
    "table7_measured_compact.tex":
        r"Pooled point-level RMSE (dB) on the measured 3.5~GHz data, averaged over three seeds. All models are "
        r"fitted on the measured data. In the few-shot columns, which withhold a scenario, the learned estimators "
        r"are refitted with the target anchors, the multi-wall and log-distance models add a bias fitted on them, "
        r"and only non-anchor observations are scored. Bold marks the lowest value in each column.",
    "table4_external_3p5ghz_grouped_rmse.tex":
        r"Point-level RMSE (dB) on the measured 3.5~GHz data, as mean $\pm$ SD over three seeds. Pooled values "
        r"weight observations equally, and the macro value weights the three withheld scenarios equally. Bold "
        r"marks the lowest value in each column.",
    "table5_external_3p5ghz_fewshot_rmse.tex":
        r"Leave-scenario-out few-shot pooled RMSE (dB) on the non-anchor observations of the measured 3.5~GHz "
        r"data, as mean $\pm$ SD over three anchor selections. Bold marks the lowest value in each column.",
    "tableS_factorial_contrasts.tex":
        r"Signed contrasts of the $2\times2$ ablation (Table~8 of the main text) at 1\% anchors: differences of "
        r"per-map RMSE (dB), averaged over matched maps and the three anchor seeds. Cells A and B use the "
        r"multi-wall base with and without the residual context, and C and D the multi-wall plus residual-IDW "
        r"base with and without it. Intervals are 95\% building-cluster bootstrap intervals with 20\,000 "
        r"resamples. Positive buildings and seeds count those with a higher RMSE for the first configuration.",
}

TEMPLATES = {**SOURCES, **{m: CANONICAL for m in (
    "multi_wall", "multi_wall_residual_idw", "wallpath_rf", "wallpath_calibrated")}}
LABEL = {
    "log_distance": "Log-distance prior",
    "multi_wall": "Multi-wall prior",
    "multi_wall_residual_idw": "Multi-wall residual IDW",
    "direct_rf_all_features": "Direct RF",
    "direct_extra_all_features": "Direct ExtraTrees",
    "direct_rf_all_features_bias_crossfit": "Direct RF + cross-fitted bias",
    "direct_extra_all_features_bias_crossfit": "Direct ExtraTrees + cross-fitted bias",
    "wallpath_extra": "WallPath-PI",
    "wallpath_rf": "WallPath-RF",
    "wallpath_calibrated": "WallPath-Calibrated",
    "logdistance_direct_extra": "Log-distance direct ExtraTrees",
    "logdistance_residual_extra": "Log-distance residual ExtraTrees",
    "logdistance_residual_extra_no_wall": "Log-distance residual ExtraTrees, no wall inputs",
}
GROUPS = (
    ("Analytic and interpolation baselines", ("log_distance", "multi_wall", "multi_wall_residual_idw")),
    ("Direct ensembles", ("direct_rf_all_features", "direct_extra_all_features")),
    ("Direct ensembles with cross-fitted anchor bias",
     ("direct_rf_all_features_bias_crossfit", "direct_extra_all_features_bias_crossfit")),
    ("Residual ensembles, multi-wall prior", ("wallpath_extra", "wallpath_rf", "wallpath_calibrated")),
    ("ExtraTrees on the log-distance inputs",
     ("logdistance_direct_extra", "logdistance_residual_extra", "logdistance_residual_extra_no_wall")),
)
BIAS_METHODS = ("direct_rf_all_features_bias_crossfit", "direct_extra_all_features_bias_crossfit")
LOADED = tuple(m for _, ms in GROUPS for m in ms if m not in BIAS_METHODS)
# (row label, inputs, direct method, residual method); U-Net values come from the neural table.
PAIRS = (
    ("ExtraTrees, multi-wall prior", "27", "direct_extra_all_features", "wallpath_extra"),
    ("ExtraTrees, log-distance prior", "25", "logdistance_direct_extra", "logdistance_residual_extra"),
    ("Random forest, multi-wall prior", "27", "direct_rf_all_features", "wallpath_rf"),
    ("U-Net, multi-wall prior", "maps", "Direct U-Net", "Residual U-Net"),
)
DECOMP = ("direct_extra_all_features", "wallpath_extra", "logdistance_direct_extra",
          "logdistance_residual_extra", "direct_rf_all_features", "wallpath_rf")
CONTRAST_LABEL = {
    "C1_residual_vs_direct_target": "C1 Residual vs direct target",
    "C2_logdistance_table_vs_full_table_direct": "C2 Log-distance vs full inputs, direct",
    "C3_with_vs_without_explicit_wall_inputs": "C3 With vs without wall inputs",
    "C4_no_wall_vs_wallpath_pi": "C4 No-wall residual vs WallPath-PI",
    "C5_no_wall_vs_direct_extratrees": "C5 No-wall residual vs Direct ExtraTrees",
    "C6_no_wall_vs_direct_rf": "C6 No-wall residual vs Direct RF",
}
# Full method names (those of the methods table) for the group rows that span a whole table.
CONTRAST_FULL = {
    "C1_residual_vs_direct_target": "C1 Log-distance residual ExtraTrees vs log-distance direct ExtraTrees",
    "C2_logdistance_table_vs_full_table_direct": "C2 Log-distance direct ExtraTrees vs Direct ExtraTrees",
    "C3_with_vs_without_explicit_wall_inputs": "C3 Log-distance residual ExtraTrees with vs without wall inputs",
    "C4_no_wall_vs_wallpath_pi": "C4 Log-distance residual ExtraTrees without wall inputs vs WallPath-PI",
    "C5_no_wall_vs_direct_extratrees":
        "C5 Log-distance residual ExtraTrees without wall inputs vs Direct ExtraTrees",
    "C6_no_wall_vs_direct_rf": "C6 Log-distance residual ExtraTrees without wall inputs vs Direct RF",
}
BUILDING_CONTRASTS = (
    ("wallpath_extra", "direct_extra_all_features", "WallPath-PI vs Direct ExtraTrees"),
    ("logdistance_residual_extra", "logdistance_direct_extra", "Log-distance residual vs direct"),
    ("wallpath_extra", "direct_rf_all_features", "WallPath-PI vs Direct RF"),
)
# (name in the neural table, printed label)
NEURAL = (
    ("WallPath-PI (canonical)", "WallPath-PI"),
    ("Direct U-Net", "Direct U-Net"),
    ("Direct U-Net + anchor bias", "Direct U-Net + anchor bias"),
    ("Residual U-Net", "Residual U-Net"),
    ("RadioUNet-S indoor adapter", "RadioUNet-S"),
)
SCORINGS = (("rmse", "Full-grid RMSE"), ("non_anchor_rmse", "Non-anchor RMSE"))


def panel(columns: int, title: str) -> str:
    return rf"\multicolumn{{{columns}}}{{@{{}}l}}{{\emph{{{title}}}}} \\"


def two_line(top: str, bottom: str) -> str:
    return rf"\shortstack{{{top}\\{bottom}}}"


def num(x: float, digits: int = 3) -> str:
    s = f"{abs(x):.{digits}f}"
    return ("$-$" + s) if x < 0 and float(s) != 0 else s


def pm(mean: float, sd: float) -> str:
    return f"{num(mean)} $\\pm$ {sd:.3f}"


def load_all():
    data = {t: {m: {s: load_method(m, t, s, TEMPLATES[m], []) for s in SEEDS} for m in LOADED} for t in TASKS}
    for t in TASKS:
        ref = data[t]["wallpath_extra"]
        for m in LOADED:
            for s in SEEDS:
                df = data[t][m][s]
                if not df.index.equals(ref[s].index):
                    raise SystemExit(f"Task {t} seed {s}: {m} scored on different maps")
                for col in ("anchor_count", "valid_count"):
                    if not np.array_equal(df[col].to_numpy(), ref[s][col].to_numpy()):
                        raise SystemExit(f"Task {t} seed {s}: {m} differs in {col}")
    return data


def seed_stats(data, task, method, metric):
    v = np.array([data[task][method][s][metric].mean() for s in SEEDS], dtype=float)
    return float(v.mean()), float(v.std(ddof=1))


def main_transfer_table(data, rows):
    bias = pd.read_csv(BASE / "table3_frozen_transfer_main_metrics.csv").set_index("method_id")
    values = {}
    for m in LOADED:
        for t in TASKS:
            for metric in ("rmse", "non_anchor_rmse"):
                values[(m, t, metric)] = seed_stats(data, t, m, metric)
    for m in BIAS_METHODS:
        for t in (2, 3):
            for metric in ("rmse", "non_anchor_rmse"):
                values[(m, t, metric)] = (float(bias.loc[m, f"task{t}_{metric}_mean"]),
                                          float(bias.loc[m, f"task{t}_{metric}_std"]))
    best = {(t, metric): min(v[0] for (m, tt, mm), v in values.items() if tt == t and mm == metric)
            for t in TASKS for metric in ("rmse", "non_anchor_rmse")}
    lines = [
        r"\begin{table*}[htbp]", r"\centering",
        r"\caption{Mean per-map RMSE (dB) at 1\% anchors on the held-out buildings B21--B25, as mean $\pm$ SD over "
        r"the three anchor seeds. On Task~2 (unseen frequencies) and Task~3 (unseen frequencies and antennas) the "
        r"Task~1 estimators are applied frozen. Non-anchor scoring excludes the anchor pixels, and the cross-fitted "
        r"bias correction applies only to transfer. Bold marks the lowest value in each column of each panel; "
        r"neural models are compared in Table~\ref{tab:neural-reconstruction}.}",
        r"\label{tab:transfer-main}", r"\footnotesize", r"\setlength{\tabcolsep}{6pt}",
        r"\begin{tabular}{@{}lccc@{}}", r"\toprule",
        r"Method & Task 1 & Task 2 & Task 3 \\",
    ]
    for metric, title in SCORINGS:
        lines += [r"\midrule", panel(4, title)]
        for g, (_, methods) in enumerate(GROUPS):
            if g:
                lines.append(r"\addlinespace[3pt]")
            for m in methods:
                cells = []
                for t in TASKS:
                    if (m, t, metric) not in values:
                        cells.append("--")
                        continue
                    mean, sd = values[(m, t, metric)]
                    cell = pm(mean, sd)
                    cells.append(rf"\textbf{{{cell}}}" if np.isclose(mean, best[(t, metric)]) else cell)
                    rows.append({"table": "transfer_main", "method": m, "task": t, "metric": metric,
                                 "mean": mean, "sd": sd})
                lines.append(f"{LABEL[m]} & " + " & ".join(cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table*}"]
    return "\n".join(lines) + "\n"


def neural_table(rows):
    neural = pd.read_csv(BASE / "table5_neural_reconstruction.csv").set_index("method")
    lines = [
        r"\begin{table*}[htbp]", r"\centering",
        r"\caption{Mean per-map RMSE (dB) of the neural models and WallPath-PI at 1\% anchors, under full-grid and "
        r"non-anchor scoring, as mean $\pm$ SD over the three anchor seeds. The neural results come from a "
        r"separate implementation and are not strictly paired with those of WallPath-PI. Bold marks the lowest "
        r"value in each column of each panel.}",
        r"\label{tab:neural-reconstruction}", r"\small", r"\setlength{\tabcolsep}{8pt}",
        r"\begin{tabular}{@{}lccc@{}}", r"\toprule",
        r"Method & Task 1 & Task 2 & Task 3 \\",
    ]
    for metric, title in SCORINGS:
        lines += [r"\midrule", panel(4, title)]
        best = {t: min(float(neural.loc[k, f"task{t}_{metric}_mean"]) for k, _ in NEURAL) for t in TASKS}
        for key, label in NEURAL:
            cells = []
            for t in TASKS:
                mean = float(neural.loc[key, f"task{t}_{metric}_mean"])
                cell = pm(mean, float(neural.loc[key, f"task{t}_{metric}_sd"]))
                cells.append(rf"\textbf{{{cell}}}" if np.isclose(mean, best[t]) else cell)
                rows.append({"table": "neural", "method": label, "task": t, "metric": metric, "mean": mean})
            lines.append(f"{label} & " + " & ".join(cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table*}"]
    return "\n".join(lines) + "\n"


def residual_effect_table(data, rows):
    neural = pd.read_csv(BASE / "table5_neural_reconstruction.csv").set_index("method")
    lines = [
        r"\begin{table*}[htbp]", r"\centering",
        r"\caption{Effect of the prediction target with identical inputs: mean per-map RMSE (dB) at 1\% anchors, "
        r"averaged over the three anchor seeds, of learners that predict the path loss (Direct) or the residual of "
        r"the refitted prior (Residual). Change is (residual $-$ direct)/direct, so negative values favor the "
        r"residual target. Inputs is the number of input features, which the U-Nets take as maps. U-Net values come "
        r"from a separate implementation (Table~\ref{tab:neural-reconstruction}).}",
        r"\label{tab:residual-effect}", r"\footnotesize", r"\setlength{\tabcolsep}{2.8pt}",
        r"\begin{tabular}{@{}>{\raggedright\arraybackslash}p{2.4cm}cccccccccc@{}}", r"\toprule",
        r"& & \multicolumn{3}{c}{Task 1} & \multicolumn{3}{c}{Task 2} & \multicolumn{3}{c}{Task 3} \\",
        r"& & \multicolumn{3}{c}{(no frequency/antenna shift)} & \multicolumn{3}{c}{(frequencies)} "
        r"& \multicolumn{3}{c}{(frequencies, antennas)} \\",
        r"\cmidrule(lr){3-5}\cmidrule(lr){6-8}\cmidrule(l){9-11}",
        r"Learner and prior & Inputs & Direct & Residual & Change & Direct & Residual & Change & Direct & Residual & Change \\",
        r"\midrule",
    ]
    for i, (label, inputs, direct, resid) in enumerate(PAIRS):
        cells = []
        for t in TASKS:
            if direct in neural.index:
                d, r = float(neural.loc[direct, f"task{t}_rmse_mean"]), float(neural.loc[resid, f"task{t}_rmse_mean"])
            else:
                d, r = seed_stats(data, t, direct, "rmse")[0], seed_stats(data, t, resid, "rmse")[0]
            change = 100.0 * (r - d) / d
            cells += [f"{d:.3f}", f"{r:.3f}", num(change, 1) + r"\%"]
            rows.append({"table": "residual_effect", "method": label, "task": t, "metric": "direct_rmse", "mean": d})
            rows.append({"table": "residual_effect", "method": label, "task": t, "metric": "residual_rmse", "mean": r})
            rows.append({"table": "residual_effect", "method": label, "task": t, "metric": "change_percent", "mean": change})
        if i:
            lines.append(r"\addlinespace[3pt]")
        learner, prior = label.removesuffix(" prior").split(", ")
        lines.append(rf"{learner},\newline {prior} & {inputs} & " + " & ".join(cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table*}"]
    return "\n".join(lines) + "\n"


def decomposition_table(data, rows):
    lines = [
        r"\begin{table*}[htbp]", r"\centering",
        r"\caption{Map-level offset and within-map error under frozen transfer at 1\% anchors, averaged over maps "
        r"and the three anchor seeds. Offset is the squared mean error of a map and Within-map its error variance, "
        r"which add up to its mean squared error. Mean error is prediction minus truth, so negative values mean "
        r"underprediction. Share is the offset as a percentage of the mean squared error.}",
        r"\label{tab:offset-decomposition}", r"\small", r"\setlength{\tabcolsep}{4pt}",
        r"\begin{tabular}{@{}lcccc@{}}", r"\toprule",
        r"Method & Mean error (dB) & Offset (dB$^2$) & Within-map (dB$^2$) & Share (\%) \\",
    ]
    pairs = (DECOMP[0:2], DECOMP[2:4], DECOMP[4:6])
    for t, title in ((2, "Task 2 (frequencies)"), (3, "Task 3 (frequencies, antennas)")):
        lines += [r"\midrule", panel(5, title)]
        for g, methods in enumerate(pairs):
            if g:
                lines.append(r"\addlinespace[3pt]")
            for m in methods:
                df = pd.concat([data[t][m][s] for s in SEEDS])
                n = df["count"].astype(float)
                # Population variance, so that offset plus within-map variance equals the MSE exactly.
                off, var = float((df["bias_db"] ** 2).mean()), float((df["std_error_db"] ** 2 * (n - 1) / n).mean())
                mse = float((df["rmse"] ** 2).mean())
                me, share = float(df["bias_db"].mean()), 100.0 * off / mse
                cells = [num(me, 2), f"{off:.2f}", f"{var:.2f}", f"{share:.1f}"]
                for k, v in (("mean_error", me), ("offset_sq", off), ("within_var", var), ("mse", mse), ("share", share)):
                    rows.append({"table": "offset_decomposition", "method": m, "task": t, "metric": k, "mean": v})
                lines.append(f"{LABEL[m]} & " + " & ".join(cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table*}"]
    return "\n".join(lines) + "\n"


def contrast_table(rows):
    pc = pd.read_csv(SUMMARY / "paired_contrasts.csv")
    lines = [
        r"\begin{table*}[t]", r"\centering",
        r"\caption{Paired contrasts of the retrospective controls (Section~\ref{sec:retrospective-controls}) "
        r"at 1\% anchors. Diff. is the comparator's minus the candidate's per-map RMSE (dB), so positive values "
        r"favor the candidate, named first, and Rel. is this difference relative to the comparator's mean RMSE. "
        r"Seeds, Buildings, and Maps give the anchor seeds, held-out buildings, and share of maps with a positive "
        r"difference. The 95\% interval and the omit-one range are those of Section~\ref{sec:metrics}. The last "
        r"column gives the difference under non-anchor scoring.}",
        r"\label{tab:contrasts}", r"\footnotesize", r"\setlength{\tabcolsep}{5pt}",
        r"\begin{tabular}{@{}ccccccccc@{}}", r"\toprule",
        "Task & " + two_line("Diff.", "(dB)") + " & " + two_line("Rel.", r"(\%)") + " & Seeds & Buildings & "
        + two_line("Maps", r"(\%)") + r" & 95\% interval & Omit-one range & "
        + two_line("Non-anchor", "diff. (dB)") + r" \\",
    ]
    for i, (cid, label) in enumerate(CONTRAST_FULL.items()):
        lines += [r"\midrule" if i == 0 else r"\addlinespace[3pt]", panel(9, label)]
        for t in TASKS:
            r = pc.loc[(pc.contrast == cid) & (pc.task == t) & (pc.metric == "rmse")].iloc[0]
            na = pc.loc[(pc.contrast == cid) & (pc.task == t) & (pc.metric == "non_anchor_rmse")].iloc[0]
            lines.append(
                f"{t} & {num(r.mean_difference_db)} & {num(r.relative_change_percent, 1)} & "
                f"{int(r.positive_seeds)}/3 & {int(r.positive_buildings)}/5 & {r.map_win_percent:.1f} & "
                f"[{num(r.ci95_lower_db)}, {num(r.ci95_upper_db)}] & [{num(r.omit_one_min_db)}, {num(r.omit_one_max_db)}] & "
                f"{num(na.mean_difference_db)} \\\\")
            rows.append({"table": "contrasts", "method": cid, "task": t, "metric": "rmse_diff", "mean": r.mean_difference_db})
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table*}"]
    return "\n".join(lines) + "\n"


def building_table(data, rows):
    rng = np.random.default_rng(BOOT_SEED)
    idx = {t: rng.integers(0, len(BUILDINGS), size=(N_BOOT, len(BUILDINGS))) for t in TASKS}
    pc = pd.read_csv(SUMMARY / "paired_contrasts.csv")
    c1 = paired_contrast(data[2], "logdistance_residual_extra", "logdistance_direct_extra", "rmse", idx[2])[0]
    ref = pc.loc[(pc.contrast == "C1_residual_vs_direct_target") & (pc.task == 2) & (pc.metric == "rmse")].iloc[0]
    if not np.isclose(c1["ci95_lower_db"], ref.ci95_lower_db, atol=1e-12, rtol=0):
        raise SystemExit("Bootstrap sequence does not reproduce the committed summary")
    stats_rf = pd.read_csv(TRANSFER_STATS)
    stats_rf = stats_rf.loc[(stats_rf.baseline_method == "direct_rf_all_features") & (stats_rf.scope == "overall")
                            & (stats_rf.metric == "rmse")]
    cols, stats = [], []
    for cand, comp, label in BUILDING_CONTRASTS:
        for t in (2, 3):
            row, brows = paired_contrast(data[t], cand, comp, "rmse", idx[t])
            if comp == "direct_rf_all_features":
                published = stats_rf.loc[stats_rf.task == f"task{t}"].iloc[0]
                if not np.isclose(row["mean_difference_db"], published.cluster_mean_paired_difference, atol=1e-9):
                    raise SystemExit("WallPath-PI vs Direct RF mean differs from the published value")
                row["ci95_lower_db"], row["ci95_upper_db"] = published.difference_ci_low, published.difference_ci_high
            cols.append((label, t))
            stats.append((row, {b["building"]: b["mean_difference_db"] for b in brows}))
            for k in ("mean_difference_db", "ci95_lower_db", "ci95_upper_db", "omit_one_min_db", "omit_one_max_db",
                      "map_win_percent", "positive_buildings"):
                rows.append({"table": "buildings", "method": f"{cand}|{comp}", "task": t, "metric": k, "mean": row[k]})
    lines = [
        r"\begin{table*}[!htbp]", r"\centering",
        r"\caption{Building-level paired RMSE differences (dB) under frozen transfer at 1\% anchors, averaged over "
        r"the maps of a building and the three anchor seeds. Each entry is the comparator's minus the candidate's "
        r"RMSE, so positive values favor the first-named method. The omit-one range, the 95\% interval, and Maps "
        r"are defined as in Table~\ref{tab:contrasts}.}",
        r"\label{tab:building-level}", r"\setlength{\tabcolsep}{4pt}", r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{lcccccc}", r"\toprule",
        "& " + " & ".join(rf"\multicolumn{{2}}{{c}}{{{label}}}" for _, _, label in BUILDING_CONTRASTS) + r" \\",
        r"\cmidrule(lr){2-3}\cmidrule(lr){4-5}\cmidrule(lr){6-7}",
        "Building & " + " & ".join(f"Task {t}" for _, t in cols) + r" \\", r"\midrule",
    ]
    for b in BUILDINGS:
        lines.append(f"{b} & " + " & ".join(num(s[1][b]) for s in stats) + r" \\")
    lines += [r"\midrule",
              "All maps & " + " & ".join(num(s[0]["mean_difference_db"]) for s in stats) + r" \\",
              "Omit-one range & " + " & ".join(
                  f"[{num(s[0]['omit_one_min_db'])}, {num(s[0]['omit_one_max_db'])}]" for s in stats) + r" \\",
              r"95\% interval & " + " & ".join(
                  f"[{num(s[0]['ci95_lower_db'])}, {num(s[0]['ci95_upper_db'])}]" for s in stats) + r" \\",
              r"Maps (\%) & " + " & ".join(f"{s[0]['map_win_percent']:.1f}" for s in stats) + r" \\",
              r"\bottomrule", r"\end{tabular}", r"}", r"\end{table*}"]
    return "\n".join(lines) + "\n"


def anchor_counts(task: int, rate: float) -> tuple[int, int, int]:
    """Minimum, median, and maximum target-anchor count per map for WallPath-PI."""
    if np.isclose(rate, 0.01):
        folders = [f"transfer_task1_to_task{task}_final_seed{s}_r001" for s in SEEDS]
    elif task == 2:
        folders = [f"phycom_rate_sweep_task2_seed{s}_src001_tgt0005_005" for s in SEEDS]
    else:
        folders = [f"phycom_rate_sweep_task3_seed{s}_src001_tgt0005" for s in SEEDS] + [
            "phycom_rate_sweep_task3_seed11_src001_tgt005"]
    frames = []
    for folder in folders:
        df = pd.read_csv(REPO_ROOT / "results" / folder / "per_sample_metrics.csv")
        frames.append(df.loc[(df["method"] == "wallpath_extra") & np.isclose(df["sparse_rate"], rate)])
    df = pd.concat(frames)
    if df.empty:
        raise SystemExit(f"No anchor counts for task {task}, rate {rate}")
    per_map = df.groupby("sample_id")["anchor_count"].agg(["min", "max"])
    if not (per_map["min"] == per_map["max"]).all():
        raise SystemExit(f"Anchor count of a map differs between seeds (task {task}, rate {rate})")
    counts = per_map["min"]
    return int(counts.min()), int(np.median(counts)), int(counts.max())


def robustness_table(rows):
    rate = pd.read_csv(BASE / "tableS_anchor_rate.csv")
    noise = pd.read_csv(BASE / "tableS_anchor_noise.csv")
    lines = [
        r"\begin{table}[htbp]", r"\centering",
        r"\caption{Sensitivity of the frozen WallPath-PI model, trained at 1\% anchors, to the target-anchor rate "
        r"and to zero-mean Gaussian noise on the anchor values. RMSE in dB as mean $\pm$ SD over the $n$ anchor "
        r"seeds run. $\Delta$ is the change in full-grid RMSE from the 1\%, noise-free reference with the same "
        r"seeds. Anchors is the median (minimum--maximum) number of target anchors per map.}",
        r"\label{tab:robustness}", r"\small", r"\setlength{\tabcolsep}{4pt}",
        r"\begin{tabular}{lcccccc}", r"\toprule",
        r"Task & Condition & $n$ & Anchors & Full grid & Non-anchor & $\Delta$ (dB) \\",
    ]

    def cell(mean, sd):
        return f"{mean:.3f}" if pd.isna(sd) else pm(mean, sd)

    def delta(x):
        return "ref." if x == 0 else ("+" if x > 0 else "") + num(x)

    lines += [r"\midrule", r"\multicolumn{7}{l}{\emph{Target-anchor rate, no added noise}} \\"]
    for _, r in rate.iterrows():
        lo, med, hi = anchor_counts(int(r.task), float(r.condition))
        cond = f"{100 * r.condition:g}\\%"
        lines.append(f"{int(r.task)} & {cond} & {int(r.n_seeds)} & {med} ({lo}--{hi}) & "
                     f"{cell(r.rmse_mean, r.rmse_seed_sd)} & {cell(r.non_anchor_rmse_mean, r.non_anchor_rmse_seed_sd)} & "
                     f"{delta(r.rmse_delta_db)} \\\\")
        rows.append({"table": "robustness", "method": "rate", "task": int(r.task), "metric": f"rmse_{r.condition}",
                     "mean": r.rmse_mean})
    lines += [r"\midrule", r"\multicolumn{7}{l}{\emph{Anchor noise standard deviation, 1\% anchors}} \\"]
    for _, r in noise.iterrows():
        lo, med, hi = anchor_counts(int(r.task), 0.01)
        lines.append(f"{int(r.task)} & {int(r.condition)}~dB & {int(r.n_seeds)} & {med} ({lo}--{hi}) & "
                     f"{cell(r.rmse_mean, r.rmse_seed_sd)} & {cell(r.non_anchor_rmse_mean, r.non_anchor_rmse_seed_sd)} & "
                     f"{delta(r.rmse_delta_db)} \\\\")
        rows.append({"table": "robustness", "method": "noise", "task": int(r.task), "metric": f"rmse_{r.condition}",
                     "mean": r.rmse_mean})
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    return "\n".join(lines) + "\n"


def control_metrics_table(data, rows):
    """Supplementary table: MAE, P90 error and mean signed error of the control-analysis methods."""
    ms = pd.read_csv(SUMMARY / "method_summary.csv")
    methods = ("log_distance", "direct_rf_all_features", "direct_extra_all_features", "wallpath_extra",
               "logdistance_direct_extra", "logdistance_residual_extra", "logdistance_residual_extra_no_wall")
    panels = (("mae", "Full-grid MAE"), ("non_anchor_mae", "Non-anchor MAE"),
              ("p90_ae", "Full-grid P90 absolute error"), ("non_anchor_p90_ae", "Non-anchor P90 absolute error"),
              ("bias_db", "Mean error"))
    lines = [
        r"\begin{table*}[tbp]", r"\centering",
        r"\caption{MAE, P90 absolute error, and mean signed error (dB) of the methods in the control analysis at "
        r"1\% anchors, as mean $\pm$ SD over the three anchor seeds. The mean error is prediction minus truth, so "
        r"negative values mean underprediction. Table~3 of the main text gives the RMSE.}",
        r"\label{tab:supp-control-metrics}", r"\footnotesize", r"\setlength{\tabcolsep}{6pt}",
        r"\begin{tabular}{@{}lccc@{}}", r"\toprule",
        r"Method & Task 1 & Task 2 & Task 3 \\",
    ]
    summary = {}
    for t in TASKS:
        for m in methods:
            r = ms.loc[(ms.task == t) & (ms.method == m)].iloc[0]
            if int(r.seeds) != 3:
                raise SystemExit(f"{m} task {t}: expected three seeds")
            check = seed_stats(data, t, m, "rmse")[0]
            if not np.isclose(check, r.rmse_mean, atol=1e-9, rtol=0):
                raise SystemExit(f"{m} task {t}: method summary differs from the per-map results")
            summary[(t, m)] = r
    for k, title in panels:
        lines += [r"\midrule", panel(4, title)]
        for m in methods:
            cells = [pm(summary[(t, m)][f"{k}_mean"], summary[(t, m)][f"{k}_seed_sd"]) for t in TASKS]
            lines.append(f"{LABEL[m]} & " + " & ".join(cells) + r" \\")
            for t in TASKS:
                rows.append({"table": "S_control_metrics", "method": m, "task": t, "metric": k,
                             "mean": summary[(t, m)][f"{k}_mean"], "sd": summary[(t, m)][f"{k}_seed_sd"]})
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table*}"]
    return "\n".join(lines) + "\n"


def control_contrasts_table(rows):
    """Supplementary table: MAE and P90 versions of contrasts C1-C6 (full-grid scoring)."""
    pc = pd.read_csv(SUMMARY / "paired_contrasts.csv")
    lines = [
        r"\begin{table*}[tbp]", r"\centering",
        r"\caption{Contrasts C1--C6 for MAE and P90 absolute error (full-grid scoring) at 1\% anchors, with the "
        r"conventions of Table~9 of the main text.}",
        r"\label{tab:supp-control-contrasts}", r"\fontsize{9}{11}\selectfont", r"\setlength{\tabcolsep}{3.5pt}",
        r"\begin{tabular}{@{}ccccccccccc@{}}", r"\toprule",
        r"& \multicolumn{5}{c}{MAE} & \multicolumn{5}{c}{P90 absolute error} \\",
        r"\cmidrule(lr){2-6}\cmidrule(l){7-11}",
        "Task & " + " & ".join([two_line("Diff.", "(dB)"), two_line("Rel.", r"(\%)"), "Seeds", "Buildings",
                                r"95\% interval"] * 2) + r" \\",
    ]
    max_na_shift = 0.0
    for i, (cid, label) in enumerate(CONTRAST_FULL.items()):
        lines += [r"\midrule" if i == 0 else r"\addlinespace[3pt]", panel(11, label)]
        for t in TASKS:
            cells = []
            for metric in ("mae", "p90_ae"):
                r = pc.loc[(pc.contrast == cid) & (pc.task == t) & (pc.metric == metric)].iloc[0]
                na = pc.loc[(pc.contrast == cid) & (pc.task == t) & (pc.metric == f"non_anchor_{metric}")].iloc[0]
                max_na_shift = max(max_na_shift, abs(na.mean_difference_db - r.mean_difference_db))
                cells += [num(r.mean_difference_db), num(r.relative_change_percent, 1),
                          f"{int(r.positive_seeds)}/3", f"{int(r.positive_buildings)}/5",
                          f"[{num(r.ci95_lower_db)}, {num(r.ci95_upper_db)}]"]
                rows.append({"table": "S_control_contrasts", "method": cid, "task": t, "metric": f"{metric}_diff",
                             "mean": r.mean_difference_db})
            lines.append(f"{t} & " + " & ".join(cells) + r" \\")
    rows.append({"table": "S_control_contrasts", "method": "all", "task": 0,
                 "metric": "max_abs_non_anchor_shift_mae_p90", "mean": max_na_shift})
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table*}"]
    return "\n".join(lines) + "\n"


def control_buildings_table(rows):
    """Supplementary table: per-building and per-seed RMSE differences of contrasts C1-C6."""
    pc = pd.read_csv(SUMMARY / "paired_contrasts.csv")
    bd = pd.read_csv(SUMMARY / "building_differences.csv")
    lines = [
        r"\begin{table*}[tbp]", r"\centering",
        r"\caption{RMSE differences (dB) of contrasts C1--C6 at 1\% anchors by building, averaged over its maps and "
        r"the three anchor seeds, and by anchor seed, averaged over all maps. Positive values favor the candidate "
        r"(Table~9 of the main text).}",
        r"\label{tab:supp-control-buildings}", r"\setlength{\tabcolsep}{3.5pt}", r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{ll" + "c" * (len(BUILDINGS) + len(SEEDS)) + "}", r"\toprule",
        r"& & \multicolumn{" + str(len(BUILDINGS)) + r"}{c}{Building} & \multicolumn{" + str(len(SEEDS))
        + r"}{c}{Anchor seed} \\",
        rf"\cmidrule(lr){{3-{2 + len(BUILDINGS)}}}\cmidrule(lr){{{3 + len(BUILDINGS)}-{2 + len(BUILDINGS) + len(SEEDS)}}}",
        "Contrast & Task & " + " & ".join(BUILDINGS) + " & " + " & ".join(str(s) for s in SEEDS) + r" \\",
    ]
    for cid, label in CONTRAST_LABEL.items():
        lines.append(r"\midrule")
        for t in TASKS:
            r = pc.loc[(pc.contrast == cid) & (pc.task == t) & (pc.metric == "rmse")].iloc[0]
            b = bd.loc[(bd.contrast == cid) & (bd.task == t) & (bd.metric == "rmse")].set_index("building")
            if sorted(b.index) != sorted(BUILDINGS):
                raise SystemExit(f"{cid} task {t}: unexpected buildings")
            if int((b["mean_difference_db"] > 0).sum()) != int(r.positive_buildings):
                raise SystemExit(f"{cid} task {t}: building signs differ from the contrast summary")
            cells = [num(b.loc[x, "mean_difference_db"]) for x in BUILDINGS]
            cells += [num(r[f"seed_difference_{s}"]) for s in SEEDS]
            lines.append(f"{label if t == 1 else ''} & {t} & " + " & ".join(cells) + r" \\")
            for x in BUILDINGS:
                rows.append({"table": "S_control_buildings", "method": cid, "task": t, "metric": f"rmse_{x}",
                             "mean": b.loc[x, "mean_difference_db"]})
    lines += [r"\bottomrule", r"\end{tabular}", r"}", r"\end{table*}"]
    return "\n".join(lines) + "\n"


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    data = load_all()
    rows: list[dict] = []
    tables = {
        "table_transfer_main": main_transfer_table(data, rows),
        "table_residual_effect": residual_effect_table(data, rows),
        "table5_neural_reconstruction": neural_table(rows),
        "table_offset_decomposition": decomposition_table(data, rows),
        "table_contrasts": contrast_table(rows),
        "table_building_level": building_table(data, rows),
        "table_robustness": robustness_table(rows),
        "tableS_control_metrics": control_metrics_table(data, rows),
        "tableS_control_contrasts": control_contrasts_table(rows),
        "tableS_control_buildings": control_buildings_table(rows),
    }
    for stem, tex in tables.items():
        (OUT / f"{stem}.tex").write_text(tex, encoding="utf-8")
    for name, edits in REUSED.items():
        text = (BASE / name).read_text(encoding="utf-8")
        for old, new in edits:
            if text.count(old) != 1:
                raise SystemExit(f"{name}: caption text to edit not found exactly once")
            text = text.replace(old, new)
        rows_tex = text.split("\n")
        at = [i for i, line in enumerate(rows_tex) if line.startswith("\\caption{")]
        if len(at) != 1:
            raise SystemExit(f"{name}: expected one caption line")
        rows_tex[at[0]] = "\\caption{" + CAPTIONS[name] + "}"
        (OUT / name).write_text("\n".join(rows_tex), encoding="utf-8")
    pd.DataFrame(rows).to_csv(OUT / "table_values.csv", index=False)
    print(f"Wrote {len(tables)} tables, copied {len(REUSED)} tables from {BASE.relative_to(REPO_ROOT)}, "
          f"and wrote table_values.csv "
          f"({len(rows)} values) to {OUT.relative_to(REPO_ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
