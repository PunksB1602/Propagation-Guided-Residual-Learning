#!/usr/bin/env python
"""Summarize the retrospective log-distance controls.

Reads the archived and the new per-map results, checks that all methods were
scored on identical maps and anchor masks, and reports for Tasks 1-3:

* per seed and as three-seed mean and standard deviation: full-grid and
  non-anchor RMSE, MAE and P90 absolute error, and the mean signed error;
* the six contrasts fixed before the runs, as paired
  per-map differences (comparator minus candidate, so a positive value means the
  candidate has the lower error): mean, relative change, per-seed values and their
  standard deviation, positive seeds, share of maps won, per-building means,
  positive buildings, omit-one-building range and a 95% building-cluster
  bootstrap interval (20,000 resamples, seed 20261021, the same procedure as the
  factorial contrasts in results/phycom_factorial_summary).

Before the new results are touched, a self-check reproduces published values
from archived runs with the same code: the transfer-table means and standard
deviations, the building-sensitivity omit-one values and the factorial contrast
intervals. The script
stops if any of them differs. Every outcome is reported; nothing is selected.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Dict, List, Sequence

_REPO = Path(__file__).resolve().parents[2]
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from scripts.analysis.phycom_r3_common import (  # noqa: E402
    BUILDINGS,
    RATE,
    REPO_ROOT,
    SEEDS,
    environment_record,
    read_per_sample,
    rel,
    require_new_dir,
    sha256_file,
    write_json,
)

N_BOOT = 20000
BOOT_SEED = 20261021
EXPECTED_MAPS = {1: 250, 2: 750, 3: 5550}
CANONICAL = {1: "results/wallpath_pi_task1_final_seed{seed}_r001/run_1",
             2: "results/transfer_task1_to_task2_final_seed{seed}_r001",
             3: "results/transfer_task1_to_task3_final_seed{seed}_r001"}
SOURCES = {
    "log_distance": CANONICAL,
    "wallpath_extra": CANONICAL,
    "direct_rf_all_features": CANONICAL,
    "direct_extra_all_features": CANONICAL,
    "logdistance_residual_extra": {1: "results/phycom_logdistance_residual_seed{seed}_r001/run_1",
                                   2: "results/phycom_logdistance_transfer_task2_seed{seed}_r001",
                                   3: "results/phycom_logdistance_transfer_task3_seed{seed}_r001"},
    "logdistance_direct_extra": {1: "results/phycom_logdistance_direct_seed{seed}_r001/run_1",
                                 2: "results/phycom_logdistance_direct_transfer_task2_seed{seed}_r001",
                                 3: "results/phycom_logdistance_direct_transfer_task3_seed{seed}_r001"},
    "logdistance_residual_extra_no_wall": {1: "results/phycom_logdistance_no_wall_seed{seed}_r001/run_1",
                                           2: "results/phycom_logdistance_no_wall_transfer_task2_seed{seed}_r001",
                                           3: "results/phycom_logdistance_no_wall_transfer_task3_seed{seed}_r001"},
}
LABELS = {
    "log_distance": "Log-distance prior (anchor-fitted, no learner)",
    "wallpath_extra": "WallPath-PI (multi-wall residual ExtraTrees)",
    "direct_rf_all_features": "Direct RF",
    "direct_extra_all_features": "Direct ExtraTrees",
    "logdistance_residual_extra": "Log-distance residual ExtraTrees",
    "logdistance_direct_extra": "Log-distance direct ExtraTrees",
    "logdistance_residual_extra_no_wall": "Log-distance residual ExtraTrees without explicit wall inputs",
}
METRICS = ("rmse", "non_anchor_rmse", "mae", "non_anchor_mae", "p90_ae", "non_anchor_p90_ae", "bias_db")
CONTRAST_METRICS = METRICS[:-1]
# (id, candidate, comparator, role); difference = comparator - candidate.
CONTRASTS = (
    ("C1_residual_vs_direct_target", "logdistance_residual_extra", "logdistance_direct_extra", "primary"),
    ("C2_logdistance_table_vs_full_table_direct", "logdistance_direct_extra", "direct_extra_all_features", "secondary"),
    ("C3_with_vs_without_explicit_wall_inputs", "logdistance_residual_extra", "logdistance_residual_extra_no_wall", "secondary"),
    ("C4_no_wall_vs_wallpath_pi", "logdistance_residual_extra_no_wall", "wallpath_extra", "secondary"),
    ("C5_no_wall_vs_direct_extratrees", "logdistance_residual_extra_no_wall", "direct_extra_all_features", "secondary"),
    ("C6_no_wall_vs_direct_rf", "logdistance_residual_extra_no_wall", "direct_rf_all_features", "secondary"),
)
COUNT_COLUMNS = ("anchor_count", "valid_count", "non_anchor_count")


def load_method(method: str, task: int, seed: int, template: Dict[int, str], used: List[str]) -> pd.DataFrame:
    path = REPO_ROOT / template[task].format(seed=seed) / "per_sample_metrics.csv"
    df = read_per_sample(path, methods=[method], seed=seed, rate=RATE)
    if len(df) != EXPECTED_MAPS[task] or not df["sample_id"].is_unique:
        raise SystemExit(f"{rel(path)}: {len(df)} rows for {method}, expected {EXPECTED_MAPS[task]} unique maps")
    if set(df["scene_id"]) != set(BUILDINGS):
        raise SystemExit(f"{rel(path)}: unexpected buildings {sorted(set(df['scene_id']))}")
    if rel(path) not in used:
        used.append(rel(path))
    return df.set_index(["scene_id", "sample_id"]).sort_index()


def load_all(methods: Sequence[str], sources: Dict[str, Dict[int, str]], tasks=(1, 2, 3), seeds=SEEDS):
    """{task: {method: {seed: frame}}}, with identical maps and counts across methods."""
    used: List[str] = []
    data: Dict[int, Dict[str, Dict[int, pd.DataFrame]]] = {}
    for task in tasks:
        data[task] = {m: {s: load_method(m, task, s, sources[m], used) for s in seeds} for m in methods}
        for seed in seeds:
            ref = data[task][methods[0]][seed]
            for m in methods[1:]:
                other = data[task][m][seed]
                if not other.index.equals(ref.index):
                    raise SystemExit(f"Task {task} seed {seed}: {m} was scored on different maps")
                for col in COUNT_COLUMNS:
                    if not np.array_equal(other[col].to_numpy(), ref[col].to_numpy()):
                        raise SystemExit(f"Task {task} seed {seed}: {m} differs in {col} (anchor masks not matched)")
    return data, used


def seed_table(data) -> pd.DataFrame:
    rows = []
    for task, by_method in data.items():
        for method, by_seed in by_method.items():
            for seed, df in by_seed.items():
                rows.append({"task": task, "method": method, "seed": seed, "maps": len(df),
                             **{m: float(df[m].mean()) for m in METRICS}})
    return pd.DataFrame(rows)


def method_summary(seeds_df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (task, method), g in seeds_df.groupby(["task", "method"], sort=False):
        row = {"task": task, "method": method, "label": LABELS.get(method, method), "seeds": len(g)}
        for m in METRICS:
            v = g[m].to_numpy(dtype=float)
            row[f"{m}_mean"] = float(v.mean())
            row[f"{m}_seed_sd"] = float(v.std(ddof=1))
            row[f"{m}_seed_min"] = float(v.min())
            row[f"{m}_seed_max"] = float(v.max())
        rows.append(row)
    return pd.DataFrame(rows)


def paired_contrast(by_method, candidate: str, comparator: str, metric: str,
                    building_indices: np.ndarray, seeds=SEEDS):
    """Paired per-map contrast; returns (summary row, per-building rows)."""
    parts = []
    for seed in seeds:
        a = by_method[candidate][seed][metric]
        b = by_method[comparator][seed][metric]
        parts.append(pd.DataFrame({"seed": seed, "difference": (b - a).to_numpy(dtype=float),
                                   "comparator_value": b.to_numpy(dtype=float)}, index=a.index))
    work = pd.concat(parts).reset_index()
    diff = work["difference"].to_numpy(dtype=float)
    seed_means = work.groupby("seed")["difference"].mean().reindex(seeds).to_numpy()
    blocks = work.groupby("scene_id")["difference"].agg(["sum", "count"]).reindex(BUILDINGS)
    sums, counts = blocks["sum"].to_numpy(dtype=float), blocks["count"].to_numpy(dtype=float)
    replicates = sums[building_indices].sum(axis=1) / counts[building_indices].sum(axis=1)
    lower, upper = np.quantile(replicates, [0.025, 0.975])
    per_map = work.groupby(["scene_id", "sample_id"])["difference"].mean()  # seed-averaged
    building_mean = per_map.groupby(level="scene_id").mean().reindex(BUILDINGS)
    omit = [float(per_map.drop(index=b, level="scene_id").mean()) for b in BUILDINGS]
    observed = float(diff.mean())
    row = {
        "metric": metric, "candidate": candidate, "comparator": comparator,
        "mean_difference_db": observed,
        "relative_change_percent": 100.0 * observed / float(work["comparator_value"].mean()),
        "seed_difference_11": float(seed_means[0]), "seed_difference_22": float(seed_means[1]),
        "seed_difference_33": float(seed_means[2]),
        "seed_sd_db": float(np.std(seed_means, ddof=1)),
        "positive_seeds": int((seed_means > 0).sum()), "seeds": len(seeds),
        "map_win_percent": 100.0 * float((per_map > 0).mean()),
        "positive_buildings": int((blocks["sum"] > 0).sum()), "buildings": len(BUILDINGS),
        "ci95_lower_db": float(lower), "ci95_upper_db": float(upper),
        "omit_one_min_db": min(omit), "omit_one_max_db": max(omit),
    }
    buildings = [{"metric": metric, "candidate": candidate, "comparator": comparator, "building": b,
                  "maps": int(blocks.loc[b, "count"] / len(seeds)),
                  "mean_difference_db": float(building_mean[b]),
                  **{f"seed{s}_mean_difference_db": float(work.loc[(work.scene_id == b) & (work.seed == s), "difference"].mean())
                     for s in seeds},
                  "mean_without_building_db": omit[i]}
                 for i, b in enumerate(BUILDINGS)]
    return row, buildings


def self_check() -> Dict[str, float]:
    """Reproduce published numbers with this code before using it on new runs."""
    worst: Dict[str, float] = {}
    methods = ["wallpath_extra", "direct_rf_all_features", "direct_extra_all_features", "logdistance_residual_extra"]
    data, _ = load_all(methods, SOURCES, tasks=(2, 3))
    summary = method_summary(seed_table(data))
    t3 = pd.read_csv(REPO_ROOT / "paper_artifacts/table_sources/table3_frozen_transfer_main_metrics.csv")
    diffs = []
    for method in methods:
        ref = t3.loc[t3["method_id"] == method].iloc[0]
        for task in (2, 3):
            mine = summary.loc[(summary.task == task) & (summary.method == method)].iloc[0]
            for metric in ("rmse", "non_anchor_rmse"):
                diffs.append(abs(mine[f"{metric}_mean"] - ref[f"task{task}_{metric}_mean"]))
                diffs.append(abs(mine[f"{metric}_seed_sd"] - ref[f"task{task}_{metric}_std"]))
    worst["table3_means_and_sds"] = max(diffs)
    t4 = pd.read_csv(REPO_ROOT / "paper_artifacts/table_sources/table6_building_sensitivity.csv")
    dummy = np.zeros((10, len(BUILDINGS)), dtype=int)
    diffs = []
    for task in (2, 3):
        _, rows = paired_contrast(data[task], "wallpath_extra", "direct_rf_all_features", "rmse", dummy)
        for r in rows:
            ref = t4.loc[(t4.task == f"task{task}") & (t4.excluded_building == r["building"]), "mean_paired_gain_db"]
            diffs.append(abs(float(ref.iloc[0]) - r["mean_without_building_db"]))
    worst["table4_omit_one"] = max(diffs)
    # Factorial contrast "MW_residual_features" (cell B minus cell A) with the same RNG sequence.
    fac_sources = {"wallpath_extra": CANONICAL,
                   "ablation_mw_no_residual_context": {
                       1: "results/phycom_factorial_ablation_mw_no_residual_context_seed{seed}_r001/run_1",
                       2: "results/phycom_factorial_mw_no_residual_context_task2_seed{seed}_r001",
                       3: "results/phycom_factorial_mw_no_residual_context_task3_seed{seed}_r001"}}
    fac, _ = load_all(list(fac_sources), fac_sources)
    ref = pd.read_csv(REPO_ROOT / "results/phycom_factorial_summary/contrast_summary.csv")
    rng = np.random.default_rng(BOOT_SEED)
    diffs = []
    for task in (1, 2, 3):
        idx = rng.integers(0, len(BUILDINGS), size=(N_BOOT, len(BUILDINGS)))
        row, _ = paired_contrast(fac[task], "wallpath_extra", "ablation_mw_no_residual_context", "rmse", idx)
        r = ref.loc[(ref.task == task) & (ref.contrast == "MW_residual_features")].iloc[0]
        diffs += [abs(row["mean_difference_db"] - r.mean_gain_db), abs(row["seed_sd_db"] - r.seed_sd_db),
                  abs(row["ci95_lower_db"] - r.ci95_lower_db), abs(row["ci95_upper_db"] - r.ci95_upper_db),
                  float(row["positive_buildings"] != r.positive_buildings),
                  float(row["positive_seeds"] != r.positive_seeds)]
    worst["factorial_contrast_bootstrap"] = max(diffs)
    return worst


def _fmt(x: float, digits: int = 3) -> str:
    return f"{x:.{digits}f}".replace("-", "\u2212")


def write_markdown(path: Path, summary: pd.DataFrame, contrasts: pd.DataFrame, buildings: pd.DataFrame) -> None:
    lines = [
        "# Log-distance controls: summary",
        "",
        "Controls added after the other results were known. Their configurations, the metrics and the six "
        "contrasts were fixed before the runs. All outcomes are reported; no configuration was selected "
        "or tuned on Task 2 or Task 3. Anchor rate 1%, anchor seeds 11, 22 and 33, buildings B21-B25.",
        "",
        "Differences are comparator minus candidate (dB); positive values favour the candidate. "
        "Intervals: 95% building-cluster bootstrap (20,000 resamples, seed 20261021); only five buildings, "
        "so intervals are descriptive.",
        "",
    ]
    for task in (1, 2, 3):
        lines += [f"## Task {task}", "",
                  "| Method | RMSE | Non-anchor RMSE | MAE | Non-anchor MAE | P90 | Non-anchor P90 | Mean signed error |",
                  "|---|---|---|---|---|---|---|---|"]
        for _, r in summary.loc[summary.task == task].iterrows():
            cells = [f"{_fmt(r[f'{m}_mean'])} ± {r[f'{m}_seed_sd']:.3f}" for m in METRICS]
            lines.append(f"| {r['label']} | " + " | ".join(cells) + " |")
        lines += ["", "| Contrast | Metric | Mean diff. | Rel. (%) | Seed SD | Seeds > 0 | Maps won (%) | Buildings > 0 | 95% interval | Omit-one range |",
                  "|---|---|---|---|---|---|---|---|---|---|"]
        for _, r in contrasts.loc[(contrasts.task == task) & contrasts.metric.isin(["rmse", "non_anchor_rmse"])].iterrows():
            lines.append(
                f"| {r['contrast']} | {r['metric']} | {_fmt(r['mean_difference_db'])} | {_fmt(r['relative_change_percent'], 1)} | "
                f"{r['seed_sd_db']:.3f} | {r['positive_seeds']}/3 | {r['map_win_percent']:.1f} | {r['positive_buildings']}/5 | "
                f"[{_fmt(r['ci95_lower_db'])}, {_fmt(r['ci95_upper_db'])}] | [{_fmt(r['omit_one_min_db'])}, {_fmt(r['omit_one_max_db'])}] |")
        lines += ["", "Per-building mean RMSE differences (seed-averaged per map):", "",
                  "| Contrast | " + " | ".join(BUILDINGS) + " |", "|---|" + "---|" * len(BUILDINGS)]
        sub = buildings.loc[(buildings.task == task) & (buildings.metric == "rmse")]
        for contrast, g in sub.groupby("contrast", sort=False):
            vals = g.set_index("building").reindex(BUILDINGS)["mean_difference_db"]
            lines.append(f"| {contrast} | " + " | ".join(_fmt(v) for v in vals) + " |")
        lines.append("")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Summarize the log-distance controls.")
    parser.add_argument("--out-dir", type=Path, default=REPO_ROOT / "results" / "phycom_logdistance_controls_summary")
    parser.add_argument("--self-check-only", action="store_true")
    args = parser.parse_args(argv)
    checks = self_check()
    for name, value in checks.items():
        print(f"[self-check] {name}: max difference {value:.3g}")
    if any(v > 1.0e-9 for v in checks.values()):
        print("SELF-CHECK FAILED: the analysis code does not reproduce the published values.")
        return 1
    print("[self-check] published values reproduced")
    if args.self_check_only:
        return 0
    out = require_new_dir(args.out_dir, "Summary folder")
    methods = list(SOURCES)
    data, used = load_all(methods, SOURCES)
    seeds_df = seed_table(data)
    summary = method_summary(seeds_df)
    rng = np.random.default_rng(BOOT_SEED)
    contrast_rows, building_rows = [], []
    for task in (1, 2, 3):
        idx = rng.integers(0, len(BUILDINGS), size=(N_BOOT, len(BUILDINGS)))
        for cid, cand, comp, role in CONTRASTS:
            for metric in CONTRAST_METRICS:
                row, brows = paired_contrast(data[task], cand, comp, metric, idx)
                contrast_rows.append({"task": task, "contrast": cid, "role": role, **row})
                building_rows += [{"task": task, "contrast": cid, **b} for b in brows]
    contrasts = pd.DataFrame(contrast_rows)
    buildings = pd.DataFrame(building_rows)
    seeds_df.to_csv(out / "seed_metrics.csv", index=False)
    summary.to_csv(out / "method_summary.csv", index=False)
    contrasts.to_csv(out / "paired_contrasts.csv", index=False)
    buildings.to_csv(out / "building_differences.csv", index=False)
    write_markdown(out / "summary.md", summary, contrasts, buildings)
    write_json(out / "analysis_manifest.json", {
        "inputs": [{"path": p, "sha256": sha256_file(REPO_ROOT / p)} for p in used],
        "anchor_rate": RATE, "seeds": list(SEEDS), "bootstrap_replicates": N_BOOT, "bootstrap_seed": BOOT_SEED,
        "difference_definition": "comparator minus candidate; positive favours the candidate",
        "contrasts": [{"id": c, "candidate": a, "comparator": b, "role": r} for c, a, b, r in CONTRASTS],
        "self_check_max_differences": checks,
        "environment": environment_record(),
    })
    print(f"Wrote {rel(out)}: seed_metrics.csv, method_summary.csv, paired_contrasts.csv, "
          "building_differences.csv, summary.md, analysis_manifest.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
