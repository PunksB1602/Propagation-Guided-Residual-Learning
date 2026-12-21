#!/usr/bin/env python
"""Paired method comparison for WallPath-PI experiments.

Reads a ``per_sample_metrics.csv`` produced by ``run_experiment`` and builds
journal-grade comparison tables. Comparisons are *paired*: a sample only
contributes to a delta when both methods scored the very same
``(sample_id, sparse_rate, sparse_seed)`` cell, so the difference removes the
per-scene difficulty that otherwise dominates RMSE.

Outputs (written next to the input CSV unless ``--out-dir`` is given):
  - method_comparison.csv   : per (sparse_rate, method, metric) mean/median + bootstrap CI.
  - paired_delta_summary.csv : primary-vs-baseline paired deltas with bootstrap 95% CI,
                               percentage of samples improved, win rate, and a
                               distribution-free sign-test p-value.
  - method_comparison_summary.txt : short readable digest.

Statistical care
----------------
We never report a t-test that assumes independence across overlapping regions.
Significance is expressed two ways, both valid for paired data: (a) a bootstrap
95% CI of the mean paired delta (significant when it excludes 0), and (b) an
exact two-sided sign test on the per-sample improvement direction. Region
metrics (``nlos_rmse``, ``high_wall_rmse`` ...) may be NaN on samples with too
few pixels; such pairs are dropped per metric rather than imputed.

CLI
---
python scripts/analysis/compare_methods.py --input results/.../per_sample_metrics.csv
python scripts/analysis/compare_methods.py --run-dir results/wallpath_pi_synthetic/run_2
"""
from __future__ import annotations

import argparse
from fractions import Fraction
from math import comb
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import numpy as np
import pandas as pd

PAIR_KEYS = ["sample_id", "sparse_rate", "sparse_seed"]
DEFAULT_PRIMARY = "wallpath_extra"
DEFAULT_BASELINES = (
    "multi_wall",
    "multi_wall_residual_idw",
    "direct_rf_sparse_anchor",
    "direct_rf_all_features",
    "direct_extra_all_features",
)
# Lower-is-better metrics; region metrics support the NLOS / high-wall claim.
DEFAULT_METRICS = ("rmse", "mae", "nlos_rmse", "los_rmse", "high_wall_rmse", "unclipped_rmse")


def bootstrap_mean_ci(values: np.ndarray, n_boot: int = 2000, confidence: float = 0.95, seed: int = 42) -> Dict[str, float]:
    """Percentile bootstrap CI for the mean of ``values`` (non-finite dropped)."""
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    if values.size == 0:
        return {"mean": float("nan"), "ci_low": float("nan"), "ci_high": float("nan"), "n": 0}
    rng = np.random.default_rng(int(seed))
    idx = rng.integers(0, values.size, size=(int(n_boot), values.size))
    draws = values[idx].mean(axis=1)
    alpha = (1.0 - float(confidence)) / 2.0
    return {
        "mean": float(np.mean(values)),
        "ci_low": float(np.quantile(draws, alpha)),
        "ci_high": float(np.quantile(draws, 1.0 - alpha)),
        "n": int(values.size),
    }


def sign_test_two_sided(deltas: np.ndarray) -> float:
    """Exact two-sided sign test p-value for paired deltas.

    Tests H0: P(improve) = P(worsen) = 0.5. Non-finite values and exact ties
    (delta == 0) are excluded. Returns NaN when no informative pairs remain.
    """
    d = np.asarray(deltas, dtype=float)
    d = d[np.isfinite(d)]
    d = d[d != 0.0]
    n = int(d.size)
    if n == 0:
        return float("nan")
    k = int((d < 0).sum())  # improvements (lower error)
    tail = min(k, n - k)
    num = sum(comb(n, i) for i in range(0, tail + 1))
    return float(min(1.0, 2.0 * float(Fraction(num, 2 ** n))))


def load_per_sample(input_csv: Path) -> pd.DataFrame:
    if not Path(input_csv).exists():
        raise FileNotFoundError(f"Missing per-sample metrics CSV: {input_csv}")
    df = pd.read_csv(input_csv)
    missing = [c for c in (["method"] + PAIR_KEYS) if c not in df.columns]
    if missing:
        raise KeyError(f"{input_csv} is missing required columns: {missing}")
    return df


def build_method_comparison(df: pd.DataFrame, metrics: Sequence[str], n_boot: int, confidence: float, seed: int) -> pd.DataFrame:
    available = [m for m in metrics if m in df.columns]
    rows: List[dict] = []
    rates = sorted(df["sparse_rate"].dropna().unique().tolist())
    for rate in [*rates, "all"]:
        sub = df if rate == "all" else df[df["sparse_rate"] == rate]
        for method, g in sub.groupby("method", dropna=False):
            for metric in available:
                vals = g[metric].to_numpy()
                ci = bootstrap_mean_ci(vals, n_boot=n_boot, confidence=confidence, seed=seed)
                finite = vals[np.isfinite(vals)]
                rows.append({
                    "sparse_rate": rate,
                    "method": method,
                    "metric": metric,
                    "n": int(ci["n"]),
                    "mean": ci["mean"],
                    "median": float(np.median(finite)) if finite.size else float("nan"),
                    "std": float(np.std(finite, ddof=1)) if finite.size > 1 else float("nan"),
                    "ci_low": ci["ci_low"],
                    "ci_high": ci["ci_high"],
                })
    return pd.DataFrame(rows)


def _paired_deltas(df: pd.DataFrame, primary: str, baseline: str, metric: str) -> pd.DataFrame:
    prim = df[df["method"] == primary][PAIR_KEYS + [metric]].rename(columns={metric: "primary"})
    base = df[df["method"] == baseline][PAIR_KEYS + [metric]].rename(columns={metric: "baseline"})
    merged = prim.merge(base, on=PAIR_KEYS, how="inner")
    merged["delta"] = merged["primary"] - merged["baseline"]
    return merged


def build_paired_summary(df: pd.DataFrame, primary: str, baselines: Sequence[str], metrics: Sequence[str],
                         n_boot: int, confidence: float, seed: int) -> pd.DataFrame:
    available_metrics = [m for m in metrics if m in df.columns]
    methods_present = set(df["method"].unique())
    rates = sorted(df["sparse_rate"].dropna().unique().tolist())
    rows: List[dict] = []
    for baseline in baselines:
        if baseline not in methods_present:
            continue
        for metric in available_metrics:
            paired = _paired_deltas(df, primary, baseline, metric)
            for rate in [*rates, "all"]:
                block = paired if rate == "all" else paired[paired["sparse_rate"] == rate]
                deltas = block["delta"].to_numpy()
                finite = deltas[np.isfinite(deltas)]
                ci = bootstrap_mean_ci(finite, n_boot=n_boot, confidence=confidence, seed=seed)
                n_pairs = int(finite.size)
                improved = int((finite < 0).sum())
                worsened = int((finite > 0).sum())
                ci_excludes_zero = bool(np.isfinite(ci["ci_low"]) and np.isfinite(ci["ci_high"]) and (ci["ci_high"] < 0 or ci["ci_low"] > 0))
                sign_p = sign_test_two_sided(finite)
                # Conservative verdict: demand agreement between the paired bootstrap CI
                # and the exact sign test, so tiny-n bootstrap overconfidence cannot
                # claim significance on its own.
                significant_95 = bool(ci_excludes_zero and np.isfinite(sign_p) and sign_p < 0.05)
                rows.append({
                    "comparison": f"{primary}_vs_{baseline}",
                    "primary": primary,
                    "baseline": baseline,
                    "metric": metric,
                    "sparse_rate": rate,
                    "n_pairs": n_pairs,
                    "mean_delta": ci["mean"],
                    "median_delta": float(np.median(finite)) if n_pairs else float("nan"),
                    "ci_low": ci["ci_low"],
                    "ci_high": ci["ci_high"],
                    "pct_improved": float(100.0 * improved / n_pairs) if n_pairs else float("nan"),
                    "win_rate": float(improved / n_pairs) if n_pairs else float("nan"),
                    "n_worsened": worsened,
                    "sign_test_p": sign_p,
                    "ci_excludes_zero": ci_excludes_zero,
                    "significant_95": significant_95,
                })
    return pd.DataFrame(rows)


def _fmt(x: float, nd: int = 3) -> str:
    return "nan" if x is None or (isinstance(x, float) and not np.isfinite(x)) else f"{x:.{nd}f}"


def render_text(primary: str, baselines: Sequence[str], paired: pd.DataFrame, confidence: float) -> str:
    lines: List[str] = []
    lines.append("=" * 74)
    lines.append(f"WallPath-PI paired method comparison (primary = {primary})")
    lines.append("=" * 74)
    lines.append("Delta = primary - baseline on identical (sample_id, sparse_rate, sparse_seed).")
    lines.append("Negative delta = WallPath-PI improves (lower error). Lower is better.")
    lines.append(f"Significant = bootstrap {int(confidence * 100)}% CI excludes 0 AND sign-test p < 0.05 (paired).")
    lines.append("")
    for baseline in baselines:
        sub = paired[(paired["baseline"] == baseline) & (paired["sparse_rate"] == "all")]
        if sub.empty:
            continue
        lines.append(f"--- {primary} vs {baseline} (all sparse rates) ---")
        for _, r in sub.iterrows():
            sig = "yes" if r["significant_95"] else "no"
            lines.append(
                f"  {r['metric']:<16} mean_delta={_fmt(r['mean_delta'])}  "
                f"median={_fmt(r['median_delta'])}  "
                f"CI=[{_fmt(r['ci_low'])}, {_fmt(r['ci_high'])}]  "
                f"improved={_fmt(r['pct_improved'], 1)}%  "
                f"sign_p={_fmt(r['sign_test_p'])}  sig={sig}  n={int(r['n_pairs'])}"
            )
        # Headline RMSE win rate.
        rmse_row = sub[sub["metric"] == "rmse"]
        if not rmse_row.empty:
            wr = float(rmse_row.iloc[0]["win_rate"])
            lines.append(f"  RMSE win rate vs {baseline}: {_fmt(100.0 * wr, 1)}% of samples")
        lines.append("")
    # Per-sparse-rate NLOS / high-wall focus (supports the regime claim).
    region_metrics = [m for m in ("nlos_rmse", "high_wall_rmse") if (paired["metric"] == m).any()]
    if region_metrics:
        lines.append("--- Regime focus by sparse rate (NLOS / high-wall RMSE delta) ---")
        for baseline in baselines:
            for metric in region_metrics:
                block = paired[(paired["baseline"] == baseline) & (paired["metric"] == metric) & (paired["sparse_rate"] != "all")]
                for _, r in block.iterrows():
                    sig = "yes" if r["significant_95"] else "no"
                    lines.append(
                        f"  vs {baseline:<10} {metric:<14} rate={str(r['sparse_rate']):<7} "
                        f"mean_delta={_fmt(r['mean_delta'])}  improved={_fmt(r['pct_improved'], 1)}%  sig={sig}  n={int(r['n_pairs'])}"
                    )
        lines.append("")
    lines.append("Note: significance requires both the paired bootstrap CI to exclude 0 and the")
    lines.append("exact sign test (p < 0.05); no independence-assuming t-test is reported.")
    lines.append("=" * 74)
    return "\n".join(lines)


def compare_methods(input_csv: Path, *, out_dir: Optional[Path] = None, primary: str = DEFAULT_PRIMARY,
                    baselines: Sequence[str] = DEFAULT_BASELINES, metrics: Sequence[str] = DEFAULT_METRICS,
                    n_boot: int = 2000, confidence: float = 0.95, seed: int = 42,
                    write_outputs: bool = True, verbose: bool = True) -> Dict[str, object]:
    input_csv = Path(input_csv)
    df = load_per_sample(input_csv)
    if primary not in set(df["method"].unique()):
        raise ValueError(f"Primary method '{primary}' not present in {input_csv}. "
                         f"Available: {sorted(df['method'].unique())}")
    method_comparison = build_method_comparison(df, metrics, n_boot, confidence, seed)
    paired_summary = build_paired_summary(df, primary, baselines, metrics, n_boot, confidence, seed)
    text = render_text(primary, baselines, paired_summary, confidence)
    if verbose:
        print(text)

    result: Dict[str, object] = {
        "input_csv": str(input_csv),
        "primary": primary,
        "baselines": list(baselines),
        "method_comparison": method_comparison,
        "paired_summary": paired_summary,
        "text": text,
    }
    if write_outputs:
        out_dir = Path(out_dir) if out_dir is not None else input_csv.parent
        out_dir.mkdir(parents=True, exist_ok=True)
        mc_path = out_dir / "method_comparison.csv"
        pd_path = out_dir / "paired_delta_summary.csv"
        txt_path = out_dir / "method_comparison_summary.txt"
        method_comparison.to_csv(mc_path, index=False)
        paired_summary.to_csv(pd_path, index=False)
        txt_path.write_text(text, encoding="utf-8")
        result.update({"method_comparison_csv": str(mc_path), "paired_delta_summary_csv": str(pd_path), "summary_txt": str(txt_path)})
    return result


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Paired method comparison from per_sample_metrics.csv.")
    src = parser.add_mutually_exclusive_group(required=True)
    src.add_argument("--input", type=Path, help="Path to per_sample_metrics.csv.")
    src.add_argument("--run-dir", type=Path, help="Run directory containing per_sample_metrics.csv.")
    parser.add_argument("--out-dir", type=Path, default=None, help="Output directory (default: input's folder).")
    parser.add_argument("--primary", type=str, default=DEFAULT_PRIMARY)
    parser.add_argument("--baselines", type=str, nargs="+", default=list(DEFAULT_BASELINES))
    parser.add_argument("--metrics", type=str, nargs="+", default=list(DEFAULT_METRICS))
    parser.add_argument("--n-boot", type=int, default=2000)
    parser.add_argument("--confidence", type=float, default=0.95)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)
    input_csv = args.input if args.input is not None else (args.run_dir / "per_sample_metrics.csv")
    compare_methods(
        input_csv, out_dir=args.out_dir, primary=args.primary, baselines=args.baselines,
        metrics=args.metrics, n_boot=int(args.n_boot), confidence=float(args.confidence), seed=int(args.seed),
        write_outputs=True, verbose=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
