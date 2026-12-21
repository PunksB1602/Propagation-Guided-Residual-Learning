#!/usr/bin/env python
"""Create the temporary smoke-test inputs for the log-distance controls.

Writes small map subsets, smoke copies of the new configurations and a smoke run
plan below ``data/smoke_r3/smoke`` (git-ignored). The smoke plan has the same
structure as ``scripts/phycom_r3_run_plan.json``, so the smoke runs exercise the
same runner commands as the full experiments. Only the map lists, result
locations and experiment names differ from the frozen configurations. Smoke
numbers are never compared with any reported result.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

_REPO = Path(__file__).resolve().parents[2]
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))

import pandas as pd  # noqa: E402
import yaml  # noqa: E402

from scripts.analysis.phycom_r3_common import (  # noqa: E402
    REPO_ROOT,
    SMOKE_ROOT,
    TASKS,
    parse_sample_id,
    positions_subset,
    rel,
    require_new_dir,
)


def _subset(task: int, split: str, ids, out_csv: Path) -> Path:
    df = pd.read_csv(TASKS[task].data_root / split)
    sub = df.loc[df["sample_id"].astype(str).isin(set(ids))]
    if len(sub) != len(set(ids)):
        raise SystemExit(f"Task {task}: smoke maps missing from {split}")
    sub.to_csv(out_csv, index=False)
    return out_csv


def _smoke_config(source: str, out_path: Path, name: str, *, eval_csv: Path,
                  train_csv: Path | None = None, results_root: Path | None = None) -> str:
    raw = yaml.safe_load((REPO_ROOT / source).read_text(encoding="utf-8"))
    raw["experiment"]["experiment_name"] = name
    raw["paths"]["eval_csv"] = str(eval_csv.resolve())
    if train_csv is not None:
        raw["paths"]["train_csv"] = str(train_csv.resolve())
        raw["paths"]["val_csv"] = str(eval_csv.resolve())
    if results_root is not None:
        raw["paths"]["results_root"] = str(results_root.resolve())
    out_path.write_text(yaml.safe_dump(raw, sort_keys=False), encoding="utf-8")
    return rel(out_path)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Create smoke-test inputs (git-ignored).")
    parser.add_argument("--out-root", type=Path, default=SMOKE_ROOT / "smoke")
    args = parser.parse_args(argv)
    for task in (1, 2, 3):
        for split in ("train_split.csv", "val_split.csv"):
            if not (TASKS[task].data_root / split).is_file():
                raise SystemExit(f"Missing split file, nothing was written: {TASKS[task].data_root / split}")
    root = require_new_dir(args.out_root, "Smoke folder")
    subsets, configs, results = root / "subsets", root / "configs", root / "results"
    subsets.mkdir()
    configs.mkdir()
    results.mkdir()

    def ids(task: int, split: str, keep=lambda b, ant, f: True):
        col = pd.read_csv(TASKS[task].data_root / split)["sample_id"].astype(str)
        chosen = [s for s in col if keep(*parse_sample_id(s)[:3])]
        return positions_subset(chosen, (0,))

    # Position S0 of each group: all 20 source buildings, the five evaluation
    # buildings, every Task 2 frequency, and every Task 3 antenna at f1.
    t1_train = _subset(1, "train_split.csv", ids(1, "train_split.csv"), subsets / "task1_train.csv")
    t1_eval = _subset(1, "val_split.csv", ids(1, "val_split.csv"), subsets / "task1_eval.csv")
    t2_eval = _subset(2, "val_split.csv", ids(2, "val_split.csv"), subsets / "task2_eval.csv")
    t3_eval = _subset(3, "val_split.csv", ids(3, "val_split.csv", lambda b, ant, f: f == 1), subsets / "task3_eval.csv")

    blocks = (
        ("direct_seed11", "logdistance_direct_extra", 11,
         "configs/config_phycom_logdistance_direct_seed11_r001.yaml",
         "configs/config_phycom_logdistance_direct_task{task}_transfer.yaml",
         "results/phycom_logdistance_residual_seed11_r001/run_1",
         "results/phycom_logdistance_transfer_task{task}_seed11_r001"),
        ("nowall_seed22", "logdistance_residual_extra_no_wall", 22,
         "configs/config_phycom_logdistance_no_wall_seed22_r001.yaml",
         "configs/config_phycom_logdistance_task{task}_transfer.yaml",
         "results/phycom_logdistance_residual_seed22_r001/run_1",
         "results/phycom_logdistance_transfer_task{task}_seed22_r001"),
    )
    runs = []
    for label, method, seed, train_cfg, target_cfg, train_cmp, transfer_cmp in blocks:
        name = f"smoke_r3_{label}"
        cfg = _smoke_config(train_cfg, configs / f"{name}.yaml", name,
                            eval_csv=t1_eval, train_csv=t1_train, results_root=results)
        exp_dir = rel(results / name)
        runs.append({"id": f"{label}_train", "kind": "train", "method": method, "seed": seed, "task": 1,
                     "config": cfg, "experiment_dir": exp_dir, "comparator": train_cmp,
                     "comparator_method": "logdistance_residual_extra", "smoke": True})
        for task, eval_csv in ((2, t2_eval), (3, t3_eval)):
            tname = f"{name}_task{task}_target"
            tcfg = _smoke_config(target_cfg.format(task=task), configs / f"{tname}.yaml", tname, eval_csv=eval_csv)
            runs.append({"id": f"{label}_task{task}", "kind": "transfer", "method": method, "seed": seed,
                         "task": task, "source_run": f"{exp_dir}/run_1", "target_config": tcfg,
                         "out_dir": rel(results / f"{name}_transfer_task{task}"),
                         "comparator": transfer_cmp.format(task=task),
                         "comparator_method": "logdistance_residual_extra", "smoke": True})
    plan = root / "smoke_plan.json"
    plan.write_text(json.dumps({"description": "Smoke test only; never compared with reported results.",
                                "runs": runs}, indent=2) + "\n", encoding="utf-8")
    print(f"Smoke maps: Task 1 train {len(pd.read_csv(t1_train))}, Task 1 eval {len(pd.read_csv(t1_eval))}, "
          f"Task 2 {len(pd.read_csv(t2_eval))}, Task 3 {len(pd.read_csv(t3_eval))}")
    print(f"Smoke plan: {rel(plan)} ({len(runs)} runs)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
