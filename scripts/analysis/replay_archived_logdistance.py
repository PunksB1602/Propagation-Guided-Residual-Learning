#!/usr/bin/env python
"""Replay an archived log-distance model on a fixed subset of rebuilt maps.

The archived seed-11 ``logdistance_residual_extra`` estimator is evaluated
unchanged, with the standard transfer evaluator, on the maps at transmitter
positions S0 and S25 of every building/antenna/frequency group of the B21-B25
evaluation split (Task 1: 10 maps, Task 2: 30, Task 3: 150). The subset rule is
fixed in advance and does not depend on any result. Every per-map metric must
equal the archived per-map record of the same map, which confirms that rebuilt
data, anchor masks, features and evaluation reproduce the archived results.

All outputs are written below ``--work-dir`` (git-ignored ``data/smoke_r3``).
"""
from __future__ import annotations

import argparse
import sys
import time
import warnings
from pathlib import Path
from typing import Any, Dict

_REPO = Path(__file__).resolve().parents[2]
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))

import pandas as pd  # noqa: E402
import yaml  # noqa: E402

from scripts.analysis.phycom_r3_common import (  # noqa: E402
    RATE,
    REPO_ROOT,
    TASKS,
    compare_metric_tables,
    ensure_no_path_overrides,
    environment_record,
    positions_subset,
    read_per_sample,
    rel,
    require_new_dir,
    write_json,
)

POSITIONS = (0, 25)


def target_config_path(task: int, seed: int) -> Path:
    if task == 1:
        return REPO_ROOT / f"configs/config_phycom_logdistance_residual_seed{seed}_r001.yaml"
    return REPO_ROOT / f"configs/config_phycom_logdistance_task{task}_transfer.yaml"


def write_subset_inputs(task: int, base_config: Path, ids, folder: Path, experiment_name: str) -> Path:
    """Subset CSV plus a copy of ``base_config`` that evaluates only that CSV."""
    spec = TASKS[task]
    val = pd.read_csv(spec.data_root / "val_split.csv")
    subset = val.loc[val["sample_id"].astype(str).isin(set(ids))]
    if len(subset) != len(ids):
        raise SystemExit(f"Task {task}: subset maps missing from val_split.csv")
    csv_path = folder / "subset_val_split.csv"
    subset.to_csv(csv_path, index=False)
    raw = yaml.safe_load(base_config.read_text(encoding="utf-8"))
    raw["paths"]["eval_csv"] = str(csv_path.resolve())
    raw["experiment"]["experiment_name"] = experiment_name
    cfg_path = folder / "target_config.yaml"
    cfg_path.write_text(yaml.safe_dump(raw, sort_keys=False), encoding="utf-8")
    return cfg_path


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Replay an archived log-distance model on rebuilt maps.")
    parser.add_argument("--source-run", type=Path, required=True,
                        help="Folder whose models/ holds the archived estimator.")
    parser.add_argument("--method", default="logdistance_residual_extra")
    parser.add_argument("--seed", type=int, default=11)
    parser.add_argument("--tasks", type=int, nargs="+", default=[1, 2, 3], choices=[1, 2, 3])
    parser.add_argument("--work-dir", type=Path, required=True, help="Output folder (must not exist).")
    parser.add_argument("--tolerance-db", type=float, default=1.0e-6)
    args = parser.parse_args(argv)
    ensure_no_path_overrides()
    from sklearn.exceptions import InconsistentVersionWarning
    warnings.simplefilter("error", InconsistentVersionWarning)
    from scripts.analysis.evaluate_transfer import evaluate_transfer, model_filename

    model_path = args.source_run / "models" / model_filename(args.method, RATE, args.seed)
    if not model_path.is_file():
        raise SystemExit(f"Archived model not found: {model_path}")
    others = sorted(p.name for p in (args.source_run / "models").glob("*.joblib") if p.name != model_path.name)
    if others:
        raise SystemExit(f"Unexpected extra models in the source folder: {others}")
    for task in args.tasks:
        for needed in (TASKS[task].data_root / "val_split.csv", TASKS[task].logdistance_per_sample(args.seed)):
            if not needed.is_file():
                raise SystemExit(f"Missing input, nothing was started: {needed}")
    work = require_new_dir(args.work_dir, "Replay folder")
    started = time.time()
    report: Dict[str, Any] = {
        "purpose": "archived model replayed on rebuilt maps",
        "model": rel(model_path), "method": args.method, "seed": args.seed, "rate": RATE,
        "subset_rule": f"positions S{POSITIONS[0]} and S{POSITIONS[1]} of every building/antenna/frequency group",
        "tolerance_db": args.tolerance_db, "environment": environment_record(),
    }
    all_ok = True
    for task in args.tasks:
        spec = TASKS[task]
        folder = work / f"task{task}"
        folder.mkdir()
        val_ids = pd.read_csv(spec.data_root / "val_split.csv")["sample_id"].astype(str)
        ids = positions_subset(val_ids, POSITIONS)
        target_cfg = write_subset_inputs(task, target_config_path(task, args.seed), ids, folder,
                                         f"smoke_r3_replay_task{task}_seed{args.seed}")
        evaluate_transfer(
            source_run=args.source_run, target_config=target_cfg, out_dir=folder / "out",
            methods=[args.method], source_sparse_rate=RATE, sparse_rates=[RATE], sparse_seeds=[args.seed],
        )
        replay = read_per_sample(folder / "out" / "per_sample_metrics.csv", methods=[args.method], seed=args.seed)
        archived = read_per_sample(spec.logdistance_per_sample(args.seed), methods=[args.method], seed=args.seed)
        archived = archived.loc[archived["sample_id"].astype(str).isin(set(ids))]
        cmp = compare_metric_tables(archived, replay, keys=["sample_id"], float_tolerance=args.tolerance_db)
        cmp["maps"] = len(ids)
        cmp["archived_source"] = rel(spec.logdistance_per_sample(args.seed))
        report[f"task{task}"] = cmp
        all_ok &= cmp["ok"]
        print(f"[replay task {task}] {len(ids)} maps: {'OK' if cmp['ok'] else 'FAIL'} "
              f"(max difference {cmp['max_abs_difference']:.3g} dB)", flush=True)
        write_json(work / "report.json", report)
    report["all_ok"] = bool(all_ok)
    report["duration_minutes"] = round((time.time() - started) / 60.0, 1)
    write_json(work / "report.json", report)
    print(("REPLAY MATCHES THE ARCHIVED RESULTS" if all_ok else "REPLAY DIFFERS") + f"  -> {rel(work / 'report.json')}")
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
