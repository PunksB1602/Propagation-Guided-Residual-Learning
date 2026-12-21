from __future__ import annotations

from pathlib import Path

from wallpath_pi.data.splits import make_scene_disjoint_split
from wallpath_pi.data.synthetic import generate_synthetic_dataset
from wallpath_pi.training.pipeline import run_experiment
from wallpath_pi.utils.config import load_config


def _build_config(tmp_path: Path, *, export_npz: bool) -> dict:
    """A tiny baseline-only experiment config over fresh synthetic data."""
    cfg = load_config(Path("configs/config.yaml"))

    data_root = tmp_path / "data"
    synth_cfg = dict(cfg["synthetic"])
    synth_cfg.update({"num_scenes": 3, "samples_per_scene": 1, "image_size": 16, "overwrite": True})
    generate_synthetic_dataset(data_root, synth_cfg)
    make_scene_disjoint_split(
        input_csv=data_root / "manifest.csv",
        train_out=data_root / "train_split.csv",
        val_out=data_root / "val_split.csv",
        meta_out=data_root / "split_meta.json",
        group_column="scene_id",
        val_ratio=0.34,
        seed=7,
    )

    cfg["data_root"] = str(data_root)
    cfg["results_root"] = str(tmp_path / "results")
    cfg["train_csv"] = "train_split.csv"
    cfg["val_csv"] = "val_split.csv"
    cfg["eval_csv"] = "val_split.csv"
    cfg["repo_root"] = str(tmp_path)
    # Baseline-only methods keep the run fast (no forest training needed) while
    # still producing a non-empty primary evaluation payload to export.
    cfg["methods"] = ["multi_wall", "idw"]
    cfg["primary_method"] = "multi_wall"
    cfg["sparse_rates"] = [0.05]
    cfg["sparse_seeds"] = [11]
    cfg["min_anchors"] = 4
    cfg["cache_features"] = False
    cfg["experiment_name"] = "export_gating_test"

    eval_cfg = dict(cfg.get("evaluation", {}) or {})
    eval_cfg["export_npz"] = export_npz
    eval_cfg["primary_sparse_rate"] = 0.05
    eval_cfg["primary_sparse_seed"] = 11
    cfg["evaluation"] = eval_cfg
    return cfg


def test_export_npz_false_does_not_write_npz(tmp_path):
    cfg = _build_config(tmp_path, export_npz=False)
    run_dir = run_experiment(cfg)
    assert not (run_dir / "eval_outputs_primary.npz").exists()


def test_export_npz_true_writes_npz(tmp_path):
    cfg = _build_config(tmp_path, export_npz=True)
    run_dir = run_experiment(cfg)
    assert (run_dir / "eval_outputs_primary.npz").exists()
