"""Final source refits and frozen U-Net evaluation; no held-out tuning."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path

try:
    import fcntl
except ImportError:  # not available on Windows; the run lock is skipped there
    fcntl = None

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from scripts.analysis.run_neural_unet_selection import (
    arrays, digest, normalization, predict, prepare, save_checkpoint, save_json, train_epoch,
)
import numpy as np
import pandas as pd
import torch
import yaml
from wallpath_pi.data.dataset import WallPathManifest
from wallpath_pi.evaluation.metrics import compute_metrics
from wallpath_pi.models.unet import ReconstructionUNet
from wallpath_pi.training.pipeline import _prepare_sample
from wallpath_pi.utils.config import load_config


def aggregate(rows: pd.DataFrame, output: Path) -> None:
    metrics = [name for name in rows.columns if name not in {"method", "sample_id", "scene_id", "task", "seed", "sparse_rate", "source_rate", "retrained"}]
    rows.groupby(["task", "method", "seed", "sparse_rate"])[metrics].mean().reset_index().to_csv(output / "summary.csv", index=False)
    rows.groupby(["task", "method", "scene_id", "seed", "sparse_rate"])[metrics].mean().reset_index().to_csv(output / "per_building.csv", index=False)


def features_for_sample(prep) -> np.ndarray:
    table = prep.feature_table
    features = np.zeros((table.X.shape[1] + 1, *prep.sample.shape), dtype=np.float32)
    features[:-1, table.valid_mask] = table.X.T
    features[-1] = prep.sparse_mask
    return features


def evaluate(models: dict, manifest: WallPathManifest, config: dict, settings: dict, seed: int, rate: float, task: int, output: Path, root_output: Path, device=None) -> None:
    output.mkdir(parents=True, exist_ok=True)
    if (output / "complete.json").exists():
        return
    partial = output / "per_sample_metrics.partial.csv"
    rows = pd.read_csv(partial).to_dict("records") if partial.exists() else []
    done = {row["sample_id"] for row in rows}
    expected_methods = set(models) | {f"{name}_anchor_bias" for name in models} | {"multi_wall", "multi_wall_residual_idw"}
    if rows:
        prior = pd.DataFrame(rows)
        if prior.duplicated(["sample_id", "method"]).any() or any(set(group.method) != expected_methods for _, group in prior.groupby("sample_id")):
            raise ValueError("Incomplete or duplicate resumed neural map rows")
    device = device or torch.device("cuda")
    networks = {}
    for method, payload in models.items():
        network = ReconstructionUNet(len(payload["mean"]), settings["width"]).to(device)
        network.load_state_dict(payload["state_dict"])
        networks[method] = network
    for index, sample in enumerate(manifest.iter_samples()):
        if sample.sample_id in done:
            continue
        prep = _prepare_sample(sample, config, rate, seed)
        features = features_for_sample(prep)
        if [*prep.feature_table.feature_names, "anchor_mask"] != next(iter(models.values()))["feature_names"]:
            raise ValueError("Target feature schema differs from frozen source")
        predictions = {"multi_wall": prep.multi_wall_pred, "multi_wall_residual_idw": prep.multi_wall_residual_idw_pred}
        observed = getattr(prep, "observed_anchor_values", None)
        if observed is None:
            observed = prep.sample.path_loss[prep.sparse_mask]
        for method, network in networks.items():
            payload = models[method]
            estimate = predict(network, features, payload["mean"], payload["std"], payload["offset_db"], payload["scale_db"], device, settings["crop_size"])
            if method == "unet_residual":
                estimate += prep.multi_wall_pred
            predictions[method] = estimate
            bias = float(np.mean(observed - estimate[prep.sparse_mask]))
            predictions[f"{method}_anchor_bias"] = estimate + bias
        for method, estimate in predictions.items():
            if not np.isfinite(estimate[sample.valid_mask]).all():
                raise RuntimeError("Nonfinite neural prediction")
            metrics = compute_metrics(estimate, sample.path_loss, sample.valid_mask,
                sparse_mask=prep.sparse_mask, los_mask=prep.base_maps.los,
                wall_count=prep.base_maps.wall_count, wall_mask=sample.wall_mask,
                anchor_count=int(prep.sparse_mask.sum()), clip_min_db=config["clip_min_db"], clip_max_db=config["clip_max_db"])
            rows.append({"task": task, "method": method, "sample_id": sample.sample_id,
                "scene_id": sample.scene_id, "seed": seed, "sparse_rate": rate,
                "source_rate": settings["anchor_rate"], "retrained": False, **metrics})
        # Atomic per-map progress preserves expensive CPU preparation on restart.
        temporary = partial.with_suffix(".csv.tmp")
        pd.DataFrame(rows).to_csv(temporary, index=False)
        temporary.replace(partial)
        save_json(root_output / "status.json", {"state": "neural_frozen_evaluation", "task": task,
            "seed": seed, "target_rate": rate, "maps": index + 1, "total": len(manifest),
            "updated_at": time.strftime("%Y-%m-%dT%H:%M:%S")})
        if index % 25 == 0:
            print(f"[evaluate] task={task} seed={seed} rate={rate} maps={index+1}/{len(manifest)}", flush=True)
    frame = pd.DataFrame(rows)
    if len(frame) != len(manifest) * len(expected_methods):
        raise ValueError("Neural evaluation missing maps or methods")
    frame.to_csv(output / "per_sample_metrics.csv", index=False)
    aggregate(frame, output)
    if task == 3:
        subset = frame[frame.sample_id.str.contains("_Ant1_", regex=False)].copy()
        subset["task"] = 2
        subset.to_csv(output / "task2_per_sample_metrics.csv", index=False)
        # Separate source-like/frequency/antenna conditions; do not confuse Task2/3 overlap.
        frame["condition"] = np.where(frame.sample_id.str.contains("_Ant1_f1_", regex=False), "source_like",
            np.where(frame.sample_id.str.contains("_Ant1_", regex=False), "frequency_shift", "antenna_shift"))
        frame.groupby(["method", "condition"])[["non_anchor_rmse", "non_anchor_mae", "non_anchor_p90_ae"]].mean().to_csv(output / "conditions.csv")
    save_json(output / "complete.json", {"state": "completed", "maps": len(manifest), "methods": sorted(expected_methods), "source_weights_updated": False})
    del networks
    torch.cuda.empty_cache()


def run(config_path: Path, output: Path, phase: str = "all") -> None:
    settings = yaml.safe_load(config_path.read_text())
    selection_dir = ROOT / settings["selection_directory"]
    selection_protocol = json.loads((selection_dir / "protocol.json").read_text())
    selection = json.loads((selection_dir / "summary.json").read_text())
    if selection["state"] != "source_selection_completed":
        raise ValueError("Source-only selection incomplete")
    expected = {row["method"]: row["best_epoch"] for row in selection["methods"]}
    if expected != settings["selected_epochs"]:
        raise ValueError("Epoch recipe differs from source-only selection")
    for key in ("width", "crop_size", "anchor_rate", "target_scale_db", "learning_rate", "weight_decay"):
        if settings[key] != selection_protocol["settings"][key]:
            raise ValueError(f"Final recipe differs from selection: {key}")
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU required")
    device = torch.device("cuda")
    config = load_config(ROOT / settings["source_config"])
    data_root = (ROOT / config["data_root"]).resolve()
    config["data_root"] = str(data_root)
    config["_resolved_cache_root"] = str(ROOT / "data/processed/cache/revision_base_maps")
    tracked = [Path(__file__).resolve(), ROOT / "scripts/analysis/run_neural_unet_selection.py", *sorted((ROOT / "src").rglob("*.py"))]
    hashes = {str(path.relative_to(ROOT)): digest(path) for path in tracked}
    for name, value in selection_protocol["source_hashes"].items():
        if hashes.get(name) != value:
            raise ValueError(f"Selection compute source drift: {name}")
    identity = {"settings": settings, "source_hashes": hashes, "source_config": config["_full_config"],
        "selection_protocol_sha256": digest(selection_dir / "protocol.json"), "torch": torch.__version__}
    fingerprint = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
    protocol = output / "protocol.json"
    if protocol.exists() and json.loads(protocol.read_text())["fingerprint"] != fingerprint:
        raise ValueError("Final run source/settings changed; use a new directory")
    save_json(protocol, {**identity, "fingerprint": fingerprint, "selection": "B17-B20 source-only seed11",
        "final_source_buildings": list(range(1, 21)), "heldout_buildings": list(range(21, 26)),
        "lr_schedule": "Replay source-validation learning rates, identical recipe across final seeds"})
    frame = pd.read_csv(data_root / "manifest.csv")
    train = frame[frame.scene_id.isin([f"B{i}" for i in range(1, 21)])].copy()
    heldout = frame[frame.scene_id.isin([f"B{i}" for i in range(21, 26)])].copy()
    if len(train) != 1000 or len(heldout) != 250:
        raise ValueError("Unexpected Task1 split")
    train.to_csv(output / "source_train.csv", index=False)
    heldout.to_csv(output / "task1_heldout.csv", index=False)
    target_root = ROOT / "data/icassp2025_indoor_converted_task3_full"
    target = pd.read_csv(target_root / "manifest.csv")
    target = target[target.scene_id.isin(heldout.scene_id)].copy()
    if len(target) != 5550:
        raise ValueError("Unexpected Task3 held-out split")
    target.to_csv(output / "task3_heldout.csv", index=False)
    for seed in (settings["seeds"] if phase != "sensitivity" else []):
        local_settings = dict(settings, seed=seed)
        directory = output / f"seed{seed}"
        directory.mkdir(exist_ok=True)
        cache = directory / "feature_cache"
        if seed == selection_protocol["settings"]["seed"]:
            # Verify all source raster hashes before reusing the selection cache.
            for row in train.itertuples():
                if digest(data_root / row.scene_path) != selection_protocol["source_data_sha256"][row.sample_id]:
                    raise ValueError("Source raster differs from selection")
            cache = Path(selection_protocol["feature_cache"])
        model_files = {method: directory / f"{method}.pt" for method in settings["selected_epochs"]}
        if not all(path.exists() for path in model_files.values()):
            paths = prepare(WallPathManifest(output / "source_train.csv", data_root), config, cache, local_settings, output)
            mean, std, offsets = normalization(paths)
            feature_names = arrays(paths[0])["feature_names"].tolist()
            for method, epochs in settings["selected_epochs"].items():
                if model_files[method].exists():
                    continue
                torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
                model = ReconstructionUNet(len(mean), settings["width"]).to(device)
                optimizer = torch.optim.AdamW(model.parameters(), lr=settings["learning_rate"], weight_decay=settings["weight_decay"])
                rng = np.random.default_rng(seed)
                curve = pd.read_csv(selection_dir / f"{method}_curve.csv")
                # Each curve stores the LR *after* source validation, for the next epoch.
                lrs = [settings["learning_rate"], *curve.learning_rate.tolist()]
                last = directory / f"{method}_last.pt"
                start = 1
                if last.exists():
                    checkpoint = torch.load(last, map_location=device, weights_only=False)
                    if checkpoint["fingerprint"] != fingerprint:
                        raise ValueError("Final checkpoint fingerprint differs")
                    model.load_state_dict(checkpoint["state_dict"]); optimizer.load_state_dict(checkpoint["optimizer"])
                    rng.bit_generator.state = checkpoint["numpy_rng"]
                    torch.set_rng_state(checkpoint["torch_rng"].cpu())
                    torch.cuda.set_rng_state_all([state.cpu() for state in checkpoint["cuda_rng"]])
                    start = checkpoint["epoch"] + 1
                for epoch in range(start, epochs + 1):
                    for group in optimizer.param_groups:
                        group["lr"] = lrs[epoch - 1]
                    def progress(step, total):
                        save_json(output / "status.json", {"state": "final_neural_training", "seed": seed,
                            "method": method, "epoch": epoch, "epochs": epochs, "maps": step, "total": total,
                            "updated_at": time.strftime("%Y-%m-%dT%H:%M:%S")})
                        print(f"[refit] seed={seed} {method} epoch={epoch}/{epochs} maps={step}/{total}", flush=True)
                    loss = train_epoch(model, paths, optimizer, mean, std, offsets[method], local_settings,
                        method == "unet_residual", rng, device, progress)
                    save_checkpoint(last, {"state_dict": model.state_dict(), "optimizer": optimizer.state_dict(),
                        "epoch": epoch, "numpy_rng": rng.bit_generator.state, "torch_rng": torch.get_rng_state(),
                        "cuda_rng": torch.cuda.get_rng_state_all(), "fingerprint": fingerprint})
                    curve_path = directory / f"{method}_training_curve.csv"
                    history = pd.read_csv(curve_path).to_dict("records") if curve_path.exists() else []
                    history = [row for row in history if row["epoch"] < epoch]
                    history.append({"epoch": epoch, "training_mse_scaled": loss, "learning_rate": lrs[epoch - 1]})
                    pd.DataFrame(history).to_csv(curve_path, index=False)
                    print(f"[refit] seed={seed} {method} epoch={epoch} loss={loss:.6f}", flush=True)
                save_checkpoint(model_files[method], {"state_dict": {name: value.cpu() for name, value in model.state_dict().items()},
                    "mean": mean, "std": std, "offset_db": offsets[method], "scale_db": settings["target_scale_db"],
                    "feature_names": feature_names, "epochs": epochs, "seed": seed, "fingerprint": fingerprint})
                del model, optimizer
                torch.cuda.empty_cache()
        models = {method: torch.load(path, map_location="cpu", weights_only=False) for method, path in model_files.items()}
        frozen_hashes = {method: digest(path) for method, path in model_files.items()}
        evaluate(models, WallPathManifest(output / "task1_heldout.csv", data_root), config, settings, seed,
            settings["anchor_rate"], 1, directory / "task1", output)
        target_config = dict(config, data_root=str(target_root))
        # Complete central three-seed evidence before expensive rate sensitivity.
        evaluate(models, WallPathManifest(output / "task3_heldout.csv", target_root), target_config, settings, seed,
            settings["anchor_rate"], 3, directory / "task3_rate0.01", output)
        if frozen_hashes != {method: digest(path) for method, path in model_files.items()}:
            raise RuntimeError("Source checkpoint changed during transfer")
    if phase != "sensitivity":
        save_json(output / "central_complete.json", {"state": "completed", "seeds": settings["seeds"]})
    elif not (output / "central_complete.json").exists():
        raise ValueError("Central neural evaluation must finish before sensitivity")
    if phase == "central":
        save_json(output / "status.json", {"state": "central_completed_sensitivity_queued"})
        return
    for seed in settings["seeds"]:
        directory = output / f"seed{seed}"
        models = {method: torch.load(directory / f"{method}.pt", map_location="cpu", weights_only=False) for method in settings["selected_epochs"]}
        for rate in settings["target_rates"]:
            if rate == settings["anchor_rate"]:
                continue
            evaluate(models, WallPathManifest(output / "task3_heldout.csv", target_root), dict(config, data_root=str(target_root)),
                settings, seed, rate, 3, directory / f"task3_rate{rate:g}", output)
    save_json(output / "status.json", {"state": "completed", "updated_at": time.strftime("%Y-%m-%dT%H:%M:%S")})


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "configs/config_neural_unet_final.yaml")
    parser.add_argument("--out-dir", type=Path, default=ROOT / "results/neural_unet")
    parser.add_argument("--phase", choices=["central", "sensitivity", "all"], default="all")
    args = parser.parse_args()
    output = args.out_dir.resolve(); output.mkdir(parents=True, exist_ok=True)
    with (output / "run.lock").open("w") as lock:
        if fcntl is not None:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        save_json(output / "status.json", {"state": "preflight", "pid": os.getpid()})
        try:
            run(args.config, output, args.phase)
        except Exception as error:
            save_json(output / "status.json", {"state": "failed", "error": str(error)})
            raise


if __name__ == "__main__":
    main()
