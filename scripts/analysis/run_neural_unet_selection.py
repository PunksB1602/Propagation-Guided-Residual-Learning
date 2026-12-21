"""Resumable, source-only matched U-Net model-selection experiment."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import hashlib
import json
import os
import multiprocessing
import sys
import time
from pathlib import Path
from typing import Sequence

try:
    import fcntl
except ImportError:  # not available on Windows; the run lock is skipped there
    fcntl = None

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import numpy as np
import pandas as pd
import torch
import yaml

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from wallpath_pi.data.dataset import SceneSample, WallPathManifest, load_scene_npz
from wallpath_pi.evaluation.metrics import compute_metrics
from wallpath_pi.models.unet import ReconstructionUNet
from wallpath_pi.training.pipeline import _prepare_sample
from wallpath_pi.utils.config import load_config


def digest(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def save_json(path: Path, value: dict) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def save_checkpoint(path: Path, value: dict) -> None:
    temporary = path.with_suffix(".pt.tmp")
    torch.save(value, temporary)
    temporary.replace(path)


def source_partition(frame: pd.DataFrame, settings: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    train = {f"B{i}" for i in settings["training_buildings"]}
    valid = {f"B{i}" for i in settings["validation_buildings"]}
    permitted = {f"B{i}" for i in range(1, 21)}
    if not train or not valid or train & valid or not (train | valid) <= permitted:
        raise ValueError("Selection requires disjoint training/validation within B1-B20")
    if frame["sample_id"].duplicated().any():
        raise ValueError("Duplicate source sample identifiers")
    if not (train | valid) <= set(frame["scene_id"]):
        raise ValueError("A requested source building is missing")
    return frame[frame.scene_id.isin(train)].copy(), frame[frame.scene_id.isin(valid)].copy()


def arrays(path: Path) -> dict:
    with np.load(path, allow_pickle=False) as payload:
        return {name: payload[name] for name in payload.files}


def prepare_one(sample: SceneSample, config: dict, cache: Path, settings: dict) -> Path:
    path = cache / f"{sample.sample_id}.npz"
    if not path.exists():
        prep = _prepare_sample(sample, config, settings["anchor_rate"], settings["seed"])
        table = prep.feature_table
        features = np.zeros((table.X.shape[1] + 1, *sample.shape), dtype=np.float32)
        features[:-1, table.valid_mask] = table.X.T
        features[-1] = prep.sparse_mask.astype(np.float32)
        temporary = path.with_suffix(".npz.tmp")
        with temporary.open("wb") as stream:
            np.savez_compressed(stream, features=features, target=sample.path_loss,
                baseline=prep.multi_wall_pred, idw=prep.multi_wall_residual_idw_pred,
                valid=sample.valid_mask, anchors=prep.sparse_mask,
                feature_names=np.asarray([*table.feature_names, "anchor_mask"]),
                scene_id=sample.scene_id, sample_id=sample.sample_id)
        temporary.replace(path)
    return path


def prepare_row(row: dict, root: str, config: dict, cache: Path, settings: dict) -> Path:
    sample = load_scene_npz(Path(root) / row["scene_path"], row)
    return prepare_one(sample, config, cache, settings)


def prepare(manifest: WallPathManifest | Sequence[SceneSample], config: dict, cache: Path, settings: dict, output: Path) -> list[Path]:
    cache.mkdir(parents=True, exist_ok=True)
    workers = int(settings.get("prepare_workers", 1))
    if workers < 1:
        raise ValueError("prepare_workers must be positive")
    if isinstance(manifest, WallPathManifest) and workers > 1:
        rows = manifest.df.to_dict("records")
        paths = [cache / f"{row['sample_id']}.npz" for row in rows]
        pending = [row for row, path in zip(rows, paths) if not path.exists()]
        ready = len(paths) - len(pending)
        def report():
            save_json(output / "status.json", {"state": "preparing_source_features",
                "maps_ready": ready, "maps_total": len(paths), "cpu_workers": workers,
                "updated_at": time.strftime("%Y-%m-%dT%H:%M:%S")})
            print(f"[cache] {ready}/{len(paths)} workers={workers}", flush=True)
        report()
        # Linux fork shares the large imported libraries. Workers perform only
        # CPU feature construction and never access CUDA or model training.
        # Windows has no fork, so the default start method is used there.
        start = "fork" if "fork" in multiprocessing.get_all_start_methods() else None
        with ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context(start)) as pool:
            futures = [pool.submit(prepare_row, row, str(manifest.data_root), config, cache, settings) for row in pending]
            for future in as_completed(futures):
                future.result()
                ready += 1
                report()
        return paths
    paths = []
    samples = manifest.iter_samples() if isinstance(manifest, WallPathManifest) else manifest
    for index, sample in enumerate(samples):
        path = prepare_one(sample, config, cache, settings)
        paths.append(path)
        if index % 25 == 0 or index + 1 == len(manifest):
            save_json(output / "status.json", {"state": "preparing_source_features",
                "maps_ready": index + 1, "maps_total": len(manifest), "updated_at": time.strftime("%Y-%m-%dT%H:%M:%S")})
            print(f"[cache] {index + 1}/{len(manifest)} {sample.sample_id}", flush=True)
    return paths


def normalization(paths: list[Path]) -> tuple[np.ndarray, np.ndarray, dict]:
    total = squares = None
    count = 0
    targets = {"unet_direct": [], "unet_residual": []}
    for path in paths:
        data = arrays(path)
        mask = data["valid"] & ~data["anchors"]
        values = data["features"][:, data["valid"]][:, ::64].astype(np.float64)
        if total is None:
            total = np.zeros(values.shape[0]); squares = np.zeros(values.shape[0])
        total += values.sum(axis=1); squares += (values * values).sum(axis=1)
        count += values.shape[1]
        targets["unet_direct"].append(data["target"][mask][::64])
        targets["unet_residual"].append((data["target"] - data["baseline"])[mask][::64])
    if not count or total is None or squares is None:
        raise ValueError("No valid source training pixels for normalization")
    mean = total / count
    std = np.maximum(np.sqrt(np.maximum(squares / count - mean * mean, 0)), 1.0)
    offsets = {name: float(np.concatenate(values).astype(np.float64).mean()) for name, values in targets.items()}
    return mean.astype(np.float32), std.astype(np.float32), offsets


def train_epoch(model, paths, optimizer, mean, std, offset, settings, residual, rng, device, progress=None) -> float:
    model.train()
    losses = []
    for step, index in enumerate(rng.permutation(len(paths)), 1):
        data = arrays(paths[index])
        height, width = data["target"].shape
        crop = settings["crop_size"]
        y = int(rng.integers(max(1, height - crop + 1)))
        x = int(rng.integers(max(1, width - crop + 1)))
        region = (slice(y, min(height, y + crop)), slice(x, min(width, x + crop)))
        features = (data["features"][(slice(None), *region)] - mean[:, None, None]) / std[:, None, None]
        target = data["target"][region].copy()
        if residual:
            target -= data["baseline"][region]
        target = (target - offset) / settings["target_scale_db"]
        mask = (data["valid"] & ~data["anchors"])[region]
        if not mask.any():
            continue
        inputs = torch.from_numpy(features.copy()).unsqueeze(0).to(device)
        labels = torch.from_numpy(target.copy()).unsqueeze(0).unsqueeze(0).to(device)
        valid = torch.from_numpy(mask.copy()).unsqueeze(0).unsqueeze(0).to(device)
        optimizer.zero_grad(set_to_none=True)
        prediction = model(inputs)
        loss = torch.nn.functional.mse_loss(prediction[valid], labels[valid])
        if not torch.isfinite(loss):
            raise RuntimeError("Nonfinite training loss")
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        optimizer.step()
        losses.append(float(loss.detach()))
        if progress and (step % 100 == 0 or step == len(paths)):
            progress(step, len(paths))
    if not losses:
        raise ValueError("No non-anchor training pixels")
    return float(np.mean(losses))


def predict(model, features, mean, std, offset, scale, device, tile_size=256) -> np.ndarray:
    model.eval()
    height, width = features.shape[-2:]
    sums = np.zeros((height, width), dtype=np.float64)
    counts = np.zeros((height, width), dtype=np.float64)
    starts = lambda length: sorted(set([*range(0, max(1, length - tile_size + 1), tile_size // 2), max(0, length - tile_size)]))
    with torch.inference_mode():
        for y in starts(height):
            for x in starts(width):
                region = (slice(y, min(y + tile_size, height)), slice(x, min(x + tile_size, width)))
                tile = (features[(slice(None), *region)] - mean[:, None, None]) / std[:, None, None]
                value = model(torch.from_numpy(tile.copy()).unsqueeze(0).to(device))[0, 0].cpu().numpy()
                sums[region] += value * scale + offset
                counts[region] += 1
    if not (counts > 0).all():
        raise RuntimeError("Incomplete tiled prediction")
    return (sums / counts).astype(np.float32)


def validate(model, paths, mean, std, offset, settings, residual, device) -> tuple[float, list[dict]]:
    rows = []
    for path in paths:
        data = arrays(path)
        estimate = predict(model, data["features"], mean, std, offset, settings["target_scale_db"], device, settings["crop_size"])
        if residual:
            estimate += data["baseline"]
        metrics = compute_metrics(estimate, data["target"], data["valid"], sparse_mask=data["anchors"], anchor_count=int(data["anchors"].sum()))
        rows.append({"sample_id": str(data["sample_id"]), "scene_id": str(data["scene_id"]), **metrics})
    return float(np.mean([row["non_anchor_rmse"] for row in rows])), rows


def run(settings_path: Path, output: Path, reuse_cache: Path | None = None) -> None:
    settings = yaml.safe_load(settings_path.read_text())
    if set(settings["methods"]) != {"unet_direct", "unet_residual"}:
        raise ValueError("The matched selection requires direct and residual methods")
    if not 0 < settings["anchor_rate"] < 1 or settings["target_scale_db"] <= 0:
        raise ValueError("Invalid anchor rate or target scale")
    if settings["crop_size"] < 32 or not 1 <= settings["min_epochs"] <= settings["max_epochs"]:
        raise ValueError("Invalid crop size or epoch limits")
    if not torch.cuda.is_available():
        raise RuntimeError("A working CUDA GPU is required")
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    device = torch.device("cuda")
    config = load_config(ROOT / settings["source_config"])
    data_root = (ROOT / config["data_root"]).resolve()
    config["data_root"] = str(data_root)
    config["cache_root"] = str(ROOT / "data/processed/cache/revision_base_maps")
    config["_resolved_cache_root"] = config["cache_root"]
    frame = pd.read_csv(data_root / "manifest.csv")
    training, validation = source_partition(frame, settings)
    source = pd.concat((training, validation), ignore_index=True)
    tracked = [Path(__file__).resolve()]
    tracked += sorted((ROOT / "src").rglob("*.py"))
    identity = {"settings": settings, "source_config": config["_full_config"],
        "source_hashes": {str(path.relative_to(ROOT)): digest(path) for path in tracked},
        "source_manifest_sha256": hashlib.sha256(source.to_csv(index=False).encode()).hexdigest(),
        "source_data_sha256": {str(row.sample_id): digest(data_root / row.scene_path) for row in source.itertuples()},
        "packages": {"torch": torch.__version__, "numpy": np.__version__, "pandas": pd.__version__}}
    fingerprint = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
    cache = output / "feature_cache"
    if reuse_cache is not None:
        previous = json.loads((reuse_cache / "protocol.json").read_text())
        old_settings = {key: value for key, value in previous["settings"].items() if key != "prepare_workers"}
        new_settings = {key: value for key, value in settings.items() if key != "prepare_workers"}
        if old_settings != new_settings:
            raise ValueError("Cached feature scientific settings differ")
        for key in ("source_config", "source_data_sha256", "source_manifest_sha256", "packages"):
            if previous[key] != identity[key]:
                raise ValueError(f"Cached feature provenance differs: {key}")
        for name, value in identity["source_hashes"].items():
            if name.startswith("src/") and previous["source_hashes"].get(name) != value:
                raise ValueError(f"Cached feature source differs: {name}")
        cache = reuse_cache / "feature_cache"
    protocol = output / "protocol.json"
    if protocol.exists() and json.loads(protocol.read_text())["fingerprint"] != fingerprint:
        raise ValueError("Selection inputs, code, or settings changed; use a new output directory")
    save_json(protocol, {**identity, "fingerprint": fingerprint,
        "architecture": "U-Net adaptation, four downsampling levels, GroupNorm, linear regression head",
        "selection_metric": "mean per-map non-anchor RMSE on B17-B20",
        "heldout_or_transfer_evaluation": False, "gpu": torch.cuda.get_device_name(),
        "training_maps": len(training), "validation_maps": len(validation),
        "feature_cache": str(cache), "reused_cache_protocol": str(reuse_cache) if reuse_cache else None})
    training.to_csv(output / "training.csv", index=False)
    validation.to_csv(output / "validation.csv", index=False)
    source.to_csv(output / "source.csv", index=False)
    paths = prepare(WallPathManifest(output / "source.csv", data_root), config, cache, settings, output)
    train_ids = set(training.sample_id)
    training_paths = [path for path in paths if path.stem in train_ids]
    validation_paths = [path for path in paths if path.stem not in train_ids]
    mean, std, offsets = normalization(training_paths)
    names = arrays(paths[0])["feature_names"].tolist()
    baseline_rows = []
    for path in validation_paths:
        data = arrays(path)
        for method, key in (("multi_wall", "baseline"), ("multi_wall_residual_idw", "idw")):
            metrics = compute_metrics(data[key], data["target"], data["valid"], sparse_mask=data["anchors"])
            baseline_rows.append({"method": method, "sample_id": path.stem, **metrics})
    pd.DataFrame(baseline_rows).to_csv(output / "validation_classical_baselines.csv", index=False)
    summary = []
    for method in settings["methods"]:
        complete = output / f"{method}_complete.json"
        if complete.exists():
            summary.append(json.loads(complete.read_text())); continue
        torch.manual_seed(settings["seed"])
        torch.cuda.manual_seed_all(settings["seed"])
        model = ReconstructionUNet(len(mean), settings["width"]).to(device)
        optimizer = torch.optim.AdamW(model.parameters(), lr=settings["learning_rate"], weight_decay=settings["weight_decay"])
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, factor=0.5, patience=3, min_lr=1e-6)
        rng = np.random.default_rng(settings["seed"])
        last = output / f"{method}_last.pt"
        start, best, best_epoch, curve = 1, float("inf"), 0, []
        if last.exists():
            checkpoint = torch.load(last, map_location=device, weights_only=False)
            model.load_state_dict(checkpoint["state_dict"])
            optimizer.load_state_dict(checkpoint["optimizer"])
            scheduler.load_state_dict(checkpoint["scheduler"])
            rng.bit_generator.state = checkpoint["numpy_rng"]
            torch.set_rng_state(checkpoint["torch_rng"].cpu())
            torch.cuda.set_rng_state_all([state.cpu() for state in checkpoint["cuda_rng"]])
            start, best, best_epoch, curve = checkpoint["epoch"] + 1, checkpoint["best"], checkpoint["best_epoch"], checkpoint["curve"]
        residual = method == "unet_residual"
        elapsed = sum(row["seconds"] for row in curve)
        torch.cuda.reset_peak_memory_stats()
        for epoch in range(start, settings["max_epochs"] + 1):
            if epoch > settings["min_epochs"] and epoch - 1 - best_epoch >= settings["patience"]:
                break
            def progress(step, total):
                save_json(output / "status.json", {"state": "source_training", "method": method,
                    "epoch": epoch, "maps": step, "total": total, "updated_at": time.strftime("%Y-%m-%dT%H:%M:%S")})
                print(f"[{method}] epoch={epoch} maps={step}/{total}", flush=True)
            progress(0, len(training_paths))
            started = time.monotonic()
            loss = train_epoch(model, training_paths, optimizer, mean, std, offsets[method], settings, residual, rng, device, progress)
            save_json(output / "status.json", {"state": "source_validation", "method": method, "epoch": epoch})
            score, rows = validate(model, validation_paths, mean, std, offsets[method], settings, residual, device)
            if not np.isfinite(score):
                raise RuntimeError("Nonfinite source-validation score")
            scheduler.step(score)
            seconds = time.monotonic() - started
            elapsed += seconds
            curve.append({"epoch": epoch, "training_mse_scaled": loss, "validation_non_anchor_rmse_db": score,
                "learning_rate": optimizer.param_groups[0]["lr"], "seconds": seconds})
            payload = {"state_dict": model.state_dict(), "mean": mean, "std": std,
                "offset_db": offsets[method], "scale_db": settings["target_scale_db"], "feature_names": names,
                "fingerprint": fingerprint, "method": method, "settings": settings}
            if score < best:
                best, best_epoch = score, epoch
                save_checkpoint(output / f"{method}_best.pt", {**payload, "epoch": epoch, "validation_non_anchor_rmse_db": score})
                pd.DataFrame(rows).to_csv(output / f"{method}_best_validation_metrics.csv", index=False)
            save_checkpoint(last, {**payload, "optimizer": optimizer.state_dict(), "scheduler": scheduler.state_dict(),
                "epoch": epoch, "best": best, "best_epoch": best_epoch, "curve": curve,
                "numpy_rng": rng.bit_generator.state, "torch_rng": torch.get_rng_state(), "cuda_rng": torch.cuda.get_rng_state_all()})
            pd.DataFrame(curve).to_csv(output / f"{method}_curve.csv", index=False)
            print(f"[{method}] epoch={epoch} val_non_anchor_rmse={score:.4f} best={best:.4f} seconds={seconds:.1f}", flush=True)
        result = {"method": method, "best_epoch": best_epoch, "best_validation_non_anchor_rmse_db": best,
            "epochs_completed": len(curve), "hit_epoch_limit": len(curve) == settings["max_epochs"],
            "parameters": sum(parameter.numel() for parameter in model.parameters()), "training_validation_seconds": elapsed,
            "peak_gpu_allocated_bytes": torch.cuda.max_memory_allocated(), "heldout_evaluated": False}
        save_json(complete, result)
        summary.append(result)
        del model, optimizer, scheduler
        torch.cuda.empty_cache()
    save_json(output / "summary.json", {"state": "source_selection_completed", "methods": summary,
        "next_step": "Inspect source convergence, freeze final settings, then refit B1-B20 before held-out evaluation"})
    save_json(output / "status.json", {"state": "source_selection_completed", "updated_at": time.strftime("%Y-%m-%dT%H:%M:%S")})


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "configs/config_neural_unet_selection.yaml")
    parser.add_argument("--out-dir", type=Path, default=ROOT / "results/neural_unet_selection")
    parser.add_argument("--reuse-cache", type=Path, help="Prior selection directory; verify provenance before reusing features")
    arguments = parser.parse_args()
    output = arguments.out_dir.resolve()
    output.mkdir(parents=True, exist_ok=True)
    with (output / "run.lock").open("w") as lock:
        try:
            if fcntl is not None:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise SystemExit("A selection process is already using this output directory")
        save_json(output / "status.json", {"state": "preflight", "pid": os.getpid()})
        try:
            run(arguments.config.resolve(), output, arguments.reuse_cache.resolve() if arguments.reuse_cache else None)
        except Exception as error:
            save_json(output / "status.json", {"state": "failed", "error": str(error)})
            raise


if __name__ == "__main__":
    main()
