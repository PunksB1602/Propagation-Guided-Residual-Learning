"""Pinned author RadioWNet, adapted to measurement-assisted indoor reconstruction."""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import sys
import time

try:
    import fcntl
except ImportError:  # not available on Windows; the run lock is skipped there
    fcntl = None

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from scripts.analysis.run_neural_unet_selection import digest, save_checkpoint, save_json, source_partition
import numpy as np
import pandas as pd
import torch
from torch.nn import functional as F
import yaml
from wallpath_pi.data.dataset import WallPathManifest
from wallpath_pi.data.sparse import make_sparse_mask
from wallpath_pi.evaluation.metrics import compute_metrics


UPSTREAM = ROOT / "third_party/RadioUNet"


def check_deadline():
    deadline = os.environ.get("WPPI_REVIEW_DEADLINE")
    if deadline and time.time() >= float(deadline):
        raise TimeoutError("48-hour budget reached; saved work is incomplete")


def load_author_model(channels: int = 5, phase: str = "firstU"):
    specification = importlib.util.spec_from_file_location("pinned_radiounet_modules", UPSTREAM / "lib/modules.py")
    if specification is None or specification.loader is None:
        raise RuntimeError("Cannot load pinned author module")
    module = importlib.util.module_from_spec(specification)
    specification.loader.exec_module(module)
    return module.RadioWNet(inputs=channels, phase=phase)


def encode(sample, settings: dict, seed: int) -> dict:
    mask = make_sparse_mask(sample.valid_mask, sampling_rate=settings["anchor_rate"],
        seed=seed, sample_id=sample.sample_id, min_points=settings["min_anchors"])
    gain = settings["gain_reference_db"] - sample.path_loss
    sparse = np.zeros(sample.shape, dtype=np.float32)
    sparse[mask] = gain[mask]
    transmitter = np.zeros(sample.shape, dtype=np.float32)
    x, y = np.rint(sample.tx_xy).astype(int)
    # Official release has a few off-raster TX coordinates; project onto border
    # for this raster-only author input adapter, documenting the information loss.
    transmitter[np.clip(y, 0, sample.shape[0]-1), np.clip(x, 0, sample.shape[1]-1)] = 1
    if sample.reflectance is None or sample.transmittance is None:
        raise ValueError("Published indoor adapter requires both structural channels")
    inputs = np.stack((sample.reflectance / settings["structural_scale"], sample.transmittance / settings["structural_scale"], transmitter, sparse, mask.astype(np.float32))).astype(np.float32)
    if not np.isfinite(inputs).all():
        raise ValueError("Nonfinite published-baseline inputs")
    return {"features": inputs, "gain": gain, "target": sample.path_loss,
        "valid": sample.valid_mask, "anchors": mask, "scene_id": sample.scene_id,
        "sample_id": sample.sample_id}


def read(path: Path) -> dict:
    with np.load(path, allow_pickle=False) as payload:
        return {name: payload[name] for name in payload.files}


def cache_source(manifest, settings, seed, cache, output):
    cache.mkdir(parents=True, exist_ok=True)
    paths = []
    for index, sample in enumerate(manifest.iter_samples()):
        check_deadline()
        path = cache / f"{sample.sample_id}.npz"
        if not path.exists():
            data = encode(sample, settings, seed)
            temporary = path.with_suffix(".npz.tmp")
            with temporary.open("wb") as stream:
                np.savez_compressed(stream, **data)
            temporary.replace(path)
        paths.append(path)
        if index % 50 == 0:
            save_json(output / "status.json", {"state": "caching_source", "seed": seed, "maps": index+1, "total": len(manifest)})
    return paths


def forward(model, inputs):
    height, width = inputs.shape[-2:]
    padded = F.pad(inputs, (0, (-width) % 64, 0, (-height) % 64))
    return [value[..., :height, :width] for value in model(padded)]


def train_epoch(model, paths, optimizer, settings, rng, stage, device):
    model.train()
    losses = []
    for index in rng.permutation(len(paths)):
        check_deadline()
        data = read(paths[index])
        height, width = data["gain"].shape
        size = settings["crop_size"]
        y = int(rng.integers(max(1, height-size+1))); x = int(rng.integers(max(1, width-size+1)))
        region = (slice(y, min(y+size, height)), slice(x, min(x+size, width)))
        inputs = torch.from_numpy(data["features"][(slice(None), *region)].copy()).unsqueeze(0).to(device)
        target = torch.from_numpy(data["gain"][region].copy()).unsqueeze(0).unsqueeze(0).to(device)
        valid = torch.from_numpy(data["valid"][region].copy()).unsqueeze(0).unsqueeze(0).to(device)
        if not bool(valid.any()):
            continue
        optimizer.zero_grad(set_to_none=True)
        prediction = forward(model, inputs)[stage]
        # Dense valid-pixel MSE follows the authors' dense stage training.
        loss = F.mse_loss(prediction[valid], target[valid])
        if not bool(torch.isfinite(loss)):
            raise RuntimeError("Nonfinite RadioWNet training loss")
        loss.backward(); optimizer.step()
        losses.append(float(loss.detach()))
    if not losses:
        raise ValueError("No valid training crops")
    return float(np.mean(losses))


def prediction(model, data, stage, device, size=256):
    height, width = data["target"].shape
    sums = np.zeros((height, width), dtype=np.float64); counts = np.zeros_like(sums)
    starts = lambda n: sorted(set([*range(0, max(1, n-size+1), size//2), max(0, n-size)]))
    model.eval()
    with torch.inference_mode():
        for y in starts(height):
            for x in starts(width):
                region = (slice(y, min(y+size, height)), slice(x, min(x+size, width)))
                inputs = torch.from_numpy(data["features"][(slice(None), *region)].copy()).unsqueeze(0).to(device)
                gain = forward(model, inputs)[stage][0, 0].cpu().numpy()
                sums[region] += gain; counts[region] += 1
    if not (counts > 0).all():
        raise RuntimeError("Uncovered prediction pixels")
    return (sums / counts).astype(np.float32)


def validate(model, paths, settings, stage, device):
    rows = []
    for path in paths:
        check_deadline()
        data = read(path)
        estimate = settings["gain_reference_db"] - prediction(model, data, stage, device, settings["crop_size"])
        if not np.isfinite(estimate[data["valid"]]).all():
            raise RuntimeError("Nonfinite RadioWNet prediction")
        rows.append({"sample_id": path.stem, **compute_metrics(estimate, data["target"], data["valid"], sparse_mask=data["anchors"])})
    return float(np.mean([row["non_anchor_rmse"] for row in rows])), rows


def fit(model, paths, settings, stage, epochs, seed, directory, device, validation=None, resume_selection=False):
    directory.mkdir(parents=True, exist_ok=True)
    last = directory / "last.pt"; completed = directory / "complete.json"
    model.phase = "firstU" if stage == 0 else "secondU"
    if completed.exists() and not (resume_selection and validation is not None and json.loads(completed.read_text()).get("hit_selection_epoch_limit")):
        payload = torch.load(directory / "best.pt", map_location=device, weights_only=False)
        model.load_state_dict(payload["state_dict"])
        return json.loads(completed.read_text())["selected_epoch"]
    # Authors' stage detach boundaries retained; only active stage parameters optimized.
    for name, parameter in model.named_parameters():
        parameter.requires_grad_(name.startswith("W") == (stage == 1))
    optimizer = torch.optim.Adam([p for p in model.parameters() if p.requires_grad], lr=settings["learning_rate"])
    rng = np.random.default_rng(seed)
    start, best, selected, curve = 1, float("inf"), 0, []
    if last.exists():
        payload = torch.load(last, map_location=device, weights_only=False)
        model.load_state_dict(payload["state_dict"]); optimizer.load_state_dict(payload["optimizer"])
        rng.bit_generator.state = payload["rng"]
        start, best, selected, curve = payload["epoch"]+1, payload["best"], payload["selected"], payload["curve"]
    for epoch in range(start, epochs+1):
        if validation is not None and epoch > settings.get("selection_min_epochs", epochs) and epoch-1-selected >= settings.get("selection_patience", epochs):
            break
        check_deadline()
        lr = settings["learning_rate"] * settings["lr_gamma"] ** ((epoch-1)//settings["lr_step"])
        for group in optimizer.param_groups: group["lr"] = lr
        save_json(directory / "status.json", {"state": "training", "stage": stage+1, "epoch": epoch, "epochs": epochs, "seed": seed})
        started = time.monotonic()
        loss = train_epoch(model, paths, optimizer, settings, rng, stage, device)
        score, rows = validate(model, validation, settings, stage, device) if validation is not None else (None, [])
        curve.append({"epoch": epoch, "train_crop_mse_db2": loss, "validation_non_anchor_rmse": score, "lr": lr, "seconds": time.monotonic()-started})
        if validation is None or (score is not None and score < best):
            best = score if score is not None else loss; selected = epoch
            save_checkpoint(directory / "best.pt", {"state_dict": model.state_dict(), "epoch": epoch})
            if rows: pd.DataFrame(rows).to_csv(directory / "best_validation.csv", index=False)
        save_checkpoint(last, {"state_dict": model.state_dict(), "optimizer": optimizer.state_dict(), "rng": rng.bit_generator.state,
            "epoch": epoch, "best": best, "selected": selected, "curve": curve})
        pd.DataFrame(curve).to_csv(directory / "curve.csv", index=False)
        plots(directory)
        print(f"[RadioWNet] seed={seed} stage={stage+1} epoch={epoch}/{epochs} loss={loss:.4f} validation={score}", flush=True)
    model.load_state_dict(torch.load(directory / "best.pt", map_location=device, weights_only=False)["state_dict"])
    save_json(completed, {"selected_epoch": selected, "best": best, "selection": validation is not None,
        "hit_selection_epoch_limit": validation is not None and selected == epochs})
    return selected


def plots(output):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    for path in output.rglob("curve.csv"):
        frame = pd.read_csv(path)
        fig, axes = plt.subplots(1, 2, figsize=(10, 4))
        axes[0].plot(frame.epoch, np.sqrt(frame.train_crop_mse_db2)); axes[0].set_title("Training crop RMSE proxy")
        axes[1].plot(frame.epoch, frame.validation_non_anchor_rmse); axes[1].set_title("Source validation non-anchor RMSE")
        for ax in axes: ax.set_xlabel("Epoch"); ax.set_ylabel("dB"); ax.grid(alpha=0.3)
        fig.tight_layout(); fig.savefig(path.with_name("curves.png"), dpi=160); plt.close(fig)


def run(config_path, output, extend_selection=None, selection_from=None):
    settings = yaml.safe_load(config_path.read_text())
    import subprocess
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=UPSTREAM, text=True).strip()
    if commit != settings["upstream_commit"]:
        raise ValueError("Upstream commit differs")
    identity = {"settings": settings, "upstream": commit, "upstream_module_sha256": digest(UPSTREAM / "lib/modules.py"),
        "adapter_sha256": digest(Path(__file__)), "torch": torch.__version__,
        "helper_sha256": digest(ROOT / "scripts/analysis/run_neural_unet_selection.py"),
        "data_modules": {str(p.relative_to(ROOT)):digest(p) for p in (ROOT / "src/wallpath_pi/data/dataset.py", ROOT / "src/wallpath_pi/data/sparse.py")},
        "manifest_sha256": {str(task):digest(ROOT / f"data/icassp2025_indoor_converted_task{task}_full/manifest.csv") for task in (1,3)}}
    data_hashes = output / "dataset_fingerprints.json"
    fingerprints = {}
    for task in (1,3):
        root = ROOT / f"data/icassp2025_indoor_converted_task{task}_full"
        records = pd.read_csv(root / "manifest.csv")
        if task == 3:
            records = records[records.scene_id.isin([f"B{i}" for i in range(21,26)])]
        fingerprints[str(task)] = {row.sample_id:digest(root/row.scene_path) for row in records.itertuples()}
    if data_hashes.exists() and json.loads(data_hashes.read_text()) != fingerprints:
        raise ValueError("Published-baseline raster content changed")
    save_json(data_hashes, fingerprints)
    identity["dataset_fingerprints_sha256"] = digest(data_hashes)
    fingerprint = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
    protocol = output / "protocol.json"
    if protocol.exists() and json.loads(protocol.read_text())["fingerprint"] != fingerprint:
        previous=json.loads(protocol.read_text())
        if extend_selection is None:
            raise ValueError("Published-baseline recipe changed; choose a new directory")
        for key in ("settings","upstream","upstream_module_sha256","torch","helper_sha256","data_modules","manifest_sha256","dataset_fingerprints_sha256"):
            if previous[key]!=identity[key]:raise ValueError(f"Selection continuation input drift: {key}")
        if list(output.glob("seed*/model.pt")):raise ValueError("Cannot extend selection after final models exist")
        save_json(output/"selection_extension.json",{"previous_fingerprint":previous["fingerprint"],"new_adapter_sha256":identity["adapter_sha256"],
            "extra_epochs":extend_selection,"reason":"Best source-validation epoch reached ceiling; no heldout results used"})
    if not protocol.exists():save_json(protocol, {**identity, "fingerprint": fingerprint, "exact_published_dataset_reproduction": False,
        "adaptations": ["5 indoor channels", "structural bytes /255", "gain=160-pathloss in dB", "native-resolution crops and padded tiles", "fixed matched anchor masks", "batch size 1", "valid-pixel loss", "off-raster transmitters projected onto border"],
        "input_channels": ["reflectance", "transmittance", "transmitter", "sparse_gain", "anchor_mask"]})
    if not torch.cuda.is_available(): raise RuntimeError("CUDA required")
    torch.set_num_threads(1); torch.use_deterministic_algorithms(True); torch.backends.cudnn.benchmark = False
    device = torch.device("cuda")
    root = ROOT / "data/icassp2025_indoor_converted_task1_full"
    frame = pd.read_csv(root / "manifest.csv")
    training, validation = source_partition(frame, settings)
    source = pd.concat((training, validation), ignore_index=True)
    source.to_csv(output / "source.csv", index=False)
    seed = settings["seeds"][0]
    if selection_from is not None:
        previous=json.loads((selection_from/"protocol.json").read_text())
        for key,value in settings.items():
            if key!="seeds" and previous["settings"].get(key)!=value:
                raise ValueError(f"Frozen selection settings differ: {key}")
        if previous["upstream_module_sha256"]!=identity["upstream_module_sha256"] or previous["data_modules"]!=identity["data_modules"]:
            raise ValueError("Frozen selection compute source differs")
        selected=json.loads((selection_from/"selected_recipe.json").read_text())["epochs"]
        save_json(output/"selection_reuse.json",{"source":str(selection_from),"recipe_sha256":digest(selection_from/"selected_recipe.json"),
            "epochs":selected,"reason":"Replicate the frozen source-only recipe across additional seeds; no retuning"})
    else:
        paths = cache_source(WallPathManifest(output / "source.csv", root), settings, seed, output / f"cache_seed{seed}", output)
        train_ids = set(training.sample_id)
        train_paths = [p for p in paths if p.stem in train_ids]; valid_paths = [p for p in paths if p.stem not in train_ids]
        torch.manual_seed(seed)
        model = load_author_model().to(device)
        selected = []
        for stage in (0, 1):
            directory=output/"selection"/f"stage{stage+1}"
            completed=json.loads((directory/"complete.json").read_text()) if (directory/"complete.json").exists() else {}
            extend=extend_selection is not None and completed.get("hit_selection_epoch_limit",False)
            epochs=settings["selection_epochs"]+(extend_selection if extend else 0)
            selected.append(fit(model, train_paths, settings, stage, epochs, seed,
                directory, device, valid_paths,resume_selection=extend))
            plots(output)
            if selected[-1] == epochs:
                raise RuntimeError("Best validation epoch reached selection ceiling; review convergence before final scoring")
        del model; torch.cuda.empty_cache()
    save_json(output / "selected_recipe.json", {"epochs": selected, "validation_buildings": settings["validation_buildings"], "heldout_tuning": False})
    for seed in settings["seeds"]:
        local = output / f"seed{seed}"; local.mkdir(exist_ok=True)
        model_path = local / "model.pt"
        if not model_path.exists():
            paths = cache_source(WallPathManifest(output / "source.csv", root), settings, seed, output / f"cache_seed{seed}", output)
            torch.manual_seed(seed); model = load_author_model().to(device)
            for stage, epochs in enumerate(selected):
                fit(model, paths, settings, stage, epochs, seed, local / f"stage{stage+1}", device)
            save_checkpoint(model_path, {"state_dict": {k:v.cpu() for k,v in model.state_dict().items()}, "fingerprint": fingerprint, "seed": seed})
            del model; torch.cuda.empty_cache()
        model = load_author_model(phase="secondU").to(device)
        model.load_state_dict(torch.load(model_path, map_location=device, weights_only=False)["state_dict"])
        for task in (1, 3):
            destination = local / f"task{task}"; destination.mkdir(exist_ok=True)
            if (destination / "complete.json").exists(): continue
            data_root = ROOT / f"data/icassp2025_indoor_converted_task{task}_full"
            subset = pd.read_csv(data_root / "manifest.csv")
            subset = subset[subset.scene_id.isin([f"B{i}" for i in range(21,26)])]
            subset.to_csv(destination / "manifest.csv", index=False)
            manifest = WallPathManifest(destination / "manifest.csv", data_root)
            result = destination / "per_sample_metrics.csv"
            rows = pd.read_csv(result).to_dict("records") if result.exists() else []
            done = {r["sample_id"] for r in rows}
            for index, sample in enumerate(manifest.iter_samples()):
                check_deadline()
                if sample.sample_id in done: continue
                data = encode(sample, settings, seed)
                estimate = settings["gain_reference_db"] - prediction(model, data, 1, device, settings["crop_size"])
                if not np.isfinite(estimate[sample.valid_mask]).all(): raise RuntimeError("Nonfinite evaluation")
                metrics = compute_metrics(estimate, sample.path_loss, sample.valid_mask, sparse_mask=data["anchors"], anchor_count=int(data["anchors"].sum()), wall_mask=sample.wall_mask)
                rows.append({"method": "RadioUNet_s_indoor_adapter", "sample_id": sample.sample_id, "scene_id": sample.scene_id,
                    "seed": seed, "task": task, "sparse_rate": settings["anchor_rate"], "retrained": False, **metrics})
                temporary = result.with_suffix(".csv.tmp"); pd.DataFrame(rows).to_csv(temporary,index=False); temporary.replace(result)
                save_json(output / "status.json", {"state": "frozen_evaluation", "seed": seed, "task": task, "maps": index+1, "total": len(manifest)})
            if len(rows) != len(manifest): raise ValueError("Incomplete published evaluation")
            results = pd.DataFrame(rows)
            results.groupby("method")[["rmse","non_anchor_rmse","non_anchor_mae","non_anchor_p90_ae"]].mean().to_csv(destination / "summary.csv")
            if task == 3: results[results.sample_id.str.contains("_Ant1_",regex=False)].to_csv(destination / "task2_metrics.csv",index=False)
            save_json(destination / "complete.json", {"maps":len(rows),"frozen":True})
        plots(output); del model; torch.cuda.empty_cache()
    save_json(output / "status.json", {"state": "completed"})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config",type=Path,default=ROOT / "configs/config_neural_radiounet_seed11.yaml")
    parser.add_argument("--out-dir",type=Path,default=ROOT / "results/neural_radiounet_seed11")
    parser.add_argument("--extend-selection",type=int,help="Source-only extra epochs after ceiling; preserve original protocol and record continuation")
    parser.add_argument("--selection-from",type=Path,help="Reuse verified frozen source-only epoch selection for independent seed refits")
    args = parser.parse_args(); output = args.out_dir.resolve(); output.mkdir(parents=True,exist_ok=True)
    with (output / "run.lock").open("w") as lock:
        if fcntl is not None:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        try: run(args.config,output,args.extend_selection,args.selection_from)
        except Exception as error:
            save_json(output / "status.json", {"state":"failed","error":str(error)})
            raise
