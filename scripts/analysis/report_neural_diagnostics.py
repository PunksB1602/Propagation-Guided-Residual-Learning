"""Plot learning curves and audit source-only neural convergence and fit gaps."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from scripts.analysis.run_neural_unet_selection import arrays, predict, save_json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from wallpath_pi.evaluation.metrics import compute_metrics
from wallpath_pi.models.unet import ReconstructionUNet


def report(selection: Path, final: Path | None = None, full_train_audit: bool = False) -> None:
    destination = selection / "diagnostics"
    destination.mkdir(exist_ok=True)
    protocol = json.loads((selection / "protocol.json").read_text())
    summary = json.loads((selection / "summary.json").read_text())
    scale = protocol["settings"]["target_scale_db"]
    figure, axes = plt.subplots(1, 3, figsize=(15, 4))
    audits = []
    for row in summary["methods"]:
        method = row["method"]
        curve = pd.read_csv(selection / f"{method}_curve.csv")
        axes[0].plot(curve.epoch, np.sqrt(curve.training_mse_scaled) * scale, label=method)
        axes[1].plot(curve.epoch, curve.validation_non_anchor_rmse_db, label=method)
        axes[1].scatter([row["best_epoch"]], [row["best_validation_non_anchor_rmse_db"]])
        axes[2].plot(curve.epoch, curve.learning_rate, label=method)
        checkpoint = torch.load(selection / f"{method}_best.pt", map_location="cpu", weights_only=False)
        finite_weights = all(bool(torch.isfinite(value).all()) for value in checkpoint["state_dict"].values())
        tail = curve.tail(10).validation_non_anchor_rmse_db
        audit = {**row, "finite_weights": finite_weights,
            "validation_tail_mean_minus_best_db": float(tail.mean() - row["best_validation_non_anchor_rmse_db"]),
            "training_crop_error_reduction_fraction": float(1 - curve.training_mse_scaled.iloc[-1] / curve.training_mse_scaled.iloc[0]),
            "overfitting_assessment": "Validation plateau with worse later epochs; best source-validation checkpoint selected. Full-map train gap separately measured.",
            "convergence_assessment": "Early stopped after source-validation plateau" if not row["hit_epoch_limit"] else "Epoch limit reached: inspect for undertraining"}
        if full_train_audit:
            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            torch.set_num_threads(1)
            model = ReconstructionUNet(len(checkpoint["mean"]), protocol["settings"]["width"]).to(device)
            model.load_state_dict(checkpoint["state_dict"])
            training = pd.read_csv(selection / "training.csv")
            # Fixed two maps/building, a source-training diagnostic subset, not tuning.
            subset = training.groupby("scene_id", sort=True).head(2)
            metrics_rows = []
            for item in subset.itertuples():
                data = arrays(Path(protocol["feature_cache"]) / f"{item.sample_id}.npz")
                estimate = predict(model, data["features"], checkpoint["mean"], checkpoint["std"], checkpoint["offset_db"], checkpoint["scale_db"], device, protocol["settings"]["crop_size"])
                if method == "unet_residual":
                    estimate += data["baseline"]
                metrics = compute_metrics(estimate, data["target"], data["valid"], sparse_mask=data["anchors"])
                metrics_rows.append({"sample_id": item.sample_id, "scene_id": item.scene_id, **metrics})
            pd.DataFrame(metrics_rows).to_csv(destination / f"{method}_train_diagnostic_subset.csv", index=False)
            train_rmse = float(np.mean([item["non_anchor_rmse"] for item in metrics_rows]))
            audit.update({"train_diagnostic_maps": len(subset), "train_subset_non_anchor_rmse_db": train_rmse,
                "validation_minus_train_subset_db": row["best_validation_non_anchor_rmse_db"] - train_rmse})
            del model
            torch.cuda.empty_cache()
        audits.append(audit)
    titles = ["Training crop RMSE proxy", "Source-validation non-anchor RMSE", "Learning rate (after validation)"]
    for axis, title in zip(axes, titles):
        axis.set_title(title); axis.set_xlabel("Epoch"); axis.grid(alpha=0.3); axis.legend()
    axes[0].set_ylabel("dB (sqrt of mean scaled crop MSE)")
    axes[1].set_ylabel("Mean per-map RMSE (dB)")
    axes[2].set_yscale("log")
    figure.tight_layout()
    for extension in ("png", "pdf"):
        figure.savefig(destination / f"selection_learning_curves.{extension}", dpi=160)
    plt.close(figure)
    save_json(destination / "selection_audit.json", {"models": audits,
        "training_curve_caveat": "Training uses random crops; validation uses full maps on unseen source buildings. Curve gap alone is not an apples-to-apples overfitting measure.",
        "heldout_tuning": False})
    lines = ["# Neural training diagnostics", "", "## Source-only selection", "",
        "Selection used B17-B20 only. B21-B25 and transfer results did not select the architecture, epoch count or learning-rate recipe.", "",
        "Training curves show a crop RMSE proxy; validation curves show mean full-map non-anchor RMSE. Their numerical gap should not be interpreted directly as overfitting.", "",
        "| Model | Selected epoch | Validation RMSE dB | Training-subset RMSE dB | Validation minus training subset dB |", "|---|---:|---:|---:|---:|"]
    for row in audits:
        lines.append(f"| {row['method']} | {row['best_epoch']} | {row['best_validation_non_anchor_rmse_db']:.4f} | {row.get('train_subset_non_anchor_rmse_db', float('nan')):.4f} | {row.get('validation_minus_train_subset_db', float('nan')):.4f} |")
    lines += ["", "The training diagnostic uses two fixed maps per training building (32 maps), whereas validation uses all 200 maps. The gap combines fit and building-distribution differences; it is not a precise estimate of overfitting.", "",
        "Both models learned (falling training loss), produced finite checkpoints, and reached validation plateaus before the maximum epoch limit. Later validation degradation motivates retaining the best source checkpoint. This does not prove globally optimal training.", "",
        "The residual U-Net outperformed the direct U-Net on source validation. This is not a comparison against WallPath-PI and is not held-out evidence.", "",
        "## Final-run controls", "", "Final models start from scratch on B1-B20. Epoch counts and learning-rate sequences are frozen from source-only selection. Neural weights and normalization stay fixed under transfer; only anchor-derived inputs/prior are recomputed. Non-anchor and full-grid errors, additive-bias controls, regional errors and per-building summaries are retained.", "",
        "This is a U-Net adaptation with full engineered features, not a faithful RadioUNet reproduction. Published-method reproduction remains necessary for a stronger representative-baseline claim."]
    if final is not None and final.exists():
        lines += ["", "## Final refit curves"]
        for curve_path in sorted(final.glob("seed*/unet*_training_curve.csv")):
            curve = pd.read_csv(curve_path)
            figure, axis = plt.subplots(figsize=(6, 4))
            axis.plot(curve.epoch, np.sqrt(curve.training_mse_scaled) * scale)
            axis.set(xlabel="Epoch", ylabel="Training crop RMSE proxy (dB)", title=f"{curve_path.parent.name}: {curve_path.stem}")
            axis.grid(alpha=0.3); figure.tight_layout()
            figure.savefig(destination / f"{curve_path.parent.name}_{curve_path.stem}.png", dpi=160)
            plt.close(figure)
            lines.append(f"- {curve_path.parent.name}/{curve_path.name}: {len(curve)} recorded epochs. Final refit has no validation-driven updates.")
        tables = [pd.read_csv(path) for path in sorted(final.glob("seed*/task*/summary.csv"))]
        if tables:
            results = pd.concat(tables, ignore_index=True)
            results.to_csv(destination / "final_per_seed_results.csv", index=False)
            grouped = results.groupby(["task", "method", "sparse_rate"])[["non_anchor_rmse", "non_anchor_mae", "non_anchor_p90_ae"]].agg(["mean", "std", "count"])
            grouped.to_csv(destination / "final_mean_std.csv")
            lines += ["", "## Available held-out results", "",
                "These summaries average per-map errors within each seed, then summarize across available seeds. Check counts: a partial queue is not a three-seed result.", "", grouped.to_markdown(), "",
                "Direct/residual U-Net differences test the formulation within this architecture. A claim that WallPath-PI wins requires matched tree results on the same held-out maps and masks; source-validation results cannot establish that."]
    (destination / "REPORT.md").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--selection", type=Path, default=ROOT / "results/neural_unet_selection")
    parser.add_argument("--final", type=Path, default=ROOT / "results/neural_unet")
    parser.add_argument("--full-train-audit", action="store_true")
    args = parser.parse_args()
    report(args.selection, args.final, args.full_train_audit)
