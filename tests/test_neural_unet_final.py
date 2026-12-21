from pathlib import Path

import numpy as np
import pandas as pd
import pytest

torch = pytest.importorskip("torch")

from scripts.analysis.run_neural_unet_final import evaluate
from wallpath_pi.data.dataset import WallPathManifest
from wallpath_pi.data.synthetic import generate_synthetic_dataset
from wallpath_pi.models.unet import ReconstructionUNet
from wallpath_pi.training.pipeline import _prepare_sample
from wallpath_pi.utils.config import load_config


def test_final_evaluation_reports_complete_nonanchor_and_bias_controls(tmp_path):
    torch.set_num_threads(1)
    config = load_config(Path("configs/config.yaml"))
    generate_synthetic_dataset(tmp_path / "data", dict(config["synthetic"], num_scenes=1,
        samples_per_scene=1, image_size=32, overwrite=True))
    manifest = WallPathManifest(tmp_path / "data/manifest.csv", tmp_path / "data")
    prep = _prepare_sample(manifest.sample(0), config, 0.1, 11)
    names = [*prep.feature_table.feature_names, "anchor_mask"]
    model = ReconstructionUNet(len(names), 8)
    payload = {"state_dict": model.state_dict(), "mean": np.zeros(len(names), dtype=np.float32),
        "std": np.ones(len(names), dtype=np.float32), "offset_db": 50, "scale_db": 40, "feature_names": names}
    models = {"unet_direct": payload, "unet_residual": payload}
    before = {name: value.clone() for name, value in model.state_dict().items()}
    settings = {"width": 8, "anchor_rate": 0.1, "crop_size": 32}
    output = tmp_path / "evaluation"
    evaluate(models, manifest, config, settings, 11, 0.1, 1, output, tmp_path, torch.device("cpu"))
    frame = pd.read_csv(output / "per_sample_metrics.csv")
    assert len(frame) == 6
    assert set(frame.method) == {"unet_direct", "unet_residual", "unet_direct_anchor_bias", "unet_residual_anchor_bias", "multi_wall", "multi_wall_residual_idw"}
    assert (frame.non_anchor_count < frame.valid_count).all()
    assert not frame.retrained.any()
    for name, value in model.state_dict().items():
        torch.testing.assert_close(value, before[name])
    evaluate(models, manifest, config, settings, 11, 0.1, 1, output, tmp_path, torch.device("cpu"))
    assert len(pd.read_csv(output / "per_sample_metrics.csv")) == 6
