from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

torch = pytest.importorskip("torch")

from scripts.analysis.run_neural_unet_selection import predict, prepare, source_partition, train_epoch
from wallpath_pi.data.dataset import WallPathManifest
from wallpath_pi.data.synthetic import generate_synthetic_dataset
from wallpath_pi.models.unet import ReconstructionUNet
from wallpath_pi.utils.config import load_config


def test_source_partition_rejects_overlap_and_heldout_buildings():
    frame = pd.DataFrame({"scene_id": ["B1", "B17", "B21"], "sample_id": ["a", "b", "c"]})
    settings = {"training_buildings": [1], "validation_buildings": [17]}
    train, valid = source_partition(frame, settings)
    assert train.sample_id.tolist() == ["a"]
    assert valid.sample_id.tolist() == ["b"]
    for training, validation in (([1], [1]), ([1], [21])):
        with pytest.raises(ValueError, match="B1-B20"):
            source_partition(frame, {"training_buildings": training, "validation_buildings": validation})


def test_neural_cache_cannot_observe_non_anchor_labels(tmp_path):
    config = load_config(Path("configs/config.yaml"))
    synthetic = dict(config["synthetic"], num_scenes=1, samples_per_scene=1, image_size=32, overwrite=True)
    generate_synthetic_dataset(tmp_path / "data", synthetic)
    manifest = WallPathManifest(tmp_path / "data/manifest.csv", tmp_path / "data")
    settings = {"anchor_rate": 0.1, "seed": 11}
    original = prepare(manifest, config, tmp_path / "original", settings, tmp_path)[0]
    with np.load(original) as data:
        anchor_mask = data["anchors"].copy()
        features = data["features"].copy()
        baseline = data["baseline"].copy()
    sample = manifest.sample(0)
    changed = sample.path_loss.copy()
    changed[sample.valid_mask & ~anchor_mask] += 30
    revised = replace(sample, path_loss=changed)
    altered = prepare([revised], config, tmp_path / "altered", settings, tmp_path)[0]
    with np.load(altered) as data:
        np.testing.assert_array_equal(data["features"], features)
        np.testing.assert_array_equal(data["baseline"], baseline)
        np.testing.assert_array_equal(data["anchors"], anchor_mask)
    parallel = prepare(manifest, config, tmp_path / "parallel", dict(settings, prepare_workers=2), tmp_path)[0]
    with np.load(parallel) as data:
        np.testing.assert_array_equal(data["features"], features)
        np.testing.assert_array_equal(data["baseline"], baseline)


def test_unet_trains_and_tiles_variable_maps(tmp_path):
    torch.set_num_threads(1)
    torch.manual_seed(11)
    model = ReconstructionUNet(3, width=8)
    rng = np.random.default_rng(11)
    features = rng.normal(size=(3, 37, 53)).astype(np.float32)
    target = (50 + features[0]).astype(np.float32)
    path = tmp_path / "map.npz"
    np.savez(path, features=features, target=target, baseline=np.full_like(target, 50),
        valid=np.ones_like(target, dtype=bool), anchors=np.zeros_like(target, dtype=bool))
    mean = np.zeros(3, dtype=np.float32)
    std = np.ones(3, dtype=np.float32)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001)
    before = model.head.weight.detach().clone()
    settings = {"crop_size": 32, "target_scale_db": 40}
    loss = train_epoch(model, [path], optimizer, mean, std, 0, settings, True, rng, torch.device("cpu"))
    assert np.isfinite(loss)
    assert not torch.equal(before, model.head.weight.detach())
    first = predict(model, features, mean, std, 50, 40, torch.device("cpu"), tile_size=32)
    second = predict(model, features, mean, std, 50, 40, torch.device("cpu"), tile_size=32)
    assert first.shape == target.shape
    assert np.isfinite(first).all()
    np.testing.assert_array_equal(first, second)
