from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("torchvision")

from scripts.analysis.run_neural_radiounet import UPSTREAM, encode, forward, load_author_model
from wallpath_pi.data.dataset import SceneSample


def test_published_inputs_isolate_hidden_labels_and_preserve_anchors():
    target = np.arange(32*32,dtype=np.float32).reshape(32,32)/100+50
    sample = SceneSample("B1","B1_Ant1_f1_S0",Path("unused"),target,np.ones((32,32),bool),
        np.zeros((32,32),bool),np.zeros((32,32),np.int32),np.array([3,5]),868e6,0.25,
        transmittance=np.zeros((32,32),np.float32),reflectance=np.zeros((32,32),np.float32))
    settings = {"anchor_rate":0.01,"min_anchors":16,"gain_reference_db":160,"structural_scale":255}
    first = encode(sample,settings,11)
    changed = target.copy(); changed[~first["anchors"]] += 25
    second = encode(replace(sample,path_loss=changed),settings,11)
    np.testing.assert_array_equal(first["features"],second["features"])
    np.testing.assert_array_equal(first["features"][3,first["anchors"]],160-target[first["anchors"]])
    assert first["anchors"].sum()==16


@pytest.mark.skipif(not (UPSTREAM / "lib/modules.py").exists(),reason="Pinned author code not installed")
def test_author_two_stages_train_separately_with_variable_shapes():
    torch.set_num_threads(1)
    model = load_author_model()
    inputs = torch.zeros(1,5,73,91)
    first,second = forward(model,inputs)
    assert first.shape == second.shape == (1,1,73,91)
    first.mean().backward()
    assert model.layer00[0].weight.grad is not None
    assert model.Wlayer00[0].weight.grad is None
    model.zero_grad(set_to_none=True); model.phase="secondU"
    _,second = forward(model,inputs)
    second.mean().backward()
    assert model.layer00[0].weight.grad is None
    assert model.Wlayer00[0].weight.grad is not None
