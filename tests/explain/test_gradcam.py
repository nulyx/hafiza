import numpy as np
import pytest
import torch

from hafiza.data.crop import BOX_SHAPE
from hafiza.explain.gradcam import explain, explain_with_all
from hafiza.models.cnn import HippocampusNet

pytestmark = pytest.mark.model


def test_map_follows_a_mirrored_scan():
    torch.manual_seed(0)
    model = HippocampusNet().eval()
    crop = torch.randn(32, 16, 24)
    logit, heat = explain(model, crop)
    mirrored_logit, mirrored = explain(model, crop.flip(0))
    assert heat.shape == crop.shape
    assert heat.min() >= 0 and heat.max() > 0
    assert mirrored_logit == pytest.approx(logit, abs=1e-4)
    assert np.allclose(mirrored[::-1], heat, atol=1e-4)


def test_saved_models_are_averaged(tmp_path):
    paths = []
    for seed in range(2):
        torch.manual_seed(seed)
        state = HippocampusNet().state_dict()
        paths.append(tmp_path / f"{seed}.pt")
        torch.save(state | {"mean": torch.tensor(0.5), "std": torch.tensor(0.3)}, paths[-1])
    crop = np.random.default_rng(0).random(BOX_SHAPE).astype(np.float16)
    probability, heat = explain_with_all(paths, crop)
    assert 0 < probability < 1
    assert heat.shape == BOX_SHAPE
    assert heat.max() == pytest.approx(1)
