import torch

from hafiza.data.crop import BOX_SHAPE
from hafiza.models.cnn import HippocampusNet, count_parameters


def test_model_returns_one_logit_per_crop_and_stays_small():
    model = HippocampusNet().eval()
    with torch.inference_mode():
        logits = model(torch.randn(2, 1, *BOX_SHAPE))
    assert logits.shape == (2,)
    assert count_parameters(model) < 500_000
