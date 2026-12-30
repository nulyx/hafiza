import pytest
import torch

from hafiza.data.crop import BOX_SHAPE
from hafiza.models.cnn import HippocampusNet, count_parameters
from hafiza.models.layers import (
    AttentionPool,
    ConvBlock,
    GlobalResponseNorm,
    TransformerBlock,
    sinusoidal_position_3d,
)

pytestmark = pytest.mark.model


@pytest.fixture(scope="module")
def model():
    torch.manual_seed(0)
    return HippocampusNet().eval()


def test_model_returns_one_logit_per_crop_and_stays_small(model):
    with torch.inference_mode():
        logits = model(torch.randn(2, 1, *BOX_SHAPE))
    assert logits.shape == (2,)
    assert 450_000 < count_parameters(model) < 550_000


def test_mirrored_crops_get_the_same_answer(model):
    crops = torch.randn(3, 1, 32, 16, 16)
    with torch.inference_mode():
        assert torch.allclose(model(crops), model(crops.flip(2)), atol=1e-5)


def test_odd_left_right_width_is_rejected(model):
    with pytest.raises(ValueError, match="must be even"):
        model(torch.randn(1, 1, 31, 16, 16))


def test_response_norm_starts_neutral_and_survives_half_precision():
    layer = GlobalResponseNorm(4)
    x = torch.randn(2, 4, 3, 3, 3)
    assert torch.equal(layer(x), x)
    assert torch.isfinite(layer(torch.zeros_like(x))).all()
    torch.nn.init.ones_(layer.gain)
    # The sum of squares of these values is far above the largest half precision number.
    assert torch.isfinite(layer((x * 200).half())).all()


def test_attention_pool_starts_as_a_plain_average_and_supports_batched_sides():
    pool = AttentionPool(5)
    tokens = torch.randn(2, 7, 5)
    assert torch.allclose(pool(tokens), tokens.mean(dim=1), atol=1e-6)
    paired = torch.randn(2, 2, 7, 5)
    assert torch.allclose(pool(paired), paired.mean(dim=2), atol=1e-6)


def test_sinusoidal_position_3d_and_transformer_block():
    pos = sinusoidal_position_3d((4, 6, 5), 128, torch.device("cpu"), torch.float32)
    assert pos.shape == (1, 120, 128)
    assert torch.isfinite(pos).all()
    block = TransformerBlock(32, heads=4, drop_path=0.1).eval()
    tokens = torch.randn(2, 12, 32)
    assert block(tokens).shape == tokens.shape
    with pytest.raises(ValueError, match="drop_path"):
        ConvBlock(8, drop_path=1.0)
