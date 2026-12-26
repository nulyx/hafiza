import numpy as np
import pytest

from hafiza.data.crop import BOX_SHAPE, BRAIN_SHAPE, crop_hippocampus, shrink_brain
from hafiza.data.region import BRAIN, HIPPOCAMPUS

AFFINE = np.array([[-1.5, 0, 0, 84], [0, 1.5, 0, -120], [0, 0, 1.5, -72], [0, 0, 0, 1]])
SHAPE = (113, 137, 113)


@pytest.mark.parametrize(("region", "shape"), [(HIPPOCAMPUS, BOX_SHAPE), (BRAIN, BRAIN_SHAPE)])
def test_padded_input_loses_nothing_in_the_network(region, shape):
    x, y, z = region.pad(np.ones((2, *shape), np.float16)).shape[1:]
    assert (x // 2 % 8, y % 8, z % 8) == (0, 0, 0)


def test_centers_match_the_scans():
    grid = np.stack(np.meshgrid(*map(np.arange, SHAPE), indexing="ij"), axis=-1)
    places = grid @ AFFINE[:3, :3].T + AFFINE[:3, 3]
    for axis in range(3):
        brain = shrink_brain(places[..., axis])
        assert brain.mean() == pytest.approx(BRAIN.center_mm[axis])
        box = crop_hippocampus(places[..., axis], AFFINE)
        assert box.mean() == pytest.approx(HIPPOCAMPUS.center_mm[axis], abs=1)
