import numpy as np
import pytest

from hafiza.data.crop import BOX_CENTER_MM, BOX_SHAPE, crop_hippocampus

# Same grid as the Radiata scans.
AFFINE = np.array([[-1.5, 0, 0, 84], [0, 1.5, 0, -120], [0, 0, 1.5, -72], [0, 0, 0, 1]])
SHAPE = (113, 137, 113)


def test_crop_is_centered_on_the_hippocampi():
    grid = np.stack(np.meshgrid(*map(np.arange, SHAPE), indexing="ij"), axis=-1)
    millimetres = grid @ AFFINE[:3, :3].T + AFFINE[:3, 3]
    for axis, center in enumerate(BOX_CENTER_MM):
        crop = crop_hippocampus(millimetres[..., axis], AFFINE)
        assert crop.shape == BOX_SHAPE
        assert crop.mean() == pytest.approx(center, abs=1.5)


def test_crop_rejects_volumes_that_are_too_small():
    with pytest.raises(ValueError, match="does not fit"):
        crop_hippocampus(np.zeros((40, 40, 40)), AFFINE)
