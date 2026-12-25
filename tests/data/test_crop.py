import nibabel as nib
import numpy as np
import pandas as pd
import pytest

from hafiza.data.crop import (
    BOX_CENTER_MM,
    BOX_SHAPE,
    BRAIN_SHAPE,
    crop_hippocampus,
    shrink_brain,
)
from hafiza.data.prepare import save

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


def test_small_brain_keeps_the_average_of_every_block():
    volume = np.random.default_rng(0).random(SHAPE, np.float32)
    small = shrink_brain(volume)
    assert small.shape == BRAIN_SHAPE
    assert small[1, 2, 3] == pytest.approx(volume[2:4, 4:6, 6:8].mean())


def test_saved_images_have_the_order_of_the_table(tmp_path):
    paths = [str(tmp_path / f"{number}.nii.gz") for number in range(3)]
    for number, path in enumerate(paths):
        volume = np.random.default_rng(number).normal(number + 1, 0.1, SHAPE).astype(np.float32)
        nib.save(nib.Nifti1Image(volume, AFFINE), path)
    names = ["person_id", "participant_id", "cohort", "scanner", "age", "sex", "label"]
    scans = pd.DataFrame({name: list("abc") for name in names})
    scans = scans.assign(total_intracranial_volume=1500, path=paths)
    save(scans, tmp_path / "out", "external_", "test")
    for name, shape in {"crops": BOX_SHAPE, "brains": BRAIN_SHAPE}.items():
        images = np.load(tmp_path / f"out/external_{name}.npy")
        assert images.shape == (3, *shape)
        assert images.dtype == np.float16
        means = images.astype(np.float32).mean(axis=(1, 2, 3))
        assert means.tolist() == pytest.approx([1, 2, 3], abs=0.01)
    assert pd.read_csv(tmp_path / "out/external_scans.csv")["person_id"].tolist() == list("abc")
