import nibabel as nib
import numpy as np
import pandas as pd
import pytest
from nibabel.processing import resample_from_to

from hafiza.data.process import standard
from hafiza.data.process.align import align, similarity
from hafiza.data.process.intensity import TISSUE_LEVELS, match_tissues, tissue_centers
from hafiza.data.process.load import load_scan, reduce_resolution
from hafiza.data.process.standard import Quality, standardize_all


def make_head(shape, affine):
    """Draw a lopsided object, so that every wrong turn or shift is visible."""
    grid = np.stack(np.meshgrid(*map(np.arange, shape), indexing="ij"), axis=-1)
    x, y, z = np.moveaxis(nib.affines.apply_affine(affine, grid), -1, 0)
    head = (x / 50) ** 2 + (y / 65) ** 2 + (z / 45) ** 2 < 1
    volume = head * 0.6
    volume[(x - 20) ** 2 + (y - 25) ** 2 + (z - 10) ** 2 < 15**2] = 1.0
    volume[(x + 25) ** 2 + (y + 20) ** 2 + (z + 12) ** 2 < 12**2] = 0.2
    return volume.astype(np.float32)


def test_alignment_undoes_a_turn_and_a_shift():
    affine = np.diag([-4.0, 4.0, 4.0, 1.0])
    affine[:3, 3] = [84, -84, -64]
    template = nib.Nifti1Image(make_head((43, 43, 33), affine), affine)
    angle = np.deg2rad(8)
    turn = np.eye(4)
    turn[:2, :2] = [[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]]
    turn[:3, 3] = [9, -7, 5]
    # The same voxels with another affine are the same head in another position.
    head = np.asarray(template.dataobj)
    before = resample_from_to(nib.Nifti1Image(head, turn @ affine), template, order=1)
    assert similarity(np.asarray(before.dataobj), head) < 0.5
    # This simple shape has few details, so the result varies between 0.89 and 1.
    assert similarity(align(head, turn @ affine, template), head) > 0.85


def test_tissues_get_the_usual_levels_and_keep_their_share():
    rng = np.random.default_rng(0)
    tissue = rng.choice(3, size=(40, 40, 40), p=[0.2, 0.45, 0.35])
    volume = np.array([90.0, 300.0, 420.0])[tissue] + rng.normal(0, 8, tissue.shape)
    mask = np.ones(tissue.shape, bool)
    mask[:5] = False
    matched = match_tissues(volume, mask)
    assert tissue_centers(matched[mask]) == pytest.approx(TISSUE_LEVELS, abs=0.01)
    assert (matched[~mask] == 0).all()
    assert (matched[mask] < 0.48).mean() == pytest.approx(0.2, abs=0.01)


def test_fine_voxels_are_averaged_and_stay_in_place(tmp_path):
    affine = np.diag([0.5, 0.5, 1.0, 1.0])
    affine[:3, 3] = [-10, 5, 3]
    volume = np.random.default_rng(0).random((9, 8, 6), np.float32)
    small, moved = reduce_resolution(volume, affine)
    assert small.shape == (4, 4, 6)
    assert small[0, 0, 0] == pytest.approx(volume[:2, :2, 0].mean())
    # The centre of the first block lies between voxel 0 and 1.
    assert moved[:3, 3] == pytest.approx([-9.75, 5.25, 3])
    nib.save(nib.Nifti1Image(volume[..., None], affine), tmp_path / "scan.nii.gz")
    assert load_scan(tmp_path / "scan.nii.gz").shape == (4, 4, 6)


def test_failed_scans_are_left_out_and_finished_ones_kept(tmp_path, monkeypatch, capsys):
    calls = []

    def fake(path, extractor, template):
        calls.append(path.name)
        if path.name == "broken":
            raise RuntimeError("no brain found")
        score = 0.3 if path.name == "tilted" else 0.8
        return nib.Nifti1Image(np.zeros((2, 2, 2), np.float32), np.eye(4)), Quality(1400, score)

    monkeypatch.setattr(standard, "standardize", fake)
    monkeypatch.setattr(standard, "BrainExtractor", object)
    scans = pd.DataFrame({"participant_id": list("abc"), "path": ["fine", "broken", "tilted"]})
    for _ in range(2):
        result = standardize_all(scans, tmp_path, tmp_path / "out", None, "test")
        assert result["participant_id"].tolist() == ["a"]
        assert result["total_intracranial_volume"].tolist() == [1400]
    assert calls == ["fine", "broken", "tilted", "broken"]
    assert "left out c: bad alignment 0.30" in capsys.readouterr().out
