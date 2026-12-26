import torch

from hafiza.training import augment as module


def test_affine_without_any_change_returns_the_input(monkeypatch):
    for name in ("MAX_DEGREES", "MAX_SHIFT_MM", "MAX_SCALE"):
        monkeypatch.setattr(module, name, 0.0)
    batch = torch.randn(2, 1, 12, 10, 8)
    assert torch.allclose(module.random_affine(batch, 1.5), batch, atol=1e-4)


def test_shift_is_measured_in_voxels(monkeypatch):
    monkeypatch.setattr(module, "MAX_DEGREES", 0.0)
    monkeypatch.setattr(module, "MAX_SCALE", 0.0)
    batch = torch.zeros(64, 1, 24, 20, 16)
    batch[:, :, 12, 10, 8] = 1
    moved = module.random_affine(batch, 1.5).flatten(1).argmax(dim=1)
    position = torch.stack(torch.unravel_index(moved, (24, 20, 16)), dim=1)
    distance = (position - torch.tensor([12, 10, 8])).abs()
    assert distance.max() <= module.MAX_SHIFT_MM / 1.5 + 1
    assert (distance.max(dim=0).values >= 2).all()


def test_augment_changes_values_but_not_the_shape():
    batch = torch.randn(3, 1, 12, 10, 8)
    changed = module.augment(batch, 1.5)
    assert changed.shape == batch.shape
    assert torch.isfinite(changed).all()
    assert not torch.allclose(changed, batch)
