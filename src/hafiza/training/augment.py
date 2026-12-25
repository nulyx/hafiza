"""Random changes that make every training crop look slightly different."""

import math

import torch
from torch.nn import functional

MAX_DEGREES = 10.0
MAX_SHIFT_VOXELS = 3.0
# Kept small on purpose, because the size of the hippocampus is what we want to see.
MAX_SCALE = 0.05


def _uniform(shape: tuple[int, ...], limit: float, device: torch.device) -> torch.Tensor:
    return (torch.rand(shape, device=device) * 2 - 1) * limit


def _rotations(angles: torch.Tensor) -> torch.Tensor:
    """Build rotation matrices from three angles per sample."""
    result = torch.eye(3, device=angles.device).repeat(len(angles), 1, 1)
    for axis in range(3):
        first, second = [other for other in range(3) if other != axis]
        cos, sin = angles[:, axis].cos(), angles[:, axis].sin()
        turn = torch.eye(3, device=angles.device).repeat(len(angles), 1, 1)
        turn[:, first, first] = turn[:, second, second] = cos
        turn[:, first, second], turn[:, second, first] = -sin, sin
        result = result @ turn
    return result


def random_affine(batch: torch.Tensor) -> torch.Tensor:
    """Rotate, shift and scale every volume a little."""
    count, device = len(batch), batch.device
    # grid_sample expects the axes in reverse order, in units of half the volume size.
    half = torch.tensor(batch.shape[:1:-1], device=device, dtype=torch.float32) / 2
    scale = 1 + _uniform((count, 1, 1), MAX_SCALE, device)
    matrix = _rotations(_uniform((count, 3), math.radians(MAX_DEGREES), device)) * scale
    matrix = matrix * half[None, None, :] / half[None, :, None]
    shift = _uniform((count, 3), MAX_SHIFT_VOXELS, device) / half
    grid = functional.affine_grid(
        torch.cat([matrix, shift[:, :, None]], dim=2), list(batch.shape), align_corners=False
    )
    return functional.grid_sample(batch, grid, padding_mode="border", align_corners=False)


def augment(batch: torch.Tensor) -> torch.Tensor:
    """Apply all random changes to a batch shaped (samples, 1, left-right, back-front, up)."""
    batch = random_affine(batch)
    mirrored = torch.rand(len(batch), device=batch.device) < 0.5
    batch = torch.where(mirrored[:, None, None, None, None], batch.flip(2), batch)
    shape = (len(batch), 1, 1, 1, 1)
    batch = batch * (1 + _uniform(shape, 0.1, batch.device)) + _uniform(shape, 0.1, batch.device)
    return batch + torch.randn_like(batch) * 0.05
