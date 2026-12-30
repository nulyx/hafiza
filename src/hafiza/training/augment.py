"""Random changes that make every training crop look slightly different."""

import math

import torch
from torch.nn import functional

MAX_DEGREES = 10.0
MAX_SHIFT_MM = 4.5
# Kept small on purpose, because the size of the hippocampus is what we want to see.
MAX_SCALE = 0.05
GAMMA_LOG_RANGE = 0.15
CUTOUT_PROB = 0.3
CUTOUT_FRACTION = 0.2


def _uniform(shape: tuple[int, ...], limit: float, device: torch.device) -> torch.Tensor:
    return (torch.rand(shape, device=device) * 2 - 1) * limit


def _rotations(angles: torch.Tensor) -> torch.Tensor:
    """Build 3D rotation matrices in closed form from three angles per sample."""
    c0, c1, c2 = angles.cos().unbind(dim=1)
    s0, s1, s2 = angles.sin().unbind(dim=1)
    row0 = torch.stack((c1 * c2, -c1 * s2, -s1), dim=1)
    row1 = torch.stack((-s0 * s1 * c2 + c0 * s2, s0 * s1 * s2 + c0 * c2, -s0 * c1), dim=1)
    row2 = torch.stack((c0 * s1 * c2 + s0 * s2, -c0 * s1 * s2 + s0 * c2, c0 * c1), dim=1)
    return torch.stack((row0, row1, row2), dim=1)


def random_affine(batch: torch.Tensor, voxel_mm: float) -> torch.Tensor:
    """Rotate, shift and scale every volume a little."""
    count, device = len(batch), batch.device
    # grid_sample expects the axes in reverse order, in units of half the volume size.
    half = torch.tensor(batch.shape[:1:-1], device=device, dtype=torch.float32) / 2
    scale = 1 + _uniform((count, 1, 1), MAX_SCALE, device)
    matrix = _rotations(_uniform((count, 3), math.radians(MAX_DEGREES), device)) * scale
    matrix = matrix * half[None, None, :] / half[None, :, None]
    shift = _uniform((count, 3), MAX_SHIFT_MM / voxel_mm, device) / half
    grid = functional.affine_grid(
        torch.cat([matrix, shift[:, :, None]], dim=2), list(batch.shape), align_corners=False
    )
    return functional.grid_sample(batch, grid, padding_mode="border", align_corners=False)


def random_gamma(batch: torch.Tensor, log_range: float = GAMMA_LOG_RANGE) -> torch.Tensor:
    """Apply a smooth non-linear contrast curve per sample to mimic scanner differences."""
    flat = batch.flatten(1)
    low = flat.amin(dim=1).view(-1, 1, 1, 1, 1)
    span = (flat.amax(dim=1).view(-1, 1, 1, 1, 1) - low).clamp_min(1e-6)
    gamma = _uniform((len(batch), 1, 1, 1, 1), log_range, batch.device).exp()
    scaled = ((batch - low) / span).clamp(0.0, 1.0)
    return scaled.pow(gamma) * span + low


def random_cutout(
    batch: torch.Tensor, prob: float = CUTOUT_PROB, fraction: float = CUTOUT_FRACTION
) -> torch.Tensor:
    """Mask one small random 3D patch in some samples to discourage local memorization."""
    if prob <= 0:
        return batch
    depth, height, width = batch.shape[2:]
    patch = (
        max(1, int(round(depth * fraction))),
        max(1, int(round(height * fraction))),
        max(1, int(round(width * fraction))),
    )
    out = batch.clone()
    apply = torch.rand(len(batch), device=batch.device) < prob
    for index in torch.nonzero(apply, as_tuple=False).flatten().tolist():
        x0 = int(torch.randint(0, depth - patch[0] + 1, (1,)).item())
        y0 = int(torch.randint(0, height - patch[1] + 1, (1,)).item())
        z0 = int(torch.randint(0, width - patch[2] + 1, (1,)).item())
        out[index, :, x0 : x0 + patch[0], y0 : y0 + patch[1], z0 : z0 + patch[2]] = 0.0
    return out


def augment(batch: torch.Tensor, voxel_mm: float) -> torch.Tensor:
    """Apply all random changes to a batch shaped (samples, 1, left-right, back-front, up).

    Mirroring is not needed, because the network gives the same answer for mirrored crops.
    """
    batch = random_affine(batch, voxel_mm)
    batch = random_gamma(batch)
    shape = (len(batch), 1, 1, 1, 1)
    batch = batch * (1 + _uniform(shape, 0.1, batch.device)) + _uniform(shape, 0.1, batch.device)
    batch = batch + torch.randn_like(batch) * 0.05
    return random_cutout(batch)
