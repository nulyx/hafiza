"""Align a brain with the average Radiata brain. Runs on a graphics card if there is one."""

import nibabel as nib
import numpy as np
import torch
from torch.nn import functional

SMOOTHING_MM = 0.5
# About the distance from the centre to the edge of the brain. Shifts are measured in this
# unit, so that a step of any parameter moves the edge of the brain by a similar distance.
BRAIN_RADIUS_MM = 70.0
# Resolution divisor, number of steps, step size and whether the brain may only be moved,
# turned and resized. Small steps make sure that a brain is never turned upside down.
STAGES = ((4, 120, 0.02, True), (2, 60, 0.005, False), (1, 25, 0.002, False))


def _shrink(
    volume: torch.Tensor, affine: torch.Tensor, factor: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """Average blocks of voxels and return the matching affine."""
    step = torch.diag(torch.tensor([factor, factor, factor, 1.0])).to(affine)
    step[:3, 3] = (factor - 1) / 2
    return functional.avg_pool3d(volume, factor), affine @ step


def _to_unit_box(shape: torch.Size, like: torch.Tensor) -> torch.Tensor:
    """Return the matrix from voxel numbers to the -1 to 1 range that PyTorch samples with."""
    matrix = torch.zeros(4, 4).to(like)
    for axis, size in enumerate(shape[-3:]):
        # PyTorch lists the axes the other way around.
        matrix[2 - axis, axis] = 2 / (size - 1)
        matrix[2 - axis, 3] = -1
    matrix[3, 3] = 1
    return matrix


def _sample(
    moving: torch.Tensor,
    moving_affine: torch.Tensor,
    shape: torch.Size,
    fixed_affine: torch.Tensor,
    transform: torch.Tensor,
) -> torch.Tensor:
    """Read the moving volume at the voxels of the fixed one."""
    to_moving = _to_unit_box(moving.shape, transform) @ torch.linalg.inv(moving_affine)
    to_fixed = fixed_affine @ torch.linalg.inv(_to_unit_box(shape, transform))
    matrix = (to_moving @ transform @ to_fixed)[None, :3]
    grid = functional.affine_grid(matrix, list(shape), align_corners=True)
    return functional.grid_sample(moving, grid, align_corners=True)


def _similar(linear: torch.Tensor) -> torch.Tensor:
    """Keep only the turning and the overall size of a linear change."""
    size = linear.trace() / 3 * torch.eye(3).to(linear)
    return (linear - linear.T) / 2 + size


def _center(volume: torch.Tensor, affine: torch.Tensor) -> torch.Tensor:
    """Return the centre of mass in millimetres."""
    volume = volume[0, 0]
    total = volume.sum()
    if total <= 0:
        raise ValueError("Cannot align an empty volume")
    voxel = [
        (volume.sum(dim=[d for d in range(3) if d != axis]) * torch.arange(size).to(volume)).sum()
        / total
        for axis, size in enumerate(volume.shape)
    ]
    return affine[:3, :3] @ torch.stack(voxel) + affine[:3, 3]


def _correlation(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    a, b = a - a.mean(), b - b.mean()
    return (a * b).sum() / (a.square().sum() * b.square().sum()).sqrt().clamp_min(1e-6)


def _smooth(volume: torch.Tensor, affine: torch.Tensor) -> torch.Tensor:
    """Blur slightly, so that the larger target voxels do not pick up scanner noise."""
    for axis, spacing in enumerate(affine[:3, :3].norm(dim=0).tolist()):
        offsets = torch.arange(-2, 3).to(volume) * spacing
        kernel = torch.exp(-0.5 * (offsets / SMOOTHING_MM) ** 2)
        shape = [1, 1, 1, 1, 1]
        shape[axis + 2] = 5
        padding = [2 if other == axis else 0 for other in range(3)]
        kernel = (kernel / kernel.sum()).reshape(shape)
        volume = functional.conv3d(volume, kernel, padding=padding)
    return volume


def align(
    brain: np.ndarray, affine: np.ndarray, template: nib.Nifti1Image, device: str = "cpu"
) -> np.ndarray:
    """Move, turn, scale and shear the brain so that it lies on the template."""

    def load(array: np.ndarray) -> torch.Tensor:
        return torch.tensor(np.asarray(array, dtype=np.float32), device=device)

    fixed, fixed_affine = load(template.dataobj)[None, None], load(template.affine)
    moving, moving_affine = load(brain)[None, None], load(affine)
    fixed_center, moving_center = _center(fixed, fixed_affine), _center(moving, moving_affine)

    def build(shift: torch.Tensor, linear: torch.Tensor) -> torch.Tensor:
        """Return the matrix from template to scan millimetres."""
        matrix = torch.linalg.matrix_exp(linear)
        offset = moving_center + shift * BRAIN_RADIUS_MM - matrix @ fixed_center
        last = torch.tensor([[0.0, 0.0, 0.0, 1.0]], device=device)
        return torch.cat([torch.cat([matrix, offset[:, None]], dim=1), last])

    shift, linear = torch.zeros(3, device=device), torch.zeros(3, 3, device=device)
    for factor, steps, step_size, only_similar in STAGES:
        small, small_affine = _shrink(fixed, fixed_affine, factor)
        small_moving, small_moving_affine = _shrink(moving, moving_affine, factor)
        shift.requires_grad_()
        linear.requires_grad_()
        optimizer = torch.optim.Adam([shift, linear], lr=step_size)
        schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, steps, step_size / 20)
        for _ in range(steps):
            change = _similar(linear) if only_similar else linear
            moved = _sample(
                small_moving, small_moving_affine, small.shape, small_affine, build(shift, change)
            )
            loss = -_correlation(moved, small)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            schedule.step()
        shift = shift.detach()
        linear = _similar(linear.detach()) if only_similar else linear.detach()

    with torch.no_grad():
        moving = _smooth(moving, moving_affine)
        moved = _sample(moving, moving_affine, fixed.shape, fixed_affine, build(shift, linear))
    return moved[0, 0].cpu().numpy()


def similarity(volume: np.ndarray, template: np.ndarray) -> float:
    """Correlate a volume with the template inside the brain. Bad alignments score low."""
    inside = template > 0.1
    return float(np.corrcoef(volume[inside], template[inside])[0, 1])
