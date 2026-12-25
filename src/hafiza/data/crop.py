"""Cut the inputs of the model out of an MNI-aligned scan."""

import nibabel as nib
import numpy as np

# Midpoint between the two hippocampi in MNI space (mm): left-right, back-front, down-up.
BOX_CENTER_MM = (0.0, -22.0, -12.0)
# Box size in voxels. At 1.5 mm this is 96 x 72 x 60 mm, which leaves room around the
# hippocampi because the scans are only roughly aligned with each other.
BOX_SHAPE = (64, 48, 40)
# The whole brain is stored with 3 mm voxels, which is about as much data as the box.
BRAIN_SHAPE = (56, 68, 56)


def box_slices(affine: np.ndarray, volume_shape: tuple[int, ...]) -> tuple[slice, ...]:
    """Convert the box from MNI millimetres to voxel slices of the given volume."""
    center = nib.affines.apply_affine(np.linalg.inv(affine), BOX_CENTER_MM)
    starts = np.rint(center - (np.array(BOX_SHAPE) - 1) / 2).astype(int)
    stops = starts + BOX_SHAPE
    if (starts < 0).any() or (stops > volume_shape).any():
        raise ValueError(f"Box {starts} to {stops} does not fit in volume {volume_shape}")
    return tuple(slice(int(a), int(b)) for a, b in zip(starts, stops, strict=True))


def crop_hippocampus(volume: np.ndarray, affine: np.ndarray) -> np.ndarray:
    """Return the part of the volume that contains both hippocampi."""
    return volume[box_slices(affine, volume.shape)]


def shrink_brain(volume: np.ndarray) -> np.ndarray:
    """Return the whole brain at half the resolution, for models that look at everything."""
    x, y, z = BRAIN_SHAPE
    blocks = volume[: 2 * x, : 2 * y, : 2 * z].reshape(x, 2, y, 2, z, 2)
    return blocks.mean(axis=(1, 3, 5))
