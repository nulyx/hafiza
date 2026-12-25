"""Open raw scans, which come in many shapes and resolutions."""

from pathlib import Path

import nibabel as nib
import numpy as np

# The final scans have 1.5 mm voxels, so finer detail than this only costs time and memory.
TARGET_MM = 1.0


def reduce_resolution(volume: np.ndarray, affine: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Average neighbouring voxels along every axis that is much finer than needed."""
    sizes = np.linalg.norm(affine[:3, :3], axis=0)
    factors = np.maximum(1, np.rint(TARGET_MM / sizes)).astype(int)
    if (factors == 1).all():
        return volume, affine
    shape = [size // factor for size, factor in zip(volume.shape, factors, strict=True)]
    trimmed = volume[tuple(slice(n * f) for n, f in zip(shape, factors, strict=True))]
    blocks = trimmed.reshape([n for pair in zip(shape, factors, strict=True) for n in pair])
    # The centre of a block of voxels lies between them.
    step = np.diag([*factors, 1.0])
    step[:3, 3] = (factors - 1) / 2
    return blocks.mean(axis=(1, 3, 5)), affine @ step


def load_scan(path: Path) -> nib.Nifti1Image:
    """Load one 3D scan with voxels of about 1 mm."""
    image = nib.squeeze_image(nib.load(path))
    if len(image.shape) != 3:
        raise ValueError(f"expected one 3D volume, found shape {image.shape}")
    volume = np.nan_to_num(np.asarray(image.dataobj, dtype=np.float32))
    return nib.Nifti1Image(*reduce_resolution(volume, image.affine))
