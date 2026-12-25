"""Bring scans of different scanners to the same brightness scale."""

import numpy as np
import SimpleITK as sitk

# Mean brightness of fluid, grey matter and white matter in the Radiata scans.
TISSUE_LEVELS = (0.31, 0.65, 0.94)
MAX_LEVEL = 1.4


def correct_bias(volume: np.ndarray, mask: np.ndarray, shrink: int = 4) -> np.ndarray:
    """Remove the slow brightness change that the scanner adds across the head."""
    image = sitk.GetImageFromArray(volume.astype(np.float32))
    region = sitk.GetImageFromArray(mask.astype(np.uint8))
    n4 = sitk.N4BiasFieldCorrectionImageFilter()
    n4.SetMaximumNumberOfIterations([30, 30, 20])
    n4.Execute(sitk.Shrink(image, [shrink] * 3), sitk.Shrink(region, [shrink] * 3))
    field = sitk.GetArrayFromImage(n4.GetLogBiasFieldAsImage(image))
    return volume / np.exp(field)


def tissue_centers(values: np.ndarray, rounds: int = 50) -> np.ndarray:
    """Split brain voxels into three brightness groups (k-means) and return their means."""
    values = np.sort(values[:: max(1, len(values) // 100_000)])
    centers = np.quantile(values, [0.05, 0.45, 0.85])
    totals = np.concatenate([[0.0], np.cumsum(values, dtype=np.float64)])
    for _ in range(rounds):
        edges = np.searchsorted(values, (centers[1:] + centers[:-1]) / 2)
        edges = np.array([0, *edges, len(values)])
        if (np.diff(edges) == 0).any():
            raise ValueError("Could not separate three tissue types")
        centers = np.diff(totals[edges]) / np.diff(edges)
    return centers


def match_tissues(volume: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Stretch the brightness so that the three tissues get their usual levels.

    Only the levels change. The amount of fluid, which grows with atrophy, stays the same.
    """
    low, middle, high = tissue_centers(volume[mask])
    top = high + (MAX_LEVEL - TISSUE_LEVELS[2]) * (high - middle) / (
        TISSUE_LEVELS[2] - TISSUE_LEVELS[1]
    )
    levels = np.interp(volume, [0, low, middle, high, top], [0, *TISSUE_LEVELS, MAX_LEVEL])
    return np.where(mask, levels, 0).astype(np.float32)
