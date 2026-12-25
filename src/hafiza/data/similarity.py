"""Compare scans with each other to find people who appear under several ids."""

from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import nibabel as nib
import numpy as np


def load_small(path: Path) -> np.ndarray:
    """Load a scan at half resolution by averaging 2x2x2 blocks."""
    volume = np.asarray(nib.load(path).dataobj, dtype=np.float32)
    x, y, z = (size // 2 for size in volume.shape)
    blocks = volume[: x * 2, : y * 2, : z * 2].reshape(x, 2, y, 2, z, 2)
    return blocks.mean(axis=(1, 3, 5))


def load_brain_matrix(paths: Sequence[Path], workers: int = 4) -> np.ndarray:
    """Stack scans as rows, keeping only voxels that are inside the brain in most scans."""
    sample = np.stack([load_small(path) for path in paths[:: max(1, len(paths) // 20)]])
    mask = (sample > 0).mean(axis=0) > 0.9
    with ThreadPoolExecutor(workers) as pool:
        return np.stack(list(pool.map(lambda path: load_small(path)[mask], paths)))


def _standardize(rows: np.ndarray) -> np.ndarray:
    rows = rows - rows.mean(axis=1, keepdims=True)
    return rows / np.linalg.norm(rows, axis=1, keepdims=True)


def similarity_matrix(scans: np.ndarray) -> np.ndarray:
    """Correlate every pair of scans after removing the anatomy they all share."""
    scans = _standardize(scans)
    unique = _standardize(scans - scans.mean(axis=0))
    return unique @ unique.T


def group_people(ids: Sequence[str], similarity: np.ndarray, threshold: float) -> list[str]:
    """Give one shared id to all ids that are linked by a similarity above the threshold."""
    parent = {name: name for name in ids}

    def find(name: str) -> str:
        while parent[name] != name:
            name = parent[name]
        return name

    for i, j in zip(*np.nonzero(np.triu(similarity, k=1) > threshold), strict=True):
        first, second = sorted((find(ids[i]), find(ids[j])))
        parent[second] = first
    return [find(name) for name in ids]
