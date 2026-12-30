"""Compare scans with each other to find people who appear under several ids."""

from collections.abc import Sequence

import numpy as np


def brain_rows(brains: np.ndarray) -> np.ndarray:
    """Turn brains into rows, keeping only voxels that are inside the brain in most scans."""
    sample = brains[:: max(1, len(brains) // 20)]
    mask = (sample > 0).mean(axis=0) > 0.9
    return np.stack([brain[mask].astype(np.float32) for brain in brains])


def _standardize(rows: np.ndarray) -> np.ndarray:
    rows = rows - rows.mean(axis=1, keepdims=True)
    norms = np.maximum(np.linalg.norm(rows, axis=1, keepdims=True), 1e-12)
    return rows / norms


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
