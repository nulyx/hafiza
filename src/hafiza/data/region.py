"""The parts of the brain that a model can look at."""

from dataclasses import dataclass

import numpy as np

from hafiza.data.crop import BOX_CENTER_MM


@dataclass(frozen=True)
class Region:
    """One kind of model input, and where it lies in the brain."""

    name: str
    file: str
    voxel_mm: float
    center_mm: tuple[float, float, float]
    # Empty voxels added on both sides of every axis. The network halves each side of the brain
    # three times, so sizes that cannot be divided would lose their last slices.
    padding: tuple[int, int, int] = (0, 0, 0)

    def pad(self, volumes: np.ndarray) -> np.ndarray:
        """Add the empty border to one volume or to a stack of volumes."""
        border = [(0, 0)] * (volumes.ndim - 3) + [(size, size) for size in self.padding]
        return np.pad(volumes, border)


HIPPOCAMPUS = Region("hippocampus", "crops.npy", 1.5, BOX_CENTER_MM)
BRAIN = Region("brain", "brains.npy", 3.0, (0.75, -18.75, 11.25), padding=(4, 2, 0))
REGIONS = {region.name: region for region in (HIPPOCAMPUS, BRAIN)}
