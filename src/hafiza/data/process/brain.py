"""Remove everything outside the brain with the deepbet network."""

import warnings

import nibabel as nib
import numpy as np
import torch


class BrainExtractor:
    """Find the brain in a raw head scan. Loading the network once saves time."""

    def __init__(self) -> None:
        if not hasattr(torch.jit, "load"):
            # PyTorch 2.16 moved this function, and deepbet still uses the old name.
            from torch.jit._serialization import load

            torch.jit.load = load
        from deepbet.bet import BrainExtraction

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            self._network = BrainExtraction(no_gpu=not torch.cuda.is_available())

    def __call__(self, image: nib.Nifti1Image) -> tuple[np.ndarray, float]:
        """Return the brain mask in the voxel order of the image, and its volume in cm3."""
        _, mask, volume = self._network.run(image)
        return np.asarray(mask.dataobj) > 0, float(volume)
