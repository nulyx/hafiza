"""Prepare the public MNI152 brain, so that no real person has to be shown.

Copyright (C) 1993-2004 Louis Collins, McConnell Brain Imaging Centre, Montreal Neurological
Institute, McGill University. It may be used, copied, modified and distributed freely.
"""

from pathlib import Path
from urllib.request import urlopen

import nibabel as nib
import numpy as np
from scipy.ndimage import affine_transform

from hafiza.data.crop import crop_hippocampus, shrink_brain
from hafiza.data.process.intensity import match_tissues
from hafiza.data.region import BRAIN, Region

URL = (
    "https://raw.githubusercontent.com/nilearn/nilearn/0.12.1/nilearn/datasets/data/"
    "mni_icbm152_t1_tal_nlin_sym_09a_converted.nii.gz"
)
FILE = Path("data/template/mni152.nii.gz")
# The grid of the prepared scans.
AFFINE = np.array([[-1.5, 0, 0, 84], [0, 1.5, 0, -120], [0, 0, 1.5, -72], [0, 0, 0, 1]])
SHAPE = (113, 137, 113)


def load_template(region: Region, path: Path = FILE) -> np.ndarray:
    """Return the template brain in the same form as the input of the model."""
    if not path.is_file():
        path.parent.mkdir(parents=True, exist_ok=True)
        with urlopen(URL, timeout=60) as answer:
            path.write_bytes(answer.read())
    image = nib.load(path)
    to_voxels = np.linalg.inv(image.affine) @ AFFINE
    volume = affine_transform(
        image.get_fdata(dtype=np.float32), to_voxels[:3, :3], to_voxels[:3, 3], SHAPE, order=1
    )
    volume = match_tissues(volume, volume > 0.05 * volume.max())
    part = shrink_brain(volume) if region is BRAIN else crop_hippocampus(volume, AFFINE)
    return region.pad(part)
