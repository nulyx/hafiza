"""Build the clean scan table and the matching array of hippocampus crops."""

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import nibabel as nib
import numpy as np
import pandas as pd

from hafiza.data.crop import crop_hippocampus
from hafiza.data.folds import assign_folds
from hafiza.data.radiata import DEFAULT_DIR, read_metadata, select_scans
from hafiza.data.similarity import group_people, load_brain_matrix, similarity_matrix

# Scans of different people stay below 0.48 and matching ids start at 0.66.
SAME_PERSON_THRESHOLD = 0.55

DEFAULT_OUTPUT = Path("data/processed")


def load_crop(path: Path) -> np.ndarray:
    """Load one scan and return its hippocampus crop."""
    image = nib.load(path)
    return crop_hippocampus(np.asarray(image.dataobj, dtype=np.float32), image.affine)


def prepare(root: Path = DEFAULT_DIR, output: Path = DEFAULT_OUTPUT) -> pd.DataFrame:
    """Save scans.csv and crops.npy. Row N of the table describes crop N of the array."""
    scans = select_scans(read_metadata(root))
    paths = [root / path for path in scans["t1_local_path"]]
    matrix = load_brain_matrix(paths)
    people = group_people(
        scans["participant_id"].tolist(), similarity_matrix(matrix), SAME_PERSON_THRESHOLD
    )
    scans.insert(0, "person_id", people)
    # The original split puts some people in several parts, so it must not be used.
    scans = scans.drop(columns=["split", "clinical_diagnosis"])
    scans["fold"] = assign_folds(scans)
    with ThreadPoolExecutor(4) as pool:
        crops = np.stack(list(pool.map(load_crop, paths)))
    output.mkdir(parents=True, exist_ok=True)
    scans.to_csv(output / "scans.csv", index=False)
    np.save(output / "crops.npy", crops)
    return scans


if __name__ == "__main__":
    table = prepare()
    print(f"{len(table)} scans of {table['person_id'].nunique()} people saved to {DEFAULT_OUTPUT}")
