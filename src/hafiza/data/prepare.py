"""Build the clean scan tables and the matching arrays of hippocampus crops.

Usage: python -m hafiza.data.prepare
"""

from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import nibabel as nib
import numpy as np
import pandas as pd
from tqdm import tqdm

from hafiza.data.crop import crop_hippocampus
from hafiza.data.folds import assign_folds
from hafiza.data.process.standard import build_template, standardize_all, stay_in_background
from hafiza.data.similarity import group_people, load_brain_matrix, similarity_matrix
from hafiza.data.sources import brainlat, radiata, zenodo

# Scans of different people stay below 0.48 and matching ids start at 0.66.
SAME_PERSON_THRESHOLD = 0.55

DEFAULT_OUTPUT = Path("data/processed")
# Aligned brains of the raw datasets, kept so that an interrupted run can continue.
DEFAULT_WORK = Path("data/interim")

COLUMNS = [
    "person_id",
    "participant_id",
    "cohort",
    "scanner",
    "age",
    "sex",
    "label",
    "total_intracranial_volume",
    "path",
]


def load_crop(path: Path) -> np.ndarray:
    """Load one scan and return its hippocampus crop."""
    image = nib.load(path)
    return crop_hippocampus(np.asarray(image.dataobj, dtype=np.float32), image.affine)


def load_crops(paths: Sequence[str], title: str) -> np.ndarray:
    """Cut the hippocampus box out of every scan."""
    with ThreadPoolExecutor(4) as pool:
        crops = tqdm(pool.map(load_crop, map(Path, paths)), total=len(paths), desc=title)
        return np.stack(list(crops))


def prepare_radiata(root: Path = radiata.DEFAULT_DIR) -> pd.DataFrame:
    """Return the Radiata scans in the common format."""
    scans = radiata.select_scans(radiata.read_metadata(root))
    parts = scans[["scanner_manufacturer", "scanner_model", "field_strength"]].astype(str)
    return scans.assign(
        cohort="OASIS",
        scanner=parts.agg(" ".join, axis=1),
        path=[str(root / path) for path in scans["t1_local_path"]],
    )


def add_person_ids(scans: pd.DataFrame) -> pd.DataFrame:
    """Give scans of the same person one id, also when the person has several ids."""
    matrix = load_brain_matrix([Path(path) for path in scans["path"]])
    people = group_people(
        scans["participant_id"].tolist(), similarity_matrix(matrix), SAME_PERSON_THRESHOLD
    )
    if repeated := scans["participant_id"].nunique() - len(set(people)):
        print(f"{scans['cohort'].iloc[0]}: {repeated} ids belong to a person with another id")
    return scans.assign(person_id=people)


def save(scans: pd.DataFrame, output: Path, prefix: str, title: str) -> None:
    """Save a table and its crops. Row N of the table describes crop N of the array."""
    output.mkdir(parents=True, exist_ok=True)
    np.save(output / f"{prefix}crops.npy", load_crops(scans["path"].tolist(), title))
    columns = [*COLUMNS, "fold"] if "fold" in scans else COLUMNS
    scans[columns].to_csv(output / f"{prefix}scans.csv", index=False)


def prepare(output: Path = DEFAULT_OUTPUT, work: Path = DEFAULT_WORK) -> None:
    """Save scans.csv and crops.npy for cross-validation, and external_* for the last test."""
    stay_in_background()
    oasis = prepare_radiata()
    template = build_template([Path(path) for path in oasis["path"][::6]], work / "template.nii.gz")
    raw = {}
    for name, source in {"BrainLat": brainlat, "Zenodo": zenodo}.items():
        raw[name] = standardize_all(
            source.read_scans(),
            source.DEFAULT_DIR,
            work / name.lower(),
            template,
            f"{name}: processing",
        )
    print("Looking for people who appear more than once")
    scans = pd.concat([add_person_ids(oasis), add_person_ids(raw["BrainLat"])], ignore_index=True)
    scans["fold"] = assign_folds(scans)
    save(scans, output, "", "Cutting hippocampus boxes")
    save(add_person_ids(raw["Zenodo"]), output, "external_", "Cutting external boxes")


def summarize(output: Path = DEFAULT_OUTPUT) -> str:
    """Return the number of people of every dataset and label."""
    tables = [pd.read_csv(output / f"{prefix}scans.csv") for prefix in ("", "external_")]
    scans = pd.concat(tables)
    return scans.pivot_table(
        index="cohort", columns="label", values="person_id", aggfunc="nunique", fill_value=0
    ).to_string()


if __name__ == "__main__":
    prepare()
    print(f"\nPeople per dataset:\n{summarize()}\n\nSaved to {DEFAULT_OUTPUT}")
