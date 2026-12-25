"""Build the clean scan tables and the matching arrays of model inputs.

Usage: python -m hafiza.data.prepare
"""

import argparse
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import nibabel as nib
import numpy as np
import pandas as pd

from hafiza.data.crop import crop_hippocampus, shrink_brain
from hafiza.data.folds import assign_folds
from hafiza.data.process.standard import build_template, standardize_all, stay_in_background
from hafiza.data.similarity import brain_rows, group_people, similarity_matrix
from hafiza.data.sources import brainlat, radiata, zenodo
from hafiza.progress import tqdm

# Scans of different people stay below 0.48 and matching ids start at 0.66.
SAME_PERSON_THRESHOLD = 0.55

DEFAULT_OUTPUT = Path("data/processed")
# Aligned brains of the raw datasets, kept so that an interrupted run can continue.
DEFAULT_WORK = Path("data/interim")

# Files of the hospital that is only used as the last test start with this.
EXTERNAL = "external_"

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


def load_input(path: Path) -> tuple[np.ndarray, np.ndarray]:
    """Load one scan and return its hippocampus crop and the small whole brain."""
    image = nib.load(path)
    volume = np.asarray(image.dataobj, dtype=np.float32)
    parts = crop_hippocampus(volume, image.affine), shrink_brain(volume)
    return tuple(part.astype(np.float16) for part in parts)


def load_inputs(paths: Sequence[str], title: str) -> tuple[np.ndarray, np.ndarray]:
    """Load the crops and the small brains of all scans."""
    with ThreadPoolExecutor(4) as pool:
        inputs = pool.map(load_input, map(Path, paths))
        crops, brains = zip(*tqdm(inputs, total=len(paths), desc=title, unit="scan"), strict=True)
    return np.stack(crops), np.stack(brains)


def prepare_radiata(root: Path = radiata.DEFAULT_DIR) -> pd.DataFrame:
    """Return the Radiata scans in the common format."""
    scans = radiata.select_scans(radiata.read_metadata(root))
    parts = scans[["scanner_manufacturer", "scanner_model", "field_strength"]].astype(str)
    return scans.assign(
        cohort="OASIS",
        scanner=parts.agg(" ".join, axis=1),
        path=[str(root / path) for path in scans["t1_local_path"]],
    )


def find_people(scans: pd.DataFrame, brains: np.ndarray) -> pd.Series:
    """Give scans of the same person one id, also when the person has several ids.

    Every cohort is searched on its own. Scans of one hospital look a bit alike, so a search
    over several hospitals would mistake different people for the same person.
    """
    people = pd.Series("", index=scans.index, name="person_id")
    for cohort, part in scans.reset_index(drop=True).groupby("cohort"):
        similarity = similarity_matrix(brain_rows(brains[part.index.to_numpy()]))
        ids = part["participant_id"].tolist()
        found = group_people(ids, similarity, SAME_PERSON_THRESHOLD)
        people.iloc[part.index] = found
        if repeated := len(set(ids)) - len(set(found)):
            print(f"{cohort}: {repeated} ids belong to a person with another id")
    return people


def save_table(scans: pd.DataFrame, brains: np.ndarray, output: Path, prefix: str) -> None:
    """Find repeated people, assign the folds and save the table."""
    scans = scans.assign(person_id=find_people(scans, brains))
    columns = COLUMNS
    if prefix != EXTERNAL:
        scans["fold"] = assign_folds(scans)
        columns = [*COLUMNS, "fold"]
    scans[columns].to_csv(output / f"{prefix}scans.csv", index=False)


def save(scans: pd.DataFrame, output: Path, prefix: str, title: str) -> None:
    """Save a table and its images. Row N of the table describes image N of both arrays."""
    output.mkdir(parents=True, exist_ok=True)
    crops, brains = load_inputs(scans["path"].tolist(), title)
    np.save(output / f"{prefix}crops.npy", crops)
    np.save(output / f"{prefix}brains.npy", brains)
    save_table(scans, brains, output, prefix)


def refresh_tables(output: Path = DEFAULT_OUTPUT) -> None:
    """Find repeated people and assign the folds again, using the saved images."""
    for prefix in ("", EXTERNAL):
        brains = np.load(output / f"{prefix}brains.npy", mmap_mode="r")
        save_table(pd.read_csv(output / f"{prefix}scans.csv"), brains, output, prefix)


def prepare(
    output: Path = DEFAULT_OUTPUT, work: Path = DEFAULT_WORK, all_cores: bool = False
) -> None:
    """Save the scans for cross-validation, and external_* files for the last test."""
    if not all_cores:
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
    scans = pd.concat([oasis, raw["BrainLat"]], ignore_index=True)
    save(scans, output, "", "Saving the model inputs")
    save(raw["Zenodo"], output, EXTERNAL, "Saving the external test")


def summarize(output: Path = DEFAULT_OUTPUT) -> str:
    """Return the number of people of every dataset and label."""
    tables = [pd.read_csv(output / f"{prefix}scans.csv") for prefix in ("", EXTERNAL)]
    scans = pd.concat(tables)
    return scans.pivot_table(
        index="cohort", columns="label", values="person_id", aggfunc="nunique", fill_value=0
    ).to_string()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--only-tables", action="store_true", help="keep the images, renew people and folds"
    )
    if parser.parse_args().only_tables:
        refresh_tables()
    else:
        prepare()
    print(f"\nPeople per dataset:\n{summarize()}\n\nSaved to {DEFAULT_OUTPUT}")
