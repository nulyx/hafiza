"""Download the Alzheimer and control scans of a hospital in Spain, published on Zenodo.

The people were scanned at one hospital that is not part of any other dataset here, so they
are only used as an external test. License: CC BY 4.0, https://zenodo.org/records/3935636
"""

import io
import zipfile
from pathlib import Path

import pandas as pd

from hafiza.data.sources.radiata import MIN_AGE
from hafiza.data.sources.remote_zip import list_members, read_url
from hafiza.data.sources.transfer import Item, download_items

URL = "https://zenodo.org/records/3935636/files"
TABLE = "clinical_data_id_age_gender.csv"
# "ea" is Alzheimer's disease and "crl" is a healthy control. People with bipolar disorder
# ("tb") are left out.
LABELS = {"ea": "AD", "crl": "CN"}
SEXES = {1: "female", 2: "male"}

DEFAULT_DIR = Path("data/raw/zenodo")


def select_scans(people: pd.DataFrame) -> pd.DataFrame:
    """Keep people with Alzheimer's disease and healthy controls aged 60 or older."""
    people = people[people["Subject"].isin(LABELS) & (people["Age"] >= MIN_AGE)]
    people = people.reset_index(drop=True)
    names = people["Subject"] + "_" + people["id"].astype(str)
    return pd.DataFrame(
        {
            "participant_id": "Zenodo-" + names,
            "cohort": "Zenodo",
            "scanner": "unknown 1.5",
            "age": people["Age"].astype(float),
            "sex": people["gender"].map(SEXES),
            "label": people["Subject"].map(LABELS),
            "path": "T1_original/" + names + ".nii.gz",
        }
    )


def read_scans(root: Path = DEFAULT_DIR) -> pd.DataFrame:
    """Read the downloaded table and return the selected scans."""
    return select_scans(pd.read_csv(root / TABLE, sep=None, engine="python"))


def download(root: Path = DEFAULT_DIR) -> pd.DataFrame:
    """Download the table and the selected scans. Finished files are skipped."""
    root.mkdir(parents=True, exist_ok=True)
    if not (root / TABLE).is_file():
        archive = zipfile.ZipFile(io.BytesIO(read_url(f"{URL}/Clinical_data.zip?download=1")))
        (root / TABLE).write_bytes(archive.read(TABLE))
    scans = read_scans(root)
    if not all((root / path).is_file() for path in scans["path"]):
        url = f"{URL}/T1_preprocessed.zip?download=1"
        members = {member.filename: member for member in list_members(url)}
        items = [Item(url, members[path], root / path) for path in scans["path"]]
        download_items(items, "Zenodo: downloading")
    return scans
