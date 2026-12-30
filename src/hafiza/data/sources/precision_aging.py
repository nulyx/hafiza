"""Download healthy older-adult T1 scans from the Precision Aging Network (OpenNeuro ds007522).

Eligibility requires no diagnosis of memory loss or dementia. License: CC0.
https://openneuro.org/datasets/ds007522 (version 3.0.2)
"""

import io
from pathlib import Path

import pandas as pd

from hafiza.data.sources.openneuro import S3_URL, download_t1w_scans
from hafiza.data.sources.radiata import MIN_AGE
from hafiza.data.sources.remote_zip import read_url

DATASET = "ds007522"
DEFAULT_DIR = Path("data/raw/precision_aging")
SEXES = {"Male": "male", "Female": "female", "M": "male", "F": "female"}


def select_participants(table: pd.DataFrame) -> pd.DataFrame:
    """Keep participants aged 60 or older for baseline ses-01 age-regression pretraining."""
    people = table.copy()
    people["age"] = pd.to_numeric(people["age"], errors="coerce")
    people = people[people["age"] >= MIN_AGE].reset_index(drop=True)
    site = people["site"].fillna("unknown").astype(str) if "site" in people else "unknown"
    return pd.DataFrame(
        {
            "participant_id": "PAN-" + people["participant_id"].str.removeprefix("sub-"),
            "subject": people["participant_id"],
            "session": "ses-01",
            "cohort": "PAN-" + site,
            "age": people["age"].astype(float),
            "sex": people["sex"].map(SEXES).fillna("unknown"),
        }
    )


def download(root: Path = DEFAULT_DIR) -> pd.DataFrame:
    """Download participants.tsv and one baseline T1w scan per 60+ participant."""
    root.mkdir(parents=True, exist_ok=True)
    table_path = root / "participants.tsv"
    if not table_path.is_file():
        content = read_url(f"{S3_URL}/{DATASET}/participants.tsv")
        pd.read_csv(io.BytesIO(content), sep="\t")
        table_path.write_bytes(content)
    candidates = select_participants(pd.read_csv(table_path, sep="\t", dtype=str))
    return download_t1w_scans(DATASET, candidates, root, "Precision Aging")


def read_scans(root: Path = DEFAULT_DIR) -> pd.DataFrame:
    """Read the resolved manifest of downloaded Precision Aging scans."""
    return pd.read_csv(root / "manifest.csv")
