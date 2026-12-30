"""Download healthy older-adult T1 scans from the Dallas Lifespan Brain Study (OpenNeuro ds004856).

Follows cognitively healthy adults across adulthood. License: CC0.
https://openneuro.org/datasets/ds004856 (version 1.3.0)
"""

import io
from pathlib import Path

import pandas as pd

from hafiza.data.sources.openneuro import S3_URL, download_t1w_scans
from hafiza.data.sources.radiata import MIN_AGE
from hafiza.data.sources.remote_zip import read_url

DATASET = "ds004856"
DEFAULT_DIR = Path("data/raw/dallas_lifespan")
SEXES = {"m": "male", "f": "female", "M": "male", "F": "female"}
WAVES = (1, 2, 3)


def select_participants(table: pd.DataFrame) -> pd.DataFrame:
    """Pick the first MRI wave aged 60 or older for each participant (one T1 per person)."""
    rows = []
    for record in table.to_dict("records"):
        subject = str(record["participant_id"])
        sex = SEXES.get(str(record.get("Sex", "")).strip(), "unknown")
        for wave in WAVES:
            raw_age = pd.to_numeric(record.get(f"AgeMRI_W{wave}"), errors="coerce")
            if pd.notna(raw_age) and float(raw_age) >= MIN_AGE:
                rows.append(
                    {
                        "participant_id": "DLBS-" + subject.removeprefix("sub-"),
                        "subject": subject,
                        "session": f"ses-wave{wave}",
                        "cohort": "DLBS",
                        "age": float(raw_age),
                        "sex": sex,
                    }
                )
                break
    return pd.DataFrame(rows)


def download(root: Path = DEFAULT_DIR) -> pd.DataFrame:
    """Download participants.tsv and one 60+ T1w scan per Dallas Lifespan participant."""
    root.mkdir(parents=True, exist_ok=True)
    table_path = root / "participants.tsv"
    if not table_path.is_file():
        content = read_url(f"{S3_URL}/{DATASET}/participants.tsv")
        pd.read_csv(io.BytesIO(content), sep="\t")
        table_path.write_bytes(content)
    candidates = select_participants(pd.read_csv(table_path, sep="\t", dtype=str))
    return download_t1w_scans(DATASET, candidates, root, "Dallas Lifespan")


def read_scans(root: Path = DEFAULT_DIR) -> pd.DataFrame:
    """Read the resolved manifest of downloaded Dallas Lifespan scans."""
    return pd.read_csv(root / "manifest.csv")
