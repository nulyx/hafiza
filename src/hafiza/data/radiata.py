"""Download the OASIS part of the Radiata brain-structure dataset."""

from pathlib import Path

import pandas as pd
from huggingface_hub import hf_hub_download, snapshot_download

REPO_ID = "radiata-ai/brain-structure"
# Pinned so that every run uses exactly the same files.
REVISION = "aea73e2a9734955407eb8bcf2325b479a5f39144"

STUDIES = ("OASIS-1", "OASIS-2")
MIN_AGE = 60
LABELS = {"cognitively_normal": "CN", "Alzheimers_disease": "AD"}

DEFAULT_DIR = Path("data/raw/radiata")


def select_scans(metadata: pd.DataFrame) -> pd.DataFrame:
    """Keep OASIS scans of people aged 60 or older and add a short label column."""
    keep = metadata["study"].isin(STUDIES) & (metadata["age"] >= MIN_AGE)
    scans = metadata[keep].reset_index(drop=True)
    scans["label"] = scans["clinical_diagnosis"].map(LABELS)
    if scans["label"].isna().any():
        raise ValueError("Unknown clinical_diagnosis value in metadata")
    return scans


def read_metadata(root: Path = DEFAULT_DIR) -> pd.DataFrame:
    """Read the metadata table, keeping ids as text so leading zeros survive."""
    return pd.read_csv(root / "metadata.csv", dtype={"participant_id": str, "session_id": str})


def download(root: Path = DEFAULT_DIR, max_workers: int = 8) -> pd.DataFrame:
    """Download the metadata and the selected scans. Finished files are skipped."""
    source = {"repo_id": REPO_ID, "repo_type": "dataset", "revision": REVISION, "local_dir": root}
    hf_hub_download(filename="metadata.csv", **source)
    scans = select_scans(read_metadata(root))
    snapshot_download(
        allow_patterns=scans["t1_local_path"].tolist(), max_workers=max_workers, **source
    )
    missing = [path for path in scans["t1_local_path"] if not (root / path).is_file()]
    if missing:
        raise FileNotFoundError(f"{len(missing)} scans are missing, first: {missing[0]}")
    return scans


if __name__ == "__main__":
    selected = download()
    print(f"{len(selected)} scans ready in {DEFAULT_DIR}")
