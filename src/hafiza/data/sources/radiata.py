"""Download the OASIS part of the Radiata brain-structure dataset."""

from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import pandas as pd

from hafiza.data.sources.remote_zip import download_gzip, read_url
from hafiza.progress import tqdm

# Pinned so that every run uses exactly the same files.
REVISION = "aea73e2a9734955407eb8bcf2325b479a5f39144"
URL = f"https://huggingface.co/datasets/radiata-ai/brain-structure/resolve/{REVISION}"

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


def download(root: Path = DEFAULT_DIR) -> pd.DataFrame:
    """Download the metadata and the selected scans. Finished files are skipped."""
    root.mkdir(parents=True, exist_ok=True)
    if not (root / "metadata.csv").is_file():
        (root / "metadata.csv").write_bytes(read_url(f"{URL}/metadata.csv"))
    scans = select_scans(read_metadata(root))
    missing = [path for path in scans["t1_local_path"] if not (root / path).is_file()]
    if missing:
        with ThreadPoolExecutor(8) as pool:
            jobs = [pool.submit(download_gzip, f"{URL}/{path}", root / path) for path in missing]
            title = "Radiata: downloading"
            for job in tqdm(as_completed(jobs), total=len(jobs), desc=title, unit="file"):
                job.result()
    return scans


if __name__ == "__main__":
    selected = download()
    print(f"{len(selected)} scans ready in {DEFAULT_DIR}")
