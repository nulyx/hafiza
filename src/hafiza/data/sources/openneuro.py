"""Download selected T1w scans from public OpenNeuro datasets hosted on AWS S3."""

import urllib.parse
import xml.etree.ElementTree as ET
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import pandas as pd

from hafiza.data.sources.remote_zip import download_gzip, read_url
from hafiza.progress import tqdm

S3_URL = "https://s3.amazonaws.com/openneuro.org"


def _strip_ns(tag: str) -> str:
    return tag.rsplit("}", 1)[-1]


def list_s3_keys(prefix: str) -> list[str]:
    """List all object keys under `prefix` in the public OpenNeuro S3 bucket."""
    keys: list[str] = []
    token: str | None = None
    while True:
        params = {"list-type": "2", "prefix": prefix}
        if token is not None:
            params["continuation-token"] = token
        xml_bytes = read_url(f"{S3_URL}?{urllib.parse.urlencode(params)}")
        root = ET.fromstring(xml_bytes)
        truncated = False
        next_token = None
        for child in root:
            name = _strip_ns(child.tag)
            if name == "Contents":
                for item in child:
                    if _strip_ns(item.tag) == "Key" and item.text:
                        keys.append(item.text)
            elif name == "IsTruncated":
                truncated = (child.text or "").lower() == "true"
            elif name == "NextContinuationToken":
                next_token = child.text
        if not truncated or not next_token:
            break
        token = next_token
    return keys


def find_t1w(dataset: str, subject: str, session: str) -> str | None:
    """Return the first T1w NIfTI path relative to `dataset/` for one subject and session."""
    prefix = f"{dataset}/{subject}/{session}/anat/"
    t1s = sorted(key for key in list_s3_keys(prefix) if key.endswith("_T1w.nii.gz"))
    if not t1s:
        return None
    return t1s[0].removeprefix(f"{dataset}/")


def download_t1w_scans(
    dataset: str, candidates: pd.DataFrame, root: Path, title: str
) -> pd.DataFrame:
    """Resolve and download one T1w scan per candidate row. Finished files are skipped."""
    root.mkdir(parents=True, exist_ok=True)
    manifest_path = root / "manifest.csv"
    if manifest_path.is_file():
        scans = pd.read_csv(manifest_path)
    else:

        def lookup(row: dict) -> dict | None:
            rel = find_t1w(dataset, row["subject"], row["session"])
            if rel is None:
                return None
            return row | {"path": rel}

        records = candidates.to_dict("records")
        with ThreadPoolExecutor(12) as pool:
            found = list(
                tqdm(
                    pool.map(lookup, records),
                    total=len(records),
                    desc=f"{title}: finding T1w scans",
                    unit="person",
                )
            )
        scans = pd.DataFrame([row for row in found if row is not None])
        scans.to_csv(manifest_path, index=False)

    missing = [path for path in scans["path"] if not (root / path).is_file()]
    if missing:
        with ThreadPoolExecutor(8) as pool:
            jobs = [
                pool.submit(download_gzip, f"{S3_URL}/{dataset}/{path}", root / path)
                for path in missing
            ]
            for job in tqdm(
                as_completed(jobs), total=len(jobs), desc=f"{title}: downloading", unit="file"
            ):
                job.result()
    return scans
