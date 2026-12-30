"""Download the usable part of BrainLat, a dementia dataset from Latin America.

BrainLat is in the public domain (CC0). This uses the copy inside FOMO260K, which needs no
account: https://huggingface.co/datasets/FOMO-MRI/FOMO260K
"""

import io
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd

from hafiza.data.sources.radiata import MIN_AGE
from hafiza.data.sources.remote_zip import list_members, read_url
from hafiza.data.sources.transfer import Item, download_items
from hafiza.progress import tqdm

# Pinned so that every run uses exactly the same files.
REVISION = "2a317d7e545b5afd55fb80f33b295775d998b85b"
URL = f"https://huggingface.co/datasets/FOMO-MRI/FOMO260K/resolve/{REVISION}/PT010_BrainLat"
TABLES = ("participants.tsv", "mapping.tsv", "mri_info.tsv")

DEFAULT_DIR = Path("data/raw/brainlat")

# Some scanners were used almost only for patients. A model trained on them would learn the
# scanner instead of the disease, so a scanner needs at least this many people of each group.
MIN_PEOPLE_PER_LABEL = 10


def select_scans(
    participants: pd.DataFrame, mapping: pd.DataFrame, info: pd.DataFrame
) -> pd.DataFrame:
    """Keep one T1 scan of every AD or CN person from scanners that were used for both."""
    people = participants[participants["group"].isin(["AD", "CN"])].copy()
    people["age"] = pd.to_numeric(people["age"], errors="coerce")
    people = people[people["age"] >= MIN_AGE]

    scans = mapping[mapping["new_filename"].str.contains("_T1w")].copy()
    # Most scans are listed twice, once in the folder of their site and once in a common one.
    scans["is_copy"] = scans["old_path"].str.startswith("BrainLat_dataset_NewIDs")
    scans["site"] = scans["old_path"].str.extract(r"^([A-Z]+)/", expand=False)
    scans = scans.sort_values(["participant_id", "is_copy", "new_path"])
    scans = scans.drop_duplicates("participant_id").dropna(subset="site")

    parts = info[["Manufacturer", "ManufacturersModelName", "MagneticFieldStrength"]]
    scanner = parts.fillna("unknown").astype(str).agg(" ".join, axis=1)
    scanner = pd.Series(scanner.to_numpy(), index=info["filename"])
    scans["scanner"] = scans["new_path"].map(scanner[~scanner.index.duplicated()]).fillna("unknown")

    table = people.merge(scans[["participant_id", "new_path", "site", "scanner"]])
    counts = table.groupby(["site", "scanner", "group"]).size().unstack(fill_value=0)
    counts = counts.reindex(columns=["AD", "CN"], fill_value=0)
    balanced = counts.index[(counts >= MIN_PEOPLE_PER_LABEL).all(axis=1)]
    keep = pd.MultiIndex.from_frame(table[["site", "scanner"]]).isin(balanced)
    table = table[keep].reset_index(drop=True)
    return pd.DataFrame(
        {
            "participant_id": "BrainLat-" + table["participant_id"].str.removeprefix("sub-"),
            "cohort": "BrainLat-" + table["site"],
            "scanner": table["scanner"],
            "age": table["age"],
            "sex": table["sex"].map({"M": "male", "F": "female"}),
            "label": table["group"],
            "path": table["new_path"],
        }
    )


def read_scans(root: Path = DEFAULT_DIR) -> pd.DataFrame:
    """Read the downloaded tables and return the selected scans."""
    return select_scans(*(pd.read_csv(root / name, sep="\t", dtype=str) for name in TABLES))


def download(root: Path = DEFAULT_DIR) -> pd.DataFrame:
    """Download the tables and the selected T1 scans. Finished files are skipped."""
    root.mkdir(parents=True, exist_ok=True)
    for name in TABLES:
        if not (root / name).is_file():
            content = read_url(f"{URL}/{name}")
            pd.read_csv(io.BytesIO(content), sep="\t")
            (root / name).write_bytes(content)
    scans = read_scans(root)

    def find(path: str) -> Item:
        # Every session is one zip file, with the path of the scan inside it.
        person, session, rest = path.split("/", 2)
        url = f"{URL}/{person}/{session}.zip"
        members = {member.filename: member for member in list_members(url)}
        return Item(url, members[f"{session}/{rest}"], root / path)

    if missing := [path for path in scans["path"] if not (root / path).is_file()]:
        with ThreadPoolExecutor(12) as pool:
            items = list(
                tqdm(
                    pool.map(find, missing),
                    total=len(missing),
                    desc="BrainLat: reading archives",
                    unit="file",
                )
            )
        download_items(items, "BrainLat: downloading")
    return scans
