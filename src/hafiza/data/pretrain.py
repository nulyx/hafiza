"""Download and prepare healthy older-adult scans for age-regression pretraining.

Kept strictly separate from data/processed so pretraining subjects are never mixed into the
AD/CN classification folds. Runs on Google Colab via scripts/data/prepare_pretrain.py.
"""

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import nibabel as nib
import numpy as np
import pandas as pd

from hafiza.data.prepare import DEFAULT_WORK, find_people, load_inputs
from hafiza.data.process.standard import build_template, standardize_all, stay_in_background
from hafiza.data.sources import dallas_lifespan, precision_aging, radiata
from hafiza.data.sources.remote_zip import download_gzip, read_url
from hafiza.progress import tqdm

DEFAULT_PRETRAIN_OUTPUT = Path("data/pretrain")
DEFAULT_PRETRAIN_WORK = DEFAULT_WORK / "pretrain"
PRETRAIN_COLUMNS = [
    "person_id",
    "participant_id",
    "cohort",
    "age",
    "sex",
    "total_intracranial_volume",
    "path",
]


def ensure_template(work: Path) -> nib.Nifti1Image:
    """Load the Radiata template, building it from every 6th Radiata scan if missing."""
    shared = DEFAULT_WORK / "template.nii.gz"
    target = shared if shared.is_file() else work / "template.nii.gz"
    if target.is_file():
        return nib.load(target)
    root = radiata.DEFAULT_DIR
    root.mkdir(parents=True, exist_ok=True)
    if not (root / "metadata.csv").is_file():
        (root / "metadata.csv").write_bytes(read_url(f"{radiata.URL}/metadata.csv"))
    scans = radiata.select_scans(radiata.read_metadata(root))
    sample_paths = scans["t1_local_path"].iloc[::6].tolist()
    missing = [path for path in sample_paths if not (root / path).is_file()]
    if missing:
        with ThreadPoolExecutor(8) as pool:
            jobs = [
                pool.submit(download_gzip, f"{radiata.URL}/{path}", root / path) for path in missing
            ]
            for job in tqdm(
                as_completed(jobs), total=len(jobs), desc="Radiata template", unit="file"
            ):
                job.result()
    return build_template([root / path for path in sample_paths], target)


def prepare_pretrain(
    output: Path = DEFAULT_PRETRAIN_OUTPUT,
    work: Path = DEFAULT_PRETRAIN_WORK,
    all_cores: bool = False,
) -> None:
    """Standardize pretraining scans and save both hippocampus crops and 3mm whole brains."""
    if not all_cores:
        stay_in_background()
    template = ensure_template(work)
    tables = []
    for name, source in {
        "Precision Aging": precision_aging,
        "Dallas Lifespan": dallas_lifespan,
    }.items():
        processed = standardize_all(
            source.read_scans(),
            source.DEFAULT_DIR,
            work / name.lower().replace(" ", "_"),
            template,
            f"{name}: processing",
        )
        if not processed.empty:
            tables.append(processed)
    if not tables:
        raise RuntimeError("No pretraining scans survived standardization")
    scans = pd.concat(tables, ignore_index=True)
    output.mkdir(parents=True, exist_ok=True)
    crops, brains = load_inputs(scans["path"].tolist(), "Saving pretraining inputs")
    np.save(output / "crops.npy", crops)
    np.save(output / "brains.npy", brains)
    scans = scans.assign(person_id=find_people(scans, brains))
    scans[PRETRAIN_COLUMNS].to_csv(output / "scans.csv", index=False)


def summarize_pretrain(output: Path = DEFAULT_PRETRAIN_OUTPUT) -> str:
    """Return people count and age range per pretraining cohort."""
    scans = pd.read_csv(output / "scans.csv")
    summary = scans.groupby("cohort").agg(
        people=("person_id", "nunique"),
        min_age=("age", "min"),
        max_age=("age", "max"),
    )
    return summary.to_string()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--all-cores", action="store_true", help="use the whole processor")
    options = parser.parse_args()
    print("Step 1/2: downloading pretraining datasets")
    for source in (precision_aging, dallas_lifespan):
        scans = source.download()
        print(f"{len(scans)} scans ready in {source.DEFAULT_DIR}")
    print("\nStep 2/2: preparing pretraining inputs")
    prepare_pretrain(all_cores=options.all_cores)
    print(f"\nPretraining summary:\n{summarize_pretrain()}\n\nSaved to {DEFAULT_PRETRAIN_OUTPUT}")
