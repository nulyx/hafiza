"""Download all datasets and prepare them for training.

This runs on Google Colab, started by scripts/data/prepare_data.py.
"""

import argparse

from hafiza.data import prepare
from hafiza.data.sources import brainlat, radiata, zenodo


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--all-cores", action="store_true", help="use the whole processor")
    options = parser.parse_args()
    print("Step 1/2: downloading")
    for source in (radiata, brainlat, zenodo):
        scans = source.download()
        print(f"{len(scans)} scans ready in {source.DEFAULT_DIR}")
    print("\nStep 2/2: preparing")
    prepare.prepare(all_cores=options.all_cores)
    print(f"\nPeople per dataset:\n{prepare.summarize()}\n\nSaved to {prepare.DEFAULT_OUTPUT}")
