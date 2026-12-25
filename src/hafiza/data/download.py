"""Download all datasets and prepare them for training.

Usage: python -m hafiza.data.download

An interrupted run can be started again. It continues where it stopped.
"""

from hafiza.data import prepare
from hafiza.data.sources import brainlat, radiata, zenodo


def main() -> None:
    print("Step 1/2: downloading")
    for source in (radiata, brainlat, zenodo):
        scans = source.download()
        print(f"{len(scans)} scans ready in {source.DEFAULT_DIR}")
    print("\nStep 2/2: preparing")
    prepare.prepare()
    print(f"\nPeople per dataset:\n{prepare.summarize()}\n\nSaved to {prepare.DEFAULT_OUTPUT}")


if __name__ == "__main__":
    main()
