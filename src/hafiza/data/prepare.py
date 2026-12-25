"""Build the clean scan table, with one person_id per real person."""

from pathlib import Path

import pandas as pd

from hafiza.data.radiata import DEFAULT_DIR, read_metadata, select_scans
from hafiza.data.similarity import group_people, load_brain_matrix, similarity_matrix

# Scans of different people stay below 0.48 and matching ids start at 0.66.
SAME_PERSON_THRESHOLD = 0.55

DEFAULT_TABLE = Path("data/processed/scans.csv")


def prepare(root: Path = DEFAULT_DIR, output: Path = DEFAULT_TABLE) -> pd.DataFrame:
    """Find people who appear in both OASIS studies and save the scan table."""
    scans = select_scans(read_metadata(root))
    matrix = load_brain_matrix([root / path for path in scans["t1_local_path"]])
    people = group_people(
        scans["participant_id"].tolist(), similarity_matrix(matrix), SAME_PERSON_THRESHOLD
    )
    scans.insert(0, "person_id", people)
    # The original split puts some people in several parts, so it must not be used.
    scans = scans.drop(columns=["split", "clinical_diagnosis"])
    output.parent.mkdir(parents=True, exist_ok=True)
    scans.to_csv(output, index=False)
    return scans


if __name__ == "__main__":
    table = prepare()
    print(f"{len(table)} scans of {table['person_id'].nunique()} people saved to {DEFAULT_TABLE}")
