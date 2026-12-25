"""Split people, not scans, into cross-validation folds."""

import pandas as pd
from sklearn.model_selection import StratifiedKFold

N_FOLDS = 5


def assign_folds(scans: pd.DataFrame, seed: int = 0) -> pd.Series:
    """Return a fold number for every scan, balanced by dataset, diagnosis and sex."""
    people = scans.groupby("person_id").agg(
        labels=("label", lambda values: "+".join(sorted(set(values)))),
        sex=("sex", "first"),
        cohort=("cohort", "first"),
    )
    # People with both labels are too few to be balanced by sex as well.
    groups = people["labels"].where(
        people["labels"].str.contains("+", regex=False), people["labels"] + "_" + people["sex"]
    )
    groups = people["cohort"] + "_" + groups
    splitter = StratifiedKFold(N_FOLDS, shuffle=True, random_state=seed)
    folds = pd.Series(-1, index=people.index)
    for fold, (_, members) in enumerate(splitter.split(people, groups)):
        folds.iloc[members] = fold
    return scans["person_id"].map(folds).rename("fold")


def split_scans(
    scans: pd.DataFrame, test_fold: int
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Return train, validation and test scans. The fold after the test fold is validation."""
    if test_fold not in range(N_FOLDS):
        raise ValueError(f"test_fold must be between 0 and {N_FOLDS - 1}")
    validation_fold = (test_fold + 1) % N_FOLDS
    is_test = scans["fold"] == test_fold
    is_validation = scans["fold"] == validation_fold
    return scans[~is_test & ~is_validation], scans[is_validation], scans[is_test]
