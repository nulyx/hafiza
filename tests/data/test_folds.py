import pandas as pd
import pytest

from hafiza.data.folds import N_FOLDS, assign_folds, split_scans


@pytest.fixture
def scans():
    rows = []
    for number in range(100):
        label = "AD" if number % 2 else "CN"
        sex = "female" if number % 4 < 2 else "male"
        rows += [(f"p{number}", label, sex)] * (1 + number % 3)
    rows += [(f"both{number}", label, "male") for number in range(5) for label in ("CN", "AD")]
    table = pd.DataFrame(rows, columns=["person_id", "label", "sex"])
    return table.assign(fold=assign_folds(table))


def test_folds_never_split_a_person_and_stay_balanced(scans):
    assert (scans.groupby("person_id")["fold"].nunique() == 1).all()
    people = scans.drop_duplicates("person_id")
    assert people["fold"].value_counts().tolist() == [21] * N_FOLDS


@pytest.mark.parametrize("test_fold", range(N_FOLDS))
def test_split_parts_share_no_person(scans, test_fold):
    parts = split_scans(scans, test_fold)
    people = [set(part["person_id"]) for part in parts]
    assert sum(map(len, parts)) == len(scans)
    assert not (people[0] & people[1] or people[0] & people[2] or people[1] & people[2])


def test_split_rejects_unknown_fold(scans):
    with pytest.raises(ValueError, match="test_fold"):
        split_scans(scans, N_FOLDS)
