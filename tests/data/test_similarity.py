import numpy as np
import pandas as pd

from hafiza.data.prepare import find_people
from hafiza.data.similarity import group_people, similarity_matrix


def test_similarity_is_high_only_for_the_same_brain():
    rng = np.random.default_rng(0)
    shared = rng.normal(size=5000) * 3
    brains = shared + rng.normal(size=(6, 5000))
    rescan = brains[0] * 1.2 + 0.5 + rng.normal(scale=0.1, size=5000)
    similarity = similarity_matrix(np.vstack([brains, rescan]))
    assert similarity[0, 6] > 0.9
    assert similarity[0, 1:6].max() < 0.3


def test_group_people_links_chains_of_ids():
    similarity = np.eye(4)
    similarity[0, 2] = similarity[2, 0] = 0.9
    similarity[2, 3] = similarity[3, 2] = 0.9
    assert group_people(["a", "b", "c", "d"], similarity, threshold=0.5) == ["a", "b", "a", "a"]


def test_people_of_one_hospital_are_not_mistaken_for_each_other():
    rng = np.random.default_rng(0)
    shape = (10, 10, 10)
    brains = 10 + rng.normal(size=(16, *shape))
    # Everybody at the second hospital shares a pattern that comes from the scanner.
    brains[8:] += 3 * rng.normal(size=shape)
    brains[15] = brains[9] + rng.normal(scale=0.1, size=shape)
    scans = pd.DataFrame(
        {"participant_id": list("abcdefghijklmnop"), "cohort": ["A"] * 8 + ["B"] * 8}
    )
    people = find_people(scans, brains)
    assert people.nunique() == 15
    assert people[15] == people[9]
    assert find_people(scans.assign(cohort="A"), brains).nunique() < 15


def test_similarity_handles_single_scan_without_nan():
    matrix = similarity_matrix(np.ones((1, 20), dtype=np.float32))
    assert np.isfinite(matrix).all()
