import numpy as np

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
