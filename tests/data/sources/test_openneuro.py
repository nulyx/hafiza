import pandas as pd

from hafiza.data.sources import dallas_lifespan, openneuro, precision_aging


def test_openneuro_s3_listing_handles_pagination_and_finds_t1w(monkeypatch):
    pages = [
        b"""<?xml version="1.0" encoding="UTF-8"?>
        <ListBucketResult xmlns="http://s3.amazonaws.com/doc/2006-03-01/">
            <IsTruncated>true</IsTruncated>
            <NextContinuationToken>tok2</NextContinuationToken>
            <Contents><Key>ds007522/sub-01/ses-01/anat/sub-01_ses-01_T2w.nii.gz</Key></Contents>
        </ListBucketResult>""",
        b"""<?xml version="1.0" encoding="UTF-8"?>
        <ListBucketResult xmlns="http://s3.amazonaws.com/doc/2006-03-01/">
            <IsTruncated>false</IsTruncated>
            <Contents><Key>ds007522/sub-01/ses-01/anat/sub-01_ses-01_rec-defaced_T1w.nii.gz</Key></Contents>
        </ListBucketResult>""",
    ]
    calls = []

    def fake_read_url(url: str) -> bytes:
        calls.append(url)
        return pages[len(calls) - 1]

    monkeypatch.setattr(openneuro, "read_url", fake_read_url)
    path = openneuro.find_t1w("ds007522", "sub-01", "ses-01")
    assert len(calls) == 2
    assert "continuation-token=tok2" in calls[1]
    assert path == "sub-01/ses-01/anat/sub-01_ses-01_rec-defaced_T1w.nii.gz"


def test_precision_aging_selects_60_plus_and_normalizes_columns():
    table = pd.DataFrame(
        [
            ("sub-HML0001", "56.0", "Female", "Baltimore"),
            ("sub-HML0002", "64.0", "Male", "Baltimore"),
            ("sub-HML0003", "72.5", "Female", "Miami"),
            ("sub-HML0004", "n/a", "Male", "Tucson"),
        ],
        columns=["participant_id", "age", "sex", "site"],
    )
    selected = precision_aging.select_participants(table)
    assert selected["participant_id"].tolist() == ["PAN-HML0002", "PAN-HML0003"]
    assert selected["session"].tolist() == ["ses-01", "ses-01"]
    assert selected["cohort"].tolist() == ["PAN-Baltimore", "PAN-Miami"]
    assert selected["sex"].tolist() == ["male", "female"]


def test_dallas_lifespan_picks_first_wave_aged_60_plus():
    table = pd.DataFrame(
        [
            ("sub-1003", "54", "58", "63", "m"),
            ("sub-1007", "73", "77", "82", "m"),
            ("sub-1008", "22", "27", "n/a", "f"),
            ("sub-1011", "n/a", "60", "65", "f"),
        ],
        columns=["participant_id", "AgeMRI_W1", "AgeMRI_W2", "AgeMRI_W3", "Sex"],
    )
    selected = dallas_lifespan.select_participants(table)
    assert selected["participant_id"].tolist() == ["DLBS-1003", "DLBS-1007", "DLBS-1011"]
    assert selected["session"].tolist() == ["ses-wave3", "ses-wave1", "ses-wave2"]
    assert selected["age"].tolist() == [63.0, 73.0, 60.0]
    assert selected["sex"].tolist() == ["male", "male", "female"]
