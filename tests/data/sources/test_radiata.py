import pandas as pd
import pytest

from hafiza.data.sources.radiata import select_scans


def make_metadata(rows):
    return pd.DataFrame(rows, columns=["study", "age", "clinical_diagnosis"])


def test_select_scans_keeps_only_older_oasis_people():
    metadata = make_metadata(
        [
            ("OASIS-1", 60, "cognitively_normal"),
            ("OASIS-2", 80, "Alzheimers_disease"),
            ("OASIS-1", 59, "cognitively_normal"),
            ("IXI", 70, "cognitively_normal"),
        ]
    )
    scans = select_scans(metadata)
    assert scans["study"].tolist() == ["OASIS-1", "OASIS-2"]
    assert scans["label"].tolist() == ["CN", "AD"]


def test_select_scans_rejects_unknown_diagnosis():
    with pytest.raises(ValueError, match="clinical_diagnosis"):
        select_scans(make_metadata([("OASIS-1", 70, "something_else")]))
