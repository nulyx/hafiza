import pandas as pd

from hafiza.data.sources import brainlat, zenodo


def make_brainlat(groups):
    """Build the three BrainLat tables from (site, scanner, label, age, count) rows."""
    people, mapping, info = [], [], []
    for site, scanner, label, age, count in groups:
        for _ in range(count):
            person = f"sub-{len(people):03d}"
            people.append((person, "M", age, label))
            for run, folder in enumerate(["BrainLat_dataset_NewIDs", site], start=1):
                name = f"{person}_ses-01_run-{run}_T1w.nii.gz"
                path = f"{person}/ses-01/anat/{name}"
                mapping.append((f"{folder}/x/anat/x_T1w.nii.gz", path, name, person))
                info.append((path, scanner, None, "3"))
    return (
        pd.DataFrame(people, columns=["participant_id", "sex", "age", "group"]),
        pd.DataFrame(mapping, columns=["old_path", "new_path", "new_filename", "participant_id"]),
        pd.DataFrame(
            info,
            columns=["filename", "Manufacturer", "ManufacturersModelName", "MagneticFieldStrength"],
        ),
    )


def test_brainlat_keeps_only_scanners_with_both_groups():
    tables = make_brainlat(
        [
            ("AA", "good", "AD", "70", 12),
            ("AA", "good", "CN", "65", 10),
            ("AA", "good", "CN", "59", 5),
            ("AA", "good", "FTD", "70", 5),
            ("AA", "patients only", "AD", "70", 30),
            ("BB", "good", "AD", "70", 30),
            ("BB", "good", "CN", "70", 9),
            ("BB", "good", "CN", None, 9),
        ]
    )
    scans = brainlat.select_scans(*tables)
    assert scans["label"].value_counts().to_dict() == {"AD": 12, "CN": 10}
    assert set(scans["cohort"]) == {"BrainLat-AA"}
    assert scans["participant_id"].is_unique
    # The copy in the common folder is not used when the site has its own file.
    assert scans["path"].str.contains("run-2").all()
    assert set(scans["sex"]) == {"male"}


def test_zenodo_leaves_out_bipolar_and_younger_people():
    people = pd.DataFrame(
        [("ea", 1, 80, 1), ("crl", 2, 60, 2), ("crl", 3, 59, 2), ("tb", 4, 70, 1)],
        columns=["Subject", "id", "Age", "gender"],
    )
    scans = zenodo.select_scans(people)
    assert scans["label"].tolist() == ["AD", "CN"]
    assert scans["sex"].tolist() == ["female", "male"]
    assert scans["path"].tolist() == ["T1_original/ea_1.nii.gz", "T1_original/crl_2.nii.gz"]
