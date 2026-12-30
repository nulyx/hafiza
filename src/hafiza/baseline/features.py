"""Turn each scan into a few numbers for the baseline model."""

import numpy as np
import pandas as pd

# Scans are scaled so that fluid is near 1/3 and grey matter near 2/3.
FLUID_MAX_INTENSITY = 0.5

DEMOGRAPHICS = ["age", "is_male", "head_volume"]
ALL_FEATURES = [*DEMOGRAPHICS, "fluid_fraction"]
# What the features are made from in the scan table.
COLUMNS = ("age", "sex", "total_intracranial_volume")


def fluid_fraction(crop: np.ndarray) -> float:
    """Return the share of brain voxels in the crop that are fluid."""
    brain = crop[crop > 0]
    return float((brain < FLUID_MAX_INTENSITY).mean())


def build_demographics(scans: pd.DataFrame) -> pd.DataFrame:
    """Build age, sex and head-volume features per scan without needing image crops."""
    return pd.DataFrame(
        {
            "age": scans["age"].astype(float),
            "is_male": (scans["sex"] == "male").astype(float),
            "head_volume": scans["total_intracranial_volume"].astype(float),
        },
        index=scans.index,
    )


def build_features(scans: pd.DataFrame, crops: np.ndarray) -> pd.DataFrame:
    """Build one row of features per scan, in the same order as the inputs."""
    if len(scans) != len(crops):
        raise ValueError(f"{len(scans)} scans do not match {len(crops)} crops")
    return build_demographics(scans).assign(fluid_fraction=[fluid_fraction(crop) for crop in crops])
