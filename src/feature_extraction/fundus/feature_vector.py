"""
Patient-Level Feature Vector Assembly
======================================
Assembles the fixed-order, fixed-name 12-dimensional patient feature vector
(4 views x 3 frequency bands) from per-view, per-band EMD values, and
validates it before it leaves the module.
"""

from typing import Dict, List, Sequence, Tuple

import numpy as np

from src.core.exceptions import FeatureExtractionError

DEFAULT_VIEWS: List[str] = ["OD", "OS", "DG", "SG"]
DEFAULT_BAND_NAMES: List[str] = ["low", "mid", "high"]


def feature_names(
    views: Sequence[str] = DEFAULT_VIEWS,
    band_names: Sequence[str] = DEFAULT_BAND_NAMES,
) -> List[str]:
    """Returns feature names in fixed view-major, band-minor order, e.g. OD_low, OD_mid, ..., SG_high."""
    return [f"{view}_{band}" for view in views for band in band_names]


def assemble_patient_vector(
    emd_by_view_band: Dict[str, Dict[str, float]],
    views: Sequence[str] = DEFAULT_VIEWS,
    band_names: Sequence[str] = DEFAULT_BAND_NAMES,
) -> Tuple[np.ndarray, List[str]]:
    """
    Assembles the ordered patient feature vector from a nested
    {view: {band: emd_value}} mapping, validating dimensionality and
    finiteness before returning.
    """
    names = feature_names(views, band_names)
    expected_dim = len(views) * len(band_names)

    values: List[float] = []
    for view in views:
        if view not in emd_by_view_band:
            raise FeatureExtractionError(f"Missing EMD values for required view '{view}'")
        for band in band_names:
            if band not in emd_by_view_band[view]:
                raise FeatureExtractionError(f"Missing EMD value for view '{view}', band '{band}'")
            values.append(emd_by_view_band[view][band])

    vector = np.asarray(values, dtype=np.float64)

    if vector.shape[0] != expected_dim:
        raise FeatureExtractionError(
            f"Assembled feature vector has {vector.shape[0]} dimensions, expected {expected_dim}"
        )
    if np.isnan(vector).any() or np.isinf(vector).any():
        raise FeatureExtractionError("Assembled feature vector contains NaN or Inf values")

    return vector, names
