"""
Fast C_X Builder: Cached-Histogram Equivalent of the Frozen compute_fundus_cost_matrix
=============================================================================================
src.fusion.gw.costs.compute_fundus_cost_matrix recomputes every patient's FFT histograms
from the raw Baseline-view images on EVERY call (no caching) -- fine for a one-off call,
but prohibitively slow (~19 minutes per outer fold observed) when called twice per fold
(once per class) across 25 folds. scripts/fundus_feature_search.py already maintains a
disk cache of these exact histograms (outputs/fundus_search_cache/baseline_histograms.pkl,
built once). This module computes the IDENTICAL cost definition (mean EMD across the 12
Baseline view-band terms, Decision 018) using that cache + the same frozen
src.evaluation.ors_emd.pairwise_emd function -- same math as compute_fundus_cost_matrix,
just reading pre-computed histograms instead of re-deriving them from images each call.
"""

from typing import Sequence

import numpy as np

from src.core.exceptions import FeatureExtractionError
from src.evaluation.ors_emd import pairwise_emd

import scripts.fundus_feature_search as fundus_search

_BASELINE_CACHE = None


def _get_baseline_cache():
    global _BASELINE_CACHE
    if _BASELINE_CACHE is None:
        _BASELINE_CACHE = fundus_search.load_cache("baseline")
    return _BASELINE_CACHE


def compute_fundus_cost_matrix_cached(patient_ids: Sequence[str]) -> np.ndarray:
    """Pairwise mean-EMD cost matrix for `patient_ids`, identical definition to
    compute_fundus_cost_matrix (12 Baseline view-band EMD terms, averaged), but
    using the pre-computed histogram cache instead of recomputing from images."""
    cache = _get_baseline_cache()
    views, bands, histograms = cache["views"], cache["bands"], cache["histograms"]
    missing = [pid for pid in patient_ids if pid not in histograms]
    if missing:
        raise FeatureExtractionError(f"Patient(s) missing from cached baseline histograms: {missing}")

    ordered = list(patient_ids)
    n = len(ordered)
    C_X = np.zeros((n, n), dtype=np.float64)
    for a in range(n):
        for b in range(a + 1, n):
            d = pairwise_emd(histograms[ordered[a]], histograms[ordered[b]], views, bands)
            C_X[a, b] = d
            C_X[b, a] = d
    return C_X
