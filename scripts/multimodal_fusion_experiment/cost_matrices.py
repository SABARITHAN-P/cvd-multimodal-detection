"""
Generic Euclidean Intra-Domain Cost Matrices (new, NOT the frozen C_X/C_Y)
===============================================================================
The frozen src/fusion/gw/costs.py's C_X and C_Y are tied to specific,
dimension-pinned representations (12-D Baseline Fundus EMD, 62-D Echo HIM).
This experiment uses different representations (raw rgb_combined Fundus
vectors, 66-D Echo topology vectors), so a new, generic cost-matrix builder
is needed -- pairwise Euclidean distance, the standard choice for Gromov-
Wasserstein when working with arbitrary numeric feature vectors (no
distribution/histogram structure to exploit, unlike the frozen EMD/HIM
costs). The GW SOLVER itself (src/fusion/gw/solver.py::entropic_gw) is
reused completely unmodified -- only the cost-matrix construction is new.
"""

import numpy as np
from scipy.spatial.distance import pdist, squareform

from src.core.exceptions import FeatureExtractionError


def compute_euclidean_cost_matrix(feature_matrix: np.ndarray) -> np.ndarray:
    """
    Pairwise Euclidean distance matrix for `feature_matrix` (n_samples,
    n_features). Returns an (n, n) symmetric, zero-diagonal matrix.
    """
    X = np.asarray(feature_matrix, dtype=np.float64)
    if X.ndim != 2:
        raise FeatureExtractionError(f"feature_matrix must be 2D; got shape {X.shape}")
    if X.shape[0] < 2:
        raise FeatureExtractionError(f"Need at least 2 samples; got {X.shape[0]}")
    if not np.all(np.isfinite(X)):
        raise FeatureExtractionError("feature_matrix contains NaN/Inf")
    return squareform(pdist(X, metric="euclidean"))
