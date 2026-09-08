"""
Earth Mover's Distance (1-Wasserstein) Against a Healthy Reference Pool
========================================================================
Computes the Earth Mover's Distance between a patient's per-band spectral
histogram and each sample in the (fold-scoped) healthy reference pool for
that band, then aggregates to a single scalar EMD feature.
"""

from typing import List, Tuple

import numpy as np
from scipy.stats import wasserstein_distance

from src.core.exceptions import ConfigurationError, FeatureExtractionError

BandHistogram = Tuple[np.ndarray, np.ndarray]


def compute_emd_to_pool(
    sample_histogram: BandHistogram,
    reference_pool: List[BandHistogram],
    aggregation: str = "mean",
) -> float:
    """
    Computes the 1-Wasserstein distance between `sample_histogram` and every
    histogram in `reference_pool` (ground distance = |x_i - x_j| over the
    shared radial bin-center coordinate space), then aggregates across the
    pool.

    Raises FeatureExtractionError if the reference pool is empty rather than
    silently returning 0.0 or a fabricated fallback value.
    """
    if not reference_pool:
        raise FeatureExtractionError(
            "Healthy reference pool is empty; cannot compute EMD. "
            "This indicates the training fold contained no usable Normal "
            "patients for this view/band, which must not be silently ignored."
        )

    u_coords, u_weights = sample_histogram
    distances = [
        float(wasserstein_distance(u_coords, v_coords, u_weights=u_weights, v_weights=v_weights))
        for v_coords, v_weights in reference_pool
    ]

    if aggregation == "mean":
        value = float(np.mean(distances))
    elif aggregation == "median":
        value = float(np.median(distances))
    else:
        raise ConfigurationError(f"Unsupported EMD aggregation method: '{aggregation}' (expected 'mean' or 'median')")

    if np.isnan(value) or np.isinf(value):
        raise FeatureExtractionError(f"Computed EMD value is NaN/Inf: {value}")

    return value
