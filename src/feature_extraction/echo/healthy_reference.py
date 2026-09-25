"""
Healthy Reference Representative Selection (Echo, fold-scoped)
=================================================================
Selects, for ONE temporal feature channel, the single Normal training-fold
HVG that best represents the healthy class, per the representative-selection
principle confirmed from Chavan, Ranjan, Shrivastav & Janardhanan, "EMD and
Horizontal Visibility Graph Based Disease Tagging for Covid-Positive Chest
Radiographs" (SS1, point 7): within a class, build every training sample's
HVG, compute all pairwise HIM distances, and pick the sample with the
minimum total/average distance to the rest of its class as that class's
representative.

PROJECT ADAPTATION (not a direct claim from the paper): Chavan et al. select
one representative per class from a single per-subject graph. This project
selects one representative PER TEMPORAL FEATURE CHANNEL (up to 31 -- 7
first-order + 24 GLCM -- per view), since each channel has its own
independently resampled 50-node HVG (per temporal_resampling.py + hvg.py).
The underlying minimum-average-pairwise-HIM-distance selection rule is the
same; applying it once per channel instead of once per subject is this
project's own extension, done because the Echo pipeline represents a
patient by 31 separate per-channel graphs rather than by one graph.

REPRESENTATIVE-SELECTION FORMULA (for N >= 2 candidate graphs):
    D(k) = (1 / (N-1)) * sum_{l != k} HIM(k, l)
    k* = argmin_k D(k)
The candidate's distance to itself is never included (there is no HIM(k,k)
term in the sum; the division is by N-1, not N).

LEAKAGE REQUIREMENT (CLAUDE.md; mirrors the Fundus branch's
FundusHealthyReferenceManager pattern): this function must be called with
ONLY the Normal-labeled, training-fold graphs for the current CV fold and
the current feature channel. It performs no dataset loading, no manifest
reading, and no fold splitting itself -- fold-scoping is entirely the
caller's responsibility, exactly like FundusHealthyReferenceManager. Calling
this once per fold, per feature channel, with that fold's own training-fold
Normal graphs is what makes the representative fold-scoped; this module
cannot detect or prevent a caller from passing validation/test graphs by
mistake, so callers MUST construct `graphs` from training-fold-only, Normal-
only patient data.

The selected representative is always one of the supplied graphs (its own
adjacency matrix, copied) -- never a synthetic/averaged "mean graph".
"""

from dataclasses import dataclass
from typing import List, Sequence

import numpy as np

from src.core.exceptions import FeatureExtractionError
from src.feature_extraction.echo.him_distance import (
    DEFAULT_GAMMA,
    DEFAULT_XI,
    GraphSpectralCache,
    build_spectral_cache,
    compute_him_distance,
)


@dataclass(frozen=True)
class HealthyRepresentativeResult:
    """
    Result of selecting one healthy representative graph for one feature
    channel from one CV training fold's Normal graphs.

    Fields:
        representative: the selected graph's own (50, 50) adjacency matrix
            (a copy of one of the input graphs -- never synthesized).
        representative_index: the position of the selected graph within the
            `graphs` sequence passed in, so the caller can trace it back to
            the originating training patient/graph.
        average_distances: shape (N,) array, average_distances[k] = D(k) as
            defined in the module docstring, for every candidate k in input
            order. For N == 1, this is a single-element array containing
            NaN (see select_healthy_representative's docstring: the average
            intra-class distance is undefined, not 0.0, when there is no
            other graph to compare against).
        xi_used, gamma_used: the HIM parameters used for every pairwise
            distance in this selection.
    """

    representative: np.ndarray
    representative_index: int
    average_distances: np.ndarray
    xi_used: float
    gamma_used: float


def select_healthy_representative(
    graphs: Sequence[np.ndarray],
    *,
    xi: float = DEFAULT_XI,
    gamma: float = DEFAULT_GAMMA,
) -> HealthyRepresentativeResult:
    """
    Selects the healthy representative graph for one feature channel from
    `graphs`, which must contain ONLY that channel's Normal, training-fold
    HVG adjacency matrices (see module docstring for the leakage
    requirement -- this function does not and cannot enforce fold/label
    scoping itself).

    Each graph is validated exactly as him_distance.build_spectral_cache
    validates it: must be a 50x50 (GRAPH_SIZE), binary, symmetric,
    zero-diagonal adjacency matrix -- raises FeatureExtractionError
    otherwise, via the same validation path used everywhere else in the
    Echo HIM pipeline (no separate/duplicated validation logic here).

    Behavior by candidate count:
        len(graphs) == 0: raises FeatureExtractionError. Never falls back
            to a synthetic/averaged baseline.
        len(graphs) == 1: that graph is trivially the representative (there
            is nothing else in the training fold to compare it against for
            this channel). average_distances is [NaN], not [0.0], because
            "average distance to zero other graphs" is undefined, not zero
            -- this is documented behavior, not a silent default.
        len(graphs) >= 2: D(k) = mean over l != k of HIM(k, l); the graph
            minimizing D(k) is selected. Ties are broken deterministically
            by taking the lowest input index among the minimizing
            candidates (numpy.argmin's own documented first-occurrence
            behavior on an array with no NaN values here).

    Never mutates any input graph. Deterministic: identical input always
    produces an identical result.
    """
    if len(graphs) == 0:
        raise FeatureExtractionError(
            "Cannot select a healthy representative from zero Normal "
            "training-fold graphs for this feature channel. This must "
            "never silently fall back to a synthetic or averaged graph."
        )

    caches: List[GraphSpectralCache] = [build_spectral_cache(g, gamma=gamma) for g in graphs]
    n = len(caches)

    if n == 1:
        return HealthyRepresentativeResult(
            representative=caches[0].adjacency.copy(),
            representative_index=0,
            average_distances=np.array([np.nan]),
            xi_used=xi,
            gamma_used=gamma,
        )

    distances = np.zeros((n, n), dtype=np.float64)
    for i in range(n):
        for j in range(i + 1, n):
            him = compute_him_distance(caches[i], caches[j], xi=xi, gamma=gamma).HIM
            distances[i, j] = him
            distances[j, i] = him

    average_distances = distances.sum(axis=1) / float(n - 1)
    representative_index = int(np.argmin(average_distances))

    return HealthyRepresentativeResult(
        representative=caches[representative_index].adjacency.copy(),
        representative_index=representative_index,
        average_distances=average_distances,
        xi_used=xi,
        gamma_used=gamma,
    )
