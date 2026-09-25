"""
Horizontal Visibility Graph (HVG) Construction
===============================================
Implements the horizontal-visibility condition exactly as stated in Chavan,
Ranjan, Shrivastav & Janardhanan, "EMD and Horizontal Visibility Graph Based
Disease Tagging for Covid-Positive Chest Radiographs" (pp. 280-281, 284):
two sequence points i < j are connected iff every intermediate value y_k,
i < k < j, satisfies y_k < min(y_i, y_j).

Confirmed from the paper: the resulting graph is unweighted (binary 0/1
adjacency, p. 284 Fig. 4 caption) and undirected (a direct consequence of
the visibility condition being symmetric in i and j). Self-loops are
structurally impossible: the condition only ever compares a node against
other, distinct nodes.

This module implements ONLY the HVG construction described above. It does
not compute HIM, Hamming, or Ipsen-Mikhailov distances, and does not select
any healthy reference graph -- those remain separate, not-yet-implemented
modules (docs/echo_feature_extraction_design.md).
"""

from typing import Sequence, Union

import numpy as np

from src.core.exceptions import FeatureExtractionError

SEQUENCE_LENGTH = 50


def visibility_adjacency(sequence: Union[Sequence[float], np.ndarray]) -> np.ndarray:
    """
    Builds the horizontal-visibility adjacency matrix for an arbitrary-length
    1D numeric sequence, per Chavan et al.'s condition: nodes i < j are
    connected iff y_k < min(y_i, y_j) for every intermediate index k with
    i < k < j (adjacent nodes, with no intermediate index, are always
    connected).

    This is the length-agnostic graph-construction primitive. It performs no
    Echo-specific validation (e.g. the fixed 50-sample length); callers that
    need that -- build_hvg() below -- validate before calling this.

    Returns an (n, n) binary, symmetric adjacency matrix with a zero
    diagonal, where n = len(sequence).
    """
    y = np.asarray(sequence, dtype=np.float64)
    if y.ndim != 1:
        raise FeatureExtractionError(f"HVG sequence must be 1-dimensional; got shape {y.shape}")
    if y.shape[0] < 1:
        raise FeatureExtractionError("HVG sequence must contain at least one value")

    n = y.shape[0]
    adjacency = np.zeros((n, n), dtype=np.int64)

    for i in range(n):
        running_max = -np.inf
        for j in range(i + 1, n):
            if running_max < min(y[i], y[j]):
                adjacency[i, j] = 1
                adjacency[j, i] = 1
            running_max = max(running_max, y[j])

    return adjacency


def _validate_echo_sequence(sequence: Union[Sequence[float], np.ndarray]) -> np.ndarray:
    """Validates and coerces input to a 1D float64 array of exactly SEQUENCE_LENGTH values."""
    try:
        arr = np.asarray(sequence, dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise FeatureExtractionError(
            f"HVG sequence must be numeric; could not convert input to float64: {exc}"
        ) from exc

    if arr.ndim != 1:
        raise FeatureExtractionError(f"HVG sequence must be 1-dimensional; got shape {arr.shape}")
    if arr.shape[0] != SEQUENCE_LENGTH:
        raise FeatureExtractionError(
            f"HVG sequence must have exactly {SEQUENCE_LENGTH} values (the locked Echo "
            f"temporal-resampling target); got {arr.shape[0]}"
        )
    if np.isnan(arr).any():
        raise FeatureExtractionError("HVG sequence contains NaN value(s); rejected.")
    if np.isinf(arr).any():
        raise FeatureExtractionError("HVG sequence contains Inf value(s); rejected.")

    return arr


def build_hvg(sequence: Union[Sequence[float], np.ndarray]) -> np.ndarray:
    """
    Builds the Horizontal Visibility Graph adjacency matrix for one Echo
    temporal feature sequence (exactly SEQUENCE_LENGTH=50 finite values),
    per Chavan et al.'s horizontal-visibility condition (pp. 280-281).

    Returns a (50, 50) binary, symmetric adjacency matrix with a zero
    diagonal:
        A[i, j] in {0, 1}
        A[i, i] = 0
        A[i, j] = A[j, i]

    Deterministic: identical input always produces identical output.

    Raises FeatureExtractionError for wrong length, non-numeric input, NaN,
    or Inf values -- never silently coerces or drops samples.
    """
    y = _validate_echo_sequence(sequence)
    return visibility_adjacency(y)
