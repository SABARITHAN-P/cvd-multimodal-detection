"""
Dynamic Time Warping (DTW) Shape-Distance Features (new methodology, no graphs at all)
===========================================================================================
Every prior methodology in this experiment (HIM-distance-to-healthy-reference, direct
graph-topology) went through a Horizontal Visibility Graph. This module is a genuinely
different mathematical foundation: Dynamic Time Warping (Sakoe & Chiba, "Dynamic
programming algorithm optimization for spoken word recognition", IEEE Trans. ASSP,
1978) directly measures the elastic (warping-invariant) shape distance between two
raw temporal sequences -- no graph is built at any point. DTW + nearest-prototype is a
classic, extensively validated time-series-classification baseline (medical applications
include ECG, EMG, and gait-cycle classification), distinct from, and not a variant of,
the visibility-graph family used everywhere else in this study.

TWO-SIDED PROTOTYPE DESIGN (mirrors the actual classification rule in Chavan et al.,
the paper this project's HIM methodology is built on -- Sec. 5.1, Table 3: they compute
each test image's distance to BOTH a Normal-representative and a Covid-representative
and tag by whichever is closer): for each channel, this module selects one Normal-class
prototype sequence AND one Abnormal-class prototype sequence from the training fold
(each the medoid -- the training sequence minimizing total DTW distance to the rest of
its own class, exactly analogous to healthy_reference.py's HIM-based representative
selection, generalized to use DTW and both classes instead of HIM and only the healthy
class), then computes 2 DTW-distance features per channel (distance-to-Normal-prototype,
distance-to-Abnormal-prototype) for every patient -- strictly more information than the
frozen pipeline's single healthy-only HIM distance.

LEAKAGE SAFETY: prototype selection must use ONLY training-fold sequences of the
relevant class (caller's responsibility, exactly as healthy_reference.py requires for
HIM) -- this module performs no fold splitting itself.
"""

from dataclasses import dataclass
from typing import List, Sequence

import numpy as np

from src.core.exceptions import FeatureExtractionError


def dtw_distance(seq1: np.ndarray, seq2: np.ndarray) -> float:
    """
    Classic Dynamic Time Warping distance (Sakoe & Chiba, 1978) between two
    1D numeric sequences of possibly different length, using squared
    Euclidean local cost and no warping-window restriction (sequences here
    are always the locked 50-sample length after resample_to_fixed_length,
    so an unrestricted window is computationally cheap: 50x50).

    Returns the cumulative warping cost along the optimal alignment path,
    normalized by path length so distances are comparable across sequence
    pairs of different length (standard DTW normalization).
    """
    a = np.asarray(seq1, dtype=np.float64)
    b = np.asarray(seq2, dtype=np.float64)
    if a.ndim != 1 or b.ndim != 1:
        raise FeatureExtractionError(f"DTW sequences must be 1D; got shapes {a.shape}, {b.shape}")
    if a.size == 0 or b.size == 0:
        raise FeatureExtractionError("DTW sequences must be non-empty")

    n, m = a.size, b.size
    cost = np.full((n + 1, m + 1), np.inf, dtype=np.float64)
    path_len = np.zeros((n + 1, m + 1), dtype=np.int64)
    cost[0, 0] = 0.0

    for i in range(1, n + 1):
        for j in range(1, m + 1):
            local_cost = (a[i - 1] - b[j - 1]) ** 2
            candidates = (
                (cost[i - 1, j], path_len[i - 1, j]),
                (cost[i, j - 1], path_len[i, j - 1]),
                (cost[i - 1, j - 1], path_len[i - 1, j - 1]),
            )
            best_cost, best_len = min(candidates, key=lambda c: c[0])
            cost[i, j] = local_cost + best_cost
            path_len[i, j] = best_len + 1

    return float(cost[n, m] / max(path_len[n, m], 1))


@dataclass(frozen=True)
class ClassPrototypeResult:
    prototype: np.ndarray
    prototype_index: int
    average_distances: np.ndarray


def select_class_prototype(sequences: Sequence[np.ndarray]) -> ClassPrototypeResult:
    """
    Selects the medoid sequence (minimum average DTW distance to every other
    sequence in `sequences`) -- the DTW analogue of
    healthy_reference.select_healthy_representative, generalized to any
    single class's training-fold sequences (Normal OR Abnormal; caller
    decides which by what it passes in). Never synthesizes an averaged
    sequence; the prototype is always one of the inputs.
    """
    if len(sequences) == 0:
        raise FeatureExtractionError("Cannot select a class prototype from zero sequences.")
    n = len(sequences)
    if n == 1:
        return ClassPrototypeResult(prototype=np.asarray(sequences[0]).copy(), prototype_index=0, average_distances=np.array([np.nan]))

    distances = np.zeros((n, n), dtype=np.float64)
    for i in range(n):
        for j in range(i + 1, n):
            d = dtw_distance(sequences[i], sequences[j])
            distances[i, j] = d
            distances[j, i] = d

    average_distances = distances.sum(axis=1) / float(n - 1)
    prototype_index = int(np.argmin(average_distances))
    return ClassPrototypeResult(
        prototype=np.asarray(sequences[prototype_index]).copy(),
        prototype_index=prototype_index,
        average_distances=average_distances,
    )


def compute_dtw_prototype_features(sequence: np.ndarray, normal_prototype: np.ndarray, abnormal_prototype: np.ndarray) -> "tuple[float, float]":
    """Returns (distance_to_normal_prototype, distance_to_abnormal_prototype) for one
    patient-channel sequence -- the 2 DTW-distance features per channel this module
    contributes (see module docstring's two-sided design)."""
    return dtw_distance(sequence, normal_prototype), dtw_distance(sequence, abnormal_prototype)
