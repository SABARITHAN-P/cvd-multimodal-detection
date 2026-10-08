"""
Joint Fundus+Echo vector rescaling, specifically to fix two real problems found while
tuning epsilon: Fundus raw feature values (~1e-4 to 1e-3) and Echo HIM values
(~3e-2 to 1e-1) differ by roughly 100x in scale, AND Fundus contributes 108 dimensions
against Echo's 6 -- so even after fixing the scale mismatch, Fundus would still
dominate the Euclidean cost ~18x over Echo purely from having more dimensions. Both
effects make the OT cost matrix (and therefore everything derived from it, including
plan_entropy) driven almost entirely by Fundus and barely at all by Echo, which is not
what a genuinely joint Fundus+Echo distance should do.

Fix: z-score every feature (mean/std taken over the full combined pool, so this is a
pool-level rescaling, not a per-patient trick), then divide each modality's block by
the square root of its own dimensionality -- this makes each modality's EXPECTED
per-point contribution to squared Euclidean distance equal, regardless of how many raw
features it has.
"""
from typing import Tuple

import numpy as np

FUNDUS_DIM = 108
ECHO_DIM = 62


def standardize_and_balance(pool_normal: np.ndarray, pool_abnormal: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    combined = np.vstack([pool_normal, pool_abnormal])
    mean = combined.mean(axis=0)
    std = combined.std(axis=0)
    std[std < 1e-12] = 1.0  # guard against a constant column producing NaN

    def _transform(pool: np.ndarray) -> np.ndarray:
        z = (pool - mean) / std
        z[:, :FUNDUS_DIM] /= np.sqrt(FUNDUS_DIM)
        z[:, FUNDUS_DIM:FUNDUS_DIM + ECHO_DIM] /= np.sqrt(ECHO_DIM)
        return z

    return _transform(pool_normal), _transform(pool_abnormal)
