"""
Binomial-Probability Fusion Rule (self-contained copy, kept separate from
scripts/multimodal_fusion_experiment's identical logic per the explicit instruction
to keep this HIM-based fusion experiment entirely independent of the topology-feature
one -- no cross-imports between the two experiment packages).

Treats each modality-side classifier's P(Abnormal) output as an independent Bernoulli
probability and combines them via the product-of-experts rule (equivalently: sum the
two log-odds, then re-apply the sigmoid).
"""

import numpy as np

from src.core.exceptions import FeatureExtractionError

_EPS = 1e-9


def _clip_probability(p: np.ndarray) -> np.ndarray:
    return np.clip(p, _EPS, 1.0 - _EPS)


def combine_binomial_probabilities(p_a: np.ndarray, p_b: np.ndarray) -> np.ndarray:
    p_a = np.asarray(p_a, dtype=np.float64)
    p_b = np.asarray(p_b, dtype=np.float64)
    if p_a.shape != p_b.shape:
        raise FeatureExtractionError(f"p_a shape {p_a.shape} != p_b shape {p_b.shape}")

    p_a_c = _clip_probability(p_a)
    p_b_c = _clip_probability(p_b)
    logit_a = np.log(p_a_c / (1.0 - p_a_c))
    logit_b = np.log(p_b_c / (1.0 - p_b_c))
    return 1.0 / (1.0 + np.exp(-(logit_a + logit_b)))
