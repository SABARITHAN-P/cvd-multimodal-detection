"""
Binomial-Probability Fusion Rule (late/decision fusion, not feature concatenation)
========================================================================================
Treats each modality-side classifier's P(Abnormal) output as an independent Bernoulli
probability and combines them via the standard independent-evidence product-of-experts
rule (equivalently: sum the two log-odds, then re-apply the sigmoid) -- the textbook
"naive Bayes-style" combination of two independent binary classifiers' probability
outputs:

    odds_A = P_A / (1 - P_A);  odds_B = P_B / (1 - P_B)
    odds_combined = odds_A * odds_B
    P_combined = odds_combined / (1 + odds_combined)

This is mathematically identical to combining in log-odds (logit) space:
    logit(P_combined) = logit(P_A) + logit(P_B)
which is the common log-linear/product-of-experts pooling rule for independent
probabilistic classifiers (Hinton, "Training Products of Experts by Minimizing
Contrastive Divergence", 2002, Sec. 1 -- the general product-of-experts principle
applied here to two Bernoulli experts).
"""

import numpy as np

from src.core.exceptions import FeatureExtractionError

_EPS = 1e-9


def _clip_probability(p: np.ndarray) -> np.ndarray:
    return np.clip(p, _EPS, 1.0 - _EPS)


def combine_binomial_probabilities(p_a: np.ndarray, p_b: np.ndarray) -> np.ndarray:
    """
    Combines two arrays of P(Abnormal) (same shape, one value per patient)
    into one fused probability per patient via the independent-Bernoulli
    product-of-experts rule. Inputs are clipped away from exact 0/1 to avoid
    infinite log-odds; combination is otherwise exact.
    """
    p_a = np.asarray(p_a, dtype=np.float64)
    p_b = np.asarray(p_b, dtype=np.float64)
    if p_a.shape != p_b.shape:
        raise FeatureExtractionError(f"p_a shape {p_a.shape} != p_b shape {p_b.shape}")

    p_a_c = _clip_probability(p_a)
    p_b_c = _clip_probability(p_b)
    logit_a = np.log(p_a_c / (1.0 - p_a_c))
    logit_b = np.log(p_b_c / (1.0 - p_b_c))
    logit_combined = logit_a + logit_b
    return 1.0 / (1.0 + np.exp(-logit_combined))
