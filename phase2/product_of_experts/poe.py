"""
Experts and Product-of-Experts fusion in the shared 2-D transport-evidence latent space.

Expert m: class-conditional Gaussian over z_m (one per class, shrinkage covariance), giving
a class posterior p(c | z_m).

Product of Experts over M available modalities (Hinton 2002; Wu & Goodman 2018 for the
multimodal form):

    p(c | z_1..z_M)  proportional to  p(c)^(1-M) * prod_m p(c | z_m)

For M = 1 this is exactly the single expert.  A missing modality is simply left out of the
product, so the same model serves fundus-only, echo-only and both-available patients.
"""
from typing import Dict, Optional, Sequence

import numpy as np


class GaussianExpert:
    def __init__(self, shrinkage: float = 0.1):
        self.shrinkage = shrinkage

    def fit(self, Z: np.ndarray, y: np.ndarray) -> "GaussianExpert":
        self.mu_, self.prec_, self.logdet_ = {}, {}, {}
        for c in (0, 1):
            Zc = Z[y == c]
            self.mu_[c] = Zc.mean(axis=0)
            cov = np.cov(Zc, rowvar=False) if len(Zc) > 2 else np.eye(Z.shape[1])
            cov = (1 - self.shrinkage) * cov + self.shrinkage * np.eye(Z.shape[1]) * np.trace(cov) / Z.shape[1]
            self.prec_[c] = np.linalg.inv(cov)
            self.logdet_[c] = np.linalg.slogdet(cov)[1]
        return self

    def log_lik(self, Z: np.ndarray) -> np.ndarray:
        """(n, 2) class-conditional log-likelihoods."""
        out = np.zeros((len(Z), 2))
        for c in (0, 1):
            d = Z - self.mu_[c]
            out[:, c] = -0.5 * (np.einsum("ij,jk,ik->i", d, self.prec_[c], d) + self.logdet_[c])
        return out


def class_log_prior(y: np.ndarray, balanced: bool) -> np.ndarray:
    if balanced:
        return np.log(np.array([0.5, 0.5]))
    p1 = float(np.mean(y == 1))
    return np.log(np.array([1 - p1, p1]))


def poe_posterior(expert_loglik: Sequence[np.ndarray], log_prior: np.ndarray) -> np.ndarray:
    """P(abnormal) per row from the per-modality log-likelihoods (list of (n,2) arrays).

    log p(c|z_m) = log p(z_m|c) + log p(c) - log p(z_m); the p(z_m) term is constant in c and
    cancels in the final normalisation, so
        log p(c|z_1..M) = sum_m log p(z_m|c) + log p(c)         (+ const)
    which equals p(c)^(1-M) * prod_m p(c|z_m) up to normalisation.
    """
    s = np.zeros_like(expert_loglik[0]) + log_prior
    for ll in expert_loglik:
        s = s + ll
    s = s - s.max(axis=1, keepdims=True)
    e = np.exp(s)
    return e[:, 1] / e.sum(axis=1)
