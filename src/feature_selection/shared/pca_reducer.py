"""
PCA Dimensionality Reducer
===========================
Thin, config-driven wrapper around scikit-learn's PCA. Must be fit only on
training-fold data -- callers are responsible for that discipline; this
class enforces fit-before-transform.
"""

from typing import Any, Dict, Optional

import numpy as np
from sklearn.decomposition import PCA

from src.core.exceptions import FeatureExtractionError


class PcaFeatureReducer:
    """Config-driven PCA reducer (variance_threshold selects the retained-variance fraction)."""

    def __init__(self, config: Dict[str, Any]):
        self.variance_threshold = float(config.get("variance_threshold", 0.95))
        self.whiten = bool(config.get("whiten", False))
        self.svd_solver = config.get("svd_solver", "auto")
        self.random_state = int(config.get("random_state", 42))

        self._pca: Optional[PCA] = None

    def fit(self, X: np.ndarray) -> "PcaFeatureReducer":
        self._pca = PCA(
            n_components=self.variance_threshold,
            whiten=self.whiten,
            svd_solver=self.svd_solver,
            random_state=self.random_state,
        )
        self._pca.fit(X)
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        if self._pca is None:
            raise FeatureExtractionError("PcaFeatureReducer.transform called before fit()")
        return self._pca.transform(X)

    def fit_transform(self, X: np.ndarray) -> np.ndarray:
        return self.fit(X).transform(X)
