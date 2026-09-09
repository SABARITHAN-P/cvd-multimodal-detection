"""
ANOVA F-Test Feature Selector
==============================
Thin, config-driven wrapper around scikit-learn's SelectKBest/SelectPercentile
(f_classif). Must be fit only on training-fold data -- callers are
responsible for that discipline; this class enforces fit-before-transform.
"""

from typing import Any, Dict, Optional

import numpy as np
from sklearn.feature_selection import SelectKBest, SelectPercentile, f_classif

from src.core.exceptions import ConfigurationError, FeatureExtractionError
from src.utils.logger import get_logger

logger = get_logger("anova_selector")

SUPPORTED_SCORE_FUNCS = {"f_classif": f_classif}


class AnovaFeatureSelector:
    """Config-driven ANOVA F-test feature selector (k_best or percentile strategy)."""

    def __init__(self, config: Dict[str, Any]):
        self.strategy = config.get("selection_strategy", "k_best")
        self.k_features = int(config.get("k_features", 15))
        self.percentile = int(config.get("percentile", 50))
        score_func_name = config.get("score_func", "f_classif")

        if score_func_name not in SUPPORTED_SCORE_FUNCS:
            raise ConfigurationError(
                f"Unsupported ANOVA score_func '{score_func_name}'; expected one of {list(SUPPORTED_SCORE_FUNCS)}"
            )
        self.score_func = SUPPORTED_SCORE_FUNCS[score_func_name]

        self._selector = None
        self.selected_indices_: Optional[np.ndarray] = None

    def fit(self, X: np.ndarray, y: np.ndarray) -> "AnovaFeatureSelector":
        n_features = X.shape[1]

        if self.strategy == "k_best":
            k = min(self.k_features, n_features)
            if k < self.k_features:
                logger.warning(
                    f"ANOVA k_features={self.k_features} exceeds available {n_features} features; "
                    f"clamping to k={k}."
                )
            self._selector = SelectKBest(score_func=self.score_func, k=k)
        elif self.strategy == "percentile":
            self._selector = SelectPercentile(score_func=self.score_func, percentile=self.percentile)
        else:
            raise ConfigurationError(f"Unsupported ANOVA selection_strategy '{self.strategy}'")

        self._selector.fit(X, y)
        self.selected_indices_ = self._selector.get_support(indices=True)
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        if self._selector is None:
            raise FeatureExtractionError("AnovaFeatureSelector.transform called before fit()")
        return self._selector.transform(X)

    def fit_transform(self, X: np.ndarray, y: np.ndarray) -> np.ndarray:
        return self.fit(X, y).transform(X)
