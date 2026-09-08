"""
Abstract Base Feature Optimizer Interface
=========================================
Standard interface for PCA and ANOVA feature optimization.
"""

from abc import ABC, abstractmethod
from typing import Any, Dict, List, Tuple
import numpy as np


class BaseFeatureOptimizer(ABC):
    """Abstract interface for dimensionality reduction and feature selection."""

    def __init__(self, config: Dict[str, Any]):
        self.config = config

    @abstractmethod
    def fit_transform(
        self, X: np.ndarray, y: np.ndarray, feature_names: List[str]
    ) -> Tuple[np.ndarray, List[str]]:
        """Fits the optimizer on training data and transforms the feature matrix."""
        pass

    @abstractmethod
    def transform(self, X: np.ndarray) -> np.ndarray:
        """Transforms unseen feature vectors using the fitted parameters."""
        pass

