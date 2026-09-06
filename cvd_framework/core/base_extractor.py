"""
Abstract Base Feature Extractor Interface
=========================================
Standard interface for mathematical feature extractors.
"""

from abc import ABC, abstractmethod
from typing import Any, Dict, List, Tuple
import numpy as np


class BaseFeatureExtractor(ABC):
    """Abstract interface for all feature extractors."""

    def __init__(self, config: Dict[str, Any]):
        self.config = config

    @abstractmethod
    def extract(self, input_data: Any) -> Tuple[np.ndarray, List[str]]:
        """
        Extracts features from input data.

        Returns:
            Tuple[np.ndarray, List[str]]: Feature vector and corresponding feature names.
        """
        pass

