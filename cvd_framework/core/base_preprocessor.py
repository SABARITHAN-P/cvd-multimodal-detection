"""
Abstract Base Preprocessor Interface
====================================
Standard interface for image and video filters.
"""

from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any, Dict


class BasePreprocessor(ABC):
    """Abstract interface for all preprocessing modules."""

    def __init__(self, config: Dict[str, Any]):
        self.config = config

    @abstractmethod
    def process_file(self, input_path: Path, output_path: Path) -> Path:
        """Preprocesses an individual file and saves the result."""
        pass

