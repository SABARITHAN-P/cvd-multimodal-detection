"""
Classical Classifier Factory
==============================
Builds one of the exact four classical ML classifiers approved for this
research project, entirely from YAML-configured parameters. No other
classifier family is permitted -- an unrecognized name fails loudly rather
than silently defaulting to something else.
"""

from typing import Any, Dict, Optional, Type

from sklearn.base import ClassifierMixin
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

from src.core.exceptions import ConfigurationError

ALLOWED_CLASSIFIERS: Dict[str, Type[ClassifierMixin]] = {
    "decision_tree": DecisionTreeClassifier,
    "random_forest": RandomForestClassifier,
    "svm": SVC,
    "knn": KNeighborsClassifier,
}


def build_classifier(name: str, params: Optional[Dict[str, Any]] = None) -> ClassifierMixin:
    """Instantiates one of the four approved classifiers by name with the given YAML params."""
    if name not in ALLOWED_CLASSIFIERS:
        raise ConfigurationError(
            f"Unsupported classifier '{name}'. This project permits only: {sorted(ALLOWED_CLASSIFIERS)}"
        )
    return ALLOWED_CLASSIFIERS[name](**(params or {}))
