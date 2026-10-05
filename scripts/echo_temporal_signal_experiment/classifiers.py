"""
Experiment-Local Classifier Registry (broad classical set, NOT the frozen factory)
=======================================================================================
src.classifiers.classifier_factory.ALLOWED_CLASSIFIERS deliberately permits only
4 classifiers for the production Fundus/Echo study ("No other classifier family
is permitted"). This experiment explicitly requires a broader classical sweep, so
this is a separate, experiment-local registry -- the frozen factory is not
modified, imported for its allowed-set, or widened.

XGBoost/LightGBM are included only if installed in the current environment (this
experiment does not install new dependencies); if unavailable, they are logged and
skipped, never silently omitted without a trace in the run manifest.

A small MLPClassifier is included as the "neural classifier on handcrafted
features only" option the study permits (STRICTLY: no CNN/ViT/end-to-end deep
feature extraction anywhere in this experiment -- the MLP here only ever consumes
the final HIM feature vectors, exactly like every other classifier below).
"""

from typing import Any, Dict, List, Type

from sklearn.base import ClassifierMixin
from sklearn.discriminant_analysis import (
    LinearDiscriminantAnalysis,
    QuadraticDiscriminantAnalysis,
)
from sklearn.ensemble import (
    AdaBoostClassifier,
    GradientBoostingClassifier,
    RandomForestClassifier,
)
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

from src.core.exceptions import ConfigurationError
from src.utils.logger import get_logger

logger = get_logger("echo_experiment_classifiers")

EXPERIMENTAL_CLASSIFIERS: Dict[str, Type[ClassifierMixin]] = {
    "decision_tree": DecisionTreeClassifier,
    "random_forest": RandomForestClassifier,
    "svm_rbf": SVC,
    "svm_linear": SVC,
    "knn": KNeighborsClassifier,
    "logistic_regression": LogisticRegression,
    "lda": LinearDiscriminantAnalysis,
    "qda": QuadraticDiscriminantAnalysis,
    "gaussian_nb": GaussianNB,
    "gradient_boosting": GradientBoostingClassifier,
    "adaboost": AdaBoostClassifier,
    "mlp": MLPClassifier,
}

# Per-classifier-name default constructor params (NOT per-class): svm_rbf and
# svm_linear both map to SVC, so the kernel must be set explicitly per name or
# they are indistinguishable. probability=True is needed for predict_proba
# (ROC-AUC uses it); max_iter is raised for mlp/logistic_regression because
# sklearn's own defaults (200 / 100) do not reliably converge on this
# dataset's feature scale, producing ConvergenceWarnings without changing
# which features/labels the model sees.
_DEFAULT_PARAMS: Dict[str, Dict[str, Any]] = {
    "svm_rbf": {"kernel": "rbf", "probability": True},
    "svm_linear": {"kernel": "linear", "probability": True},
    "mlp": {"max_iter": 1000},
    "logistic_regression": {"max_iter": 1000},
}

try:
    from xgboost import XGBClassifier

    EXPERIMENTAL_CLASSIFIERS["xgboost"] = XGBClassifier
except ImportError:
    logger.warning("xgboost is not installed in this environment; 'xgboost' classifier skipped.")

try:
    from lightgbm import LGBMClassifier

    EXPERIMENTAL_CLASSIFIERS["lightgbm"] = LGBMClassifier
except ImportError:
    logger.warning("lightgbm is not installed in this environment; 'lightgbm' classifier skipped.")


def available_classifier_names() -> List[str]:
    return sorted(EXPERIMENTAL_CLASSIFIERS)


# Classifiers whose scikit-learn constructor accepts a random_state (internal
# randomness: tree/split selection, SMOTE-adjacent bootstrap sampling, weight
# initialization, or -- for SVC with probability=True -- the internal
# probability-calibration CV). Every other classifier here (KNN, LDA, QDA,
# GaussianNB) is already fully deterministic given its input and needs none.
_ACCEPTS_RANDOM_STATE = {
    "decision_tree", "random_forest", "svm_rbf", "svm_linear", "logistic_regression",
    "gradient_boosting", "adaboost", "mlp", "xgboost", "lightgbm",
}


def build_experimental_classifier(name: str, params: Dict[str, Any] = None, *, seed: int = None) -> ClassifierMixin:
    """
    Builds classifier `name`. If `seed` is given and the classifier accepts
    `random_state`, it is injected (params explicitly passed by the caller
    still take precedence) so every run of the same (data, classifier, seed)
    is reproducible -- required by this experiment's evaluation protocol
    ("fixed random seeds", no exceptions).
    """
    if name not in EXPERIMENTAL_CLASSIFIERS:
        raise ConfigurationError(
            f"Unsupported experimental classifier '{name}'. Available: {available_classifier_names()}"
        )
    effective_params = dict(_DEFAULT_PARAMS.get(name, {}))
    effective_params.update(params or {})
    if seed is not None and name in _ACCEPTS_RANDOM_STATE and "random_state" not in effective_params:
        effective_params["random_state"] = seed
    return EXPERIMENTAL_CLASSIFIERS[name](**effective_params)
