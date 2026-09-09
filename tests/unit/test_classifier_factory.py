"""
Unit Tests: Classifier Factory
================================
Validates that only the four approved classical classifiers can be built,
each with YAML-configured parameters, and that anything else is rejected.
"""

import pytest
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

from src.classifiers.classifier_factory import ALLOWED_CLASSIFIERS, build_classifier
from src.core.exceptions import ConfigurationError


def test_allowed_classifiers_are_exactly_the_four_approved():
    assert set(ALLOWED_CLASSIFIERS.keys()) == {"decision_tree", "random_forest", "svm", "knn"}


def test_build_decision_tree_applies_params():
    clf = build_classifier("decision_tree", {"max_depth": 3, "random_state": 42})
    assert isinstance(clf, DecisionTreeClassifier)
    assert clf.max_depth == 3
    assert clf.random_state == 42


def test_build_random_forest_applies_params():
    clf = build_classifier("random_forest", {"n_estimators": 50, "max_depth": 3, "random_state": 42})
    assert isinstance(clf, RandomForestClassifier)
    assert clf.n_estimators == 50


def test_build_svm_applies_params():
    clf = build_classifier("svm", {"kernel": "rbf", "C": 1.0, "probability": True, "random_state": 42})
    assert isinstance(clf, SVC)
    assert clf.kernel == "rbf"
    assert clf.probability is True


def test_build_knn_applies_params():
    clf = build_classifier("knn", {"n_neighbors": 3, "metric": "euclidean"})
    assert isinstance(clf, KNeighborsClassifier)
    assert clf.n_neighbors == 3


def test_build_classifier_with_no_params_uses_defaults():
    clf = build_classifier("decision_tree")
    assert isinstance(clf, DecisionTreeClassifier)


@pytest.mark.parametrize(
    "disallowed_name",
    ["logistic_regression", "naive_bayes", "xgboost", "adaboost", "gradient_boosting", "extra_trees", "mlp", "lightgbm", "catboost"],
)
def test_build_classifier_rejects_disallowed_names(disallowed_name):
    with pytest.raises(ConfigurationError):
        build_classifier(disallowed_name, {})
