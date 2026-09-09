"""Classical Machine Learning Classifiers (Decision Tree, Random Forest, SVM, KNN)."""

from src.classifiers.classifier_factory import ALLOWED_CLASSIFIERS, build_classifier

__all__ = ["build_classifier", "ALLOWED_CLASSIFIERS"]
