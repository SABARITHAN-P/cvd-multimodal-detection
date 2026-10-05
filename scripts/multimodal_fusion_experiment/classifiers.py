"""
Classifier Registry for the Fusion Experiment (reuses fundus_feature_search's registry)
=============================================================================================
Reuses scripts.fundus_feature_search.classifier_registry (Decision Tree, Random Forest,
SVM x2 kernels, KNN x2, Logistic Regression, LDA, QDA, Gaussian NB, Gradient Boosting,
AdaBoost, ANN small/medium, BalancedRandomForest, RUSBoost, EasyEnsemble, and PyTorch
MLP/CNN1D if available) UNMODIFIED -- this module only provides a thin factory wrapper
so a FRESH, independently-seeded classifier instance is built per fold (fundus_search's
own registry function already does this -- calling it once per fold is both correct and
necessary, since sklearn estimator instances carry fit state).
"""

from typing import Dict

import scripts.fundus_feature_search as fundus_search


def build_classifier_registry(seed: int) -> Dict[str, object]:
    """Fresh classifier instances for one fold (same registry as the Fundus search)."""
    return fundus_search.classifier_registry(seed)


SELF_BALANCING_CLASSIFIERS = fundus_search.SELF_BALANCING_CLASSIFIERS
