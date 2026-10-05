"""
Classifier Registry (self-contained copy -- see binomial_fusion.py's docstring for why
this is duplicated rather than imported from scripts/multimodal_fusion_experiment).
Reuses scripts.fundus_feature_search.classifier_registry UNMODIFIED as the underlying
source of truth (both experiment packages import from there, not from each other).
"""

from typing import Dict

import scripts.fundus_feature_search as fundus_search


def build_classifier_registry(seed: int) -> Dict[str, object]:
    return fundus_search.classifier_registry(seed)
