"""
Raw (un-ANOVA'd) Fundus rgb_combined Feature Vectors
=========================================================
Reuses scripts.fundus_feature_search's histogram loading and feature-family
builders (build_to_healthy, build_dual_ref) UNMODIFIED to reconstruct the
"rgb_combined" feature set (= concat[r_to_healthy, r_dual_per_band], the
RGB-representation feature set that scored 0.7793 accuracy with ANOVA k=54
+ Random Forest in that script's own grid search) -- but WITHOUT ANOVA,
PCA, or StandardScaler applied, per this experiment's explicit "no scaling/
selection" constraint. The raw feature vector's native dimensionality is
whatever build_to_healthy/build_dual_ref naturally produce (fold-scoped,
train/val split exactly as fundus_feature_search.py already does).
"""

from typing import List, Tuple

import numpy as np

import scripts.fundus_feature_search as fundus_search


def build_rgb_combined_raw(
    train_ids: List[str], val_ids: List[str], normal_train_ids: List[str], abnormal_train_ids: List[str],
) -> "Tuple[np.ndarray, np.ndarray, List[str]]":
    """
    Returns (X_train, X_val, all_ids) for the raw rgb_combined feature set,
    reusing fundus_feature_search's own cached RGB histograms and leakage-safe
    feature builders (reference pools / representative selection use ONLY
    train_ids). all_ids = train_ids + val_ids, in that concatenated order
    (matching the row order of the returned X_train/X_val split).
    """
    rgb_cache = fundus_search.load_cache("rgb")
    r_views, r_bands, r_hist = rgb_cache["views"], rgb_cache["bands"], rgb_cache["histograms"]
    all_ids = train_ids + val_ids

    r_to_healthy = fundus_search.build_to_healthy(r_hist, r_views, r_bands, train_ids, normal_train_ids, all_ids)
    r_dual_pb = fundus_search.build_dual_ref(
        r_hist, r_views, r_bands, train_ids, normal_train_ids, abnormal_train_ids, all_ids, per_band=True
    )
    combined = np.concatenate([r_to_healthy, r_dual_pb], axis=1)

    n_train = len(train_ids)
    return combined[:n_train], combined[n_train:], all_ids
