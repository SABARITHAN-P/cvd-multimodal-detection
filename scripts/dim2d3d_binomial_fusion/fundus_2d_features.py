"""
Fundus 2D Feature Grid (view x band), reusing the frozen Baseline EMD-to-healthy
definition unmodified. The only thing new here is NOT flattening the (view, band)
columns into one 12-length vector -- the natural 2D grid is kept instead.

Reuses, unmodified: scripts.fundus_feature_search.{load_cache, build_to_healthy}.
build_to_healthy's own column order is "for view in views: for band in bands: ...",
so reshaping its flat (n_patients, 12) output to (n_patients, 4, 3) is an exact,
lossless un-flattening -- not a re-derivation.
"""
import sys
from pathlib import Path
from typing import List, Tuple

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

from scripts.fundus_feature_search import load_cache, build_to_healthy

N_VIEWS = 4
N_BANDS = 3


def build_fundus_2d(
    train_ids: List[str], val_ids: List[str], normal_train_ids: List[str]
) -> Tuple[np.ndarray, np.ndarray]:
    """Returns (X_train, X_val), each shape (n, N_VIEWS, N_BANDS), fold-scoped
    (the Normal-pool reference used by EMD is built from normal_train_ids only)."""
    cache = load_cache("baseline")
    views, bands, histograms = cache["views"], cache["bands"], cache["histograms"]
    assert len(views) == N_VIEWS and len(bands) == N_BANDS, (
        f"Expected {N_VIEWS} views x {N_BANDS} bands from the Baseline cache; "
        f"got {len(views)} views x {len(bands)} bands."
    )

    all_ids = train_ids + val_ids
    flat = build_to_healthy(histograms, views, bands, train_ids, normal_train_ids, all_ids)
    grid = flat.reshape(len(all_ids), N_VIEWS, N_BANDS)

    n_train = len(train_ids)
    return grid[:n_train], grid[n_train:]
