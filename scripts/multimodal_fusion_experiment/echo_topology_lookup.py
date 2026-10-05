"""
Fixed Echo Topology-Feature Lookup (no fold-dependence, see module rationale)
=================================================================================
Unlike the frozen HIM-distance Echo representation (which needs a fold-scoped
healthy reference per Decision 007), the graph-topology features from
scripts/echo_temporal_signal_experiment/ depend ONLY on each patient's own
video -- no healthy reference, no other patient's data. Verified empirically:
the same patient's feature values are byte-identical across different CV folds'
output CSVs (max abs diff 0.0, checked for a patient appearing in two different
fold-0/fold-1 training splits). This means a single, fixed per-patient lookup
table can be built once and reused for every Fundus outer fold's GW solve,
instead of needing a fold-dependent feature-recomputation step.

Source: the 5 val_features.csv files under
outputs/features/echo_experiment/A4C_A2C/topology_intensity_basic/repeat_0/fold_*/
-- each of the echo_patient_universe 130 primary-cohort patients appears in
exactly one val split, so concatenating all 5 gives full, non-redundant coverage.
"""

from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd

from src.core.exceptions import FeatureExtractionError

TOPOLOGY_FEATURES_ROOT = Path("outputs/features/echo_experiment/A4C_A2C/topology_intensity_basic")
N_FOLDS = 5
FEATURE_DIM = 66  # 2 views x 3 channels x 11 topology descriptors


def load_fixed_echo_topology_vectors() -> "tuple[Dict[str, np.ndarray], List[str]]":
    """
    Returns ({patient_id: (66,) float64 vector}, feature_names) for every
    primary-cohort Echo patient covered by the topology_intensity_basic
    feature extraction. Raises if any patient appears more than once (would
    indicate a fold-coverage bug) or if the feature dimensionality is wrong.
    """
    frames = []
    for fold in range(N_FOLDS):
        path = TOPOLOGY_FEATURES_ROOT / "repeat_0" / f"fold_{fold}" / "val_features.csv"
        if not path.exists():
            raise FeatureExtractionError(f"Missing topology feature file: {path}")
        frames.append(pd.read_csv(path))

    combined = pd.concat(frames, ignore_index=True)
    duplicated = combined["patient_id"][combined["patient_id"].duplicated()].tolist()
    if duplicated:
        raise FeatureExtractionError(f"Duplicate patient_id(s) across fold val splits: {duplicated}")

    feature_names = [c for c in combined.columns if c not in ("patient_id", "label")]
    if len(feature_names) != FEATURE_DIM:
        raise FeatureExtractionError(f"Expected {FEATURE_DIM} topology feature columns; got {len(feature_names)}")

    vectors = {
        row["patient_id"]: row[feature_names].to_numpy(dtype=np.float64)
        for _, row in combined.iterrows()
    }
    return vectors, feature_names
