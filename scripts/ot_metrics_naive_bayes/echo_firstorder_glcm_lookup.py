"""
Fixed Echo First-Order + GLCM Lookup (the project's frozen 62-D Echo representation).

Per explicit request: use "all the important first order statistics and GLCM" for
Echo, instead of the simpler 6-D HIM-distance vector this experiment used before.
This is NOT a new feature design -- it's the project's own established 62-D Echo
coordinate system (7 first-order stats + 24 GLCM texture properties, per view, x 2
views = 62-D; configs/features/echo_frame_features.yaml), already used elsewhere
(e.g. as the GW/Ridge Echo-estimation target). Computed fresh here (not read from the
outputs/features/echo/ cache, which showed small unexplained cross-fold differences
when spot-checked) directly from the frozen preprocess_video + extract_video_temporal_
features functions, averaged over each video's sampled frames to collapse the (N,)
per-frame sequence down to one scalar per channel.

Reused unmodified: preprocess_video, extract_video_temporal_features
(src/preprocessing/echo/preprocessing.py), load_two_view_cohort
(scripts/echo_temporal_signal_experiment/patient_cohorts.py).
"""
import pickle
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

from src.preprocessing.echo.preprocessing import extract_video_temporal_features, preprocess_video
from scripts.echo_temporal_signal_experiment.patient_cohorts import load_two_view_cohort

VIEWS = ("A4C", "A2C")
VIEW_PATH_COLUMNS = {"A4C": "a4c_path", "A2C": "a2c_path"}
FRAME_FEATURES_CONFIG = yaml.safe_load(open(REPO_ROOT / "configs/features/echo_frame_features.yaml"))

VECTOR_CACHE_PATH = REPO_ROOT / "outputs/cache/ot_metrics_naive_bayes/echo_firstorder_glcm_vectors.pkl"


def extract_patient_view_vector(preprocessed, config=FRAME_FEATURES_CONFIG) -> "tuple[np.ndarray, List[str]]":
    """One view's (31,) vector: mean-over-sampled-frames of every first-order +
    GLCM channel, in a fixed, deterministic column order (dict insertion order from
    extract_video_temporal_features, which is itself deterministic given the config)."""
    sequences = extract_video_temporal_features(preprocessed, config)
    names = list(sequences.keys())
    values = np.array([float(np.mean(sequences[name])) for name in names], dtype=np.float64)
    return values, names


def load_fixed_echo_firstorder_glcm_vectors(repo_root: Path = REPO_ROOT) -> Tuple[Dict[str, np.ndarray], List[str]]:
    """Returns ({patient_id: (62,) float64 vector}, feature_names) for the 130-patient
    primary two-view HMC-QU Echo cohort."""
    if VECTOR_CACHE_PATH.exists():
        with open(VECTOR_CACHE_PATH, "rb") as f:
            return pickle.load(f)

    cohort = load_two_view_cohort()
    vectors: Dict[str, np.ndarray] = {}
    feature_names: List[str] = []
    for i, row in cohort.iterrows():
        view_values = []
        for view in VIEWS:
            preprocessed = preprocess_video(
                repo_root / str(row[VIEW_PATH_COLUMNS[view]]),
                patient_id=row["patient_id"], view=view, label=str(row["label"]),
                duplicate_group_id=row["dup_group_id"] if pd.notna(row["dup_group_id"]) else None,
            )
            if preprocessed.qc_status == "rejected":
                raise RuntimeError(f"{row['patient_id']} {view}: rejected ({preprocessed.qc_rejection_reason})")
            values, names = extract_patient_view_vector(preprocessed)
            view_values.append(values)
            if i == 0:
                feature_names.extend(f"{view}_{n}" for n in names)
        vectors[row["patient_id"]] = np.concatenate(view_values)
        if (i + 1) % 20 == 0:
            print(f"[echo_firstorder_glcm_lookup] {i + 1}/{len(cohort)} patients processed", flush=True)

    VECTOR_CACHE_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(VECTOR_CACHE_PATH, "wb") as f:
        pickle.dump((vectors, feature_names), f)
    return vectors, feature_names


if __name__ == "__main__":
    vectors, names = load_fixed_echo_firstorder_glcm_vectors()
    print(f"Built {len(vectors)} patient vectors, dim={len(names)}")
