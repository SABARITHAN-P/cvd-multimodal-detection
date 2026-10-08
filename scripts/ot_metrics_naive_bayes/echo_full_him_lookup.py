"""
Fixed Echo HIM Lookup -- FULL first-order + GLCM channel set (31 channels/view x 2
views = 62-D), replacing echo_him_lookup.py's narrower 3-channel "intensity_basic"
(6-D) version. Per explicit correction: "for echo we will use first order and glcm
then hvg and him will be find" -- i.e. first-order+GLCM are the per-frame signal
channels that FEED INTO the HVG+HIM pipeline (not a final feature vector on their
own, and not the narrow 3-channel intensity-only HIM vector either).

Pipeline per channel (unchanged from echo_him_lookup.py, just applied to all 31
first-order+GLCM channels instead of 3 intensity channels): per-frame temporal
sequence -> resample_to_fixed_length -> build_hvg -> HIM distance to a healthy-
reference graph (selected once per channel from the 40-patient Normal roster subset).

Reused UNMODIFIED: get_preprocessed (video decode+crop, cached),
extract_temporal_feature_sequences (frame_features.py -- the per-frame first-order+
GLCM computation, NOT averaged over frames here, unlike echo_firstorder_glcm_lookup.py
which averages; HVG needs the raw per-frame sequence), resample_to_fixed_length,
build_hvg, select_healthy_representative, compute_him_distance.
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

from src.feature_extraction.echo.frame_features import extract_temporal_feature_sequences
from src.feature_extraction.echo.healthy_reference import select_healthy_representative
from src.feature_extraction.echo.him_distance import DEFAULT_GAMMA, DEFAULT_XI, build_spectral_cache, compute_him_distance
from src.feature_extraction.echo.hvg import build_hvg
from src.feature_extraction.echo.temporal_resampling import resample_to_fixed_length
from scripts.echo_temporal_signal_experiment.patient_cohorts import load_two_view_cohort
from scripts.echo_temporal_signal_experiment.preprocessed_cache import get_preprocessed

VIEWS = ("A4C", "A2C")
VIEW_PATH_COLUMNS = {"A4C": "a4c_path", "A2C": "a2c_path"}
FRAME_FEATURES_CONFIG = yaml.safe_load(open(REPO_ROOT / "configs/features/echo_frame_features.yaml"))
INTENSITY_RANGE = (0.0, 1.0)
BINS = 64

GRAPH_CACHE_PATH = REPO_ROOT / "outputs/cache/ot_metrics_naive_bayes/echo_full_him_patient_graphs.pkl"
VECTOR_CACHE_PATH = REPO_ROOT / "outputs/cache/ot_metrics_naive_bayes/echo_full_him_vectors.pkl"


def _patient_channel_graphs(row: pd.Series, repo_root: Path) -> Dict[str, np.ndarray]:
    """Returns {f"{view}_{channel}": (50,50) HVG adjacency matrix} for one patient,
    across all views and all 31 first-order+GLCM channels."""
    out: Dict[str, np.ndarray] = {}
    for view in VIEWS:
        frames, mask = get_preprocessed(
            row[VIEW_PATH_COLUMNS[view]], patient_id=row["patient_id"], view=view,
            label=str(row["label"]), duplicate_group_id=row["dup_group_id"] if pd.notna(row["dup_group_id"]) else None,
            repo_root=repo_root,
        )
        sequences = extract_temporal_feature_sequences(
            list(frames), FRAME_FEATURES_CONFIG, intensity_range=INTENSITY_RANGE, bins=BINS, mask=mask,
        )
        for channel_name, sequence in sequences.items():
            resampled = resample_to_fixed_length(sequence)
            out[f"{view}_{channel_name}"] = build_hvg(resampled)
    return out


def _build_or_load_graph_cache(repo_root: Path = REPO_ROOT) -> Dict[str, Dict[str, np.ndarray]]:
    GRAPH_CACHE_PATH.parent.mkdir(parents=True, exist_ok=True)
    if GRAPH_CACHE_PATH.exists():
        with open(GRAPH_CACHE_PATH, "rb") as f:
            return pickle.load(f)

    roster = pd.read_csv(repo_root / "outputs/reports/echo_hmcqu/echo_ot_roster.csv")
    roster = roster[roster["role"].isin(["R", "T_GENOT_target"])]
    cohort = load_two_view_cohort()
    cohort = cohort[cohort["patient_id"].isin(roster["patient_id"])].reset_index(drop=True)
    assert len(cohort) == len(roster), f"Roster/cohort mismatch: {len(cohort)} vs {len(roster)}"

    cache: Dict[str, Dict[str, np.ndarray]] = {}
    for i, row in cohort.iterrows():
        cache[row["patient_id"]] = _patient_channel_graphs(row, repo_root)
        print(f"[echo_full_him_lookup] {i + 1}/{len(cohort)} patients processed", flush=True)

    with open(GRAPH_CACHE_PATH, "wb") as f:
        pickle.dump(cache, f)
    return cache


def load_fixed_echo_full_him_vectors(repo_root: Path = REPO_ROOT) -> Tuple[Dict[str, np.ndarray], List[str]]:
    """Returns ({patient_id: (62,) float64 HIM-distance vector}, feature_names) for
    the 104-patient Echo OT roster (R + T_GENOT_target)."""
    if VECTOR_CACHE_PATH.exists():
        with open(VECTOR_CACHE_PATH, "rb") as f:
            return pickle.load(f)

    graph_cache = _build_or_load_graph_cache(repo_root)
    roster = pd.read_csv(repo_root / "outputs/reports/echo_hmcqu/echo_ot_roster.csv")
    normal_ids = roster.loc[roster["role"] == "R", "patient_id"].tolist()
    all_ids = roster.loc[roster["role"].isin(["R", "T_GENOT_target"]), "patient_id"].tolist()

    keys = sorted(next(iter(graph_cache.values())).keys())

    representatives: Dict[str, np.ndarray] = {}
    for key in keys:
        normal_graphs = [graph_cache[pid][key] for pid in normal_ids]
        rep_result = select_healthy_representative(normal_graphs, xi=DEFAULT_XI, gamma=DEFAULT_GAMMA)
        representatives[key] = rep_result.representative

    vectors: Dict[str, np.ndarray] = {}
    for pid in all_ids:
        values = []
        for key in keys:
            patient_cache = build_spectral_cache(graph_cache[pid][key], gamma=DEFAULT_GAMMA)
            rep_cache = build_spectral_cache(representatives[key], gamma=DEFAULT_GAMMA)
            him_result = compute_him_distance(patient_cache, rep_cache, xi=DEFAULT_XI, gamma=DEFAULT_GAMMA)
            values.append(him_result.HIM)
        vectors[pid] = np.array(values, dtype=np.float64)

    VECTOR_CACHE_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(VECTOR_CACHE_PATH, "wb") as f:
        pickle.dump((vectors, keys), f)
    return vectors, keys


if __name__ == "__main__":
    vectors, names = load_fixed_echo_full_him_vectors()
    print(f"Built {len(vectors)} patient vectors, dim={len(names)}")
