"""
Fixed Echo HIM-Distance Lookup (2 views x 3 "intensity_basic" channels = 6-D)

Reused UNMODIFIED: hvg.build_hvg (full 50-node graph, no segmentation),
healthy_reference.select_healthy_representative (minimum-average-pairwise-HIM
representative selection, N=50 enforced as usual), him_distance.compute_him_distance.
preprocessed_cache.get_preprocessed (video decode, cached once per patient/view) and
temporal_signals.compute_temporal_sequences("intensity_basic") are reused unmodified
from the echo_temporal_signal_experiment package, exactly as the existing topology-
feature comparison already does -- so only the post-HVG step (HIM here, topology
there) differs between the two experiments, a controlled single-variable swap.

The reference pool for select_healthy_representative is the 40-patient Normal roster
subset (R) -- fixed, independent of Fundus fold boundaries, mirroring this project's
existing "fixed Echo target cohort" convention (also used by echo_topology_lookup.py
and the dim2d3d_binomial_fusion experiment's own HIM-based representative selection).
"""
import pickle
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

from src.feature_extraction.echo.hvg import build_hvg
from src.feature_extraction.echo.healthy_reference import select_healthy_representative
from src.feature_extraction.echo.him_distance import compute_him_distance, DEFAULT_GAMMA, DEFAULT_XI, build_spectral_cache
from src.feature_extraction.echo.temporal_resampling import resample_to_fixed_length
from scripts.echo_temporal_signal_experiment.preprocessed_cache import get_preprocessed
from scripts.echo_temporal_signal_experiment.temporal_signals import compute_temporal_sequences
from scripts.echo_temporal_signal_experiment.patient_cohorts import load_two_view_cohort

VIEWS = ("A4C", "A2C")
SIGNAL_CONFIG = "intensity_basic"
CHANNELS = ("roi_mean_intensity", "roi_median_intensity", "roi_std_intensity")
VIEW_PATH_COLUMNS = {"A4C": "a4c_path", "A2C": "a2c_path"}
FEATURE_DIM = len(VIEWS) * len(CHANNELS)  # 6

GRAPH_CACHE_PATH = REPO_ROOT / "outputs/cache/ot_binomial_him_echo/patient_hvgs.pkl"
VECTOR_CACHE_PATH = REPO_ROOT / "outputs/cache/ot_binomial_him_echo/him_vectors.pkl"


def _patient_graphs(row: pd.Series, repo_root: Path) -> Dict[str, np.ndarray]:
    """Returns {f"{view}_{channel}": (50,50) adjacency matrix} for one patient."""
    out: Dict[str, np.ndarray] = {}
    for view in VIEWS:
        frames, mask = get_preprocessed(
            row[VIEW_PATH_COLUMNS[view]], patient_id=row["patient_id"], view=view,
            label=str(row["label"]),
            duplicate_group_id=row["dup_group_id"] if pd.notna(row["dup_group_id"]) else None,
            repo_root=repo_root,
        )
        sequences = compute_temporal_sequences(frames, mask, SIGNAL_CONFIG)
        for channel in CHANNELS:
            resampled = resample_to_fixed_length(sequences[channel])
            out[f"{view}_{channel}"] = build_hvg(resampled)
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
    assert len(cohort) == len(roster), f"Roster/cohort mismatch: {len(roster)} vs {len(cohort)}"

    cache: Dict[str, Dict[str, np.ndarray]] = {}
    for i, row in cohort.iterrows():
        cache[row["patient_id"]] = _patient_graphs(row, repo_root)
        if (i + 1) % 10 == 0:
            print(f"[echo_him_lookup] {i + 1}/{len(cohort)} patients processed", flush=True)

    with open(GRAPH_CACHE_PATH, "wb") as f:
        pickle.dump(cache, f)
    return cache


def load_fixed_echo_him_vectors(repo_root: Path = REPO_ROOT) -> Tuple[Dict[str, np.ndarray], List[str]]:
    """Returns ({patient_id: (6,) float64 HIM-distance vector}, feature_names) for the
    104-patient Echo OT roster (R + T_GENOT_target)."""
    if VECTOR_CACHE_PATH.exists():
        with open(VECTOR_CACHE_PATH, "rb") as f:
            return pickle.load(f)

    graph_cache = _build_or_load_graph_cache(repo_root)
    roster = pd.read_csv(repo_root / "outputs/reports/echo_hmcqu/echo_ot_roster.csv")
    normal_ids = roster.loc[roster["role"] == "R", "patient_id"].tolist()
    all_ids = roster.loc[roster["role"].isin(["R", "T_GENOT_target"]), "patient_id"].tolist()

    keys = [f"{v}_{c}" for v in VIEWS for c in CHANNELS]
    feature_names = keys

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
        pickle.dump((vectors, feature_names), f)
    return vectors, feature_names
