"""
Echo 3D Feature Tensor (view x channel x segment), via segment-wise HVG+HIM.

NEW for this experiment: every prior Echo HIM pipeline in this project (frozen and
experimental alike) collapses one channel's whole 50-sample resampled sequence into a
SINGLE HVG -> single HIM-distance-to-healthy-reference number. Here, each channel's
50-sample sequence is split into S equal, non-overlapping segments FIRST, a separate
HVG is built per segment (reusing hvg.visibility_adjacency, which is length-agnostic
and unmodified), and a separate HIM distance to a segment-specific healthy-reference
graph is computed per segment -- adding a genuine third ("segment"/time) axis beyond
the usual (view, channel) grid, which is what makes the Echo representation 3D instead
of 2D.

Reused unmodified: preprocessed_cache.get_preprocessed (video decode + sector
detection, cached once per (patient, view) -- this is "reload the original video", not
reuse of any cached FEATURE), temporal_signals.compute_temporal_sequences
("intensity_basic": roi_mean/median/std, 3 channels), temporal_resampling.
resample_to_fixed_length, hvg.visibility_adjacency, him_distance.{compute_hamming,
compute_ipsen_mikhailov, compute_him, DEFAULT_GAMMA, DEFAULT_XI,
_build_spectral_cache_unchecked}. The underscore-prefixed cache builder is reused
because the production build_spectral_cache enforces exactly 50 nodes (the frozen
Echo HVG size); segment graphs have 50/S < 50 nodes, so the N-agnostic internal
builder (the same one the module's own test suite uses for the paper's N=8 worked
example) is the correct, already-validated entry point for a non-50 graph size --
nothing about the Hamming/IM/HIM formulas themselves is modified.

Healthy-reference selection (segment-level) mirrors healthy_reference.py's own
minimum-average-pairwise-HIM-distance rule exactly, generalized here to arbitrary
graph size since that module's public function is hardcoded to N=50 via
build_spectral_cache.
"""
import pickle
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

from src.feature_extraction.echo.hvg import visibility_adjacency
from src.feature_extraction.echo.him_distance import (
    DEFAULT_GAMMA, DEFAULT_XI, compute_hamming, compute_ipsen_mikhailov, compute_him,
    _build_spectral_cache_unchecked,
)
from src.feature_extraction.echo.temporal_resampling import resample_to_fixed_length
from scripts.echo_temporal_signal_experiment.temporal_signals import compute_temporal_sequences
from scripts.echo_temporal_signal_experiment.preprocessed_cache import get_preprocessed
from scripts.echo_temporal_signal_experiment.patient_cohorts import load_two_view_cohort

VIEWS = ("A4C", "A2C")
SIGNAL_CONFIG = "intensity_basic"
CHANNELS = ("roi_mean_intensity", "roi_median_intensity", "roi_std_intensity")
N_SEGMENTS = 5
SEGMENT_LENGTH = 50 // N_SEGMENTS  # 10

GRAPH_CACHE_PATH = REPO_ROOT / "outputs/cache/dim2d3d_binomial_fusion/segment_graphs.pkl"
VIEW_PATH_COLUMNS = {"A4C": "a4c_path", "A2C": "a2c_path"}


def _split_segments(sequence_50: np.ndarray) -> List[np.ndarray]:
    assert len(sequence_50) == 50
    return [sequence_50[s * SEGMENT_LENGTH:(s + 1) * SEGMENT_LENGTH] for s in range(N_SEGMENTS)]


def _patient_segment_graphs(row: pd.Series, repo_root: Path) -> Dict[str, List[np.ndarray]]:
    """Returns {f"{view}_{channel}": [adjacency_segment_0, ..., adjacency_segment_{S-1}]}."""
    out: Dict[str, List[np.ndarray]] = {}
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
            segments = _split_segments(resampled)
            out[f"{view}_{channel}"] = [visibility_adjacency(seg) for seg in segments]
    return out


def build_or_load_segment_graph_cache(repo_root: Path = REPO_ROOT) -> Dict[str, Dict[str, List[np.ndarray]]]:
    """{patient_id: {f"{view}_{channel}": [S adjacency matrices]}} for the fixed
    104-patient Echo OT roster (R + T_GENOT_target). Cached once to disk (patient-level
    raw-graph extraction has no leakage concern -- only representative selection and
    classifier fitting are fold-scoped, both downstream of this cache)."""
    GRAPH_CACHE_PATH.parent.mkdir(parents=True, exist_ok=True)
    if GRAPH_CACHE_PATH.exists():
        with open(GRAPH_CACHE_PATH, "rb") as f:
            return pickle.load(f)

    roster = pd.read_csv(repo_root / "outputs/reports/echo_hmcqu/echo_ot_roster.csv")
    roster = roster[roster["role"].isin(["R", "T_GENOT_target"])]
    cohort = load_two_view_cohort()
    cohort = cohort[cohort["patient_id"].isin(roster["patient_id"])].reset_index(drop=True)
    assert len(cohort) == len(roster), (
        f"Roster/cohort mismatch: {len(roster)} roster patients, {len(cohort)} found in the "
        f"two-view cohort."
    )

    cache: Dict[str, Dict[str, List[np.ndarray]]] = {}
    for i, row in cohort.iterrows():
        cache[row["patient_id"]] = _patient_segment_graphs(row, repo_root)
        if (i + 1) % 10 == 0:
            print(f"[echo_3d_features] {i + 1}/{len(cohort)} patients processed", flush=True)

    with open(GRAPH_CACHE_PATH, "wb") as f:
        pickle.dump(cache, f)
    return cache


def _select_segment_representative(graphs: List[np.ndarray], gamma: float = DEFAULT_GAMMA) -> np.ndarray:
    """Minimum-average-pairwise-HIM-distance representative, for arbitrary graph size
    (generalization of healthy_reference.select_healthy_representative's formula)."""
    if len(graphs) == 0:
        raise ValueError("Cannot select a representative from zero graphs.")
    caches = [_build_spectral_cache_unchecked(g, gamma) for g in graphs]
    n = len(caches)
    if n == 1:
        return caches[0].adjacency.copy()

    distances = np.zeros((n, n), dtype=np.float64)
    for i in range(n):
        for j in range(i + 1, n):
            H = compute_hamming(caches[i].adjacency, caches[j].adjacency)
            IM = compute_ipsen_mikhailov(caches[i], caches[j], gamma)
            him = compute_him(H, IM, DEFAULT_XI)
            distances[i, j] = distances[j, i] = him
    avg = distances.sum(axis=1) / float(n - 1)
    return caches[int(np.argmin(avg))].adjacency.copy()


def build_echo_3d_tensors(
    patient_ids: List[str], normal_ids: List[str], graph_cache: Dict, gamma: float = DEFAULT_GAMMA
) -> np.ndarray:
    """Returns (n_patients, 2, 3, N_SEGMENTS) HIM-distance tensor. The healthy-reference
    segment-graph for each (view, channel, segment) cell is selected from `normal_ids`
    only (fold-scoped by the caller for the Fundus-side use; for the fixed Echo roster
    this is the Normal roster subset R, unaffected by Fundus fold boundaries -- the same
    "fixed target cohort" convention already established for this project's GW fusion)."""
    keys = [f"{v}_{c}" for v in VIEWS for c in CHANNELS]

    representatives: Dict[str, List[np.ndarray]] = {}
    for key in keys:
        reps = []
        for seg in range(N_SEGMENTS):
            normal_graphs = [graph_cache[pid][key][seg] for pid in normal_ids]
            reps.append(_select_segment_representative(normal_graphs, gamma))
        representatives[key] = reps

    tensor = np.zeros((len(patient_ids), len(VIEWS), len(CHANNELS), N_SEGMENTS), dtype=np.float64)
    for p_idx, pid in enumerate(patient_ids):
        for v_idx, view in enumerate(VIEWS):
            for c_idx, channel in enumerate(CHANNELS):
                key = f"{view}_{channel}"
                for seg in range(N_SEGMENTS):
                    patient_cache = _build_spectral_cache_unchecked(graph_cache[pid][key][seg], gamma)
                    rep_cache = _build_spectral_cache_unchecked(representatives[key][seg], gamma)
                    H = compute_hamming(patient_cache.adjacency, rep_cache.adjacency)
                    IM = compute_ipsen_mikhailov(patient_cache, rep_cache, gamma)
                    tensor[p_idx, v_idx, c_idx, seg] = compute_him(H, IM, DEFAULT_XI)
    return tensor
