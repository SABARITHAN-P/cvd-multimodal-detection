"""
C_X / C_Y Intra-Domain Cost Assembly Adapters (Decision 018 / 019 / 021J)
=============================================================================
Thin adapters that assemble the frozen, project-approved intra-domain cost
matrices from the EXISTING, unmodified project primitives:

    C_X  <- src.evaluation.ors_emd.pairwise_emd            (Decision 018)
    C_Y  <- src.feature_extraction.echo.him_distance         (Decision 019)

Neither cost is redesigned here. No new distance definition, aggregation,
view/band/channel set, or normalization is introduced -- this module only
loops over patient pairs and calls the existing functions.

C_X(i,i') = (1/12) * sum over the 12 frozen Baseline view-band terms of
            W1(H_i,v,b, H_i',v,b)                     -- reference-free.

C_Y(j,j') = (1/62) * sum_{k=1..62} HIM_k(y_j, y_j')    -- computed directly
            between the two patients' own per-channel HVGs (NOT against a
            healthy reference) -- also reference-free, per Decision 019.
"""
from pathlib import Path
from typing import Dict, List, Sequence, Union

import numpy as np
import pandas as pd

from src.core.exceptions import FeatureExtractionError
from src.evaluation.ors_emd import (
    baseline_view_paths,
    compute_all_histograms,
    pairwise_emd,
)
from src.feature_extraction.fundus.feature_vector import DEFAULT_VIEWS as FUNDUS_BASELINE_VIEWS
from src.feature_extraction.echo.echo_cv_feature_pipeline import _preprocess_and_extract
from src.feature_extraction.echo.him_distance import (
    DEFAULT_GAMMA,
    DEFAULT_XI,
    build_spectral_cache,
    compute_him_distance,
)
from src.feature_extraction.echo.hvg import build_hvg
from src.feature_extraction.echo.temporal_resampling import resample_to_fixed_length

FUNDUS_BAND_NAMES = ("low", "mid", "high")  # matches configs/features/fundus_features.yaml
ECHO_VIEWS = ("A4C", "A2C")


# ---------------------------------------------------------------------------
# C_X -- Fundus Baseline 12-D pairwise EMD (Decision 018/020)
# ---------------------------------------------------------------------------

def compute_fundus_cost_matrix(
    patient_ids: Sequence[str],
    patients_df: pd.DataFrame,
    bands_config: List[Dict],
    rgb_channels_dir: Union[str, Path] = "",
) -> np.ndarray:
    """
    Builds the n x n Baseline Fundus intra-domain cost matrix C_X for the
    given `patient_ids`, reusing the existing, unmodified
    `ors_emd.pairwise_emd` / `compute_all_histograms` machinery with the
    Baseline (OD/OS/DG/SG) view set -- Hybrid/RGB are never used here
    (Decision 020).

    `patients_df` must be the Fundus patient-universe DataFrame (as produced
    by `fundus_feature_pipeline.load_patient_universe`), indexable by the
    `patient_id` column and containing the Baseline view-path columns
    `build_view_paths` reads. Only patients in `patient_ids` are processed.
    """
    if len(patient_ids) < 1:
        raise FeatureExtractionError("compute_fundus_cost_matrix requires at least 1 patient")
    subset = patients_df[patients_df["patient_id"].isin(patient_ids)]
    missing = set(patient_ids) - set(subset["patient_id"])
    if missing:
        raise FeatureExtractionError(f"Fundus patient(s) not found in patients_df: {sorted(missing)}")

    view_paths = baseline_view_paths(subset, rgb_channels_dir)
    histograms = compute_all_histograms(view_paths, bands_config, FUNDUS_BASELINE_VIEWS)

    ordered = list(patient_ids)
    n = len(ordered)
    C_X = np.zeros((n, n), dtype=np.float64)
    for a in range(n):
        for b in range(a + 1, n):
            d = pairwise_emd(histograms[ordered[a]], histograms[ordered[b]], FUNDUS_BASELINE_VIEWS, FUNDUS_BAND_NAMES)
            C_X[a, b] = d
            C_X[b, a] = d
    return C_X


# ---------------------------------------------------------------------------
# C_Y -- Echo patient-vs-patient mean HIM over 62 channels (Decision 019)
# ---------------------------------------------------------------------------

def compute_echo_patient_graphs(
    echo_rows: pd.DataFrame,
    frame_features_config: Dict,
    repo_root: Union[str, Path] = ".",
) -> Dict[str, Dict[str, np.ndarray]]:
    """
    For every patient row in `echo_rows` (must contain `patient_id`, `label`,
    `dup_group_id`, `a4c_path`, `a2c_path`, exactly as
    `echo_patient_universe.load_patient_universe` produces), computes the 62
    per-channel HVG adjacency matrices (A4C_<name> and A2C_<name> keys),
    reusing the frozen, unmodified preprocessing -> temporal-feature ->
    resampling -> HVG chain via `echo_cv_feature_pipeline._preprocess_and_extract`.

    No healthy reference is used or constructed here -- these are each
    patient's OWN graphs, required for both the reference-free C_Y cost and
    (given a separately-supplied fixed reference) the 62-D pseudo-target
    Echo vectors.
    """
    graphs: Dict[str, Dict[str, np.ndarray]] = {}
    for _, row in echo_rows.iterrows():
        pid = row["patient_id"]
        patient_graphs: Dict[str, np.ndarray] = {}
        for view in ECHO_VIEWS:
            sequences = _preprocess_and_extract(row, view, frame_features_config, repo_root)
            for channel_name, seq in sequences.items():
                resampled = resample_to_fixed_length(seq)
                patient_graphs[f"{view}_{channel_name}"] = build_hvg(resampled)
        if len(patient_graphs) != 62:
            raise FeatureExtractionError(
                f"Expected exactly 62 channel graphs for patient '{pid}'; got {len(patient_graphs)}"
            )
        graphs[pid] = patient_graphs
    return graphs


def compute_echo_cost_matrix(
    patient_ids: Sequence[str],
    graphs_by_patient: Dict[str, Dict[str, np.ndarray]],
    xi: float = DEFAULT_XI,
    gamma: float = DEFAULT_GAMMA,
) -> np.ndarray:
    """
    Builds the m x m Echo intra-domain cost matrix C_Y for `patient_ids`,
    using the arithmetic mean of all 62 patient-vs-patient channel-level
    graph HIM distances (Decision 019) -- reference-free, computed directly
    from each patient's own graphs via `compute_him_distance`.
    """
    if len(patient_ids) < 1:
        raise FeatureExtractionError("compute_echo_cost_matrix requires at least 1 patient")
    missing = set(patient_ids) - set(graphs_by_patient)
    if missing:
        raise FeatureExtractionError(f"Echo patient(s) missing precomputed graphs: {sorted(missing)}")

    channel_names = sorted(next(iter(graphs_by_patient.values())).keys())
    if len(channel_names) != 62:
        raise FeatureExtractionError(f"Expected 62 channels; found {len(channel_names)}")

    ordered = list(patient_ids)
    n = len(ordered)
    # cache spectral decompositions once per (patient, channel) pair
    caches = {
        pid: {ch: build_spectral_cache(graphs_by_patient[pid][ch], gamma=gamma) for ch in channel_names}
        for pid in ordered
    }

    C_Y = np.zeros((n, n), dtype=np.float64)
    for a in range(n):
        for b in range(a + 1, n):
            him_values = [
                compute_him_distance(caches[ordered[a]][ch], caches[ordered[b]][ch], xi=xi, gamma=gamma).HIM
                for ch in channel_names
            ]
            d = float(np.mean(him_values))
            C_Y[a, b] = d
            C_Y[b, a] = d
    return C_Y
