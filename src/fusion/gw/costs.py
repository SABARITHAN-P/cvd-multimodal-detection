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
from scipy.stats import wasserstein_distance

from src.core.exceptions import FeatureExtractionError
from src.evaluation.ors_emd import (
    baseline_view_paths,
    compute_all_histograms,
    get_pairwise_emd,
    pairwise_emd,
    rgb_view_paths,
    select_representative,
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
# ORS-EMD-augmented C_X -- new experiment, NOT part of the frozen Decision 020
# pipeline. Combines the 12 Baseline view-band EMD terms with 2 additional
# terms derived from RGB ORS-EMD representative-distance features (the RGB
# representation, since it obtains the highest observed ROC-AUC of the three
# ORS-EMD variants), so the GW coupling sees an "augmented 14-D-equivalent"
# Fundus cost instead of the frozen 12-D-only cost.
# ---------------------------------------------------------------------------


def compute_ors_emd_representative_distances(
    fold_train_ids: Sequence[str],
    patients_df: pd.DataFrame,
    bands_config: List[Dict],
    rgb_channels_dir: Union[str, Path],
    normal_train_ids: Sequence[str],
    abnormal_train_ids: Sequence[str],
    alpha: float = 0.5,
    additional_ids: Sequence[str] = (),
) -> Dict[str, Dict[str, float]]:
    """
    Fold-level (both classes together) step: selects the RGB ORS-EMD Normal
    and Abnormal representatives from `fold_train_ids` only (reusing the
    existing, unmodified `select_representative`/`get_pairwise_emd`
    leakage-guarded machinery, exactly as `ors_emd.run_ors_emd_fold` already
    does for Experiment A/B), then returns every patient's 2-D
    representative-distance vector `{"d_normal": ..., "d_abnormal": ...}`.

    `additional_ids` (typically this fold's validation patients) are scored
    against the already-selected representatives out-of-sample -- they never
    enter `select_representative`'s candidate pools, so representative
    selection itself only ever sees `fold_train_ids`. This mirrors
    `ors_emd.run_ors_emd_fold`'s own train-select / val-score split.

    Must be called ONCE per outer fold, on this fold's full training-fold id
    set (both classes) -- NOT per class -- because representative selection
    needs the opposite class to compute D_inter. The resulting distances are
    then consumed per class by `compute_fundus_cost_matrix_ors_emd_augmented`.
    """
    if set(normal_train_ids) | set(abnormal_train_ids) != set(fold_train_ids):
        raise FeatureExtractionError(
            "normal_train_ids/abnormal_train_ids must partition fold_train_ids exactly"
        )

    all_ids = list(fold_train_ids) + list(additional_ids)
    subset = patients_df[patients_df["patient_id"].isin(all_ids)]
    missing = set(all_ids) - set(subset["patient_id"])
    if missing:
        raise FeatureExtractionError(f"Fundus patient(s) not found in patients_df: {sorted(missing)}")

    rgb_paths = rgb_view_paths(subset, rgb_channels_dir)
    rgb_views = list(rgb_paths[next(iter(rgb_paths))].keys())
    histograms = compute_all_histograms(rgb_paths, bands_config, rgb_views)

    cache: Dict = {}
    ordered = list(fold_train_ids)
    for a in range(len(ordered)):
        for b in range(a + 1, len(ordered)):
            i, j = ordered[a], ordered[b]
            key = (i, j) if i < j else (j, i)
            cache[key] = pairwise_emd(histograms[i], histograms[j], rgb_views, FUNDUS_BAND_NAMES)

    r_normal, _ = select_representative(cache, list(normal_train_ids), list(abnormal_train_ids), fold_train_ids, alpha)
    r_abnormal, _ = select_representative(cache, list(abnormal_train_ids), list(normal_train_ids), fold_train_ids, alpha)

    def _distance(pid: str, rep: str) -> float:
        key = (pid, rep) if pid < rep else (rep, pid)
        if key in cache:
            return cache[key]
        return pairwise_emd(histograms[pid], histograms[rep], rgb_views, FUNDUS_BAND_NAMES)

    return {
        pid: {"d_normal": _distance(pid, r_normal), "d_abnormal": _distance(pid, r_abnormal)}
        for pid in all_ids
    }


def compute_fundus_cost_matrix_ors_emd_augmented(
    patient_ids: Sequence[str],
    patients_df: pd.DataFrame,
    bands_config: List[Dict],
    ors_emd_distances: Dict[str, Dict[str, float]],
    rgb_channels_dir: Union[str, Path] = "",
) -> np.ndarray:
    """
    Per-class augmented C_X: the mean of the 12 frozen Baseline view-band EMD
    terms (identical to `compute_fundus_cost_matrix`) PLUS 2 new terms per
    patient pair -- the absolute difference of each patient's RGB ORS-EMD
    representative-distance value (`d_normal`, `d_abnormal`), supplied by
    `compute_ors_emd_representative_distances` for this fold. All 14 terms
    are averaged with equal weight.

    `ors_emd_distances` must already contain an entry for every id in
    `patient_ids` (the fold-level distances computed once for both classes).
    """
    missing = set(patient_ids) - set(ors_emd_distances)
    if missing:
        raise FeatureExtractionError(f"ors_emd_distances missing entry for patient(s): {sorted(missing)}")

    subset = patients_df[patients_df["patient_id"].isin(patient_ids)]
    missing_df = set(patient_ids) - set(subset["patient_id"])
    if missing_df:
        raise FeatureExtractionError(f"Fundus patient(s) not found in patients_df: {sorted(missing_df)}")

    view_paths = baseline_view_paths(subset, rgb_channels_dir)
    histograms = compute_all_histograms(view_paths, bands_config, FUNDUS_BASELINE_VIEWS)

    ordered = list(patient_ids)
    n = len(ordered)
    C_X = np.zeros((n, n), dtype=np.float64)
    for a in range(n):
        for b in range(a + 1, n):
            i, j = ordered[a], ordered[b]
            baseline_terms: List[float] = []
            for view in FUNDUS_BASELINE_VIEWS:
                for band in FUNDUS_BAND_NAMES:
                    ca, wa = histograms[i][view][band]
                    cb, wb = histograms[j][view][band]
                    baseline_terms.append(float(wasserstein_distance(ca, cb, u_weights=wa, v_weights=wb)))

            ors_emd_terms = [
                abs(ors_emd_distances[i]["d_normal"] - ors_emd_distances[j]["d_normal"]),
                abs(ors_emd_distances[i]["d_abnormal"] - ors_emd_distances[j]["d_abnormal"]),
            ]
            d = float(np.mean(baseline_terms + ors_emd_terms))
            if np.isnan(d) or np.isinf(d):
                raise FeatureExtractionError(f"Augmented Fundus cost is NaN/Inf for pair ({i}, {j})")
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
