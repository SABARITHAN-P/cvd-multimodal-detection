"""
Fixed-Reference 62-D Echo Target Vectors + Raw Graphs (one-time build, cached)
===================================================================================
Builds the two things src.fusion.gw.class_conditional.run_class_conditional_gw needs
for the Echo side, for every one of the 130-patient OT roster's T_GENOT patients
(Decision 016: the 40-patient R Normal subset + the 64-patient T_GENOT_target
Abnormal subset = 104 patients) -- NEITHER of which existed anywhere in the repo yet
(class_conditional.py's own docstring notes the "fold-orchestration driver" that would
produce these was not yet implemented):

    1. echo_target_vectors: {patient_id: 62-D HIM-distance-to-reference vector}
       (A4C 31-D || A2C 31-D), computed against ONE FIXED healthy reference built
       from R (the 40 Normal roster patients) -- analogous to the frozen per-fold
       healthy_reference.py build, but using the fixed R population instead of a
       Fundus-fold-scoped training population, because Echo is not Fundus-fold-
       dependent in this architecture (Decision 016's own design).
    2. echo_graphs_by_patient: {patient_id: {62 channel names: (50,50) HVG}},
       each patient's OWN graphs (reference-free), for the C_Y cost.

Reuses UNMODIFIED: echo_cv_feature_pipeline._preprocess_and_extract (video decode +
frozen 31-channel first-order/GLCM extraction), temporal_resampling.resample_to_fixed_length,
hvg.build_hvg, healthy_reference.select_healthy_representative, view_feature_vector
.compute_patient_view_him_features, patient_feature_vector.combine_patient_view_features,
src.fusion.gw.costs.compute_echo_patient_graphs.

One-time build (~208 video decodes); result is cached to disk (npz) and reused on
every subsequent call/run.
"""

from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import pandas as pd

from src.core.exceptions import FeatureExtractionError
from src.feature_extraction.echo.echo_cv_feature_pipeline import _preprocess_and_extract
from src.feature_extraction.echo.echo_patient_universe import load_patient_universe
from src.feature_extraction.echo.healthy_reference import select_healthy_representative
from src.feature_extraction.echo.hvg import build_hvg
from src.feature_extraction.echo.patient_feature_vector import PatientEchoFeatureVector, combine_patient_view_features
from src.feature_extraction.echo.temporal_resampling import resample_to_fixed_length
from src.feature_extraction.echo.view_feature_vector import compute_patient_view_him_features
from src.fusion.gw.costs import compute_echo_patient_graphs
from src.utils.config_parser import load_yaml_config
from src.utils.logger import get_logger

logger = get_logger("him_fusion_echo_target_build")

ROSTER_PATH = "outputs/reports/echo_hmcqu/echo_ot_roster.csv"
FRAME_FEATURES_CONFIG_PATH = "configs/features/echo_frame_features.yaml"
CACHE_DIR = Path("outputs/cache/him_fusion_experiment")
VECTORS_CACHE = CACHE_DIR / "echo_target_vectors.npz"
GRAPHS_CACHE = CACHE_DIR / "echo_patient_graphs.npz"
ECHO_VIEWS = ("A4C", "A2C")


def _load_roster_rows() -> pd.DataFrame:
    """T_GENOT patients (R + T_GENOT_target) with their video paths, joined from the
    frozen echo_patient_universe cohort and the fixed OT roster's role assignment."""
    roster = pd.read_csv(ROSTER_PATH)
    universe = load_patient_universe()
    t_genot = roster[roster["role"].isin(("R", "T_GENOT_target"))][["patient_id", "role"]]
    merged = universe.merge(t_genot, on="patient_id", how="inner")
    if len(merged) != len(t_genot):
        raise FeatureExtractionError(
            f"Roster/universe join produced {len(merged)} rows; expected {len(t_genot)} T_GENOT patients."
        )
    return merged


def _build_fixed_healthy_reference(
    r_rows: pd.DataFrame, frame_features_config: dict,
) -> Dict[str, np.ndarray]:
    """One HVG-based healthy representative per of the 62 channels, built from
    ONLY the 40 R (Normal) roster patients -- reuses select_healthy_representative
    exactly as the frozen fold-scoped build does, just with R as the fixed
    population instead of a Fundus-fold's own training-fold Normal patients."""
    channel_graphs: Dict[str, list] = {}
    for _, row in r_rows.iterrows():
        for view in ECHO_VIEWS:
            sequences = _preprocess_and_extract(row, view, frame_features_config, ".")
            for channel_name, seq in sequences.items():
                resampled = resample_to_fixed_length(seq)
                graph = build_hvg(resampled)
                channel_graphs.setdefault(f"{view}_{channel_name}", []).append(graph)

    representatives: Dict[str, np.ndarray] = {}
    for channel, graphs in channel_graphs.items():
        result = select_healthy_representative(graphs)
        representatives[channel] = result.representative
    if len(representatives) != 62:
        raise FeatureExtractionError(f"Expected 62 fixed reference channels; got {len(representatives)}")
    logger.info(f"Fixed healthy reference built from {len(r_rows)} R patients, {len(representatives)} channels.")
    return representatives


def _compute_target_vector(row: pd.Series, fixed_reference: Dict[str, np.ndarray]) -> PatientEchoFeatureVector:
    frame_features_config = load_yaml_config(FRAME_FEATURES_CONFIG_PATH)
    view_records = {}
    for view in ECHO_VIEWS:
        sequences = _preprocess_and_extract(row, view, frame_features_config, ".")
        view_reference = {
            ch.split(f"{view}_", 1)[1]: adj for ch, adj in fixed_reference.items() if ch.startswith(f"{view}_")
        }
        view_records[view] = compute_patient_view_him_features(
            row["patient_id"], view, sequences, view_reference, label=str(row["label"])
        )
    combined = combine_patient_view_features(view_records["A4C"], view_records["A2C"])
    if not isinstance(combined, PatientEchoFeatureVector):
        raise FeatureExtractionError(f"Patient '{row['patient_id']}' unexpectedly ineligible for a 62-D vector.")
    return combined


def build_and_cache_echo_targets() -> "Tuple[Dict[str, np.ndarray], Dict[str, Dict[str, np.ndarray]]]":
    """
    Returns (echo_target_vectors, echo_graphs_by_patient) for all 104 T_GENOT
    patients, building from scratch (and caching to disk) on first call, or
    loading from cache on subsequent calls.
    """
    if VECTORS_CACHE.exists() and GRAPHS_CACHE.exists():
        logger.info(f"Loading cached echo targets from {CACHE_DIR}")
        with np.load(VECTORS_CACHE, allow_pickle=False) as data:
            vectors = {pid: data[pid] for pid in data.files}
        with np.load(GRAPHS_CACHE, allow_pickle=False) as data:
            graphs: Dict[str, Dict[str, np.ndarray]] = {}
            for key in data.files:
                pid, channel = key.split("||", 1)
                graphs.setdefault(pid, {})[channel] = data[key]
        return vectors, graphs

    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    frame_features_config = load_yaml_config(FRAME_FEATURES_CONFIG_PATH)
    t_genot_rows = _load_roster_rows()
    r_rows = t_genot_rows[t_genot_rows["role"] == "R"]
    logger.info(f"T_GENOT: {len(t_genot_rows)} patients (R={len(r_rows)}, target={len(t_genot_rows) - len(r_rows)})")

    fixed_reference = _build_fixed_healthy_reference(r_rows, frame_features_config)

    vectors: Dict[str, np.ndarray] = {}
    for i, (_, row) in enumerate(t_genot_rows.iterrows()):
        combined = _compute_target_vector(row, fixed_reference)
        vectors[row["patient_id"]] = combined.values
        if (i + 1) % 20 == 0:
            logger.info(f"  target vectors: {i + 1}/{len(t_genot_rows)}")

    graphs = compute_echo_patient_graphs(t_genot_rows, frame_features_config, repo_root=".")

    np.savez_compressed(VECTORS_CACHE, **vectors)
    flat_graphs = {f"{pid}||{ch}": arr for pid, chans in graphs.items() for ch, arr in chans.items()}
    np.savez_compressed(GRAPHS_CACHE, **flat_graphs)
    logger.info(f"Cached echo targets to {CACHE_DIR}")
    return vectors, graphs
