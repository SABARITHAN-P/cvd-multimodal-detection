"""
AIIMS Echo feature extraction: per-patient 6-D HIM-distance vector, matching
scripts.ot_binomial_him_echo.echo_him_lookup's feature definition exactly (2 "views" x 3
"intensity_basic" channels = 6-D), so the AIIMS joint vectors are directly comparable to
the rest of this project's HIM-based Echo representation.

"View" here does not mean A4C/A2C (AIIMS DICOM is not tagged by anatomical view at all,
unlike HMC-QU) -- it means the two cine clips with the most frames for that patient, a
documented simplification, not a clinical view assignment.

Reference representatives (what each patient's HIM distance is measured against) are
the SAME 40-patient Normal/"R" HMC-QU graphs scripts.ot_binomial_him_echo.echo_him_lookup
already builds (reused here, not recomputed), so AIIMS patients are compared to the
project's one existing fixed Echo healthy reference, not a new one.
"""
import sys
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pydicom

REPO_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO_ROOT))

from src.feature_extraction.echo.healthy_reference import select_healthy_representative
from src.feature_extraction.echo.hvg import build_hvg
from src.feature_extraction.echo.him_distance import DEFAULT_GAMMA, DEFAULT_XI, build_spectral_cache, compute_him_distance
from src.feature_extraction.echo.temporal_resampling import resample_to_fixed_length
from src.utils.logger import get_logger

from scripts.echo_temporal_signal_experiment.temporal_signals import compute_temporal_sequences
from scripts.ot_binomial_him_echo.echo_him_lookup import (
    CHANNELS, GRAPH_CACHE_PATH as HMCQU_GRAPH_CACHE_PATH, VIEWS as HMCQU_VIEWS,
)
from scripts.ot_metrics_naive_bayes.aiims_paired.dicom_preprocessing import preprocess_dicom_video
from scripts.ot_metrics_naive_bayes.aiims_paired.patient_crosswalk import CINE_PATIENTS, ECHO_DICOM_ROOT, AiimsPatient

logger = get_logger("ot_metrics_naive_bayes.aiims_echo")

N_AIIMS_VIEWS = 2  # the 2 longest cine clips per patient, standing in for "2 views"
AIIMS_VIEW_NAMES = ["view1", "view2"]
FEATURE_DIM = N_AIIMS_VIEWS * len(CHANNELS)


def _list_all_dicom_files() -> List[Path]:
    return sorted(set(ECHO_DICOM_ROOT.rglob("IM_*")) | set(ECHO_DICOM_ROOT.rglob("SR_*")))


def _patient_cine_files(patient: AiimsPatient, all_files: List[Path]) -> List[Path]:
    """Returns this patient's multi-frame cine DICOM files, longest (most frames) first."""
    matches = []
    for f in all_files:
        if not f.is_file():
            continue
        try:
            ds = pydicom.dcmread(str(f), stop_before_pixels=True, force=True)
        except Exception:
            continue
        if str(ds.get("PatientName", "")) != patient.dicom_patient_name:
            continue
        n_frames = int(getattr(ds, "NumberOfFrames", 1))
        if n_frames > 1:
            matches.append((n_frames, f))
    matches.sort(key=lambda t: -t[0])
    return [f for _n, f in matches]


def _build_normal_representatives() -> Dict[str, np.ndarray]:
    """Reuses the already-built (cached on disk) HMC-QU graph cache from
    echo_him_lookup to get the same 40-patient Normal representative graphs used by the
    rest of this project's HIM-based Echo features."""
    import pickle
    import pandas as pd

    if not HMCQU_GRAPH_CACHE_PATH.exists():
        raise FileNotFoundError(
            f"{HMCQU_GRAPH_CACHE_PATH} missing -- run scripts/ot_binomial_him_echo/run_experiment.py "
            f"(or load_fixed_echo_him_vectors()) at least once first to build the HMC-QU graph cache."
        )
    with open(HMCQU_GRAPH_CACHE_PATH, "rb") as fh:
        graph_cache = pickle.load(fh)

    roster = pd.read_csv(REPO_ROOT / "outputs/reports/echo_hmcqu/echo_ot_roster.csv")
    normal_ids = roster.loc[roster["role"] == "R", "patient_id"].tolist()

    keys = [f"{v}_{c}" for v in HMCQU_VIEWS for c in CHANNELS]
    representatives: Dict[str, np.ndarray] = {}
    for key in keys:
        normal_graphs = [graph_cache[pid][key] for pid in normal_ids]
        rep_result = select_healthy_representative(normal_graphs, xi=DEFAULT_XI, gamma=DEFAULT_GAMMA)
        representatives[key] = rep_result.representative
    return representatives


def extract_patient_echo_vector(patient: AiimsPatient, all_files: List[Path], representatives: Dict[str, np.ndarray]) -> Optional[np.ndarray]:
    cine_files = _patient_cine_files(patient, all_files)[:N_AIIMS_VIEWS]
    if len(cine_files) < N_AIIMS_VIEWS:
        logger.warning(f"{patient.srm_id} ({patient.dicom_patient_name}): only {len(cine_files)} cine clip(s) found; expected {N_AIIMS_VIEWS}. Skipping.")
        return None

    values: List[float] = []
    rep_keys = [f"{v}_{c}" for v in HMCQU_VIEWS for c in CHANNELS]
    for view_idx, dicom_path in enumerate(cine_files):
        preprocessed = preprocess_dicom_video(dicom_path, patient_id=patient.srm_id, view=AIIMS_VIEW_NAMES[view_idx])
        if preprocessed.qc_status == "rejected":
            logger.warning(f"{patient.srm_id} view {view_idx}: preprocessing rejected ({preprocessed.qc_rejection_reason}). Skipping patient.")
            return None
        sequences = compute_temporal_sequences(preprocessed.frames, preprocessed.mask, "intensity_basic")
        for channel in CHANNELS:
            resampled = resample_to_fixed_length(sequences[channel])
            graph = build_hvg(resampled)
            patient_cache = build_spectral_cache(graph, gamma=DEFAULT_GAMMA)
            rep_key = rep_keys[view_idx * len(CHANNELS) + CHANNELS.index(channel)]
            rep_cache = build_spectral_cache(representatives[rep_key], gamma=DEFAULT_GAMMA)
            him_result = compute_him_distance(patient_cache, rep_cache, xi=DEFAULT_XI, gamma=DEFAULT_GAMMA)
            values.append(him_result.HIM)

    return np.array(values, dtype=np.float64)


def build_all_aiims_echo_vectors() -> Dict[str, np.ndarray]:
    all_files = _list_all_dicom_files()
    representatives = _build_normal_representatives()
    vectors: Dict[str, np.ndarray] = {}
    for patient in CINE_PATIENTS:
        vec = extract_patient_echo_vector(patient, all_files, representatives)
        if vec is not None:
            vectors[patient.srm_id] = vec
            logger.info(f"{patient.srm_id} ({patient.dicom_patient_name}): echo vector {vec}")
    return vectors


if __name__ == "__main__":
    vecs = build_all_aiims_echo_vectors()
    print(f"Extracted Echo vectors for {len(vecs)}/{len(CINE_PATIENTS)} cine-eligible AIIMS patients.")
    for pid, v in vecs.items():
        print(pid, v)
