"""
AIIMS Echo feature extraction using the project's frozen 62-D first-order + GLCM
representation (configs/features/echo_frame_features.yaml), replacing the earlier
6-D HIM-distance vector in echo_features.py. Simpler than the HIM path: no healthy
representative or HVG needed at all -- just extract_video_temporal_features on each
cine clip, averaged over frames.

"View" is still not a real A4C/A2C tag (AIIMS DICOM carries no such label) -- it's the
2 longest cine clips per patient, same documented simplification as echo_features.py.
"""
import sys
from pathlib import Path
from typing import List, Optional

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO_ROOT))

from src.utils.logger import get_logger

from scripts.ot_metrics_naive_bayes.echo_firstorder_glcm_lookup import extract_patient_view_vector
from scripts.ot_metrics_naive_bayes.aiims_paired.dicom_preprocessing import preprocess_dicom_video
from scripts.ot_metrics_naive_bayes.aiims_paired.echo_features import _list_all_dicom_files, _patient_cine_files
from scripts.ot_metrics_naive_bayes.aiims_paired.patient_crosswalk import CINE_PATIENTS, AiimsPatient

logger = get_logger("ot_metrics_naive_bayes.aiims_echo_fog")

N_AIIMS_VIEWS = 2
AIIMS_VIEW_NAMES = ["view1", "view2"]


def extract_patient_echo_vector(patient: AiimsPatient, all_files: List[Path]) -> Optional[np.ndarray]:
    cine_files = _patient_cine_files(patient, all_files)[:N_AIIMS_VIEWS]
    if len(cine_files) < N_AIIMS_VIEWS:
        logger.warning(f"{patient.srm_id} ({patient.dicom_patient_name}): only {len(cine_files)} cine clip(s); expected {N_AIIMS_VIEWS}. Skipping.")
        return None

    view_values = []
    for view_idx, dicom_path in enumerate(cine_files):
        preprocessed = preprocess_dicom_video(dicom_path, patient_id=patient.srm_id, view=AIIMS_VIEW_NAMES[view_idx])
        if preprocessed.qc_status == "rejected":
            logger.warning(f"{patient.srm_id} view {view_idx}: preprocessing rejected ({preprocessed.qc_rejection_reason}). Skipping patient.")
            return None
        values, _names = extract_patient_view_vector(preprocessed)
        view_values.append(values)

    return np.concatenate(view_values)


def build_all_aiims_echo_vectors_fog():
    all_files = _list_all_dicom_files()
    vectors = {}
    for patient in CINE_PATIENTS:
        vec = extract_patient_echo_vector(patient, all_files)
        if vec is not None:
            vectors[patient.srm_id] = vec
            logger.info(f"{patient.srm_id} ({patient.dicom_patient_name}): echo vector dim={vec.shape}")
    return vectors


if __name__ == "__main__":
    vecs = build_all_aiims_echo_vectors_fog()
    print(f"Extracted first-order+GLCM Echo vectors for {len(vecs)}/{len(CINE_PATIENTS)} cine-eligible AIIMS patients.")
    for pid, v in vecs.items():
        print(pid, v.shape)
