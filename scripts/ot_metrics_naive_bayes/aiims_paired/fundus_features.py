"""
AIIMS Fundus feature extraction: raw "rgb_combined" vectors for the 17 paired patients,
matching scripts.multimodal_fusion_experiment.fundus_rgb_combined.build_rgb_combined_raw's
feature definition exactly (concat[r_to_healthy, r_dual_per_band]) so the AIIMS joint
vectors are directly comparable to every other Fundus vector in this project.

These 17 patients are not in the existing 97-patient Fundus cache (confirmed: zero
overlap) -- they need the frozen crop+CLAHE preprocessing run on them from scratch. This
reuses materialize_patient_rgb_channels UNMODIFIED on each patient's raw OD/OS/DG/SG
image (first match by filename prefix), after copying/converting each to the
{view}.png naming it expects under a scratch "original" directory -- no frozen
preprocessing code is touched, only its input file layout is adapted.

Reference pools (train_ids/normal_train_ids/abnormal_train_ids passed to
build_to_healthy/build_dual_ref) are the FULL existing 97-patient cohort, since these 17
AIIMS patients are held out entirely and never contribute to any reference/training
population themselves.
"""
import sys
from pathlib import Path
from typing import Dict, List

import cv2
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO_ROOT))

import scripts.fundus_feature_search as fundus_search
from src.feature_extraction.fundus.rgb_channel_materializer import materialize_patient_rgb_channels
from src.utils.logger import get_logger

from scripts.ot_metrics_naive_bayes.aiims_paired.patient_crosswalk import MATCHED_PATIENTS, resolve_fundus_view_paths, AiimsPatient

logger = get_logger("ot_metrics_naive_bayes.aiims_fundus")

SCRATCH_ORIGINAL_DIR = REPO_ROOT / "outputs/cache/ot_metrics_naive_bayes/aiims_fundus_originals"
SCRATCH_RGB_DIR = REPO_ROOT / "outputs/cache/ot_metrics_naive_bayes/aiims_fundus_rgb"


def _materialize_original(patient: AiimsPatient) -> Path:
    """Copies/converts this patient's raw OD/OS/DG/SG images to original/{view}.png,
    the filename layout materialize_patient_rgb_channels expects."""
    view_paths = resolve_fundus_view_paths(patient)
    out_dir = SCRATCH_ORIGINAL_DIR / patient.srm_id / "original"
    out_dir.mkdir(parents=True, exist_ok=True)
    for view, src_path in view_paths.items():
        dst_path = out_dir / f"{view}.png"
        if dst_path.exists():
            continue
        image = cv2.imread(str(src_path))
        if image is None:
            raise FileNotFoundError(f"{patient.srm_id}: could not read raw image {src_path}")
        cv2.imwrite(str(dst_path), image)
    return out_dir.parent


def materialize_all_aiims_rgb_channels() -> Dict[str, Dict[str, Path]]:
    all_paths: Dict[str, Dict[str, Path]] = {}
    for patient in MATCHED_PATIENTS:
        try:
            patient_root = _materialize_original(patient)
            rgb_out_dir = SCRATCH_RGB_DIR / patient.srm_id
            paths = materialize_patient_rgb_channels(patient_root / "original", rgb_out_dir)
        except FileNotFoundError as exc:
            logger.warning(f"{patient.srm_id}: skipped, missing raw view image ({exc})")
            continue
        all_paths[patient.srm_id] = paths
        logger.info(f"{patient.srm_id}: materialized {len(paths)} RGB pseudo-view channels")
    return all_paths


def build_all_aiims_fundus_vectors() -> "tuple[Dict[str, np.ndarray], List[str]]":
    """Returns ({srm_id: raw rgb_combined feature vector}, feature_names)."""
    materialized = materialize_all_aiims_rgb_channels()

    rgb_cache = fundus_search.load_cache("rgb")
    r_views, r_bands, r_hist = rgb_cache["views"], rgb_cache["bands"], rgb_cache["histograms"]
    reference_ids = sorted(r_hist.keys())  # full 97-patient cohort, used as reference pool only

    # normal/abnormal reference split: derive from the existing fold-0 train+val labels
    train_ids, val_ids, y_train, y_val = fundus_search.load_fold_split(0, 0)
    all_known = dict(zip(list(train_ids) + list(val_ids), list(y_train) + list(y_val)))
    normal_ref_ids = [pid for pid in reference_ids if all_known.get(pid) == 0]
    abnormal_ref_ids = [pid for pid in reference_ids if all_known.get(pid) == 1]

    aiims_ids = sorted(materialized.keys())

    # The AIIMS patients' own histograms must be computed from the pseudo-view PNGs just
    # materialized above, using the SAME per-patient-histogram builder the main cache uses.
    from src.evaluation.ors_emd import compute_patient_histograms, rgb_view_paths
    import yaml
    bands_config = yaml.safe_load(open(REPO_ROOT / "configs/features/fundus_features.yaml"))["frequency_bands"]

    import pandas as pd
    aiims_df = pd.DataFrame({"patient_id": aiims_ids})
    aiims_view_paths = rgb_view_paths(aiims_df, SCRATCH_RGB_DIR)
    aiims_hist = {pid: compute_patient_histograms(vp, bands_config, r_views) for pid, vp in aiims_view_paths.items()}

    combined_hist = {**r_hist, **aiims_hist}
    all_for_feature_build = reference_ids + aiims_ids

    r_to_healthy = fundus_search.build_to_healthy(combined_hist, r_views, r_bands, reference_ids, normal_ref_ids, all_for_feature_build)
    r_dual_pb = fundus_search.build_dual_ref(
        combined_hist, r_views, r_bands, reference_ids, normal_ref_ids, abnormal_ref_ids, all_for_feature_build, per_band=True
    )
    combined = np.concatenate([r_to_healthy, r_dual_pb], axis=1)

    id_to_row = {pid: i for i, pid in enumerate(all_for_feature_build)}
    vectors = {pid: combined[id_to_row[pid]] for pid in aiims_ids}
    feature_names = [f"to_healthy_{i}" for i in range(r_to_healthy.shape[1])] + [f"dual_pb_{i}" for i in range(r_dual_pb.shape[1])]
    return vectors, feature_names


if __name__ == "__main__":
    vectors, names = build_all_aiims_fundus_vectors()
    print(f"Extracted Fundus vectors for {len(vectors)} AIIMS patients, dim={len(names)}")
    for pid, v in vectors.items():
        print(pid, v.shape, v[:5])
