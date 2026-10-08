"""
Real both-modality (joint Fundus+Echo) OT-metrics computation on the AIIMS paired
dataset.

*** Descriptive validation output, NOT a trained/tested classifier. ***
CLAUDE.md's own standing decision for this dataset (16 ICU Abnormal : 1 Normal) is that
it is "reserved exclusively as a held-out test set for validating Optimal Transport
feature estimation", explicitly excluded from model training due to extreme class
imbalance -- that decision applies here too. Of the 17 patients, only 10 have both a
real Fundus vector (all 17 do) AND a real multi-frame Echo cine (10 of 17 -- see
patient_crosswalk.py), giving 1 Normal : 9 Abnormal. A stratified train/test split or a
Naive Bayes fit/evaluate cycle on 10 points (1 of one class) would not produce a
meaningful number, so this script instead reports, per real patient, the six raw OT
diagnostic values computed by inserting that patient into the Normal pool (size 1) and
the Abnormal pool (size 9) in turn -- exactly the computation Gaussian Naive Bayes would
consume as its 2 input numbers, just not fit/scored as a classifier at this sample size.

One necessary, explicitly flagged deviation: for the single Normal patient (SRM001),
leave-one-out removal from the Normal pool would leave it empty (OT needs at least one
point per side), so SRM001's own "if_normal" hypothesis is computed WITHOUT removing
itself from the Normal pool first (a harmless identity match, not integrated into any
trained classifier) -- every Abnormal patient still gets proper leave-one-out treatment
on the Abnormal side.
"""
import sys
from pathlib import Path
from typing import Dict

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO_ROOT))

from src.utils.logger import get_logger

from scripts.ot_metrics_naive_bayes.ot_metrics import compute_all_metrics
from scripts.ot_metrics_naive_bayes.aiims_paired.echo_features import build_all_aiims_echo_vectors
from scripts.ot_metrics_naive_bayes.aiims_paired.fundus_features import build_all_aiims_fundus_vectors
from scripts.ot_metrics_naive_bayes.aiims_paired.patient_crosswalk import MATCHED_PATIENTS

logger = get_logger("ot_metrics_naive_bayes.aiims_joint")

RESULTS_DIR = REPO_ROOT / "outputs/evaluation/ot_metrics_naive_bayes_aiims_joint"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)
RESULTS_PATH = RESULTS_DIR / "per_patient_ot_values.csv"


def build_joint_vectors() -> "tuple[Dict[str, np.ndarray], Dict[str, int]]":
    echo_vectors = build_all_aiims_echo_vectors()
    fundus_vectors, _names = build_all_aiims_fundus_vectors()
    label_by_id = {p.srm_id: p.label for p in MATCHED_PATIENTS}

    joint: Dict[str, np.ndarray] = {}
    for srm_id, echo_vec in echo_vectors.items():
        if srm_id not in fundus_vectors:
            logger.warning(f"{srm_id}: has Echo vector but no Fundus vector; skipping.")
            continue
        joint[srm_id] = np.concatenate([fundus_vectors[srm_id], echo_vec])
    return joint, label_by_id


def main():
    joint_vectors, label_by_id = build_joint_vectors()
    normal_ids = [pid for pid in joint_vectors if label_by_id[pid] == 0]
    abnormal_ids = [pid for pid in joint_vectors if label_by_id[pid] == 1]
    logger.info(f"Real joint AIIMS patients: {len(joint_vectors)} ({len(normal_ids)} Normal, {len(abnormal_ids)} Abnormal)")
    logger.info(f"Normal: {normal_ids}")
    logger.info(f"Abnormal: {abnormal_ids}")

    pool_normal_full = np.stack([joint_vectors[pid] for pid in normal_ids])
    pool_abnormal_full = np.stack([joint_vectors[pid] for pid in abnormal_ids])

    rows = []
    for pid in list(normal_ids) + list(abnormal_ids):
        vec = joint_vectors[pid]
        is_normal = label_by_id[pid] == 0

        if is_normal:
            # leave-one-out would empty the 1-member Normal pool -- flagged deviation, see docstring
            base_normal_for_if_normal = pool_normal_full
        else:
            base_normal_for_if_normal = np.vstack([pool_normal_full, vec[None, :]])

        if is_normal:
            base_abnormal_for_if_abnormal = np.vstack([pool_abnormal_full, vec[None, :]])
        else:
            mask = np.array([other != pid for other in abnormal_ids])
            base_abnormal_for_if_abnormal = pool_abnormal_full[mask]

        base_abnormal_for_if_normal = pool_abnormal_full
        metrics_if_normal = compute_all_metrics(base_normal_for_if_normal, base_abnormal_for_if_normal).as_dict()

        base_normal_for_if_abnormal = pool_normal_full
        metrics_if_abnormal = compute_all_metrics(base_normal_for_if_abnormal, base_abnormal_for_if_abnormal).as_dict()

        row = {"patient_id": pid, "label": label_by_id[pid]}
        for name in metrics_if_normal:
            row[f"{name}_if_normal"] = metrics_if_normal[name]
            row[f"{name}_if_abnormal"] = metrics_if_abnormal[name]
        rows.append(row)

    df = pd.DataFrame(rows)
    df.to_csv(RESULTS_PATH, index=False)
    logger.info(f"\n{df.to_string(index=False)}")
    logger.info(f"Written to {RESULTS_PATH}")


if __name__ == "__main__":
    main()
