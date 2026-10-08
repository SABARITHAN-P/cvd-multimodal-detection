"""
Real both-modality AIIMS joint OT computation, with AUGMENTED reference pools.

The plain real-only version (run_joint_experiment.py) found the pools too small/
imbalanced to mean anything (1 Normal : 9 Abnormal -- metrics degenerated into pure
pool-size artifacts, e.g. plan_entropy ~= ln(pool_size)). This version keeps the 9 real
same-patient Abnormal pairs and the 1 real same-patient Normal pair, but ADDS synthetic
same-label (NOT same-patient) pairs on BOTH sides to give the pools a workable size:

    Normal pool   = 1 real AIIMS Normal pair + up to 82 synthetic pairs
                     (every Normal Fundus patient from the main 97-cohort, each
                     paired with one randomly chosen Normal Echo patient from the
                     104-patient HIM roster's 40 Normal members)
    Abnormal pool = 9 real AIIMS Abnormal pairs + up to 20 synthetic pairs
                     (every Abnormal Fundus patient from the main 97-cohort, each
                     paired with one randomly chosen Abnormal Echo patient from the
                     104-patient HIM roster's 64 Abnormal members)

This is the same "arbitrary same-label pairing" device as joint_proxy_experiment.py,
applied to BOTH classes this time (per explicit instruction), used only to give the OT
pool-vs-pool comparison enough points per side to not collapse into a pool-size
artifact -- the 10 real same-patient AIIMS pairs remain the ones actually being
evaluated; the synthetic pairs are background population only, never evaluated
themselves.
"""
import sys
from pathlib import Path
from typing import Dict

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO_ROOT))

from src.utils.logger import get_logger

import scripts.fundus_feature_search as fundus_search
from scripts.multimodal_fusion_experiment.fundus_rgb_combined import build_rgb_combined_raw
from scripts.ot_binomial_him_echo.echo_him_lookup import load_fixed_echo_him_vectors
from scripts.ot_metrics_naive_bayes.ot_metrics import compute_all_metrics
from scripts.ot_metrics_naive_bayes.aiims_paired.echo_features import build_all_aiims_echo_vectors
from scripts.ot_metrics_naive_bayes.aiims_paired.fundus_features import build_all_aiims_fundus_vectors
from scripts.ot_metrics_naive_bayes.aiims_paired.patient_crosswalk import MATCHED_PATIENTS

logger = get_logger("ot_metrics_naive_bayes.aiims_joint_augmented")

RESULTS_DIR = REPO_ROOT / "outputs/evaluation/ot_metrics_naive_bayes_aiims_joint_augmented"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)
RESULTS_PATH = RESULTS_DIR / "per_patient_ot_values.csv"
SEED = 42


def _build_synthetic_pool(label: int, rng: np.random.RandomState) -> np.ndarray:
    """Synthetic same-label joint vectors: every main-cohort Fundus patient of this
    label, paired with a random same-label Echo roster patient (different person)."""
    all_fundus_ids, _val_ids, y_all, _y_val = fundus_search.load_fold_split(0, 0)
    all_fundus_ids = list(all_fundus_ids)
    id_to_label = dict(zip(all_fundus_ids, y_all))
    normal_fundus_ids = [pid for pid in all_fundus_ids if id_to_label[pid] == 0]
    abnormal_fundus_ids = [pid for pid in all_fundus_ids if id_to_label[pid] == 1]
    fundus_label_ids = normal_fundus_ids if label == 0 else abnormal_fundus_ids

    X_fundus, _X_val, _all_ids = build_rgb_combined_raw(all_fundus_ids, [], normal_fundus_ids, abnormal_fundus_ids)
    id_to_row = {pid: i for i, pid in enumerate(all_fundus_ids)}

    echo_vectors, _names = load_fixed_echo_him_vectors()
    echo_roster = pd.read_csv(REPO_ROOT / "outputs/reports/echo_hmcqu/echo_ot_roster.csv")
    echo_roster = echo_roster[echo_roster["role"].isin(["R", "T_GENOT_target"])]
    echo_label_ids = echo_roster.loc[echo_roster["role"] == ("R" if label == 0 else "T_GENOT_target"), "patient_id"].tolist()

    rows = []
    for fid in fundus_label_ids:
        echo_pick = echo_label_ids[rng.randint(len(echo_label_ids))]
        rows.append(np.concatenate([X_fundus[id_to_row[fid]], echo_vectors[echo_pick]]))
    return np.stack(rows)


def build_augmented_pools():
    rng = np.random.RandomState(SEED)
    synthetic_normal = _build_synthetic_pool(0, rng)
    synthetic_abnormal = _build_synthetic_pool(1, rng)
    logger.info(f"Synthetic background pool sizes: Normal={len(synthetic_normal)}, Abnormal={len(synthetic_abnormal)}")
    return synthetic_normal, synthetic_abnormal


def build_real_joint_vectors() -> "tuple[Dict[str, np.ndarray], Dict[str, int]]":
    echo_vectors = build_all_aiims_echo_vectors()
    fundus_vectors, _names = build_all_aiims_fundus_vectors()
    label_by_id = {p.srm_id: p.label for p in MATCHED_PATIENTS}
    joint: Dict[str, np.ndarray] = {}
    for srm_id, echo_vec in echo_vectors.items():
        if srm_id not in fundus_vectors:
            continue
        joint[srm_id] = np.concatenate([fundus_vectors[srm_id], echo_vec])
    return joint, label_by_id


def main():
    real_joint, label_by_id = build_real_joint_vectors()
    real_normal_ids = [pid for pid in real_joint if label_by_id[pid] == 0]
    real_abnormal_ids = [pid for pid in real_joint if label_by_id[pid] == 1]
    logger.info(f"Real AIIMS joint patients: {len(real_normal_ids)} Normal, {len(real_abnormal_ids)} Abnormal")

    synthetic_normal, synthetic_abnormal = build_augmented_pools()

    real_normal_matrix = np.stack([real_joint[pid] for pid in real_normal_ids])
    real_abnormal_matrix = np.stack([real_joint[pid] for pid in real_abnormal_ids])
    pool_normal_full = np.vstack([synthetic_normal, real_normal_matrix])
    pool_abnormal_full = np.vstack([synthetic_abnormal, real_abnormal_matrix])
    logger.info(f"Augmented pool sizes: Normal={len(pool_normal_full)} ({len(synthetic_normal)} synthetic + {len(real_normal_ids)} real), "
                f"Abnormal={len(pool_abnormal_full)} ({len(synthetic_abnormal)} synthetic + {len(real_abnormal_ids)} real)")

    rows = []
    for pid in list(real_normal_ids) + list(real_abnormal_ids):
        vec = real_joint[pid]
        is_normal = label_by_id[pid] == 0

        if is_normal:
            mask = ~np.all(np.isclose(pool_normal_full, vec[None, :]), axis=1)
            base_normal_without_self = pool_normal_full[mask]
            base_normal_for_if_normal = np.vstack([base_normal_without_self, vec[None, :]])
            base_abnormal_for_if_normal = pool_abnormal_full
        else:
            base_normal_for_if_normal = np.vstack([pool_normal_full, vec[None, :]])
            base_abnormal_for_if_normal = pool_abnormal_full[~np.all(np.isclose(pool_abnormal_full, vec[None, :]), axis=1)]

        metrics_if_normal = compute_all_metrics(base_normal_for_if_normal, base_abnormal_for_if_normal).as_dict()

        if is_normal:
            base_normal_for_if_abnormal = pool_normal_full[~np.all(np.isclose(pool_normal_full, vec[None, :]), axis=1)]
            base_abnormal_for_if_abnormal = np.vstack([pool_abnormal_full, vec[None, :]])
        else:
            base_normal_for_if_abnormal = pool_normal_full
            mask = ~np.all(np.isclose(pool_abnormal_full, vec[None, :]), axis=1)
            base_abnormal_without_self = pool_abnormal_full[mask]
            base_abnormal_for_if_abnormal = np.vstack([base_abnormal_without_self, vec[None, :]])

        metrics_if_abnormal = compute_all_metrics(base_normal_for_if_abnormal, base_abnormal_for_if_abnormal).as_dict()

        row = {"patient_id": pid, "label": label_by_id[pid]}
        for name in metrics_if_normal:
            row[f"{name}_if_normal"] = metrics_if_normal[name]
            row[f"{name}_if_abnormal"] = metrics_if_abnormal[name]
        rows.append(row)

    df = pd.DataFrame(rows)
    df.to_csv(RESULTS_PATH, index=False)
    logger.info("\n" + df.to_string(index=False))
    logger.info(f"Written to {RESULTS_PATH}")


if __name__ == "__main__":
    main()
