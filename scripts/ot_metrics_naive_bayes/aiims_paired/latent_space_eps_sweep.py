"""
Epsilon sweep with Fundus and Echo projected into a SHARED latent space (equal
dimensionality) via per-modality PCA, before OT -- instead of the raw-dimension
sqrt-scaling balance used in scaled_eps_sweep.py.

Why PCA, not CCA: a shared latent space could instead be learned with Canonical
Correlation Analysis (CCA), which explicitly maximizes cross-modal correlation -- but
CCA needs real same-patient paired samples to learn that correlation from, and this
project has exactly ONE real paired Normal/Abnormal-balanced... in fact only 1 Normal
paired sample at all. Fitting CCA here would mean learning it from the synthetic
(different-person, same-label-only) pairs, which is not a trustworthy substitute for
real cross-modal correlation. PCA, by contrast, is unsupervised per modality -- it
needs no pairing at all, just each modality's own (large, real) reference cohort: the
97-patient Fundus cohort and the 104-patient Echo HIM roster, both already available.

Each modality's PCA is fit on its OWN unpaired reference cohort (never on the AIIMS
patients, which stay held out), reduced to LATENT_DIM components each, z-scored before
PCA (already different scales), then both modalities' latent vectors are concatenated
-- now naturally equal-dimensionality, no post-hoc sqrt(dim) correction needed.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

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

logger = get_logger("ot_metrics_naive_bayes.latent_eps_sweep")

LATENT_DIM = 6  # matches Echo's native dimensionality; Fundus is reduced down to meet it
SEED = 42
EPS_VALUES = [2.0, 1.0, 0.5, 0.2, 0.1, 0.05, 0.02, 0.01, 0.005, 0.002]


def fit_fundus_pca():
    all_fundus_ids, _val, y_all, _y_val = fundus_search.load_fold_split(0, 0)
    all_fundus_ids = list(all_fundus_ids)
    id_to_label = dict(zip(all_fundus_ids, y_all))
    normal_ids = [p for p in all_fundus_ids if id_to_label[p] == 0]
    abnormal_ids = [p for p in all_fundus_ids if id_to_label[p] == 1]
    X_fundus, _val, _ids = build_rgb_combined_raw(all_fundus_ids, [], normal_ids, abnormal_ids)

    scaler = StandardScaler().fit(X_fundus)
    pca = PCA(n_components=LATENT_DIM, random_state=SEED).fit(scaler.transform(X_fundus))
    logger.info(f"Fundus PCA explained variance ratio (first {LATENT_DIM}): {pca.explained_variance_ratio_}")
    return scaler, pca


def fit_echo_pca():
    echo_vectors, _names = load_fixed_echo_him_vectors()
    ids = sorted(echo_vectors.keys())
    X_echo = np.stack([echo_vectors[i] for i in ids])
    scaler = StandardScaler().fit(X_echo)
    # Echo is already 6-D; "PCA" here is really just a decorrelating rotation + scale fix
    pca = PCA(n_components=min(LATENT_DIM, X_echo.shape[1]), random_state=SEED).fit(scaler.transform(X_echo))
    logger.info(f"Echo PCA explained variance ratio (first {LATENT_DIM}): {pca.explained_variance_ratio_}")
    return scaler, pca


def project(vec: np.ndarray, scaler: StandardScaler, pca: PCA) -> np.ndarray:
    return pca.transform(scaler.transform(vec[None, :]))[0]


def main():
    fundus_scaler, fundus_pca = fit_fundus_pca()
    echo_scaler, echo_pca = fit_echo_pca()

    # --- real AIIMS patients, projected into the shared latent space ---
    echo_vectors = build_all_aiims_echo_vectors()
    fundus_vectors, _names = build_all_aiims_fundus_vectors()
    label_by_id = {p.srm_id: p.label for p in MATCHED_PATIENTS}

    real_latent = {}
    for srm_id, echo_vec in echo_vectors.items():
        if srm_id not in fundus_vectors:
            continue
        f_latent = project(fundus_vectors[srm_id], fundus_scaler, fundus_pca)
        e_latent = project(echo_vec, echo_scaler, echo_pca)
        real_latent[srm_id] = np.concatenate([f_latent, e_latent])

    real_normal_ids = [p for p in real_latent if label_by_id[p] == 0]
    real_abnormal_ids = [p for p in real_latent if label_by_id[p] == 1]
    logger.info(f"Real AIIMS patients in latent space: {len(real_normal_ids)} Normal, {len(real_abnormal_ids)} Abnormal")

    # --- synthetic same-label background pool, same latent projection ---
    def synthetic_pool(label: int, rng: np.random.RandomState) -> np.ndarray:
        all_fundus_ids, _val, y_all, _y_val = fundus_search.load_fold_split(0, 0)
        all_fundus_ids = list(all_fundus_ids)
        id_to_label = dict(zip(all_fundus_ids, y_all))
        normal_ids = [p for p in all_fundus_ids if id_to_label[p] == 0]
        abnormal_ids = [p for p in all_fundus_ids if id_to_label[p] == 1]
        fundus_label_ids = normal_ids if label == 0 else abnormal_ids
        X_fundus, _val, _ids = build_rgb_combined_raw(all_fundus_ids, [], normal_ids, abnormal_ids)
        id_to_row = {p: i for i, p in enumerate(all_fundus_ids)}

        echo_vectors_full, _n = load_fixed_echo_him_vectors()
        roster = pd.read_csv(REPO_ROOT / "outputs/reports/echo_hmcqu/echo_ot_roster.csv")
        roster = roster[roster["role"].isin(["R", "T_GENOT_target"])]
        echo_label_ids = roster.loc[roster["role"] == ("R" if label == 0 else "T_GENOT_target"), "patient_id"].tolist()

        rows = []
        for fid in fundus_label_ids:
            echo_pick = echo_label_ids[rng.randint(len(echo_label_ids))]
            f_latent = project(X_fundus[id_to_row[fid]], fundus_scaler, fundus_pca)
            e_latent = project(echo_vectors_full[echo_pick], echo_scaler, echo_pca)
            rows.append(np.concatenate([f_latent, e_latent]))
        return np.stack(rows)

    rng = np.random.RandomState(SEED)
    synthetic_normal = synthetic_pool(0, rng)
    synthetic_abnormal = synthetic_pool(1, rng)
    logger.info(f"Synthetic pool sizes: Normal={len(synthetic_normal)}, Abnormal={len(synthetic_abnormal)}")

    real_normal_matrix = np.stack([real_latent[p] for p in real_normal_ids])
    real_abnormal_matrix = np.stack([real_latent[p] for p in real_abnormal_ids])
    pool_normal_full = np.vstack([synthetic_normal, real_normal_matrix])
    pool_abnormal_full = np.vstack([synthetic_abnormal, real_abnormal_matrix])
    max_possible_entropy = float(np.log(len(pool_normal_full) * len(pool_abnormal_full)))
    logger.info(f"Pool sizes: Normal={len(pool_normal_full)}, Abnormal={len(pool_abnormal_full)}; max entropy={max_possible_entropy:.4f}")

    normal_vec = real_normal_matrix[0]
    real_abnormal_rows = {p: real_abnormal_matrix[i] for i, p in enumerate(real_abnormal_ids)}

    rows = []
    for eps in EPS_VALUES:
        baseline = compute_all_metrics(pool_normal_full, pool_abnormal_full, eps=eps)

        mask = ~np.all(np.isclose(pool_normal_full, normal_vec[None, :]), axis=1)
        normal_moved = compute_all_metrics(pool_normal_full[mask], np.vstack([pool_abnormal_full, normal_vec[None, :]]), eps=eps)

        deltas = []
        for pid in real_abnormal_ids:
            vec = real_abnormal_rows[pid]
            mask_a = ~np.all(np.isclose(pool_abnormal_full, vec[None, :]), axis=1)
            moved = compute_all_metrics(np.vstack([pool_normal_full, vec[None, :]]), pool_abnormal_full[mask_a], eps=eps)
            deltas.append(moved.plan_entropy - baseline.plan_entropy)

        rows.append({
            "eps": eps,
            "baseline_plan_entropy": baseline.plan_entropy,
            "pct_of_max_entropy": 100.0 * baseline.plan_entropy / max_possible_entropy,
            "normal_moved_to_abnormal_delta_entropy": normal_moved.plan_entropy - baseline.plan_entropy,
            "mean_abnormal_moved_to_normal_delta_entropy": float(np.mean(deltas)),
            "baseline_structure_score": baseline.structure_score,
        })
        logger.info(f"eps={eps}: {rows[-1]}")

    df = pd.DataFrame(rows)
    out_path = REPO_ROOT / "outputs/evaluation/ot_metrics_naive_bayes_aiims_joint_augmented/latent_eps_sweep.csv"
    df.to_csv(out_path, index=False)
    logger.info("\n" + df.to_string(index=False))
    logger.info(f"Written to {out_path}")


if __name__ == "__main__":
    main()
