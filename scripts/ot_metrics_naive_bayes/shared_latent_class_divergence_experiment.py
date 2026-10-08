"""
Shared-latent-space class-divergence OT + Naive Bayes.

Final corrected design, per explicit supervisor clarification (relayed and confirmed
across several rounds):
  1. Fundus features and Echo features are each projected into the SAME shared latent
     space (separately, via per-modality PCA -- no paired patients needed for this,
     since each PCA only needs its own modality's own cohort).
  2. The Normal pool and Abnormal pool are each a MIX of both modalities' patients in
     that shared space -- e.g. the Normal pool is every Normal Fundus patient's latent
     point PLUS every Normal Echo patient's latent point, pooled together as "examples
     of Normal" regardless of which modality they came from. No synthetic pairing, no
     per-patient joint vector -- a patient contributes whichever single latent point(s)
     they actually have data for. This is also why the mechanism naturally handles a
     patient who only has one modality: they simply contribute one point instead of
     two, with no special-casing needed.
  3. OT is run ONCE between the Normal pool and the Abnormal pool -- this is the
     "class divergence" the supervisor described. The six diagnostic metrics
     (marginal_error, modality_mixing_score, sinkhorn_divergence, structure_score,
     silhouette_score, plan_entropy) are computed on this ONE solve as a CONFIDENCE
     CHECK on whether the OT solve itself is trustworthy -- they are NOT the Naive
     Bayes input (this was an earlier misunderstanding, corrected).
  4. The actual Naive Bayes input, per patient: insert that patient's own latent point
     into the Normal pool and re-solve OT against the (unchanged) Abnormal pool; read
     off THIS PATIENT'S OWN transport-cost contribution from the coupling, i.e.
     sum_j P[i, j] * C[i, j] for their row i. Do the same for the Abnormal-pool
     hypothesis. The resulting [cost_if_Normal, cost_if_Abnormal] pair is what Gaussian
     Naive Bayes classifies.
"""
import sys
import warnings
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.naive_bayes import GaussianNB
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

import scripts.fundus_feature_search as fundus_search
from scripts.echo_temporal_signal_experiment.patient_cohorts import load_two_view_cohort
from scripts.multimodal_fusion_experiment.fundus_rgb_combined import build_rgb_combined_raw
from src.evaluation.metrics import compute_fold_metrics
from src.evaluation.report import aggregate_metrics
from src.utils.logger import get_logger

from scripts.ot_metrics_naive_bayes.echo_firstorder_glcm_lookup import load_fixed_echo_firstorder_glcm_vectors
from scripts.ot_metrics_naive_bayes.ot_metrics import _solve_ot, compute_all_metrics

logger = get_logger("ot_metrics_naive_bayes.shared_latent_divergence")

N_REPEATS, N_FOLDS, SEED = 5, 5, 42
LATENT_DIM = 62  # match Echo's native dimensionality instead of compressing both to 6
EPS = 0.05  # plain/simple baseline first, per instruction to report simple before novel
RESULTS_DIR = REPO_ROOT / "outputs/evaluation/ot_metrics_naive_bayes_shared_latent_divergence"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)
PER_FOLD_PATH = RESULTS_DIR / "per_fold_metrics.csv"
SUMMARY_PATH = RESULTS_DIR / "summary_metrics.csv"
CONFIDENCE_LOG_PATH = RESULTS_DIR / "confidence_checks.csv"


def _fit_fundus_pca():
    all_ids, _val, y_all, _y_val = fundus_search.load_fold_split(0, 0)
    all_ids = list(all_ids)
    id_to_label = dict(zip(all_ids, y_all))
    normal_ids = [p for p in all_ids if id_to_label[p] == 0]
    abnormal_ids = [p for p in all_ids if id_to_label[p] == 1]
    X, _val, _ids = build_rgb_combined_raw(all_ids, [], normal_ids, abnormal_ids)
    scaler = StandardScaler().fit(X)
    pca = PCA(n_components=LATENT_DIM, random_state=SEED).fit(scaler.transform(X))
    return scaler, pca


def _fit_echo_pca():
    echo_vectors, _names = load_fixed_echo_firstorder_glcm_vectors()
    ids = sorted(echo_vectors.keys())
    X = np.stack([echo_vectors[i] for i in ids])
    scaler = StandardScaler().fit(X)
    pca = PCA(n_components=LATENT_DIM, random_state=SEED).fit(scaler.transform(X))
    return scaler, pca


def _project(vec: np.ndarray, scaler: StandardScaler, pca: PCA) -> np.ndarray:
    return pca.transform(scaler.transform(vec[None, :]))[0]


def _own_transport_cost(point: np.ndarray, own_pool: np.ndarray, other_pool: np.ndarray, eps: float) -> float:
    """Inserts `point` as the last row of own_pool, solves OT against other_pool, and
    returns that row's own transport-cost contribution sum_j P[i,j]*C[i,j]."""
    pool_plus = np.vstack([own_pool, point[None, :]])
    P, C, _row_err, _col_err, _cost, _converged = _solve_ot(pool_plus, other_pool, eps)
    i = len(pool_plus) - 1
    return float(np.sum(P[i, :] * C[i, :]))


def _build_echo_latent_cohort(echo_scaler, echo_pca):
    echo_vectors, _names = load_fixed_echo_firstorder_glcm_vectors()
    cohort = load_two_view_cohort()
    normal_ids = cohort.loc[cohort["label"] == 0, "patient_id"].tolist()
    abnormal_ids = cohort.loc[cohort["label"] == 1, "patient_id"].tolist()
    normal_latent = np.stack([_project(echo_vectors[i], echo_scaler, echo_pca) for i in normal_ids])
    abnormal_latent = np.stack([_project(echo_vectors[i], echo_scaler, echo_pca) for i in abnormal_ids])
    return normal_latent, abnormal_latent


def run_one_fold(repeat: int, fold: int, fundus_scaler, fundus_pca, echo_normal_latent, echo_abnormal_latent) -> "tuple[List[Dict[str, Any]], Dict[str, Any]]":
    train_ids, val_ids, y_train, y_val = fundus_search.load_fold_split(repeat, fold)
    id_to_label = dict(zip(train_ids, y_train))
    normal_train_ids = [p for p in train_ids if id_to_label[p] == 0]
    abnormal_train_ids = [p for p in train_ids if id_to_label[p] == 1]

    X_train, X_val, _ids = build_rgb_combined_raw(train_ids, val_ids, normal_train_ids, abnormal_train_ids)
    id_to_row = {p: i for i, p in enumerate(train_ids)}

    fundus_normal_latent = np.stack([_project(X_train[id_to_row[p]], fundus_scaler, fundus_pca) for p in normal_train_ids])
    fundus_abnormal_latent = np.stack([_project(X_train[id_to_row[p]], fundus_scaler, fundus_pca) for p in abnormal_train_ids])

    pool_normal = np.vstack([fundus_normal_latent, echo_normal_latent])
    pool_abnormal = np.vstack([fundus_abnormal_latent, echo_abnormal_latent])

    confidence = compute_all_metrics(pool_normal, pool_abnormal, eps=EPS).as_dict()
    confidence.update({"repeat": repeat, "fold": fold, "pool_normal_size": len(pool_normal), "pool_abnormal_size": len(pool_abnormal)})

    def _row_vals(pid, vec):
        v_normal = _own_transport_cost(vec, pool_normal, pool_abnormal, EPS)
        v_abnormal = _own_transport_cost(vec, pool_abnormal, pool_normal, EPS)
        return {"patient_id": pid, "value_if_normal": v_normal, "value_if_abnormal": v_abnormal}

    rows_train = []
    for pid in train_ids:
        vec = _project(X_train[id_to_row[pid]], fundus_scaler, fundus_pca)
        row = _row_vals(pid, vec)
        row["label"] = id_to_label[pid]
        rows_train.append(row)

    val_id_to_row = {p: i for i, p in enumerate(val_ids)}
    rows_val = []
    for i, pid in enumerate(val_ids):
        vec = _project(X_val[i], fundus_scaler, fundus_pca)
        row = _row_vals(pid, vec)
        row["label"] = y_val[i]
        rows_val.append(row)

    train_df, val_df = pd.DataFrame(rows_train), pd.DataFrame(rows_val)
    cols = ["value_if_normal", "value_if_abnormal"]
    clf = GaussianNB()
    clf.fit(train_df[cols].values, train_df["label"].values)
    p = clf.predict_proba(val_df[cols].values)[:, 1]
    y_pred = (p >= 0.5).astype(int)
    metrics, _confusion = compute_fold_metrics(val_df["label"].values, y_pred, p)
    records = [{"repeat": repeat, "fold": fold, "classifier": "own_transport_cost", **metrics}]
    return records, confidence


def main():
    fundus_scaler, fundus_pca = _fit_fundus_pca()
    echo_scaler, echo_pca = _fit_echo_pca()
    echo_normal_latent, echo_abnormal_latent = _build_echo_latent_cohort(echo_scaler, echo_pca)
    logger.info(f"Echo latent cohort: {len(echo_normal_latent)} Normal, {len(echo_abnormal_latent)} Abnormal")

    done = set()
    all_records: List[Dict[str, Any]] = []
    confidence_rows: List[Dict[str, Any]] = []
    if PER_FOLD_PATH.exists():
        existing = pd.read_csv(PER_FOLD_PATH)
        done = set(zip(existing["repeat"], existing["fold"]))
        all_records = existing.to_dict("records")
        if CONFIDENCE_LOG_PATH.exists():
            confidence_rows = pd.read_csv(CONFIDENCE_LOG_PATH).to_dict("records")
        logger.info(f"Resuming: {len(done)} (repeat, fold) combos already completed.")

    for repeat in range(N_REPEATS):
        for fold in range(N_FOLDS):
            if (repeat, fold) in done:
                continue
            logger.info(f"=== repeat={repeat} fold={fold} ===")
            records, confidence = run_one_fold(repeat, fold, fundus_scaler, fundus_pca, echo_normal_latent, echo_abnormal_latent)
            all_records.extend(records)
            confidence_rows.append(confidence)
            pd.DataFrame(all_records).to_csv(PER_FOLD_PATH, index=False)
            pd.DataFrame(confidence_rows).to_csv(CONFIDENCE_LOG_PATH, index=False)

    per_fold_df = pd.DataFrame(all_records)
    summary_df = aggregate_metrics(per_fold_df, confidence_level=0.95)
    summary_df["non_degenerate"] = (summary_df["recall_mean"] >= 0.3) & (summary_df["specificity_mean"] >= 0.3)
    summary_df.to_csv(SUMMARY_PATH, index=False)

    confidence_df = pd.DataFrame(confidence_rows)
    max_entropy = float(np.log(confidence_df["pool_normal_size"].mean() * confidence_df["pool_abnormal_size"].mean()))
    logger.info(f"\nClassification result:\n{summary_df[['classifier', 'n_folds', 'accuracy_mean', 'accuracy_std', 'roc_auc_mean', 'mcc_mean', 'recall_mean', 'specificity_mean', 'non_degenerate']].to_string(index=False)}")
    logger.info(f"\nConfidence check (mean over {len(confidence_df)} folds): plan_entropy={confidence_df['plan_entropy'].mean():.4f} "
                f"({100*confidence_df['plan_entropy'].mean()/max_entropy:.1f}% of max={max_entropy:.4f}), "
                f"structure_score={confidence_df['structure_score'].mean():.4f}")
    logger.info(f"Summary written to {SUMMARY_PATH}; confidence checks written to {CONFIDENCE_LOG_PATH}")


if __name__ == "__main__":
    main()
