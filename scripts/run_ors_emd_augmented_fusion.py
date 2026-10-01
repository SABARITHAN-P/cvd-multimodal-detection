"""
ORS-EMD-Augmented Multimodal Fusion -- Full 25-Fold Evaluation
=================================================================
NEW EXPERIMENT, not part of the frozen Decision 020/021/022 pipeline.

Combines the RGB ORS-EMD representative-distance features (2-D:
[d_to_Normal_rep, d_to_Abnormal_rep]) with the 12-D Fundus Baseline
representation BEFORE the class-conditional Gromov-Wasserstein coupling
(src/fusion/gw/costs.py::compute_fundus_cost_matrix_ors_emd_augmented), then
carries those 2 dimensions through into the final 138-D fused vector
(src/fusion/concat_fusion.py::fuse_patient_features_ors_emd_augmented):

    [Fundus Baseline 12D | RGB ORS-EMD distances 2D
     | Normal Echo estimate 62D | Abnormal Echo estimate 62D] = 138D

Reuses every existing frozen primitive unmodified (GW solver, Ridge mapping,
Echo cost/graphs, classifier evaluation adapter) -- only the Fundus cost
matrix and the final concatenation are new, per the class-conditional
design already implemented and unit-tested in this session.

Global, fold-independent setup (run once):
    1. Materialize RGB pseudo-views for all VALID Fundus patients from their
       already-processed color originals (no raw Excel needed).
    2. Load the fixed T_GENOT roster (Decision 016) and Echo patient
       universe; build R = T_GENOT Normal patients' healthy reference
       (per docs/06_optimal_transport.md Section 7.4: R = T_GENOT Normal).
    3. Compute each T_GENOT patient's 62-D Echo target vector against R
       (fold-independent, per docs Section 7.3).
    4. Compute each T_GENOT patient's 62 per-channel HVGs (for C_Y).

Per outer fold (25 = 5 repeats x 5 folds, reusing the frozen Decision-fixed
splits already materialized at outputs/features/fundus/repeat_R/fold_F/):
    5. Load this fold's Fundus train/val patient_id + label + 12-D Baseline
       feature vectors directly from the frozen fold CSVs.
    6. Compute RGB ORS-EMD representative distances for this fold (train
       patients select the representatives; val patients are scored
       out-of-sample against them).
    7. For each class (Normal, Abnormal): build the augmented C_X, solve
       class-conditional GW against the fixed T_GENOT class subset, get
       barycentric pseudo-targets, fit the class Ridge mapping.
    8. For every train+val Fundus patient: apply both class Ridge mappings
       to the patient's 14-D (Baseline + ORS-EMD) vector, then concatenate
       into the 138-D fused vector.
    9. Run the frozen StandardScaler -> ANOVA(k=69) -> PCA -> SMOTE ->
       Classifier pipeline (DT/RF/SVM/KNN) on the fold's fused vectors.

Checkpoints every stage to outputs/fusion_ors_emd_augmented/ so a partial
run can be resumed without recomputing already-finished folds.
"""
import json
import pickle
import sys
import traceback
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pandas as pd
import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from src.core.exceptions import FeatureExtractionError
from src.evaluation.report import aggregate_metrics
from src.feature_extraction.echo.echo_patient_universe import load_patient_universe as load_echo_universe
from src.feature_extraction.fundus.rgb_channel_materializer import materialize_dataset_rgb_channels
from src.fusion.concat_fusion import fuse_patient_features_ors_emd_augmented
from src.fusion.evaluation_adapter import run_fused_fold_classifier
from src.fusion.gw.class_conditional import run_class_conditional_gw_ors_emd_augmented
from src.fusion.gw.costs import compute_echo_cost_matrix, compute_echo_patient_graphs, compute_ors_emd_representative_distances
from src.fusion.gw.ridge_mapping import fit_class_ridge_mapping

# echo_cv_feature_pipeline's healthy-reference / per-patient-vector builders
# are "private" (underscore) helpers, but this is exactly their documented
# purpose (see module docstring there); reused unmodified, not reimplemented.
from src.feature_extraction.echo.echo_cv_feature_pipeline import (
    _build_view_healthy_representatives,
    _compute_patient_vector,
)

OUT_DIR = REPO_ROOT / "outputs" / "fusion_ors_emd_augmented"
OUT_DIR.mkdir(parents=True, exist_ok=True)

FUNDUS_MANIFEST_PATH = REPO_ROOT / "datasets/processed/fundus/manifest_fundus_processed.csv"
FUNDUS_RGB_DIR = REPO_ROOT / "datasets/processed/fundus_rgb"
FUNDUS_FEATURES_ROOT = REPO_ROOT / "outputs/features/fundus"
ECHO_ROSTER_PATH = REPO_ROOT / "outputs/reports/echo_hmcqu/echo_ot_roster.csv"

FUNDUS_BASELINE_BANDS_CONFIG = yaml.safe_load(open(REPO_ROOT / "configs/features/fundus_features.yaml"))["frequency_bands"]
FRAME_FEATURES_CONFIG = {
    "first_order_stats": {
        "metrics": ["mean", "variance", "std", "skewness", "kurtosis", "energy", "entropy"],
        "histogram": {"bins": 64, "intensity_range": [0.0, 1.0]},
    },
    "glcm_texture": {
        "distances": [1, 2], "angles": [0.0, 1.5707963267948966],
        "properties": ["contrast", "homogeneity", "energy", "correlation", "dissimilarity", "ASM"],
        "levels": 64, "intensity_range": [0.0, 1.0],
    },
}
EVAL_CONFIG = {
    "feature_selection": {
        "anova": {"enabled": True, "config_path": "configs/optimization/anova_fusion_ors_emd_augmented.yaml"},
        "pca": {"enabled": True, "config_path": "configs/optimization/pca.yaml"},
    },
    "smote": {"enabled": True, "k_neighbors": 5, "random_state": 42},
}
CLASSIFIERS: Dict[str, Dict[str, Any]] = {
    "decision_tree": {"max_depth": 3, "min_samples_split": 2, "random_state": 42},
    "random_forest": {"n_estimators": 50, "max_depth": 3, "random_state": 42},
    "svm": {"kernel": "rbf", "C": 1.0, "gamma": "scale", "probability": True, "random_state": 42},
    "knn": {"n_neighbors": 3, "metric": "euclidean"},
}
SEED = 42
N_REPEATS = 5
N_FOLDS = 5


def log(msg: str) -> None:
    print(f"[ors_emd_fusion] {msg}", flush=True)


# ---------------------------------------------------------------------------
# Stage 1: RGB pseudo-view materialization
# ---------------------------------------------------------------------------

def ensure_rgb_materialized() -> pd.DataFrame:
    manifest_df = pd.read_csv(FUNDUS_MANIFEST_PATH)
    valid_df = manifest_df[manifest_df["status"] == "VALID"].copy()
    already_done = FUNDUS_RGB_DIR.exists() and len(list(FUNDUS_RGB_DIR.iterdir())) >= len(valid_df)
    if already_done:
        log(f"RGB pseudo-views already materialized for {len(valid_df)} patients at {FUNDUS_RGB_DIR}; skipping.")
    else:
        log(f"Materializing RGB pseudo-views for {len(valid_df)} VALID Fundus patients -> {FUNDUS_RGB_DIR} ...")
        materialize_dataset_rgb_channels(valid_df, FUNDUS_RGB_DIR)
        log("RGB materialization complete.")
    return valid_df


# ---------------------------------------------------------------------------
# Stage 2/3/4: Echo T_GENOT reference, target vectors, graphs (fold-independent)
# ---------------------------------------------------------------------------

def build_echo_target_artifacts():
    cache_path = OUT_DIR / "echo_target_artifacts.pkl"
    if cache_path.exists():
        log(f"Loading cached Echo T_GENOT artifacts from {cache_path}")
        with open(cache_path, "rb") as f:
            return pickle.load(f)

    roster = pd.read_csv(ECHO_ROSTER_PATH)
    genot = roster[roster["cohort"] == "T_GENOT"]
    genot_normal_ids = genot[genot["label"] == "Normal"]["patient_id"].tolist()
    genot_abnormal_ids = genot[genot["label"] == "Abnormal"]["patient_id"].tolist()
    log(f"T_GENOT: {len(genot_normal_ids)} Normal, {len(genot_abnormal_ids)} Abnormal")

    universe = load_echo_universe()
    genot_ids = genot_normal_ids + genot_abnormal_ids
    genot_rows = universe[universe["patient_id"].isin(genot_ids)]
    if len(genot_rows) != len(genot_ids):
        missing = set(genot_ids) - set(genot_rows["patient_id"])
        raise FeatureExtractionError(f"T_GENOT patients missing from Echo universe: {sorted(missing)}")

    r_rows = genot_rows[genot_rows["patient_id"].isin(genot_normal_ids)]
    log(f"Building R = T_GENOT Normal healthy reference from {len(r_rows)} patients (A4C + A2C) ...")
    a4c_reps, a4c_audit, _ = _build_view_healthy_representatives("A4C", r_rows, FRAME_FEATURES_CONFIG, REPO_ROOT)
    a2c_reps, a2c_audit, _ = _build_view_healthy_representatives("A2C", r_rows, FRAME_FEATURES_CONFIG, REPO_ROOT)

    log(f"Computing 62-D Echo target vectors for all {len(genot_rows)} T_GENOT patients against R ...")
    echo_target_vectors: Dict[str, np.ndarray] = {}
    for i, (_, row) in enumerate(genot_rows.iterrows()):
        vec = _compute_patient_vector(row, a4c_reps, a2c_reps, FRAME_FEATURES_CONFIG, REPO_ROOT)
        echo_target_vectors[row["patient_id"]] = vec.values
        if (i + 1) % 10 == 0:
            log(f"  ... {i + 1}/{len(genot_rows)} target vectors computed")

    log("Computing 62 per-channel HVGs for all T_GENOT patients (for C_Y) ...")
    echo_graphs = compute_echo_patient_graphs(genot_rows, FRAME_FEATURES_CONFIG, repo_root=REPO_ROOT)

    artifacts = {
        "genot_normal_ids": genot_normal_ids,
        "genot_abnormal_ids": genot_abnormal_ids,
        "echo_target_vectors": echo_target_vectors,
        "echo_graphs": echo_graphs,
    }
    with open(cache_path, "wb") as f:
        pickle.dump(artifacts, f)
    log(f"Cached Echo T_GENOT artifacts -> {cache_path}")
    return artifacts


# ---------------------------------------------------------------------------
# Per-fold processing
# ---------------------------------------------------------------------------

def run_one_fold(repeat: int, fold: int, fundus_patients_df: pd.DataFrame, echo_artifacts: dict) -> Dict[str, Any]:
    fold_result_path = OUT_DIR / f"fold_repeat{repeat}_fold{fold}.json"
    if fold_result_path.exists():
        log(f"repeat={repeat} fold={fold}: already computed, loading cached result.")
        with open(fold_result_path) as f:
            return json.load(f)

    fold_dir = FUNDUS_FEATURES_ROOT / f"repeat_{repeat}" / f"fold_{fold}"
    train_df = pd.read_csv(fold_dir / "train_features.csv")
    val_df = pd.read_csv(fold_dir / "val_features.csv")
    baseline_cols = ["OD_low", "OD_mid", "OD_high", "OS_low", "OS_mid", "OS_high",
                      "DG_low", "DG_mid", "DG_high", "SG_low", "SG_mid", "SG_high"]

    train_ids = train_df["patient_id"].tolist()
    val_ids = val_df["patient_id"].tolist()
    normal_train_ids = train_df[train_df["label"] == 0]["patient_id"].tolist()
    abnormal_train_ids = train_df[train_df["label"] == 1]["patient_id"].tolist()

    log(f"repeat={repeat} fold={fold}: {len(train_ids)} train / {len(val_ids)} val "
        f"({len(normal_train_ids)}N/{len(abnormal_train_ids)}A train)")

    # Step 6: RGB ORS-EMD representative distances (train selects, val scored out-of-sample).
    ors_emd_distances = compute_ors_emd_representative_distances(
        fold_train_ids=train_ids,
        patients_df=fundus_patients_df,
        bands_config=FUNDUS_BASELINE_BANDS_CONFIG,
        rgb_channels_dir=FUNDUS_RGB_DIR,
        normal_train_ids=normal_train_ids,
        abnormal_train_ids=abnormal_train_ids,
        additional_ids=val_ids,
    )

    # Step 7: class-conditional GW (augmented C_X) + Ridge, per class.
    ridge_mappings = {}
    gw_diagnostics = {}
    for class_label, class_train_ids, echo_ids in [
        ("Normal", normal_train_ids, echo_artifacts["genot_normal_ids"]),
        ("Abnormal", abnormal_train_ids, echo_artifacts["genot_abnormal_ids"]),
    ]:
        gw_out = run_class_conditional_gw_ors_emd_augmented(
            class_label=class_label,
            fundus_train_ids=class_train_ids,
            fundus_patients_df=fundus_patients_df,
            fundus_bands_config=FUNDUS_BASELINE_BANDS_CONFIG,
            ors_emd_distances=ors_emd_distances,
            echo_target_ids=echo_ids,
            echo_target_vectors=echo_artifacts["echo_target_vectors"],
            echo_graphs_by_patient=echo_artifacts["echo_graphs"],
        )
        X_c = np.array([
            np.concatenate([
                train_df.loc[train_df["patient_id"] == pid, baseline_cols].to_numpy(dtype=np.float64)[0],
                [ors_emd_distances[pid]["d_normal"], ors_emd_distances[pid]["d_abnormal"]],
            ])
            for pid in class_train_ids
        ])
        Y_c = np.stack([gw_out.pseudo_targets[pid] for pid in class_train_ids])
        ridge_mappings[class_label] = fit_class_ridge_mapping(class_label, X_c, Y_c)
        gw_diagnostics[class_label] = {
            "converged": bool(gw_out.gw_result.converged),
            "row_marginal_error": float(gw_out.gw_result.row_marginal_error),
            "col_marginal_error": float(gw_out.gw_result.col_marginal_error),
            "selected_lambda": ridge_mappings[class_label].selected_lambda,
        }

    # Step 8: build the 138-D fused vector for every train+val patient.
    def fused_matrix(df: pd.DataFrame, ids: List[str]) -> np.ndarray:
        rows = []
        for pid in ids:
            fundus_14d = np.concatenate([
                df.loc[df["patient_id"] == pid, baseline_cols].to_numpy(dtype=np.float64)[0],
                [ors_emd_distances[pid]["d_normal"], ors_emd_distances[pid]["d_abnormal"]],
            ])
            fundus_12d, ors_2d = fundus_14d[:12], fundus_14d[12:]
            echo_hat_normal = ridge_mappings["Normal"].predict(fundus_14d.reshape(1, -1))[0]
            echo_hat_abnormal = ridge_mappings["Abnormal"].predict(fundus_14d.reshape(1, -1))[0]
            rows.append(fuse_patient_features_ors_emd_augmented(fundus_12d, ors_2d, echo_hat_normal, echo_hat_abnormal))
        return np.stack(rows)

    X_train_fused = fused_matrix(train_df, train_ids)
    y_train = train_df["label"].to_numpy()
    X_val_fused = fused_matrix(val_df, val_ids)
    y_val = val_df["label"].to_numpy()

    # Step 9: classifier evaluation, all four classifiers.
    metrics_by_classifier = {}
    for clf_name, clf_params in CLASSIFIERS.items():
        metrics, _, _, _ = run_fused_fold_classifier(
            X_train_fused, y_train, X_val_fused, y_val, val_ids, clf_name, clf_params, EVAL_CONFIG, SEED,
        )
        metrics_by_classifier[clf_name] = metrics

    result = {"repeat": repeat, "fold": fold, "gw_diagnostics": gw_diagnostics, "metrics": metrics_by_classifier}
    with open(fold_result_path, "w") as f:
        json.dump(result, f, indent=2, default=float)
    log(f"repeat={repeat} fold={fold}: done. Accuracy (DT/RF/SVM/KNN) = "
        f"{[round(metrics_by_classifier[c]['accuracy'], 3) for c in CLASSIFIERS]}")
    return result


def main():
    log("=== ORS-EMD-augmented fusion: full 25-fold evaluation ===")
    manifest_valid_df = ensure_rgb_materialized()
    fundus_patients_df = manifest_valid_df  # has od_path/os_path/dg_path/sg_path + patient_id
    echo_artifacts = build_echo_target_artifacts()

    all_results = []
    for repeat in range(N_REPEATS):
        for fold in range(N_FOLDS):
            try:
                result = run_one_fold(repeat, fold, fundus_patients_df, echo_artifacts)
                all_results.append(result)
            except Exception:
                log(f"FAILED repeat={repeat} fold={fold}:\n{traceback.format_exc()}")
                raise

    # Aggregate across all 25 folds, per classifier.
    rows = []
    for r in all_results:
        for clf in CLASSIFIERS:
            row = {"classifier": clf, **r["metrics"][clf]}
            rows.append(row)
    per_fold_df = pd.DataFrame(rows)
    per_fold_df.to_csv(OUT_DIR / "per_fold_metrics.csv", index=False)

    summary_df = aggregate_metrics(per_fold_df)
    summary_df.to_csv(OUT_DIR / "summary_metrics.csv", index=False)
    log(f"=== DONE. Summary written to {OUT_DIR / 'summary_metrics.csv'} ===")
    for _, s in summary_df.iterrows():
        log(f"{s['classifier']}: accuracy={s['accuracy_mean']:.3f}+-{s['accuracy_std']:.3f}  "
            f"roc_auc={s['roc_auc_mean']:.3f}+-{s['roc_auc_std']:.3f}")


if __name__ == "__main__":
    main()
