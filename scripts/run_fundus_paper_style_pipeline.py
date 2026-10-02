"""
Fundus Pipeline Reproduced from the Base Paper (Muthukumar et al. 2025,
Scientific Reports, "Integrating electrocardiogram and fundus images for
early detection of cardiovascular diseases") -- Fundus-only, ANN classifier.

NEW EXPERIMENT, separate from this project's own frozen 12-D Baseline
pipeline. Reproduces the paper's Fundus-side methodology specifically:

    Raw fundus image -> whole-image 2D FFT -> single EMD value per view
    (no radial band-splitting, no preprocessing) -> feature vector
    -> classifier

Differences from the paper, disclosed:
    - The paper used raw, unpreprocessed images from their own private
      SRM dataset (112 patients) and a single combined ECG+Fundus EMD
      vector fed to a CNN for 4-class (ECG x Fundus) classification. This
      script is Fundus-only (this project has no matching ECG dataset) and
      classifies Normal vs. Abnormal directly from the Fundus side alone.
    - "Raw, unpreprocessed" here uses this project's saved raw color
      originals (datasets/processed/fundus/<patient>/original/<VIEW>.png),
      converted to grayscale before FFT -- the closest available analogue
      to the paper's "raw format" fundus images in this codebase.
    - The paper's EMD step is phrased as comparing "feature distributions
      of normal and abnormal cases"; to make this concrete and leakage-safe,
      this script computes each patient's EMD against a per-fold healthy
      reference (mean of Normal training-fold patients' spectra) -- reusing
      this project's own frozen, unmodified EMD/healthy-reference machinery
      (src/feature_extraction/fundus/), with a single full-range frequency
      band instead of this project's own 3-band Baseline split.
    - Classifier: the user asked for an ANN (not the paper's CNN). This
      script uses a plain feedforward multilayer perceptron
      (sklearn.neural_network.MLPClassifier), instantiated locally here
      rather than added to src/classifiers/classifier_factory.py, which
      other frozen code depends on staying restricted to exactly
      {decision_tree, random_forest, svm, knn}.

Protocol: reuses the exact same patient-level 25-fold (5 repeats x 5 folds,
seed 42) splits already used throughout this project, reconstructed from
the frozen fold CSVs (same patient_id/label assignment, just different
features).
"""
import sys
import warnings
from pathlib import Path
from typing import Dict

import numpy as np
import pandas as pd
import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
from imblearn.over_sampling import SMOTE

from src.core.exceptions import FeatureExtractionError
from src.evaluation.metrics import compute_fold_metrics
from src.evaluation.report import aggregate_metrics
from src.feature_extraction.fundus.fundus_feature_pipeline import run_cv_feature_extraction

warnings.filterwarnings("ignore", category=UserWarning)

MANIFEST_PATH = REPO_ROOT / "datasets/processed/fundus/manifest_fundus_processed.csv"
EXISTING_FOLD_CSV = REPO_ROOT / "outputs/features/fundus/repeat_0/fold_0"
CONFIG_PATH = REPO_ROOT / "configs/features/fundus_features_paper_style.yaml"
OUTPUT_FEATURES_DIR = REPO_ROOT / "outputs/features/fundus_paper_style"
OUTPUT_RESULTS_DIR = REPO_ROOT / "outputs/evaluation/fundus_paper_style_ann"
OUTPUT_RESULTS_DIR.mkdir(parents=True, exist_ok=True)

N_REPEATS = 5
N_FOLDS = 5
SEED = 42


def log(msg: str) -> None:
    print(f"[fundus_paper_style] {msg}", flush=True)


def build_patients_df() -> pd.DataFrame:
    """Reconstructs patient_id/label/view-paths without the raw Excel manifest,
    using the already-frozen fold CSVs (labels) + preprocessing manifest (paths)."""
    train = pd.read_csv(EXISTING_FOLD_CSV / "train_features.csv")[["patient_id", "label"]]
    val = pd.read_csv(EXISTING_FOLD_CSV / "val_features.csv")[["patient_id", "label"]]
    labels = pd.concat([train, val], ignore_index=True)

    manifest = pd.read_csv(MANIFEST_PATH)
    valid = manifest[manifest["status"] == "VALID"][
        ["patient_id", "od_path", "os_path", "dg_path", "sg_path"]
    ]
    # Use raw color originals instead of the frozen single-channel "final" images,
    # matching the paper's "raw, unpreprocessed" fundus images.
    for col, view in [("od_path", "OD"), ("os_path", "OS"), ("dg_path", "DG"), ("sg_path", "SG")]:
        valid[col] = valid["patient_id"].apply(
            lambda pid: str(REPO_ROOT / "datasets/processed/fundus" / pid / "original" / f"{view}.png")
        )

    merged = labels.merge(valid, on="patient_id", how="inner")
    if len(merged) != len(labels):
        missing = set(labels["patient_id"]) - set(merged["patient_id"])
        raise FeatureExtractionError(f"Patients missing raw original images: {sorted(missing)}")
    log(f"Built patient universe: {len(merged)} patients "
        f"({(merged['label'] == 0).sum()} Normal, {(merged['label'] == 1).sum()} Abnormal)")
    return merged


def ensure_features_extracted(patients_df: pd.DataFrame) -> None:
    if OUTPUT_FEATURES_DIR.exists() and len(list(OUTPUT_FEATURES_DIR.glob("repeat_*/fold_*/train_features.csv"))) == N_REPEATS * N_FOLDS:
        log(f"Paper-style features already extracted at {OUTPUT_FEATURES_DIR}; skipping.")
        return
    config = yaml.safe_load(open(CONFIG_PATH))
    log("Extracting paper-style (whole-image FFT + single-band EMD) Fundus features "
        f"for all {N_REPEATS * N_FOLDS} folds ...")
    run_cv_feature_extraction(patients_df, config, OUTPUT_FEATURES_DIR)
    log("Feature extraction complete.")


def run_one_fold(repeat: int, fold: int) -> Dict[str, float]:
    fold_dir = OUTPUT_FEATURES_DIR / f"repeat_{repeat}" / f"fold_{fold}"
    train_df = pd.read_csv(fold_dir / "train_features.csv")
    val_df = pd.read_csv(fold_dir / "val_features.csv")

    feature_cols = [c for c in train_df.columns if c not in ("patient_id", "label")]
    X_train, y_train = train_df[feature_cols].to_numpy(dtype=np.float64), train_df["label"].to_numpy()
    X_val, y_val = val_df[feature_cols].to_numpy(dtype=np.float64), val_df["label"].to_numpy()

    scaler = StandardScaler()
    X_train_t = scaler.fit_transform(X_train)
    X_val_t = scaler.transform(X_val)

    minority_count = int(min(np.bincount(y_train)))
    k_neighbors = min(5, minority_count - 1)
    if k_neighbors < 1:
        raise FeatureExtractionError(f"repeat={repeat} fold={fold}: minority class too small for SMOTE")
    smote = SMOTE(k_neighbors=k_neighbors, random_state=SEED)
    X_train_res, y_train_res = smote.fit_resample(X_train_t, y_train)

    ann = MLPClassifier(
        hidden_layer_sizes=(16, 8),
        activation="relu",
        solver="adam",
        learning_rate_init=0.001,
        max_iter=2000,
        random_state=SEED,
    )
    ann.fit(X_train_res, y_train_res)

    y_pred = ann.predict(X_val_t)
    y_score = ann.predict_proba(X_val_t)[:, 1]

    metrics, _ = compute_fold_metrics(y_val, y_pred, y_score)
    log(f"repeat={repeat} fold={fold}: accuracy={metrics['accuracy']:.3f} "
        f"roc_auc={metrics['roc_auc']:.3f}")
    return metrics


def main():
    log("=== Fundus pipeline reproduced from base paper (FFT + whole-spectrum EMD + ANN) ===")
    patients_df = build_patients_df()
    ensure_features_extracted(patients_df)

    rows = []
    for repeat in range(N_REPEATS):
        for fold in range(N_FOLDS):
            metrics = run_one_fold(repeat, fold)
            rows.append({"classifier": "ann", **metrics})

    per_fold_df = pd.DataFrame(rows)
    per_fold_df.to_csv(OUTPUT_RESULTS_DIR / "per_fold_metrics.csv", index=False)

    summary_df = aggregate_metrics(per_fold_df)
    summary_df.to_csv(OUTPUT_RESULTS_DIR / "summary_metrics.csv", index=False)

    log(f"=== DONE. Summary written to {OUTPUT_RESULTS_DIR / 'summary_metrics.csv'} ===")
    for _, s in summary_df.iterrows():
        log(f"ANN: accuracy={s['accuracy_mean']:.3f}+-{s['accuracy_std']:.3f}  "
            f"roc_auc={s['roc_auc_mean']:.3f}+-{s['roc_auc_std']:.3f}  "
            f"balanced_accuracy={s['balanced_accuracy_mean']:.3f}+-{s['balanced_accuracy_std']:.3f}")


if __name__ == "__main__":
    main()
