"""
Log-Polar FFT + Marginal-EMD Fundus Feature/Classifier Search (NEW experiment)
=====================================================================
Consumes the log-polar-warped, marginal-histogram FFT+EMD cache built by
fundus_logpolar_preprocessing.py (see that script's docstring for the full,
deliberately-different preprocessing/FFT/EMD description). This is a
separate experimental study on branch experiment/fundus-logpolar-fft-emd,
not a modification of the frozen Fundus methodology or any other search in
this project.

The cache's structure -- histograms[patient_id][view]["rotational"/
"multiscale"] = (bin_centers, bin_weights) -- is identical in shape to
fundus_feature_search.py's own histogram cache (histograms[pid][view][band]),
so the existing, already-validated feature-family builders (band_emd,
build_to_healthy, build_dual_ref), classifier registry, ANOVA grid, and
single-fold fit/eval routine are reused unmodified. Two genuinely NEW
classifiers are added on top, per explicit user request for "different
classifiers (both ML and deep learning)":
  - ExtraTreesClassifier (classical, not yet tried in any prior search)
  - A RandomOverSampler-balanced MLP (oversampling by duplication, not
    SMOTE's synthetic interpolation -- a structurally different balancing
    strategy from every other classifier in the grid)
Real PyTorch classifiers (torch_mlp, torch_cnn1d) are included automatically
via classifier_registry() now that PyTorch runs inside WSL2 (TORCH_AVAILABLE
is resolved at import time in fundus_feature_search.py).

Feature families (all leakage-safe, training-fold-only references):
  - to_healthy, dual_avg, dual_per_band, combined (to_healthy + dual_per_band)
  -- exact same definitions as fundus_feature_search.py, applied here to the
  log-polar rotational/multiscale marginal bands instead of Cartesian radial
  bands.

Patient-level 25-fold Repeated Stratified K-Fold (5x5, seed 42), same
protocol as every other experiment in this project. Resumable: every
(feature_family, anova_k, pca, classifier) combo's full metric set is
appended to a results CSV as soon as it completes.
"""
import pickle
import sys
import warnings
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))
warnings.filterwarnings("ignore")

from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.neural_network import MLPClassifier
from imblearn.over_sampling import RandomOverSampler

from src.evaluation.report import aggregate_metrics
from scripts.fundus_feature_search import (
    band_emd, build_to_healthy, build_dual_ref,
    classifier_registry, anova_k_grid, run_combo_fold, SELF_BALANCING_CLASSIFIERS,
)

CACHE_PATH = REPO_ROOT / "outputs/fundus_logpolar_cache/logpolar_histograms.pkl"
FOLD_LABELS_DIR = REPO_ROOT / "outputs/features/fundus"
RESULTS_DIR = REPO_ROOT / "outputs/evaluation/fundus_logpolar_search"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)
RESULTS_PATH = RESULTS_DIR / "grid_results.csv"
PER_FOLD_PATH = RESULTS_DIR / "grid_per_fold_metrics.csv"

N_REPEATS, N_FOLDS, SEED = 5, 5, 42


def log(msg: str) -> None:
    print(f"[fundus_logpolar_search] {msg}", flush=True)


# ---------------------------------------------------------------------------
# New classifier: RandomOverSampler (duplication-based) + MLP, self-balancing
# ---------------------------------------------------------------------------

class RandomOverSampledMLP(BaseEstimator, ClassifierMixin):
    """Oversamples the training fold by duplication (RandomOverSampler) before
    fitting an MLP -- a different balancing mechanism from SMOTE's synthetic
    interpolation used by every other non-self-balancing classifier in the
    grid. Self-contained .fit so it can be registered as "self-balancing"
    (run_combo_fold must not also apply SMOTE on top of it)."""

    def __init__(self, hidden=(32, 16), alpha=0.01, seed=42):
        self.hidden = hidden
        self.alpha = alpha
        self.seed = seed

    def fit(self, X, y):
        ros = RandomOverSampler(random_state=self.seed)
        X_res, y_res = ros.fit_resample(X, y)
        self.model_ = MLPClassifier(
            hidden_layer_sizes=self.hidden, activation="relu", solver="adam",
            alpha=self.alpha, learning_rate_init=0.001, max_iter=2000,
            early_stopping=True, validation_fraction=0.15, random_state=self.seed,
        )
        self.model_.fit(X_res, y_res)
        return self

    def predict(self, X):
        return self.model_.predict(X)

    def predict_proba(self, X):
        return self.model_.predict_proba(X)


def load_cache() -> Dict:
    with open(CACHE_PATH, "rb") as f:
        return pickle.load(f)


def load_fold_split(repeat: int, fold: int) -> Tuple[List[str], List[str], np.ndarray, np.ndarray]:
    fold_dir = FOLD_LABELS_DIR / f"repeat_{repeat}" / f"fold_{fold}"
    train = pd.read_csv(fold_dir / "train_features.csv")[["patient_id", "label"]]
    val = pd.read_csv(fold_dir / "val_features.csv")[["patient_id", "label"]]
    return train["patient_id"].tolist(), val["patient_id"].tolist(), train["label"].to_numpy(), val["label"].to_numpy()


def build_feature_sets(histograms, views, bands, train_ids, val_ids,
                        normal_train_ids, abnormal_train_ids) -> Dict[str, Tuple[np.ndarray, np.ndarray]]:
    all_ids = train_ids + val_ids
    to_healthy = build_to_healthy(histograms, views, bands, train_ids, normal_train_ids, all_ids)
    dual_avg = build_dual_ref(histograms, views, bands, train_ids, normal_train_ids, abnormal_train_ids, all_ids, per_band=False)
    dual_pb = build_dual_ref(histograms, views, bands, train_ids, normal_train_ids, abnormal_train_ids, all_ids, per_band=True)
    combined = np.concatenate([to_healthy, dual_pb], axis=1)

    n_train = len(train_ids)
    split = lambda X: (X[:n_train], X[n_train:])
    return {
        "to_healthy": split(to_healthy),
        "dual_avg": split(dual_avg),
        "dual_per_band": split(dual_pb),
        "combined": split(combined),
    }


def extended_classifier_registry(seed: int) -> Dict[str, object]:
    reg = classifier_registry(seed)
    reg["extra_trees"] = ExtraTreesClassifier(n_estimators=200, max_depth=5, random_state=seed)
    reg["mlp_randomoversample"] = RandomOverSampledMLP(hidden=(32, 16), alpha=0.01, seed=seed)
    return reg


EXTENDED_SELF_BALANCING = SELF_BALANCING_CLASSIFIERS | {"mlp_randomoversample"}


def main():
    log("=== Log-polar FFT+EMD Fundus feature/classifier search ===")
    cache = load_cache()
    views, bands, histograms = cache["views"], cache["bands"], cache["histograms"]
    log(f"Cache: {len(histograms)} patients, views={views}, bands={bands}")

    fold_splits = {(r, f): load_fold_split(r, f) for r in range(N_REPEATS) for f in range(N_FOLDS)}

    fold_feature_cache: Dict[Tuple[int, int], Dict] = {}
    for (repeat, fold), (train_ids, val_ids, y_train, y_val) in fold_splits.items():
        normal_train_ids = [pid for pid, y in zip(train_ids, y_train) if y == 0]
        abnormal_train_ids = [pid for pid, y in zip(train_ids, y_train) if y == 1]
        sets = build_feature_sets(histograms, views, bands, train_ids, val_ids, normal_train_ids, abnormal_train_ids)
        fold_feature_cache[(repeat, fold)] = {"sets": sets, "y_train": y_train, "y_val": y_val}
    log(f"Feature sets built for all {N_REPEATS * N_FOLDS} folds.")

    classifiers = extended_classifier_registry(SEED)
    log(f"Classifiers: {list(classifiers.keys())}")

    done_combos = set()
    if RESULTS_PATH.exists():
        existing = pd.read_csv(RESULTS_PATH)
        done_combos = set(zip(existing["feature_family"], existing["anova_k"].astype(str), existing["pca"], existing["classifier"]))
        log(f"Resuming: {len(done_combos)} combos already completed.")

    for feature_family in ("to_healthy", "dual_avg", "dual_per_band", "combined"):
        d = fold_feature_cache[(0, 0)]["sets"][feature_family][0].shape[1]
        for anova_k in anova_k_grid(d):
            for use_pca in (False, True):
                for clf_name in classifiers:
                    combo_key = (feature_family, str(anova_k), use_pca, clf_name)
                    if combo_key in done_combos:
                        continue
                    rows = []
                    failed = False
                    for repeat in range(N_REPEATS):
                        for fold in range(N_FOLDS):
                            cached = fold_feature_cache[(repeat, fold)]
                            X_train, X_val = cached["sets"][feature_family]
                            y_train, y_val = cached["y_train"], cached["y_val"]
                            clf = extended_classifier_registry(SEED)[clf_name]
                            try:
                                metrics = run_combo_fold(
                                    X_train, y_train, X_val, y_val, anova_k, use_pca, clf, SEED,
                                    clf_name=clf_name if clf_name in EXTENDED_SELF_BALANCING else None,
                                )
                            except Exception as e:
                                log(f"SKIP {combo_key} (repeat={repeat} fold={fold}): {type(e).__name__}: {e}")
                                failed = True
                                break
                            rows.append({
                                "feature_family": feature_family, "anova_k": anova_k, "pca": use_pca,
                                "classifier": clf_name, "repeat": repeat, "fold": fold, **metrics,
                            })
                        if failed:
                            break
                    if failed:
                        continue

                    combo_df = pd.DataFrame(rows)
                    meta_cols = ("feature_family", "anova_k", "pca", "repeat", "fold", "classifier")
                    agg_input = combo_df[["classifier"] + [c for c in combo_df.columns if c not in meta_cols]]
                    summary = aggregate_metrics(agg_input)
                    summary.insert(0, "feature_family", feature_family)
                    summary.insert(1, "anova_k", anova_k)
                    summary.insert(2, "pca", use_pca)

                    write_header = not RESULTS_PATH.exists()
                    summary.to_csv(RESULTS_PATH, mode="a", header=write_header, index=False)
                    combo_df.to_csv(PER_FOLD_PATH, mode="a", header=not PER_FOLD_PATH.exists(), index=False)

                    acc = summary["accuracy_mean"].iloc[0]
                    log(f"{feature_family} | k={anova_k} | pca={use_pca} | {clf_name} -> accuracy={acc:.3f}")

    log("=== Search complete. Identifying best SANE (non-degenerate) configuration ===")
    full = pd.read_csv(RESULTS_PATH)
    sane = full[(full["recall_mean"] >= 0.3) & (full["specificity_mean"] >= 0.3)]
    if len(sane) == 0:
        log("No non-degenerate configuration found.")
        return
    best = sane.sort_values("accuracy_mean", ascending=False).iloc[0]
    log(f"BEST (sane): feature_family={best['feature_family']} anova_k={best['anova_k']} "
        f"pca={best['pca']} classifier={best['classifier']} "
        f"accuracy={best['accuracy_mean']:.4f}+-{best['accuracy_std']:.4f} roc_auc={best['roc_auc_mean']:.4f} "
        f"balanced_accuracy={best['balanced_accuracy_mean']:.4f} mcc={best['mcc_mean']:.4f}")
    log(f"Achieved >=80% accuracy (sane): {best['accuracy_mean'] >= 0.80}")


if __name__ == "__main__":
    main()
