"""
Systematic Fundus-Only Feature/Classifier Search (NEW experiment)
=====================================================================
Goal: find a leakage-free, classical (no deep learning), FFT+EMD-based
Fundus pipeline that maximizes mean accuracy on the existing 97-patient
Fundus cohort, under the exact same patient-level 25-fold (5 repeats x 5
folds, seed 42) Repeated Stratified K-Fold protocol already used
throughout this project.

Reuses, unmodified:
  - src.evaluation.ors_emd: pairwise_emd, select_representative,
    get_pairwise_emd, build_global_pairwise_emd_cache (leakage-guarded)
  - src.feature_extraction.fundus.emd.compute_emd_to_pool (exact frozen
    "EMD to healthy-pool, mean-aggregated" definition)
  - src.evaluation.metrics.compute_fold_metrics / report.aggregate_metrics

Feature families (all computed fold-scoped, training-fold-only references
-- no validation/test patient ever enters a reference pool or
representative-selection candidate set):

  1. "to_healthy"   : per (view, band), mean EMD to the pool of Normal
                      training-fold patients (exact frozen 12-D Baseline
                      definition, Decision 008's own formula, extended
                      here to RGB).
  2. "dual_avg"      : [EMD(patient, R_Normal), EMD(patient, R_Abnormal)],
                      R_* = ORS-EMD representative patients selected via
                      the existing, unmodified `select_representative`
                      (operating on the all-band-averaged pairwise-EMD
                      cache, reproducing ORS-EMD Experiment B exactly).
  3. "dual_per_band" : per (view, band), [EMD(patient, R_Normal) at that
                      band, EMD(patient, R_Abnormal) at that band] --
                      i.e. the SAME representative patients as (2), but
                      scored band-by-band instead of averaged into one
                      number. A richer, still purely EMD-based feature.

Representations: Baseline (4 views) and RGB (12 pseudo-views). Both use
the frozen project bands_config (low/mid/high radial bands).

Preprocessing/model grid (classical only, per the task's constraints):
  StandardScaler -> [ANOVA SelectKBest, optional] -> [PCA 0.95, optional]
  -> SMOTE (train-fold only) -> one of several classical classifiers.

Every (feature_set, anova_k, pca, classifier) combination is evaluated
across all 25 folds and its mean/std accuracy (+ full metric set) is
appended to a results CSV as soon as it finishes, so a partial run is
fully inspectable and nothing is lost if interrupted.
"""
import itertools
import pickle
import sys
import warnings
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from scipy.stats import wasserstein_distance

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from sklearn.discriminant_analysis import LinearDiscriminantAnalysis, QuadraticDiscriminantAnalysis
from sklearn.ensemble import AdaBoostClassifier, GradientBoostingClassifier, RandomForestClassifier
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from sklearn.neural_network import MLPClassifier
from imblearn.over_sampling import SMOTE
from imblearn.ensemble import BalancedRandomForestClassifier, RUSBoostClassifier, EasyEnsembleClassifier

try:
    from scripts.fundus_deep_classifiers import TorchMLPClassifier, TorchCNN1DClassifier
    TORCH_AVAILABLE = True
except (OSError, ImportError):
    # Either this machine's Windows Application Control policy blocks torch's
    # DLLs from loading (WinError 4551, surfaces as OSError) -- an IT-enforced
    # restriction, not a code bug -- or torch is simply not installed in this
    # environment (ModuleNotFoundError, a subclass of ImportError). Either
    # way, genuine PyTorch deep learning is unavailable; the grid falls back
    # to the imbalance-aware classical ensembles below.
    TORCH_AVAILABLE = False

from src.core.exceptions import FeatureExtractionError
from src.evaluation.metrics import compute_fold_metrics
from src.evaluation.report import aggregate_metrics
from src.evaluation.ors_emd import get_pairwise_emd, select_representative

warnings.filterwarnings("ignore")

CACHE_DIR = REPO_ROOT / "outputs/fundus_search_cache"
FOLD_LABELS_DIR = REPO_ROOT / "outputs/features/fundus"
RESULTS_DIR = REPO_ROOT / "outputs/evaluation/fundus_feature_search"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)
RESULTS_PATH = RESULTS_DIR / "grid_results.csv"
PER_FOLD_PATH = RESULTS_DIR / "grid_per_fold_metrics.csv"

N_REPEATS, N_FOLDS, SEED = 5, 5, 42


def log(msg: str) -> None:
    print(f"[fundus_search] {msg}", flush=True)


# ---------------------------------------------------------------------------
# Load cached histograms + fold splits
# ---------------------------------------------------------------------------

def load_cache(name: str) -> Dict:
    with open(CACHE_DIR / f"{name}_histograms.pkl", "rb") as f:
        return pickle.load(f)


def load_fold_split(repeat: int, fold: int) -> Tuple[List[str], List[str], np.ndarray, np.ndarray]:
    fold_dir = FOLD_LABELS_DIR / f"repeat_{repeat}" / f"fold_{fold}"
    train = pd.read_csv(fold_dir / "train_features.csv")[["patient_id", "label"]]
    val = pd.read_csv(fold_dir / "val_features.csv")[["patient_id", "label"]]
    return train["patient_id"].tolist(), val["patient_id"].tolist(), train["label"].to_numpy(), val["label"].to_numpy()


# ---------------------------------------------------------------------------
# Feature family builders (all leakage-safe: reference pools / representative
# selection use ONLY train_ids; val_ids are only ever scored, never fitted on)
# ---------------------------------------------------------------------------

def band_emd(hist_a, hist_b, view: str, band: str) -> float:
    ca, wa = hist_a[view][band]
    cb, wb = hist_b[view][band]
    return float(wasserstein_distance(ca, cb, u_weights=wa, v_weights=wb))


def build_to_healthy(histograms: Dict, views: List[str], bands: List[str],
                      train_ids: List[str], normal_train_ids: List[str], patient_ids: List[str]) -> np.ndarray:
    """Per (view,band): mean EMD to the Normal training-fold pool (frozen formula)."""
    cols = []
    for view in views:
        for band in bands:
            pool_vals = [histograms[pid][view][band] for pid in normal_train_ids]

            def emd_to_pool(pid):
                ca, wa = histograms[pid][view][band]
                dists = [float(wasserstein_distance(ca, cb, u_weights=wa, v_weights=wb)) for cb, wb in pool_vals]
                return float(np.mean(dists))

            cols.append([emd_to_pool(pid) for pid in patient_ids])
    return np.array(cols, dtype=np.float64).T


def build_dual_ref(histograms: Dict, views: List[str], bands: List[str],
                    train_ids: List[str], normal_train_ids: List[str], abnormal_train_ids: List[str],
                    patient_ids: List[str], per_band: bool) -> np.ndarray:
    """Selects R_Normal/R_Abnormal via the existing, unmodified
    select_representative (on the all-band-averaged cache), then scores every
    patient against those two representatives -- either as one averaged
    number each (per_band=False, reproduces ORS-EMD Experiment B exactly) or
    band-by-band (per_band=True, richer)."""
    cache: Dict = {}
    for a in range(len(train_ids)):
        for b in range(a + 1, len(train_ids)):
            i, j = train_ids[a], train_ids[b]
            terms = [band_emd(histograms[i], histograms[j], v, bd) for v in views for bd in bands]
            key = (i, j) if i < j else (j, i)
            cache[key] = float(np.mean(terms))

    r_normal, _ = select_representative(cache, normal_train_ids, abnormal_train_ids, train_ids, alpha=0.5)
    r_abnormal, _ = select_representative(cache, abnormal_train_ids, normal_train_ids, train_ids, alpha=0.5)

    if not per_band:
        def dist(pid, rep):
            if pid == rep:
                return 0.0
            key = (pid, rep) if pid < rep else (rep, pid)
            if key in cache:
                return cache[key]
            terms = [band_emd(histograms[pid], histograms[rep], v, bd) for v in views for bd in bands]
            return float(np.mean(terms))
        rows = [[dist(pid, r_normal), dist(pid, r_abnormal)] for pid in patient_ids]
        return np.array(rows, dtype=np.float64)

    cols = []
    for view in views:
        for band in bands:
            cols.append([band_emd(histograms[pid], histograms[r_normal], view, band) for pid in patient_ids])
            cols.append([band_emd(histograms[pid], histograms[r_abnormal], view, band) for pid in patient_ids])
    return np.array(cols, dtype=np.float64).T


# ---------------------------------------------------------------------------
# Feature-set registry
# ---------------------------------------------------------------------------

def build_feature_sets(baseline_cache, rgb_cache, train_ids, val_ids,
                        normal_train_ids, abnormal_train_ids) -> Dict[str, Tuple[np.ndarray, np.ndarray]]:
    all_ids = train_ids + val_ids
    sets = {}

    b_views, b_bands, b_hist = baseline_cache["views"], baseline_cache["bands"], baseline_cache["histograms"]
    r_views, r_bands, r_hist = rgb_cache["views"], rgb_cache["bands"], rgb_cache["histograms"]

    b_to_healthy = build_to_healthy(b_hist, b_views, b_bands, train_ids, normal_train_ids, all_ids)
    b_dual_avg = build_dual_ref(b_hist, b_views, b_bands, train_ids, normal_train_ids, abnormal_train_ids, all_ids, per_band=False)
    b_dual_pb = build_dual_ref(b_hist, b_views, b_bands, train_ids, normal_train_ids, abnormal_train_ids, all_ids, per_band=True)

    r_to_healthy = build_to_healthy(r_hist, r_views, r_bands, train_ids, normal_train_ids, all_ids)
    r_dual_avg = build_dual_ref(r_hist, r_views, r_bands, train_ids, normal_train_ids, abnormal_train_ids, all_ids, per_band=False)
    r_dual_pb = build_dual_ref(r_hist, r_views, r_bands, train_ids, normal_train_ids, abnormal_train_ids, all_ids, per_band=True)

    n_train = len(train_ids)
    split = lambda X: (X[:n_train], X[n_train:])

    sets["baseline_to_healthy"] = split(b_to_healthy)
    sets["baseline_dual_avg"] = split(b_dual_avg)
    sets["baseline_dual_per_band"] = split(b_dual_pb)
    sets["baseline_combined"] = split(np.concatenate([b_to_healthy, b_dual_pb], axis=1))
    sets["rgb_to_healthy"] = split(r_to_healthy)
    sets["rgb_dual_avg"] = split(r_dual_avg)
    sets["rgb_dual_per_band"] = split(r_dual_pb)
    sets["rgb_combined"] = split(np.concatenate([r_to_healthy, r_dual_pb], axis=1))
    sets["baseline_rgb_to_healthy"] = split(np.concatenate([b_to_healthy, r_to_healthy], axis=1))
    return sets


# ---------------------------------------------------------------------------
# Classifier registry
# ---------------------------------------------------------------------------

def classifier_registry(seed: int) -> Dict[str, object]:
    return {
        "decision_tree_d3": DecisionTreeClassifier(max_depth=3, random_state=seed),
        "decision_tree_d5": DecisionTreeClassifier(max_depth=5, random_state=seed),
        "random_forest": RandomForestClassifier(n_estimators=100, max_depth=5, random_state=seed),
        "svm_rbf_c1": SVC(kernel="rbf", C=1.0, probability=True, random_state=seed),
        "svm_rbf_c10": SVC(kernel="rbf", C=10.0, probability=True, random_state=seed),
        "svm_linear_c1": SVC(kernel="linear", C=1.0, probability=True, random_state=seed),
        "knn_k3": KNeighborsClassifier(n_neighbors=3),
        "knn_k5": KNeighborsClassifier(n_neighbors=5),
        "logistic_regression": LogisticRegression(max_iter=2000, random_state=seed),
        "lda": LinearDiscriminantAnalysis(),
        "qda": QuadraticDiscriminantAnalysis(reg_param=0.5),
        "gaussian_nb": GaussianNB(),
        "gradient_boosting": GradientBoostingClassifier(n_estimators=100, max_depth=3, random_state=seed),
        "adaboost": AdaBoostClassifier(n_estimators=100, random_state=seed),
        # Deep-learning-adjacent, added per explicit user request to compare against
        # the classical best (rgb_combined + Random Forest, 0.779 accuracy). Small,
        # regularized architectures given the ~77-sample training folds.
        "ann_small": MLPClassifier(
            hidden_layer_sizes=(16, 8), activation="relu", solver="adam",
            alpha=0.01, learning_rate_init=0.001, max_iter=2000,
            early_stopping=True, validation_fraction=0.15, random_state=seed,
        ),
        "ann_medium": MLPClassifier(
            hidden_layer_sizes=(32, 16), activation="relu", solver="adam",
            alpha=0.01, learning_rate_init=0.001, max_iter=2000,
            early_stopping=True, validation_fraction=0.15, random_state=seed,
        ),
        # Imbalance-aware classical ensembles (imblearn) -- "any other
        # method" per the user's explicit request; these balance internally
        # (bootstrap/boosting with built-in undersampling), so SMOTE is
        # skipped for these in run_combo_fold (see SELF_BALANCING_CLASSIFIERS).
        "balanced_random_forest": BalancedRandomForestClassifier(
            n_estimators=100, max_depth=5, random_state=seed, sampling_strategy="all", replacement=True, bootstrap=False,
        ),
        "rusboost": RUSBoostClassifier(
            estimator=DecisionTreeClassifier(max_depth=3, random_state=seed),
            n_estimators=100, random_state=seed,
        ),
        "easy_ensemble": EasyEnsembleClassifier(n_estimators=20, random_state=seed),
        **(
            {
                "torch_mlp": TorchMLPClassifier(hidden=(64, 32), dropout=0.3, seed=seed),
                "torch_cnn1d": TorchCNN1DClassifier(channels=(16, 32), kernel_size=3, dropout=0.3, seed=seed),
            }
            if TORCH_AVAILABLE else {}
        ),
    }


SELF_BALANCING_CLASSIFIERS = {
    "torch_mlp", "torch_cnn1d", "balanced_random_forest", "rusboost", "easy_ensemble",
}


def anova_k_grid(d: int) -> List[int]:
    if d <= 12:
        return [d]
    ks = sorted({max(5, d // 4), max(5, d // 2), d})
    return ks


# ---------------------------------------------------------------------------
# Single-fold fit/eval for one (feature_set, anova_k, pca, classifier) combo
# ---------------------------------------------------------------------------

def run_combo_fold(X_train, y_train, X_val, y_val, anova_k, use_pca, clf, seed, clf_name=None) -> Dict[str, float]:
    scaler = StandardScaler()
    X_train_t = scaler.fit_transform(X_train)
    X_val_t = scaler.transform(X_val)

    if anova_k is not None and anova_k < X_train_t.shape[1]:
        selector = SelectKBest(score_func=f_classif, k=anova_k)
        X_train_t = selector.fit_transform(X_train_t, y_train)
        X_val_t = selector.transform(X_val_t)

    if use_pca and X_train_t.shape[1] > 1:
        pca = PCA(n_components=0.95, svd_solver="full", random_state=seed)
        X_train_t = pca.fit_transform(X_train_t)
        X_val_t = pca.transform(X_val_t)

    if clf_name in SELF_BALANCING_CLASSIFIERS:
        y_train_res = y_train
    else:
        minority = int(min(np.bincount(y_train)))
        k_neighbors = min(5, minority - 1)
        if k_neighbors >= 1:
            smote = SMOTE(k_neighbors=k_neighbors, random_state=seed)
            X_train_t, y_train_res = smote.fit_resample(X_train_t, y_train)
        else:
            y_train_res = y_train

    clf.fit(X_train_t, y_train_res)
    y_pred = clf.predict(X_val_t)
    if hasattr(clf, "predict_proba"):
        y_score = clf.predict_proba(X_val_t)[:, 1]
    else:
        y_score = clf.decision_function(X_val_t)
    metrics, _ = compute_fold_metrics(y_val, y_pred, y_score)
    return metrics


def main():
    log("=== Systematic Fundus feature/classifier search ===")
    baseline_cache = load_cache("baseline")
    rgb_cache = load_cache("rgb")

    # Precompute all feature sets for all 25 folds once (reused across the whole grid).
    fold_feature_cache: Dict[Tuple[int, int], Dict] = {}
    for repeat in range(N_REPEATS):
        for fold in range(N_FOLDS):
            train_ids, val_ids, y_train, y_val = load_fold_split(repeat, fold)
            normal_train_ids = [pid for pid, y in zip(train_ids, y_train) if y == 0]
            abnormal_train_ids = [pid for pid, y in zip(train_ids, y_train) if y == 1]
            sets = build_feature_sets(baseline_cache, rgb_cache, train_ids, val_ids, normal_train_ids, abnormal_train_ids)
            fold_feature_cache[(repeat, fold)] = {"sets": sets, "y_train": y_train, "y_val": y_val}
            log(f"Feature sets built: repeat={repeat} fold={fold} "
                f"({len(train_ids)} train / {len(val_ids)} val)")

    feature_set_names = list(next(iter(fold_feature_cache.values()))["sets"].keys())
    classifiers = classifier_registry(SEED)

    done_combos = set()
    if RESULTS_PATH.exists():
        existing = pd.read_csv(RESULTS_PATH)
        done_combos = set(zip(existing["feature_set"], existing["anova_k"].astype(str), existing["pca"], existing["classifier"]))
        log(f"Resuming: {len(done_combos)} combos already completed.")

    all_results = []
    per_fold_rows = []

    for fs_name in feature_set_names:
        d = next(iter(fold_feature_cache.values()))["sets"][fs_name][0].shape[1]
        for anova_k in anova_k_grid(d):
            for use_pca in (False, True):
                for clf_name in classifiers:
                    combo_key = (fs_name, str(anova_k), use_pca, clf_name)
                    if combo_key in done_combos:
                        continue
                    rows = []
                    failed = False
                    for repeat in range(N_REPEATS):
                        for fold in range(N_FOLDS):
                            cached = fold_feature_cache[(repeat, fold)]
                            X_train, X_val = cached["sets"][fs_name]
                            y_train, y_val = cached["y_train"], cached["y_val"]
                            clf = classifier_registry(SEED)[clf_name]
                            try:
                                metrics = run_combo_fold(X_train, y_train, X_val, y_val, anova_k, use_pca, clf, SEED, clf_name=clf_name)
                            except Exception as e:
                                log(f"SKIP {combo_key} (repeat={repeat} fold={fold}): {type(e).__name__}: {e}")
                                failed = True
                                break
                            row = {"feature_set": fs_name, "anova_k": anova_k, "pca": use_pca,
                                   "classifier": clf_name, "repeat": repeat, "fold": fold, **metrics}
                            rows.append(row)
                        if failed:
                            break
                    if failed:
                        continue

                    per_fold_rows.extend(rows)
                    combo_df = pd.DataFrame(rows)
                    agg_input = combo_df[["classifier"] + [
                        c for c in combo_df.columns if c not in ("feature_set", "anova_k", "pca", "repeat", "fold", "classifier")
                    ]]
                    summary = aggregate_metrics(agg_input)
                    summary.insert(0, "feature_set", fs_name)
                    summary.insert(1, "anova_k", anova_k)
                    summary.insert(2, "pca", use_pca)
                    all_results.append(summary)

                    write_header = not RESULTS_PATH.exists()
                    summary.to_csv(RESULTS_PATH, mode="a", header=write_header, index=False)
                    pd.DataFrame(rows).to_csv(PER_FOLD_PATH, mode="a", header=not PER_FOLD_PATH.exists(), index=False)

                    acc = summary["accuracy_mean"].iloc[0]
                    log(f"{fs_name} | k={anova_k} | pca={use_pca} | {clf_name} -> accuracy={acc:.3f}")

    log("=== Search complete. Identifying best configuration ===")
    full = pd.read_csv(RESULTS_PATH)
    best = full.sort_values("accuracy_mean", ascending=False).iloc[0]
    log(f"BEST: feature_set={best['feature_set']} anova_k={best['anova_k']} pca={best['pca']} "
        f"classifier={best['classifier']} accuracy={best['accuracy_mean']:.4f}+-{best['accuracy_std']:.4f} "
        f"roc_auc={best['roc_auc_mean']:.4f} balanced_accuracy={best['balanced_accuracy_mean']:.4f}")
    log(f"Achieved >=80% accuracy: {best['accuracy_mean'] >= 0.80}")


if __name__ == "__main__":
    main()
