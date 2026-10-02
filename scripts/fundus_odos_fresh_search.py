"""
Fresh OD/OS-Only Fundus Feature/Classifier Search (NEW, SEPARATE experiment)
=====================================================================
Consumes the freshly-preprocessed, independently-implemented OD/OS FFT+EMD
histograms built by fundus_odos_fresh_preprocessing.py (NOT the frozen
project's Baseline/RGB preprocessing, NOT any cached histogram from earlier
experiments in this session). See that script's module docstring for the
full preprocessing description.

Explores, as free parameters:
  - preprocessing variant: minimal / enhanced
  - representation: grayscale / green-channel / RGB
  - radial band count: 3 / 5
  - EMD feature family: to-healthy, dual-class-reference (per-band), and
    their combination
  - ANOVA k, PCA on/off, class balancing (SMOTE or self-balancing
    ensembles), classical classifiers (+ ANN variants) -- the SAME
    classifier/preprocessing grid machinery already built and validated in
    scripts/fundus_feature_search.py (generic ML utilities, reused here
    since they are not "Fundus preprocessing" -- only the image
    preprocessing and FFT/EMD feature code is required to be fresh).

Patient-level 25-fold Repeated Stratified K-Fold (5x5, seed 42), same
protocol as every other experiment in this project. Every
(image_variant, n_bands, feature_family, anova_k, pca, classifier) combo's
full metric set is appended to a results CSV as it completes.
"""
import pickle
import sys
import warnings
from itertools import product
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from scipy.stats import wasserstein_distance

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))
warnings.filterwarnings("ignore")

from src.evaluation.ors_emd import select_representative
from src.evaluation.report import aggregate_metrics
from scripts.fundus_feature_search import (
    classifier_registry, anova_k_grid, run_combo_fold, SELF_BALANCING_CLASSIFIERS,
)

FRESH_CACHE_DIR = REPO_ROOT / "outputs/fundus_odos_fresh_cache"
FOLD_LABELS_DIR = REPO_ROOT / "outputs/features/fundus"  # patient_id/label + 25-fold split reused (not features)
RESULTS_DIR = REPO_ROOT / "outputs/evaluation/fundus_odos_fresh_search"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)
RESULTS_PATH = RESULTS_DIR / "grid_results.csv"
PER_FOLD_PATH = RESULTS_DIR / "grid_per_fold_metrics.csv"

N_REPEATS, N_FOLDS, SEED = 5, 5, 42
PREPROCESS_VARIANTS = ("minimal", "enhanced")
REPRESENTATIONS = ("grayscale", "green", "rgb")


def log(msg: str) -> None:
    print(f"[fundus_odos_fresh_search] {msg}", flush=True)


def load_image_variant_cache(preprocess_variant: str, representation: str) -> Dict:
    path = FRESH_CACHE_DIR / f"{preprocess_variant}_{representation}.pkl"
    with open(path, "rb") as f:
        return pickle.load(f)


def load_fold_split(repeat: int, fold: int) -> Tuple[List[str], List[str], np.ndarray, np.ndarray]:
    fold_dir = FOLD_LABELS_DIR / f"repeat_{repeat}" / f"fold_{fold}"
    train = pd.read_csv(fold_dir / "train_features.csv")[["patient_id", "label"]]
    val = pd.read_csv(fold_dir / "val_features.csv")[["patient_id", "label"]]
    return train["patient_id"].tolist(), val["patient_id"].tolist(), train["label"].to_numpy(), val["label"].to_numpy()


# ---------------------------------------------------------------------------
# Feature builders (fresh, independent of fundus_feature_search.py's versions
# -- operate on this script's own histogram cache structure:
# histograms[patient_id][view_channel_key][n_bands] = [(centers,weights), ...])
# ---------------------------------------------------------------------------

def band_emd(h_a, h_b, view_key: str, n_bands: int, band_idx: int) -> float:
    ca, wa = h_a[view_key][n_bands][band_idx]
    cb, wb = h_b[view_key][n_bands][band_idx]
    return float(wasserstein_distance(ca, cb, u_weights=wa, v_weights=wb))


def build_to_healthy(histograms, view_keys, n_bands, normal_train_ids, patient_ids) -> np.ndarray:
    cols = []
    for view_key in view_keys:
        for band_idx in range(n_bands):
            pool = [histograms[pid][view_key][n_bands][band_idx] for pid in normal_train_ids]

            def emd_to_pool(pid):
                ca, wa = histograms[pid][view_key][n_bands][band_idx]
                return float(np.mean([wasserstein_distance(ca, cb, u_weights=wa, v_weights=wb) for cb, wb in pool]))

            cols.append([emd_to_pool(pid) for pid in patient_ids])
    return np.array(cols, dtype=np.float64).T


def build_dual_ref(histograms, view_keys, n_bands, train_ids, normal_train_ids, abnormal_train_ids,
                    patient_ids, per_band: bool) -> np.ndarray:
    cache: Dict = {}
    for a in range(len(train_ids)):
        for b in range(a + 1, len(train_ids)):
            i, j = train_ids[a], train_ids[b]
            terms = [band_emd(histograms[i], histograms[j], vk, n_bands, bi) for vk in view_keys for bi in range(n_bands)]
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
            terms = [band_emd(histograms[pid], histograms[rep], vk, n_bands, bi) for vk in view_keys for bi in range(n_bands)]
            return float(np.mean(terms))
        return np.array([[dist(pid, r_normal), dist(pid, r_abnormal)] for pid in patient_ids], dtype=np.float64)

    cols = []
    for view_key in view_keys:
        for band_idx in range(n_bands):
            cols.append([band_emd(histograms[pid], histograms[r_normal], view_key, n_bands, band_idx) for pid in patient_ids])
            cols.append([band_emd(histograms[pid], histograms[r_abnormal], view_key, n_bands, band_idx) for pid in patient_ids])
    return np.array(cols, dtype=np.float64).T


def build_feature_sets_for_image_variant(histograms, view_keys, n_bands, train_ids, val_ids,
                                          normal_train_ids, abnormal_train_ids) -> Dict[str, Tuple[np.ndarray, np.ndarray]]:
    all_ids = train_ids + val_ids
    to_healthy = build_to_healthy(histograms, view_keys, n_bands, normal_train_ids, all_ids)
    dual_pb = build_dual_ref(histograms, view_keys, n_bands, train_ids, normal_train_ids, abnormal_train_ids, all_ids, per_band=True)
    combined = np.concatenate([to_healthy, dual_pb], axis=1)

    n_train = len(train_ids)
    split = lambda X: (X[:n_train], X[n_train:])
    return {"to_healthy": split(to_healthy), "dual_per_band": split(dual_pb), "combined": split(combined)}


def main():
    log("=== Fresh OD/OS-only Fundus feature/classifier search ===")

    image_variants = list(product(PREPROCESS_VARIANTS, REPRESENTATIONS))
    caches = {(pv, rep): load_image_variant_cache(pv, rep) for pv, rep in image_variants}

    # Precompute fold splits once.
    fold_splits = {(r, f): load_fold_split(r, f) for r in range(N_REPEATS) for f in range(N_FOLDS)}

    classifiers = classifier_registry(SEED)
    done_combos = set()
    if RESULTS_PATH.exists():
        existing = pd.read_csv(RESULTS_PATH)
        done_combos = set(zip(
            existing["preprocess_variant"], existing["representation"], existing["n_bands"].astype(str),
            existing["feature_family"], existing["anova_k"].astype(str), existing["pca"], existing["classifier"],
        ))
        log(f"Resuming: {len(done_combos)} combos already completed.")

    for pv, rep in image_variants:
        cache = caches[(pv, rep)]
        view_keys, available_bands = cache["view_channel_keys"], cache["band_counts"]
        histograms = cache["histograms"]

        for n_bands in available_bands:
            # Build this (pv, rep, n_bands) image variant's feature sets for all 25 folds once.
            fold_feature_cache: Dict[Tuple[int, int], Dict] = {}
            for (repeat, fold), (train_ids, val_ids, y_train, y_val) in fold_splits.items():
                normal_train_ids = [pid for pid, y in zip(train_ids, y_train) if y == 0]
                abnormal_train_ids = [pid for pid, y in zip(train_ids, y_train) if y == 1]
                sets = build_feature_sets_for_image_variant(
                    histograms, view_keys, n_bands, train_ids, val_ids, normal_train_ids, abnormal_train_ids
                )
                fold_feature_cache[(repeat, fold)] = {"sets": sets, "y_train": y_train, "y_val": y_val}
            log(f"Feature sets built: preprocess={pv} representation={rep} n_bands={n_bands} (all 25 folds)")

            for feature_family in ("to_healthy", "dual_per_band", "combined"):
                d = fold_feature_cache[(0, 0)]["sets"][feature_family][0].shape[1]
                for anova_k in anova_k_grid(d):
                    for use_pca in (False, True):
                        for clf_name in classifiers:
                            combo_key = (pv, rep, str(n_bands), feature_family, str(anova_k), use_pca, clf_name)
                            if combo_key in done_combos:
                                continue
                            rows = []
                            failed = False
                            for repeat in range(N_REPEATS):
                                for fold in range(N_FOLDS):
                                    cached = fold_feature_cache[(repeat, fold)]
                                    X_train, X_val = cached["sets"][feature_family]
                                    y_train, y_val = cached["y_train"], cached["y_val"]
                                    clf = classifier_registry(SEED)[clf_name]
                                    try:
                                        metrics = run_combo_fold(X_train, y_train, X_val, y_val, anova_k, use_pca, clf, SEED, clf_name=clf_name)
                                    except Exception as e:
                                        log(f"SKIP {combo_key} (repeat={repeat} fold={fold}): {type(e).__name__}: {e}")
                                        failed = True
                                        break
                                    rows.append({
                                        "preprocess_variant": pv, "representation": rep, "n_bands": n_bands,
                                        "feature_family": feature_family, "anova_k": anova_k, "pca": use_pca,
                                        "classifier": clf_name, "repeat": repeat, "fold": fold, **metrics,
                                    })
                                if failed:
                                    break
                            if failed:
                                continue

                            combo_df = pd.DataFrame(rows)
                            meta_cols = ("preprocess_variant", "representation", "n_bands", "feature_family", "anova_k", "pca", "repeat", "fold", "classifier")
                            agg_input = combo_df[["classifier"] + [c for c in combo_df.columns if c not in meta_cols]]
                            summary = aggregate_metrics(agg_input)
                            summary.insert(0, "preprocess_variant", pv)
                            summary.insert(1, "representation", rep)
                            summary.insert(2, "n_bands", n_bands)
                            summary.insert(3, "feature_family", feature_family)
                            summary.insert(4, "anova_k", anova_k)
                            summary.insert(5, "pca", use_pca)

                            write_header = not RESULTS_PATH.exists()
                            summary.to_csv(RESULTS_PATH, mode="a", header=write_header, index=False)
                            combo_df.to_csv(PER_FOLD_PATH, mode="a", header=not PER_FOLD_PATH.exists(), index=False)

                            acc = summary["accuracy_mean"].iloc[0]
                            log(f"{pv}/{rep}/nb{n_bands}/{feature_family} | k={anova_k} | pca={use_pca} | {clf_name} -> accuracy={acc:.3f}")

    log("=== Search complete. Identifying best SANE (non-degenerate) configuration ===")
    full = pd.read_csv(RESULTS_PATH)
    sane = full[(full["recall_mean"] >= 0.3) & (full["specificity_mean"] >= 0.3)]
    if len(sane) == 0:
        log("No non-degenerate configuration found.")
        return
    best = sane.sort_values("accuracy_mean", ascending=False).iloc[0]
    log(f"BEST (sane): preprocess={best['preprocess_variant']} representation={best['representation']} "
        f"n_bands={best['n_bands']} feature_family={best['feature_family']} anova_k={best['anova_k']} "
        f"pca={best['pca']} classifier={best['classifier']} "
        f"accuracy={best['accuracy_mean']:.4f}+-{best['accuracy_std']:.4f} roc_auc={best['roc_auc_mean']:.4f} "
        f"balanced_accuracy={best['balanced_accuracy_mean']:.4f} mcc={best['mcc_mean']:.4f}")
    log(f"Achieved >=80% accuracy (sane): {best['accuracy_mean'] >= 0.80}")


if __name__ == "__main__":
    main()
