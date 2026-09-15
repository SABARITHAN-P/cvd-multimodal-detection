"""
Optimal Representative Selection via Pairwise EMD (ORS-EMD)
================================================================
Supervisor-requested adaptation of the pairwise-EMD / optimal-representative
-selection concept from "EEG-Based Analysis of Breakfast's Impact on
Cognitive Performance Using Earth Mover's Divergence" (Sections II-C/II-D)
to this project's frozen Fundus FFT + EMD spectral representation.

This module is a NEW, isolated experiment. It touches nothing in the frozen
production pipeline -- it only *reads* the already-frozen preprocessed view
images, the already-materialized RGB pseudo-view images, and the already-
completed feature-extraction CV folds' patient_id/label columns (never
their EMD-to-healthy-pool feature values, which are a completely different
methodology from this one).

Reused, unmodified, from the frozen pipeline:
    - load_preprocessed_view_image, compute_band_histograms_from_image
      (the same normalized radial-band spectral histograms the frozen
      12/24/36-D features are built from)
    - load_patient_universe, build_view_paths (Baseline view-path resolution)
    - HYBRID_VIEWS (Hybrid pseudo-view names)
    - rgb_pseudo_views, pseudo_view_name (RGB pseudo-view names)
    - run_single_fold_classifier (the frozen StandardScaler -> ANOVA -> PCA
      -> SMOTE -> Classifier pipeline, reused unmodified for Experiment B)
    - compute_fold_metrics, aggregate_metrics

======================================================================
METHOD
======================================================================
Pairwise EMD between two patients (for a given representation with a fixed
set of views and 3 frequency bands each) is defined as the arithmetic mean
of the per-(view, band) 1-Wasserstein distances between their band
histograms -- the same per-dimension EMD terms the frozen 12/24/36-D
feature vector already computes (patient-vs-healthy-pool), just computed
patient-vs-patient here instead. Views/bands are never merged before
distance computation; only the resulting scalars are averaged. This
aggregation choice was fixed before any evaluation run (see the
conversation record / experiment approval) and is never adjusted based on
validation performance.

Boundedness: radial_coordinate_grid() clips every radius to [0, 1], so every
band's histogram bin-centers lie in [0, 1]. The 1-Wasserstein distance
between two PMFs supported on [0, 1] is itself bounded in [0, 1] (it is the
integral of |CDF_a - CDF_b}| over a support of width <= 1). The mean of
[0, 1]-bounded terms is therefore also in [0, 1] -- so the paper's
`1 - D_inter` term is mathematically valid here without any additional
rescaling. This is verified empirically (not just assumed) at run time --
see `verify_emd_range` and the run manifest's `emd_range` field.

D_intra(k)     = mean pairwise EMD from training patient k to every OTHER
                 training patient in the SAME class.
D_inter(k)     = mean pairwise EMD from training patient k to every
                 training patient in the OPPOSITE class.
D_composite(k) = alpha * D_intra(k) + (1 - alpha) * (1 - D_inter(k)),  alpha = 0.5
representative = argmin_k D_composite(k)

Experiment A (pure ORS-EMD): a validation patient is classified Normal if
its EMD to R_Normal is smaller than its EMD to R_Abnormal, else Abnormal.
score(v) = EMD(v, R_Normal) - EMD(v, R_Abnormal) is used for ROC-AUC (higher
score => farther from Normal / closer to Abnormal => more evidence of the
positive/Abnormal class, matching roc_auc_score's convention). Thresholding
this score at 0 is mathematically identical to the hard-label argmin rule.

Experiment B (EMD-representative features): [EMD(patient, R_Normal),
EMD(patient, R_Abnormal)] is used as a 2-D feature vector, fed through the
frozen, unmodified run_single_fold_classifier pipeline with the same
default (non-tuned) classifier hyperparameters used by the thesis's own
frozen evaluation config, for a fair, no-extra-advantage comparison.

======================================================================
LEAKAGE SAFETY
======================================================================
Pairwise EMD between two SPECIFIC patients is a deterministic, fold-
independent property of their own spectral histograms -- it does not depend
on labels, fold membership, or any training-time decision. This module
therefore computes ONE global upper-triangle pairwise-EMD cache per
representation (exploiting EMD(i,j) = EMD(j,i); each unique pair is computed
exactly once across all 25 folds, not once per fold), then, for every fold,
restricts representative selection to that fold's own training-patient IDs
only. This is enforced structurally, not just by convention:
`select_representative` / `compute_d_intra_d_inter` take an explicit
`allowed_ids` (the fold's training patients) and raise FeatureExtractionError
if any id referenced in candidate/opposite-class selection falls outside it.
Validation-patient cache entries exist in the global cache (since it is
representation-wide) but are never read during representative selection --
they are read only afterward, to score an already-selected representative
against a validation patient, which is the intended classification step,
not leakage. See tests/unit/test_ors_emd.py for the explicit proof tests.
"""

from itertools import combinations
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np
import pandas as pd
from scipy.stats import wasserstein_distance

from src.core.exceptions import FeatureExtractionError
from src.evaluation.fundus_evaluation_pipeline import run_single_fold_classifier
from src.evaluation.metrics import compute_fold_metrics
from src.evaluation.report import aggregate_metrics
from src.feature_extraction.fundus.feature_vector import DEFAULT_VIEWS as BASELINE_VIEWS
from src.feature_extraction.fundus.fft import load_preprocessed_view_image
from src.feature_extraction.fundus.frequency_partition import compute_band_histograms_from_image
from src.feature_extraction.fundus.fundus_feature_pipeline import build_view_paths, load_patient_universe
from src.feature_extraction.fundus.fundus_feature_pipeline_hybrid import HYBRID_VIEWS
from src.feature_extraction.fundus.rgb_channel_materializer import pseudo_view_name, rgb_pseudo_views
from src.utils.io_handler import save_json
from src.utils.logger import get_logger
from src.utils.seed_manager import seed_everything

logger = get_logger("ors_emd")

BandHistogram = Tuple[np.ndarray, np.ndarray]
PatientHistograms = Dict[str, Dict[str, BandHistogram]]  # {view: {band_name: (centers, weights)}}

RGB_CHANNELS = ["R", "G", "B"]


# ---------------------------------------------------------------------------
# Per-representation view-path resolution (read-only -- never materializes
# or overwrites any preprocessed/pseudo-view image; raises loudly if a
# required image is missing rather than silently skipping it)
# ---------------------------------------------------------------------------


def baseline_view_paths(patients_df: pd.DataFrame, rgb_channels_dir: Path) -> Dict[str, Dict[str, str]]:
    return {row["patient_id"]: build_view_paths(row) for _, row in patients_df.iterrows()}


def hybrid_view_paths(patients_df: pd.DataFrame, rgb_channels_dir: Path) -> Dict[str, Dict[str, str]]:
    rgb_channels_dir = Path(rgb_channels_dir)
    paths: Dict[str, Dict[str, str]] = {}
    for _, row in patients_df.iterrows():
        pid = row["patient_id"]
        p: Dict[str, str] = {}
        for view in ("OD", "OS"):
            for channel in RGB_CHANNELS:
                name = pseudo_view_name(view, channel)
                fp = rgb_channels_dir / pid / f"{name}.png"
                if not fp.exists():
                    raise FeatureExtractionError(f"Missing already-materialized RGB pseudo-view image for Hybrid: {fp}")
                p[name] = str(fp)
        p["DG"] = str(row["dg_path"])
        p["SG"] = str(row["sg_path"])
        paths[pid] = p
    return paths


def rgb_view_paths(patients_df: pd.DataFrame, rgb_channels_dir: Path) -> Dict[str, Dict[str, str]]:
    rgb_channels_dir = Path(rgb_channels_dir)
    names = rgb_pseudo_views()
    paths: Dict[str, Dict[str, str]] = {}
    for _, row in patients_df.iterrows():
        pid = row["patient_id"]
        p: Dict[str, str] = {}
        for name in names:
            fp = rgb_channels_dir / pid / f"{name}.png"
            if not fp.exists():
                raise FeatureExtractionError(f"Missing already-materialized RGB pseudo-view image: {fp}")
            p[name] = str(fp)
        paths[pid] = p
    return paths


REPRESENTATION_VIEWS: Dict[str, List[str]] = {
    "baseline": list(BASELINE_VIEWS),
    "hybrid": list(HYBRID_VIEWS),
    "rgb": rgb_pseudo_views(),
}
PATH_BUILDERS = {"baseline": baseline_view_paths, "hybrid": hybrid_view_paths, "rgb": rgb_view_paths}


# ---------------------------------------------------------------------------
# Band histogram computation (reuses frozen fft.py / frequency_partition.py)
# ---------------------------------------------------------------------------


def compute_patient_histograms(view_paths: Dict[str, str], bands_config: List[Dict[str, Any]], views: Sequence[str]) -> PatientHistograms:
    hist: PatientHistograms = {}
    for view in views:
        path = view_paths.get(view)
        if path is None:
            raise FeatureExtractionError(f"Missing view path for required view '{view}'")
        image = load_preprocessed_view_image(path)
        hist[view] = compute_band_histograms_from_image(image, bands_config)
    return hist


def compute_all_histograms(
    patient_view_paths: Dict[str, Dict[str, str]], bands_config: List[Dict[str, Any]], views: Sequence[str]
) -> Dict[str, PatientHistograms]:
    return {pid: compute_patient_histograms(vp, bands_config, views) for pid, vp in patient_view_paths.items()}


# ---------------------------------------------------------------------------
# Pairwise EMD: mean of per-(view, band) 1-Wasserstein distances
# ---------------------------------------------------------------------------


def pairwise_emd(hist_a: PatientHistograms, hist_b: PatientHistograms, views: Sequence[str], band_names: Sequence[str]) -> float:
    """Symmetric by construction: wasserstein_distance(u,v) == wasserstein_distance(v,u),
    and the mean of a symmetric set of terms is order-independent."""
    terms: List[float] = []
    for view in views:
        for band in band_names:
            ca, wa = hist_a[view][band]
            cb, wb = hist_b[view][band]
            terms.append(float(wasserstein_distance(ca, cb, u_weights=wa, v_weights=wb)))
    value = float(np.mean(terms))
    if np.isnan(value) or np.isinf(value):
        raise FeatureExtractionError(f"Pairwise EMD is NaN/Inf (terms={terms})")
    return value


def build_global_pairwise_emd_cache(
    all_histograms: Dict[str, PatientHistograms], views: Sequence[str], band_names: Sequence[str]
) -> Dict[Tuple[str, str], float]:
    """
    Computes EMD(i, j) exactly once for every unique unordered patient pair
    (upper triangle only, exploiting EMD(i,j) = EMD(j,i)), across the FULL
    patient cohort for this representation -- not once per fold. A specific
    pair's raw EMD value does not depend on fold structure, so this is
    strictly more efficient than fold-scoped deduplication while remaining
    leakage-safe: see the module docstring's LEAKAGE SAFETY section for why.
    """
    ids = sorted(all_histograms.keys())
    cache: Dict[Tuple[str, str], float] = {}
    for i, j in combinations(ids, 2):
        cache[(i, j)] = pairwise_emd(all_histograms[i], all_histograms[j], views, band_names)
    return cache


def _canon(i: str, j: str) -> Tuple[str, str]:
    return (i, j) if i < j else (j, i)


def get_pairwise_emd(cache: Dict[Tuple[str, str], float], i: str, j: str) -> float:
    if i == j:
        return 0.0
    key = _canon(i, j)
    if key not in cache:
        raise FeatureExtractionError(f"Pairwise EMD cache missing entry for pair {key}")
    return cache[key]


def verify_emd_range(cache: Dict[Tuple[str, str], float]) -> Dict[str, float]:
    values = np.array(list(cache.values()), dtype=np.float64)
    stats = {"min": float(values.min()), "max": float(values.max()), "mean": float(values.mean())}
    if stats["min"] < 0.0 or stats["max"] > 1.0:
        raise FeatureExtractionError(
            f"Pairwise EMD values fall outside the expected [0, 1] range (min={stats['min']}, max={stats['max']}); "
            f"the '1 - D_inter' composite-divergence term would be mathematically invalid as specified. "
            f"Stopping rather than silently applying the formula."
        )
    return stats


# ---------------------------------------------------------------------------
# D_intra / D_inter / representative selection -- structurally leakage-safe
# ---------------------------------------------------------------------------


def compute_d_intra_d_inter(
    cache: Dict[Tuple[str, str], float], candidate_id: str, same_class_ids: Sequence[str],
    opposite_class_ids: Sequence[str], allowed_ids: Sequence[str],
) -> Tuple[float, float]:
    allowed = set(allowed_ids)
    same_others = [j for j in same_class_ids if j != candidate_id]
    if not same_others:
        raise FeatureExtractionError(f"Cannot compute D_intra for '{candidate_id}': no other same-class training patients")
    if not opposite_class_ids:
        raise FeatureExtractionError(f"Cannot compute D_inter for '{candidate_id}': no opposite-class training patients")

    referenced = set(same_others) | set(opposite_class_ids) | {candidate_id}
    if not referenced <= allowed:
        raise FeatureExtractionError(
            f"Leakage guard triggered: representative-selection referenced patient(s) outside the "
            f"training-fold id set: {sorted(referenced - allowed)}"
        )

    d_intra = float(np.mean([get_pairwise_emd(cache, candidate_id, j) for j in same_others]))
    d_inter = float(np.mean([get_pairwise_emd(cache, candidate_id, j) for j in opposite_class_ids]))
    return d_intra, d_inter


def select_representative(
    cache: Dict[Tuple[str, str], float], class_ids: Sequence[str], opposite_class_ids: Sequence[str],
    allowed_ids: Sequence[str], alpha: float = 0.5,
) -> Tuple[str, Dict[str, Dict[str, float]]]:
    """Selects argmin_k D_composite(k) for k in class_ids. Raises if any id in
    class_ids/opposite_class_ids falls outside allowed_ids (the fold's
    training-patient set) -- the structural leakage guard."""
    referenced = set(class_ids) | set(opposite_class_ids)
    allowed = set(allowed_ids)
    if not referenced <= allowed:
        raise FeatureExtractionError(
            f"Leakage guard triggered: representative-selection pool referenced patient(s) outside "
            f"the training-fold id set: {sorted(referenced - allowed)}"
        )

    scores: Dict[str, Dict[str, float]] = {}
    for k in class_ids:
        d_intra, d_inter = compute_d_intra_d_inter(cache, k, class_ids, opposite_class_ids, allowed_ids)
        d_composite = alpha * d_intra + (1.0 - alpha) * (1.0 - d_inter)
        scores[k] = {"d_intra": d_intra, "d_inter": d_inter, "d_composite": d_composite}

    representative = min(scores, key=lambda k: scores[k]["d_composite"])
    return representative, scores


# ---------------------------------------------------------------------------
# Fold-level orchestration: Experiment A (pure ORS-EMD) + Experiment B
# (EMD-representative features through the frozen classifier pipeline)
# ---------------------------------------------------------------------------


def run_ors_emd_fold(
    train_df: pd.DataFrame, val_df: pd.DataFrame, cache: Dict[Tuple[str, str], float], alpha: float,
    classifiers: Dict[str, Dict[str, Any]], classifier_eval_config: Dict[str, Any], seed: int,
) -> Dict[str, Any]:
    train_ids = train_df["patient_id"].tolist()
    val_ids = val_df["patient_id"].tolist()
    if set(train_ids) & set(val_ids):
        raise FeatureExtractionError("Leakage: train/val patient ID overlap detected for this fold")

    normal_train = train_df[train_df["label"] == 0]["patient_id"].tolist()
    abnormal_train = train_df[train_df["label"] == 1]["patient_id"].tolist()
    if not normal_train or not abnormal_train:
        raise FeatureExtractionError("Training fold is missing an entire class; cannot select both representatives")

    r_normal, normal_scores = select_representative(cache, normal_train, abnormal_train, train_ids, alpha)
    r_abnormal, abnormal_scores = select_representative(cache, abnormal_train, normal_train, train_ids, alpha)

    # Experiment A: classify every validation patient directly by distance to representatives.
    y_true, y_pred, y_score = [], [], []
    for _, row in val_df.iterrows():
        pid = row["patient_id"]
        d_norm = get_pairwise_emd(cache, pid, r_normal)
        d_abn = get_pairwise_emd(cache, pid, r_abnormal)
        y_true.append(int(row["label"]))
        y_pred.append(0 if d_norm < d_abn else 1)
        y_score.append(d_norm - d_abn)

    metrics_a, _ = compute_fold_metrics(np.array(y_true), np.array(y_pred), np.array(y_score))

    # Experiment B: [EMD(p, R_Normal), EMD(p, R_Abnormal)] features through the
    # frozen, unmodified StandardScaler -> ANOVA -> PCA -> SMOTE -> Classifier pipeline.
    def rep_features(pid: str) -> List[float]:
        return [get_pairwise_emd(cache, pid, r_normal), get_pairwise_emd(cache, pid, r_abnormal)]

    X_train = np.array([rep_features(pid) for pid in train_ids], dtype=np.float64)
    y_train = train_df["label"].to_numpy()
    X_val = np.array([rep_features(pid) for pid in val_ids], dtype=np.float64)
    y_val = val_df["label"].to_numpy()

    metrics_b: Dict[str, Dict[str, float]] = {}
    for clf_name, clf_params in classifiers.items():
        m, _, _, _ = run_single_fold_classifier(X_train, y_train, X_val, y_val, val_ids, clf_name, clf_params, classifier_eval_config, seed)
        metrics_b[clf_name] = m

    return {
        "metrics_a": metrics_a,
        "metrics_b": metrics_b,
        "r_normal": r_normal,
        "r_abnormal": r_abnormal,
        "normal_scores": normal_scores,
        "abnormal_scores": abnormal_scores,
        "train_ids": train_ids,
        "val_ids": val_ids,
    }


def load_fold_patient_table(features_root: str, repeat: int, fold: int) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Reads ONLY patient_id/label from the already-completed frozen feature-extraction
    fold CSVs, reusing the exact same 25 patient-level train/val splits (seed=42) --
    never the frozen 12/24/36-D EMD-to-healthy-pool feature columns themselves."""
    fold_dir = Path(features_root) / f"repeat_{repeat}" / f"fold_{fold}"
    train_path, val_path = fold_dir / "train_features.csv", fold_dir / "val_features.csv"
    if not train_path.exists() or not val_path.exists():
        raise FeatureExtractionError(f"Frozen fold feature files not found: {fold_dir}")
    train_df = pd.read_csv(train_path)[["patient_id", "label"]]
    val_df = pd.read_csv(val_path)[["patient_id", "label"]]
    return train_df, val_df


def run_ors_emd_representation(representation_name: str, config: Dict[str, Any]) -> Dict[str, Any]:
    rep_cfg = config["representations"][representation_name]
    bands_config = config["frequency_bands"]
    band_names = [b["name"] for b in bands_config]
    views = REPRESENTATION_VIEWS[representation_name]
    alpha = float(config.get("alpha", 0.5))
    seed = int(config.get("random_seed", 42))
    classifiers = config["classifier_params"]
    classifier_eval_config = {"feature_selection": config["feature_selection"], "smote": config["smote"]}

    patients_df = load_patient_universe(config["paths"]["excel_metadata"], config["paths"]["preprocessing_manifest"])
    view_paths = PATH_BUILDERS[representation_name](patients_df, config["paths"]["rgb_channels_dir"])

    logger.info(f"[{representation_name}] Computing per-patient band histograms for {len(view_paths)} patients ({len(views)} views x {len(band_names)} bands)...")
    all_hist = compute_all_histograms(view_paths, bands_config, views)

    logger.info(f"[{representation_name}] Building global pairwise EMD cache ({len(all_hist) * (len(all_hist) - 1) // 2} unique pairs)...")
    cache = build_global_pairwise_emd_cache(all_hist, views, band_names)
    emd_range = verify_emd_range(cache)
    logger.info(f"[{representation_name}] Pairwise EMD range: min={emd_range['min']:.4f} max={emd_range['max']:.4f} mean={emd_range['mean']:.4f}")

    output_dir = Path(rep_cfg["output_dir"])
    output_dir.mkdir(parents=True, exist_ok=True)

    per_fold_a: List[Dict[str, Any]] = []
    per_fold_b: List[Dict[str, Any]] = []
    representative_records: List[Dict[str, Any]] = []
    fold_audit_records: List[Dict[str, Any]] = []

    n_splits = int(config["cross_validation"]["n_splits"])
    n_repeats = int(config["cross_validation"]["n_repeats"])

    for repeat in range(n_repeats):
        for fold in range(n_splits):
            train_df, val_df = load_fold_patient_table(rep_cfg["frozen_features_root"], repeat, fold)

            train_ids_set = set(train_df["patient_id"])
            val_ids_set = set(val_df["patient_id"])
            fold_audit_records.append({
                "repeat": repeat, "fold": fold,
                "n_train": len(train_ids_set), "n_val": len(val_ids_set),
                "train_val_intersection_size": len(train_ids_set & val_ids_set),
            })

            result = run_ors_emd_fold(train_df, val_df, cache, alpha, classifiers, classifier_eval_config, seed)

            per_fold_a.append({"repeat": repeat, "fold": fold, "classifier": "ors_emd_representative", **result["metrics_a"]})
            for clf_name, m in result["metrics_b"].items():
                per_fold_b.append({"repeat": repeat, "fold": fold, "classifier": clf_name, **m})

            representative_records.append({
                "repeat": repeat, "fold": fold,
                "r_normal": result["r_normal"], "r_abnormal": result["r_abnormal"],
                "r_normal_d_composite": result["normal_scores"][result["r_normal"]]["d_composite"],
                "r_abnormal_d_composite": result["abnormal_scores"][result["r_abnormal"]]["d_composite"],
            })

            logger.info(f"[{representation_name}] repeat={repeat} fold={fold}: R_Normal={result['r_normal']} R_Abnormal={result['r_abnormal']}")

    audit_df = pd.DataFrame(fold_audit_records)
    if (audit_df["train_val_intersection_size"] != 0).any():
        raise FeatureExtractionError("Leakage audit failed: nonzero train/val patient-ID intersection in at least one fold")

    per_fold_a_df = pd.DataFrame(per_fold_a)
    per_fold_a_df.to_csv(output_dir / "experiment_a_per_fold_metrics.csv", index=False)
    aggregate_metrics(per_fold_a_df).to_csv(output_dir / "experiment_a_summary_metrics.csv", index=False)

    per_fold_b_df = pd.DataFrame(per_fold_b)
    per_fold_b_df.to_csv(output_dir / "experiment_b_per_fold_metrics.csv", index=False)
    aggregate_metrics(per_fold_b_df).to_csv(output_dir / "experiment_b_summary_metrics.csv", index=False)

    pd.DataFrame(representative_records).to_csv(output_dir / "representatives_per_fold.csv", index=False)
    audit_df.to_csv(output_dir / "leakage_audit.csv", index=False)

    manifest = {
        "representation": representation_name,
        "views": views,
        "n_patients": len(all_hist),
        "n_unique_pairs": len(cache),
        "emd_range": emd_range,
        "alpha": alpha,
        "leakage_audit_passed": True,
    }
    save_json(manifest, output_dir / "run_manifest.json")

    logger.info(f"[{representation_name}] ORS-EMD experiment complete -> {output_dir}")
    return {"per_fold_a": per_fold_a_df, "per_fold_b": per_fold_b_df, "manifest": manifest}


def run_ors_emd_experiment(config: Dict[str, Any]) -> Dict[str, Any]:
    seed_everything(int(config.get("random_seed", 42)))
    results = {}
    for representation_name in config["representations"]:
        logger.info(f"Starting ORS-EMD experiment for representation '{representation_name}'...")
        results[representation_name] = run_ors_emd_representation(representation_name, config)
    return results
