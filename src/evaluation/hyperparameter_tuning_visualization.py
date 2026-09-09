"""
Hyperparameter Tuning Study -- Publication-Quality Thesis Figures
======================================================================
Pure reporting layer over the already-completed pre-tuning (frozen on
main) and post-tuning (this study) evaluation outputs. Never re-runs
feature extraction, evaluation, or the nested-CV tuning search -- it only
reads existing outputs/evaluation/*/{summary_metrics,per_fold_metrics}.csv
and outputs/evaluation/*_tuned/best_hyperparameters.json files and renders
matplotlib figures from them, in PNG (>=300 dpi), vector PDF, and SVG.

Every plotted number is read directly from those CSV/JSON files at
render time -- nothing is invented, estimated, interpolated, smoothed,
or normalized. Statistical significance (Figure 3, the ROC-AUC delta in
Figure 6) is recomputed here from the raw per-fold metrics using the
same paired t-test / Wilcoxon methodology as the corrected technical
report, so the figures cannot silently drift from the report's numbers.

Colour palette: classifiers and pre/post conditions use the Okabe-Ito
colourblind-safe palette, chosen deliberately over the project's existing
CLASSIFIER_COLORS (which pairs green and red -- a common confusion pair
for red-green colour vision deficiency) because these are thesis-facing
figures. Representation colours (Baseline/Hybrid/RGB) reuse the existing
three-way-comparison palette (grey/blue/red) for visual continuity with
the earlier ablation-study figures; that combination does not rely on a
red-green distinction and remains colourblind-safe.
"""

from pathlib import Path
from statistics import mode as _stats_mode
from typing import Any, Dict, List, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

from src.core.exceptions import FeatureExtractionError
from src.utils.io_handler import load_json
from src.utils.logger import get_logger

logger = get_logger("hyperparameter_tuning_visualization")

plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 11,
        "axes.titlesize": 12,
        "axes.labelsize": 11,
        "legend.fontsize": 9.5,
        "figure.dpi": 300,
        "savefig.dpi": 300,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "savefig.facecolor": "white",
    }
)

CLASSIFIER_ORDER = ["decision_tree", "random_forest", "svm", "knn"]
DISPLAY_NAMES = {"decision_tree": "Decision Tree", "random_forest": "Random Forest", "svm": "SVM", "knn": "KNN"}
METRIC_LABELS = {
    "accuracy": "Accuracy",
    "precision": "Precision",
    "recall": "Recall (Sensitivity)",
    "specificity": "Specificity",
    "f1_score": "F1-Score",
    "roc_auc": "ROC-AUC",
    "balanced_accuracy": "Balanced Accuracy",
    "mcc": "MCC",
}
ALL_METRICS = list(METRIC_LABELS.keys())

# Okabe & Ito (2008) colourblind-safe palette.
CLASSIFIER_COLORS_CB = {
    "decision_tree": "#0072B2",  # blue
    "random_forest": "#009E73",  # bluish green
    "svm": "#E69F00",  # orange
    "knn": "#CC79A7",  # reddish purple
}
PRE_COLOR = "#0072B2"  # blue
POST_COLOR = "#D55E00"  # vermillion
SIG_COLOR = "#009E73"  # bluish green
NS_COLOR = "#B0B0B0"  # neutral grey

SAVE_FORMATS = ("png", "pdf", "svg")


def _savefig(fig, out_dir: Path, basename: str) -> List[Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = []
    for ext in SAVE_FORMATS:
        p = out_dir / f"{basename}.{ext}"
        fig.savefig(p, bbox_inches="tight")
        paths.append(p)
    plt.close(fig)
    return paths


def _bar_value_label(ax, bar, value: float, yerr: float = 0.0, fmt: str = "{:.3f}") -> None:
    """Places the value label clear of the error-bar whisker (if any), not just the bar top."""
    height = bar.get_height()
    va = "bottom" if height >= 0 else "top"
    pad = 0.02 * max(abs(height), 0.05)
    anchor = height + yerr + pad if height >= 0 else height - yerr - pad
    ax.text(bar.get_x() + bar.get_width() / 2, anchor, fmt.format(value), ha="center", va=va, fontsize=9)


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------


def load_summary(eval_dir: str) -> pd.DataFrame:
    path = Path(eval_dir) / "summary_metrics.csv"
    if not path.exists():
        raise FeatureExtractionError(f"Missing summary_metrics.csv at {path}")
    return pd.read_csv(path).set_index("classifier")


def load_per_fold(eval_dir: str) -> pd.DataFrame:
    path = Path(eval_dir) / "per_fold_metrics.csv"
    if not path.exists():
        raise FeatureExtractionError(f"Missing per_fold_metrics.csv at {path}")
    return pd.read_csv(path)


def load_best_hyperparameters(eval_dir: str) -> List[Dict[str, Any]]:
    path = Path(eval_dir) / "best_hyperparameters.json"
    if not path.exists():
        raise FeatureExtractionError(f"Missing best_hyperparameters.json at {path}")
    return load_json(path)


def verify_patient_counts(features_dir: str, expected: Dict[str, int]) -> Dict[str, Any]:
    """
    Independently re-derives total/normal/abnormal patient counts from a
    representation's fold-0 feature tables and compares them against the
    expected counts from the corrected technical report. Never silently
    corrects a mismatch -- returns the discrepancy for the caller to report.
    """
    fold_dir = Path(features_dir) / "repeat_0" / "fold_0"
    train_df = pd.read_csv(fold_dir / "train_features.csv")
    val_df = pd.read_csv(fold_dir / "val_features.csv")
    combined = pd.concat([train_df[["patient_id", "label"]], val_df[["patient_id", "label"]]])
    combined = combined.drop_duplicates("patient_id")

    actual = {
        "usable": int(combined["patient_id"].nunique()),
        "normal": int((combined["label"] == 0).sum()),
        "abnormal": int((combined["label"] == 1).sum()),
    }
    mismatches = {k: (expected[k], actual[k]) for k in ("usable", "normal", "abnormal") if expected[k] != actual[k]}
    return {"actual": actual, "expected": expected, "mismatches": mismatches}


# ---------------------------------------------------------------------------
# Statistical significance (recomputed from raw per-fold metrics)
# ---------------------------------------------------------------------------


def compute_significance_table(
    reps: List[Dict[str, Any]], classifiers: List[str], metrics: List[str], alpha: float
) -> pd.DataFrame:
    """
    Recomputes, per (representation, classifier, metric), the paired
    t-test and Wilcoxon signed-rank test of tuned vs untuned per-fold
    scores across the 25 matched CV folds. A comparison counts as
    significant if either test's p-value is below `alpha` (matching the
    corrected technical report's methodology exactly).
    """
    rows = []
    for rep in reps:
        pre_fold = load_per_fold(rep["pre_dir"])
        post_fold = load_per_fold(rep["post_dir"])
        for clf in classifiers:
            pre_c = pre_fold[pre_fold.classifier == clf].sort_values(["repeat", "fold"]).reset_index(drop=True)
            post_c = post_fold[post_fold.classifier == clf].sort_values(["repeat", "fold"]).reset_index(drop=True)
            for metric in metrics:
                pv, qv = pre_c[metric].to_numpy(), post_c[metric].to_numpy()
                mask = ~(np.isnan(pv) | np.isnan(qv))
                pv, qv = pv[mask], qv[mask]
                t_p = stats.ttest_rel(qv, pv).pvalue
                try:
                    w_p = stats.wilcoxon(qv, pv).pvalue
                except ValueError:
                    w_p = float("nan")
                significant = bool((t_p < alpha) or (not np.isnan(w_p) and w_p < alpha))
                rows.append(
                    {
                        "representation": rep["name"],
                        "classifier": clf,
                        "metric": metric,
                        "delta": float(np.mean(qv - pv)),
                        "t_p": t_p,
                        "w_p": w_p,
                        "significant": significant,
                    }
                )
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Figure 1 -- Final thesis model: before vs after tuning
# ---------------------------------------------------------------------------


def generate_final_model_before_after(
    pre_summary: pd.DataFrame, post_summary: pd.DataFrame, classifier: str, label: str, out_dir: Path
) -> List[Path]:
    metrics = ["roc_auc", "mcc", "balanced_accuracy", "recall", "specificity"]
    fig, axes = plt.subplots(1, len(metrics), figsize=(15, 4.2))

    for ax, metric in zip(axes, metrics):
        pre_v = pre_summary.loc[classifier, f"{metric}_mean"]
        post_v = post_summary.loc[classifier, f"{metric}_mean"]
        pre_sd = pre_summary.loc[classifier, f"{metric}_std"]
        post_sd = post_summary.loc[classifier, f"{metric}_std"]
        bars = ax.bar(["Before", "After"], [pre_v, post_v], yerr=[pre_sd, post_sd], capsize=5, color=[PRE_COLOR, POST_COLOR], edgecolor="black", linewidth=0.7, width=0.55)
        for bar, v, sd in zip(bars, [pre_v, post_v], [pre_sd, post_sd]):
            _bar_value_label(ax, bar, v, yerr=sd)
        lo = min(0, pre_v - pre_sd, post_v - post_sd) - 0.05
        hi = max(pre_v + pre_sd, post_v + post_sd) + 0.08
        ax.set_ylim(lo, hi)
        ax.set_title(METRIC_LABELS[metric], fontweight="bold", fontsize=11)
        ax.axhline(0, color="black", linewidth=0.6)
        delta = post_v - pre_v
        ax.text(0.5, hi - 0.02, f"Δ = {delta:+.3f}", ha="center", va="top", fontsize=9, transform=ax.get_yaxis_transform(), color="#333333")

    fig.suptitle(f"{label}: Hyperparameter Tuning Before vs After\n(mean ± SD across 25 CV folds)", fontweight="bold", y=1.06, fontsize=13)
    fig.tight_layout()
    return _savefig(fig, out_dir, "fig1_final_model_before_after")


# ---------------------------------------------------------------------------
# Figure 2 -- KNN ROC-AUC across representations, pre vs post
# ---------------------------------------------------------------------------


def generate_representation_roc_auc_comparison(
    reps: List[Dict[str, Any]], classifier: str, out_dir: Path
) -> List[Path]:
    fig, ax = plt.subplots(figsize=(8, 5.5))
    names = [r["name"] for r in reps]
    x = np.arange(len(names))
    width = 0.32

    pre_vals, pre_sds, post_vals, post_sds = [], [], [], []
    for rep in reps:
        pre_s = load_summary(rep["pre_dir"])
        post_s = load_summary(rep["post_dir"])
        pre_vals.append(pre_s.loc[classifier, "roc_auc_mean"])
        pre_sds.append(pre_s.loc[classifier, "roc_auc_std"])
        post_vals.append(post_s.loc[classifier, "roc_auc_mean"])
        post_sds.append(post_s.loc[classifier, "roc_auc_std"])

    bars_pre = ax.bar(x - width / 2, pre_vals, width, yerr=pre_sds, capsize=4, label="Before tuning", color=PRE_COLOR, edgecolor="black", linewidth=0.7)
    bars_post = ax.bar(x + width / 2, post_vals, width, yerr=post_sds, capsize=4, label="After tuning", color=POST_COLOR, edgecolor="black", linewidth=0.7)
    for bar, v, sd in zip(bars_pre, pre_vals, pre_sds):
        _bar_value_label(ax, bar, v, yerr=sd)
    for bar, v, sd in zip(bars_post, post_vals, post_sds):
        _bar_value_label(ax, bar, v, yerr=sd)

    ax.set_xticks(x)
    ax.set_xticklabels(names)
    ax.set_ylabel("ROC-AUC (mean ± SD, 25 CV folds)")
    ax.set_ylim(0, 0.95)
    ax.set_title(f"{DISPLAY_NAMES[classifier]} ROC-AUC Across Fundus Feature Representations", fontweight="bold")
    ax.legend(loc="upper left")
    fig.tight_layout()
    return _savefig(fig, out_dir, "fig2_representation_roc_auc_comparison")


# ---------------------------------------------------------------------------
# Figure 3 -- Statistical significance outcome summary
# ---------------------------------------------------------------------------


def generate_significance_outcome_summary(sig_table: pd.DataFrame, reps: List[Dict[str, Any]], out_dir: Path) -> List[Path]:
    n_total = len(sig_table)
    n_sig = int(sig_table["significant"].sum())
    n_ns = n_total - n_sig

    fig, (ax_pie, ax_bar) = plt.subplots(1, 2, figsize=(11, 5))

    ax_pie.pie(
        [n_sig, n_ns],
        labels=[f"Significant\n({n_sig})", f"Not significant\n({n_ns})"],
        colors=[SIG_COLOR, NS_COLOR],
        autopct=lambda p: f"{p:.1f}%",
        startangle=90,
        wedgeprops={"edgecolor": "white", "linewidth": 1.5},
        textprops={"fontsize": 10},
    )
    ax_pie.set_title(f"Overall Outcome\n({n_total} classifier × representation × metric comparisons)", fontweight="bold", fontsize=11)

    rep_names = [r["name"] for r in reps]
    sig_counts = [int(sig_table[(sig_table.representation == n) & (sig_table.significant)].shape[0]) for n in rep_names]
    ns_counts = [int(sig_table[(sig_table.representation == n) & (~sig_table.significant)].shape[0]) for n in rep_names]
    x = np.arange(len(rep_names))
    b1 = ax_bar.bar(x, sig_counts, label="Significant", color=SIG_COLOR, edgecolor="black", linewidth=0.7)
    b2 = ax_bar.bar(x, ns_counts, bottom=sig_counts, label="Not significant", color=NS_COLOR, edgecolor="black", linewidth=0.7)
    for i, (s, n) in enumerate(zip(sig_counts, ns_counts)):
        if s > 0:
            ax_bar.text(i, s / 2, str(s), ha="center", va="center", fontsize=9, color="white", fontweight="bold")
        ax_bar.text(i, s + n / 2, str(n), ha="center", va="center", fontsize=9, color="#333333")
    ax_bar.set_xticks(x)
    ax_bar.set_xticklabels(rep_names)
    ax_bar.set_ylabel(f"Comparisons out of {len(CLASSIFIER_ORDER) * len(sig_table['metric'].unique())} per representation")
    ax_bar.set_title("Breakdown by Representation", fontweight="bold", fontsize=11)
    ax_bar.legend(loc="upper right")

    fig.suptitle("Hyperparameter Tuning Outcome: Statistical Significance Summary", fontweight="bold", y=1.02, fontsize=13)
    fig.tight_layout()
    return _savefig(fig, out_dir, "fig3_significance_outcome_summary"), {"n_total": n_total, "n_significant": n_sig, "n_not_significant": n_ns}


# ---------------------------------------------------------------------------
# Figure 4 -- Computational cost
# ---------------------------------------------------------------------------


def generate_computational_cost_chart(
    fits: Dict[str, int], tuning_runtime_minutes: Dict[str, float], out_dir: Path
) -> List[Path]:
    fig, (ax_fits, ax_runtime) = plt.subplots(1, 2, figsize=(11.5, 5))

    labels = ["Untuned\npipeline", "Hyperparameter\ntuning"]
    values = [fits["untuned"], fits["tuned"]]
    bars = ax_fits.bar(labels, values, color=[PRE_COLOR, POST_COLOR], edgecolor="black", linewidth=0.7, width=0.55)
    for bar, v in zip(bars, values):
        ax_fits.text(bar.get_x() + bar.get_width() / 2, v + max(values) * 0.015, f"{v:,}", ha="center", fontweight="bold", fontsize=10)
    multiplier = values[1] / values[0]
    ax_fits.text(0.5, max(values) * 1.12, f"{multiplier:.0f}× increase", ha="center", transform=ax_fits.transData, fontsize=11, fontweight="bold", color="#333333")
    ax_fits.set_ylabel("Classifier fits performed (per representation)")
    ax_fits.set_title("Model-Fitting Cost", fontweight="bold")
    ax_fits.set_ylim(0, max(values) * 1.25)

    reps = list(tuning_runtime_minutes.keys())
    runtimes = [tuning_runtime_minutes[r] for r in reps]
    bars_r = ax_runtime.bar(reps, runtimes, color=POST_COLOR, edgecolor="black", linewidth=0.7)
    for bar, v in zip(bars_r, runtimes):
        ax_runtime.text(bar.get_x() + bar.get_width() / 2, v + max(runtimes) * 0.02, f"{v:.2f} min", ha="center", fontweight="bold", fontsize=9.5)
    ax_runtime.set_ylabel("Wall-clock time (minutes)")
    ax_runtime.set_title("Nested-CV Tuning Runtime\n(untuned pipeline completes in well under a\nminute per representation and was not\nseparately logged, so it is not shown here)", fontsize=9.5, fontweight="bold")
    ax_runtime.set_ylim(0, max(runtimes) * 1.3)
    plt.setp(ax_runtime.get_xticklabels(), rotation=15, ha="right")

    fig.suptitle("Computational Cost: Untuned Pipeline vs Hyperparameter Tuning", fontweight="bold", y=1.03, fontsize=13)
    fig.tight_layout()
    return _savefig(fig, out_dir, "fig4_computational_cost")


# ---------------------------------------------------------------------------
# Figure 5 -- Recall vs specificity trade-off
# ---------------------------------------------------------------------------


def generate_recall_specificity_tradeoff(reps: List[Dict[str, Any]], classifiers: List[str], out_dir: Path) -> List[Path]:
    fig, axes = plt.subplots(len(reps), 2, figsize=(11, 4 * len(reps)))
    if len(reps) == 1:
        axes = axes.reshape(1, 2)

    for row, rep in enumerate(reps):
        pre_s = load_summary(rep["pre_dir"])
        post_s = load_summary(rep["post_dir"])
        for col, metric in enumerate(["recall", "specificity"]):
            ax = axes[row, col]
            x = np.arange(len(classifiers))
            width = 0.32
            pre_vals = [pre_s.loc[c, f"{metric}_mean"] for c in classifiers]
            post_vals = [post_s.loc[c, f"{metric}_mean"] for c in classifiers]
            bars_pre = ax.bar(x - width / 2, pre_vals, width, label="Before", color=PRE_COLOR, edgecolor="black", linewidth=0.6)
            bars_post = ax.bar(x + width / 2, post_vals, width, label="After", color=POST_COLOR, edgecolor="black", linewidth=0.6)
            for bar, v in zip(bars_pre, pre_vals):
                ax.text(bar.get_x() + bar.get_width() / 2, v + 0.015, f"{v:.2f}", ha="center", fontsize=7.5)
            for bar, v in zip(bars_post, post_vals):
                ax.text(bar.get_x() + bar.get_width() / 2, v + 0.015, f"{v:.2f}", ha="center", fontsize=7.5)
            ax.set_xticks(x)
            ax.set_xticklabels([DISPLAY_NAMES[c] for c in classifiers], fontsize=9)
            ax.set_ylim(0, 1.05)
            ax.set_ylabel(METRIC_LABELS[metric], fontsize=9.5)
            ax.set_title(f"{rep['name']}: {METRIC_LABELS[metric]}", fontsize=10, fontweight="bold")
            if row == 0 and col == 0:
                ax.legend(loc="upper right", fontsize=8)

    fig.suptitle("Recall vs Specificity Trade-off: Before vs After Tuning", fontweight="bold", y=1.005, fontsize=13)
    fig.tight_layout()
    return _savefig(fig, out_dir, "fig5_recall_specificity_tradeoff")


# ---------------------------------------------------------------------------
# Figure 6 -- ROC-AUC improvement heatmap
# ---------------------------------------------------------------------------


def generate_roc_auc_improvement_heatmap(reps: List[Dict[str, Any]], classifiers: List[str], out_dir: Path) -> List[Path]:
    mat = np.zeros((len(reps), len(classifiers)))
    for i, rep in enumerate(reps):
        pre_s = load_summary(rep["pre_dir"])
        post_s = load_summary(rep["post_dir"])
        for j, clf in enumerate(classifiers):
            mat[i, j] = post_s.loc[clf, "roc_auc_mean"] - pre_s.loc[clf, "roc_auc_mean"]

    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    vmax = max(abs(mat.min()), abs(mat.max()))
    im = ax.imshow(mat, cmap="RdBu_r", vmin=-vmax, vmax=vmax, aspect="auto")
    ax.set_xticks(range(len(classifiers)))
    ax.set_xticklabels([DISPLAY_NAMES[c] for c in classifiers])
    ax.set_yticks(range(len(reps)))
    ax.set_yticklabels([r["name"] for r in reps])
    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            color = "white" if abs(mat[i, j]) > vmax * 0.6 else "black"
            ax.text(j, i, f"{mat[i, j]:+.3f}", ha="center", va="center", fontsize=10, color=color)
    fig.colorbar(im, ax=ax, label="ROC-AUC change (Post − Pre)", fraction=0.046, pad=0.04)
    ax.set_title("ROC-AUC Improvement from Hyperparameter Tuning", fontweight="bold")
    fig.tight_layout()
    return _savefig(fig, out_dir, "fig6_roc_auc_improvement_heatmap")


# ---------------------------------------------------------------------------
# Figure 7 -- Best (modal) hyperparameters selected
# ---------------------------------------------------------------------------


def _param_mode(values: List[Any]) -> Any:
    hashable = [v if not isinstance(v, list) else tuple(v) for v in values]
    try:
        return _stats_mode(hashable)
    except Exception:
        return max(set(hashable), key=hashable.count)


# Parameters excluded from the modal-hyperparameters table because they were
# never actually searched (each has exactly one fixed value in the search
# space: random_state is injected for reproducibility, not sampled; SVM's
# probability is fixed to [true] in configs/evaluation/hyperparameter_search_space.yaml).
# Matches the corrected technical report's own convention of only listing
# genuinely searched hyperparameters.
_NON_SEARCHED_PARAMS = {"random_state", "probability"}


def compute_modal_hyperparameters(reps: List[Dict[str, Any]], classifiers: List[str]) -> Dict[str, Dict[str, Dict[str, Any]]]:
    """For every (classifier, representation), returns the mode of each searched
    hyperparameter (including ANOVA k) across all 25 outer-CV folds."""
    result: Dict[str, Dict[str, Dict[str, Any]]] = {c: {} for c in classifiers}
    for rep in reps:
        records = load_best_hyperparameters(rep["post_dir"])
        for clf in classifiers:
            clf_records = [r for r in records if r["classifier"] == clf]
            param_keys = [k for k in clf_records[0]["classifier_params"].keys() if k not in _NON_SEARCHED_PARAMS]
            modal = {"anova_k": _param_mode([r["anova_k"] for r in clf_records])}
            for key in param_keys:
                modal[key] = _param_mode([r["classifier_params"][key] for r in clf_records])
            result[clf][rep["name"]] = modal
    return result


def generate_best_hyperparameters_table(modal: Dict[str, Dict[str, Dict[str, Any]]], classifiers: List[str], reps: List[Dict[str, Any]], out_dir: Path) -> List[Path]:
    rep_names = [r["name"] for r in reps]
    fig, axes = plt.subplots(len(classifiers), 1, figsize=(13, 3.1 * len(classifiers)))

    for ax, clf in zip(axes, classifiers):
        param_keys = [k for k in modal[clf][rep_names[0]].keys()]
        columns = ["Representation"] + param_keys
        cell_text = []
        for rep_name in rep_names:
            row = [rep_name] + [str(modal[clf][rep_name][k]) for k in param_keys]
            cell_text.append(row)

        ax.axis("off")
        tbl = ax.table(cellText=cell_text, colLabels=columns, cellLoc="center", loc="center")
        tbl.auto_set_font_size(False)
        tbl.set_fontsize(10.5)
        tbl.auto_set_column_width(col=list(range(len(columns))))
        tbl.scale(1, 2.1)
        for (r, c), cell in tbl.get_celld().items():
            cell.set_edgecolor("#999999")
            if r == 0:
                cell.set_facecolor("#0072B2")
                cell.set_text_props(color="white", fontweight="bold")
            else:
                cell.set_facecolor("#F5F5F5" if r % 2 == 0 else "white")
        ax.set_title(f"{DISPLAY_NAMES[clf]}: Modal Hyperparameters (mode across 25 outer CV folds)", fontweight="bold", fontsize=12, pad=10)

    fig.suptitle("Best Hyperparameters Selected by Nested-CV Search", fontweight="bold", y=1.005, fontsize=15)
    fig.tight_layout()
    return _savefig(fig, out_dir, "fig7_best_hyperparameters_table")


# ---------------------------------------------------------------------------
# Orchestration
# ---------------------------------------------------------------------------


def run_hyperparameter_tuning_visualization(config: Dict[str, Any]) -> Dict[str, Any]:
    reps = config["representations"]
    classifiers = config["classifiers"]
    out_dir = Path(config["output_dir"])
    final_rep_name = config["final_model"]["representation"]
    final_clf = config["final_model"]["classifier"]

    final_rep = next(r for r in reps if r["name"] == final_rep_name)

    validation: Dict[str, Any] = {"patient_counts": []}
    for rep in reps:
        v = verify_patient_counts(rep["features_dir"], config["expected_patient_counts"])
        v["representation"] = rep["name"]
        validation["patient_counts"].append(v)
        if v["mismatches"]:
            logger.warning(f"Patient-count mismatch for {rep['name']}: {v['mismatches']}")

    generated: List[Path] = []

    pre_final = load_summary(final_rep["pre_dir"])
    post_final = load_summary(final_rep["post_dir"])
    generated += generate_final_model_before_after(pre_final, post_final, final_clf, f"{final_rep_name} + {DISPLAY_NAMES[final_clf]} (Final Thesis Model)", out_dir)

    generated += generate_representation_roc_auc_comparison(reps, final_clf, out_dir)

    sig_table = compute_significance_table(reps, classifiers, config["significance_metrics"], config["significance_alpha"])
    sig_table.to_csv(out_dir / "significance_table_recomputed.csv", index=False)
    fig3_paths, sig_counts = generate_significance_outcome_summary(sig_table, reps, out_dir)
    generated += fig3_paths
    validation["significance"] = sig_counts

    generated += generate_computational_cost_chart(config["fits_per_representation"], config["tuning_runtime_minutes"], out_dir)
    generated += generate_recall_specificity_tradeoff(reps, classifiers, out_dir)
    generated += generate_roc_auc_improvement_heatmap(reps, classifiers, out_dir)

    modal = compute_modal_hyperparameters(reps, classifiers)
    generated += generate_best_hyperparameters_table(modal, classifiers, reps, out_dir)

    logger.info(f"Generated {len(generated)} file(s) (figures 1-7, {len(SAVE_FORMATS)} formats each, plus recomputed significance table) under {out_dir}")
    return {"generated_files": generated, "validation": validation, "significance_table": sig_table}
