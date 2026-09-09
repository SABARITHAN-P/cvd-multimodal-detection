"""
Fundus Evaluation: Publication-Quality Visualization & Formatted Tables
==========================================================================
Pure reporting layer on top of the already-computed evaluation outputs in
outputs/evaluation/fundus/ (per_fold_metrics.csv, summary_metrics.csv,
confusion_matrix.csv, predictions.csv, roc_curve_data.csv). Does not modify,
re-run, or alter any metric calculation, preprocessing, or classifier
training -- it only reads those existing CSVs and renders matplotlib
figures/tables from them.

The one exception is feature importance (Decision Tree / Random Forest
only): the real evaluation pipeline applies PCA before the classifier, so
the fitted models' `feature_importances_` are expressed over unnamed PCA
components, not the 12 named FFT-EMD features. To produce a ranked
per-feature importance chart, this module performs a separate diagnostic
fit -- StandardScaler -> optional ANOVA -> Classifier, deliberately
skipping PCA -- using the same real Phase 1 fold data and the same
classifier hyperparameters. This is an independent analysis for reporting
purposes only; it does not touch, replace, or feed back into the actual
evaluation results.
"""

from pathlib import Path
from typing import Any, Dict, List

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import precision_recall_fscore_support
from sklearn.preprocessing import StandardScaler

from src.classifiers.classifier_factory import build_classifier
from src.core.exceptions import FeatureExtractionError
from src.evaluation.cross_validation import iter_fold_dirs, load_fold_features
from src.feature_selection.shared.anova_selector import AnovaFeatureSelector
from src.utils.config_parser import load_yaml_config
from src.utils.io_handler import load_json, save_json
from src.utils.logger import get_logger

logger = get_logger("fundus_visualization")

plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 11,
        "axes.titlesize": 13,
        "axes.labelsize": 11,
        "figure.dpi": 300,
        "savefig.dpi": 300,
    }
)

CLASSIFIER_ORDER = ["decision_tree", "random_forest", "svm", "knn"]
DISPLAY_NAMES = {
    "decision_tree": "Decision Tree",
    "random_forest": "Random Forest",
    "svm": "SVM",
    "knn": "KNN",
}
CLASSIFIER_COLORS = {
    "decision_tree": "#1f77b4",
    "random_forest": "#2ca02c",
    "svm": "#d62728",
    "knn": "#9467bd",
}
METRIC_ORDER = ["accuracy", "precision", "recall", "specificity", "f1_score", "roc_auc", "balanced_accuracy"]
METRIC_LABELS = {
    "accuracy": "Accuracy",
    "precision": "Precision",
    "recall": "Recall",
    "specificity": "Specificity",
    "f1_score": "F1-score",
    "roc_auc": "ROC-AUC",
    "balanced_accuracy": "Balanced Accuracy",
}
FEATURE_IMPORTANCE_CLASSIFIERS = ("decision_tree", "random_forest")
CLASS_LABELS = {0: "Normal", 1: "Abnormal"}


def _ordered(df: pd.DataFrame) -> pd.DataFrame:
    """Returns df's rows ordered by CLASSIFIER_ORDER (only classifiers present)."""
    present = [c for c in CLASSIFIER_ORDER if c in set(df["classifier"])]
    return df.set_index("classifier").loc[present].reset_index()


# ---------------------------------------------------------------------------
# A. Summary metrics table
# ---------------------------------------------------------------------------


def generate_summary_table(summary_df: pd.DataFrame, out_path: Path) -> Path:
    summary_df = _ordered(summary_df)

    # Each of the 7 metric columns holds its mean value; the two trailing summary
    # columns give the "Mean +/- SD" and "95% CI" detail for the headline metric
    # (Accuracy) so that formatting is shown once, not duplicated in every cell.
    columns = ["Classifier"] + [METRIC_LABELS[m] for m in METRIC_ORDER] + ["Accuracy: Mean ± SD", "Accuracy: 95% CI"]
    rows = []
    for _, row in summary_df.iterrows():
        cells = [DISPLAY_NAMES[row["classifier"]]]
        for metric in METRIC_ORDER:
            cells.append(f"{row[f'{metric}_mean']:.3f}")
        cells.append(f"{row['accuracy_mean']:.3f} ± {row['accuracy_std']:.3f}")
        cells.append(f"[{row['accuracy_ci_lower']:.3f}, {row['accuracy_ci_upper']:.3f}]")
        rows.append(cells)

    fig, ax = plt.subplots(figsize=(2.1 * len(columns), 0.9 + 0.55 * len(rows)))
    ax.axis("off")
    table = ax.table(cellText=rows, colLabels=columns, loc="center", cellLoc="center")
    table.auto_set_font_size(False)
    table.set_fontsize(10)
    table.scale(1.0, 2.1)
    table.auto_set_column_width(col=list(range(len(columns))))
    for col_idx in range(len(columns)):
        table[0, col_idx].set_facecolor("#2c3e50")
        table[0, col_idx].set_text_props(color="white", fontweight="bold")
    for row_idx in range(1, len(rows) + 1):
        for col_idx in range(len(columns)):
            table[row_idx, col_idx].set_facecolor("#f2f2f2" if row_idx % 2 == 0 else "white")

    ax.set_title(
        "Fundus Phase 2: Classical ML Evaluation Summary\n(Repeated Stratified 5x5 Patient-Level Cross-Validation, 25 folds)",
        fontweight="bold",
        pad=20,
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out_path


# ---------------------------------------------------------------------------
# B. Confusion matrix heatmaps
# ---------------------------------------------------------------------------


def generate_confusion_matrix_heatmaps(confusion_df: pd.DataFrame, out_dir: Path) -> List[Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    saved = []

    aggregated = confusion_df.groupby("classifier")[["tn", "fp", "fn", "tp"]].sum().reset_index()

    for _, row in aggregated.iterrows():
        classifier = row["classifier"]
        if classifier not in CLASSIFIER_ORDER:
            continue
        cm = np.array([[row["tn"], row["fp"]], [row["fn"], row["tp"]]])

        fig, ax = plt.subplots(figsize=(5.5, 5))
        im = ax.imshow(cm, cmap="Blues")
        ax.set_xticks([0, 1])
        ax.set_yticks([0, 1])
        ax.set_xticklabels([CLASS_LABELS[0], CLASS_LABELS[1]])
        ax.set_yticklabels([CLASS_LABELS[0], CLASS_LABELS[1]])
        ax.set_xlabel("Predicted")
        ax.set_ylabel("Actual")
        ax.set_title(f"Confusion Matrix: {DISPLAY_NAMES[classifier]}\n(aggregated across all 25 CV folds)", fontweight="bold")

        max_val = cm.max()
        for i in range(2):
            for j in range(2):
                color = "white" if cm[i, j] > max_val / 2 else "black"
                ax.text(j, i, str(int(cm[i, j])), ha="center", va="center", color=color, fontsize=16, fontweight="bold")

        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        out_path = out_dir / f"confusion_matrix_{classifier}.png"
        fig.savefig(out_path, dpi=300, bbox_inches="tight")
        plt.close(fig)
        saved.append(out_path)

    return saved


# ---------------------------------------------------------------------------
# C. ROC curve comparison
# ---------------------------------------------------------------------------


def generate_roc_curve_comparison(roc_curve_df: pd.DataFrame, summary_df: pd.DataFrame, out_path: Path) -> Path:
    summary_lookup = summary_df.set_index("classifier")["roc_auc_mean"].to_dict()
    line_styles = {"decision_tree": "-", "random_forest": "--", "svm": "-.", "knn": ":"}
    mean_fpr = np.linspace(0.0, 1.0, 100)

    fig, ax = plt.subplots(figsize=(7, 7))
    for classifier in CLASSIFIER_ORDER:
        group = roc_curve_df[roc_curve_df["classifier"] == classifier]
        if group.empty:
            continue
        interpolated = []
        for (_, _), fold_group in group.groupby(["repeat", "fold"]):
            fold_group = fold_group.sort_values("fpr")
            tpr_interp = np.interp(mean_fpr, fold_group["fpr"], fold_group["tpr"])
            tpr_interp[0] = 0.0
            interpolated.append(tpr_interp)
        if not interpolated:
            continue
        mean_tpr = np.mean(interpolated, axis=0)
        mean_tpr[-1] = 1.0
        auc_value = summary_lookup.get(classifier, float("nan"))

        ax.plot(
            mean_fpr,
            mean_tpr,
            label=f"{DISPLAY_NAMES[classifier]} (AUC = {auc_value:.3f})",
            color=CLASSIFIER_COLORS[classifier],
            linestyle=line_styles[classifier],
            linewidth=2,
        )

    ax.plot([0, 1], [0, 1], linestyle="--", color="gray", linewidth=1, label="Chance (AUC = 0.500)")
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title("ROC Curve Comparison Across Classifiers\n(mean curve across 25 CV folds)", fontweight="bold")
    ax.legend(loc="lower right", fontsize=9.5)
    ax.set_xlim([0.0, 1.0])
    ax.set_ylim([0.0, 1.0])

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out_path


# ---------------------------------------------------------------------------
# D. Per-metric bar charts
# ---------------------------------------------------------------------------


def generate_bar_charts(summary_df: pd.DataFrame, out_dir: Path) -> List[Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    summary_df = _ordered(summary_df)
    saved = []

    for metric in METRIC_ORDER:
        fig, ax = plt.subplots(figsize=(7, 5.5))
        classifiers = summary_df["classifier"].tolist()
        means = summary_df[f"{metric}_mean"].to_numpy()
        stds = summary_df[f"{metric}_std"].to_numpy()
        colors = [CLASSIFIER_COLORS[c] for c in classifiers]
        labels = [DISPLAY_NAMES[c] for c in classifiers]

        bars = ax.bar(labels, means, yerr=stds, capsize=6, color=colors, edgecolor="black", linewidth=0.8)
        for bar, mean_val, std_val in zip(bars, means, stds):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() + std_val + 0.03,
                f"{mean_val:.3f}",
                ha="center",
                va="bottom",
                fontsize=10,
                fontweight="bold",
            )

        ax.set_ylabel(METRIC_LABELS[metric])
        ax.set_ylim(0, 1.15)
        ax.set_title(f"{METRIC_LABELS[metric]} by Classifier\n(mean ± SD across 25 CV folds)", fontweight="bold")

        out_path = out_dir / f"{metric.replace('_score', '')}_comparison.png"
        fig.savefig(out_path, dpi=300, bbox_inches="tight")
        plt.close(fig)
        saved.append(out_path)

    return saved


# ---------------------------------------------------------------------------
# E. Radar chart
# ---------------------------------------------------------------------------


def generate_radar_chart(summary_df: pd.DataFrame, out_path: Path) -> Path:
    summary_df = _ordered(summary_df)
    n_metrics = len(METRIC_ORDER)
    angles = np.linspace(0, 2 * np.pi, n_metrics, endpoint=False).tolist()
    angles += angles[:1]

    fig, ax = plt.subplots(figsize=(7.5, 7.5), subplot_kw={"projection": "polar"})
    for _, row in summary_df.iterrows():
        classifier = row["classifier"]
        values = [row[f"{m}_mean"] for m in METRIC_ORDER]
        values += values[:1]
        ax.plot(angles, values, color=CLASSIFIER_COLORS[classifier], linewidth=2, label=DISPLAY_NAMES[classifier])
        ax.fill(angles, values, color=CLASSIFIER_COLORS[classifier], alpha=0.08)

    ax.set_xticks(angles[:-1])
    ax.set_xticklabels([METRIC_LABELS[m] for m in METRIC_ORDER])
    ax.set_ylim(0, 1)
    ax.set_title("Overall Performance Comparison (Radar Chart)", fontweight="bold", pad=30)
    ax.legend(loc="upper right", bbox_to_anchor=(1.3, 1.1), fontsize=9.5)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out_path


# ---------------------------------------------------------------------------
# F. Feature importance (Decision Tree / Random Forest only)
# ---------------------------------------------------------------------------


def _compute_mean_feature_importance(config: Dict[str, Any], classifier_name: str) -> pd.Series:
    """
    Diagnostic-only re-fit: StandardScaler -> optional ANOVA -> Classifier
    (PCA deliberately skipped -- see module docstring), on the real Phase 1
    fold training data, averaged across all folds. Does not use or affect
    the actual evaluation results.
    """
    features_root = config["paths"]["features_root"]
    fold_dirs = iter_fold_dirs(features_root)

    clf_cfg = next((c for c in config["classifiers"] if c["name"] == classifier_name), None)
    if clf_cfg is None:
        raise FeatureExtractionError(f"Classifier '{classifier_name}' not found in config")

    anova_cfg = config.get("feature_selection", {}).get("anova", {})
    feature_names: List[str] = []
    importances = []

    for fold_dir in fold_dirs:
        X_train, y_train, _, _, names = load_fold_features(fold_dir)
        feature_names = names

        scaler = StandardScaler()
        X_train_t = scaler.fit_transform(X_train)

        selected_indices = np.arange(X_train_t.shape[1])
        if anova_cfg.get("enabled", False):
            selector = AnovaFeatureSelector(load_yaml_config(anova_cfg["config_path"]))
            X_train_t = selector.fit_transform(X_train_t, y_train)
            selected_indices = selector.selected_indices_

        classifier = build_classifier(classifier_name, clf_cfg.get("params", {}))
        classifier.fit(X_train_t, y_train)

        full_importance = np.zeros(len(feature_names))
        full_importance[selected_indices] = classifier.feature_importances_
        importances.append(full_importance)

    mean_importance = np.mean(importances, axis=0)
    return pd.Series(mean_importance, index=feature_names).sort_values(ascending=False)


def generate_feature_importance_charts(config: Dict[str, Any], out_dir: Path) -> List[Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    saved = []

    configured_names = {c["name"] for c in config["classifiers"]}
    for classifier_name in FEATURE_IMPORTANCE_CLASSIFIERS:
        if classifier_name not in configured_names:
            continue

        importance_series = _compute_mean_feature_importance(config, classifier_name)

        fig, ax = plt.subplots(figsize=(8, 6))
        ordered = importance_series.sort_values(ascending=True)
        ax.barh(ordered.index, ordered.values, color=CLASSIFIER_COLORS[classifier_name], edgecolor="black", linewidth=0.6)
        ax.set_xlabel("Mean Feature Importance (across 25 CV folds)")
        ax.set_title(
            f"Feature Importance: {DISPLAY_NAMES[classifier_name]}\n"
            f"(StandardScaler -> ANOVA -> Classifier, PCA excluded for named-feature attribution)",
            fontweight="bold",
        )
        for i, value in enumerate(ordered.values):
            ax.text(value, i, f" {value:.3f}", va="center", fontsize=9)

        out_path = out_dir / f"feature_importance_{classifier_name}.png"
        fig.savefig(out_path, dpi=300, bbox_inches="tight")
        plt.close(fig)
        saved.append(out_path)
        logger.info(f"Feature importance ({classifier_name}) top feature: {importance_series.index[0]} ({importance_series.iloc[0]:.4f})")

    return saved


# ---------------------------------------------------------------------------
# G. Classification report tables
# ---------------------------------------------------------------------------


def generate_classification_report_tables(predictions_df: pd.DataFrame, out_dir: Path) -> List[Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    saved = []

    for classifier in CLASSIFIER_ORDER:
        subset = predictions_df[predictions_df["classifier"] == classifier]
        if subset.empty:
            continue

        precision, recall, f1, support = precision_recall_fscore_support(
            subset["y_true"], subset["y_pred"], labels=[0, 1], zero_division=0
        )

        columns = ["Class", "Precision", "Recall", "F1-score", "Support"]
        rows = [
            [CLASS_LABELS[0], f"{precision[0]:.3f}", f"{recall[0]:.3f}", f"{f1[0]:.3f}", str(int(support[0]))],
            [CLASS_LABELS[1], f"{precision[1]:.3f}", f"{recall[1]:.3f}", f"{f1[1]:.3f}", str(int(support[1]))],
        ]

        fig, ax = plt.subplots(figsize=(6.5, 2.6))
        ax.axis("off")
        table = ax.table(cellText=rows, colLabels=columns, loc="center", cellLoc="center")
        table.auto_set_font_size(False)
        table.set_fontsize(11)
        table.scale(1.0, 2.2)
        for col_idx in range(len(columns)):
            table[0, col_idx].set_facecolor("#2c3e50")
            table[0, col_idx].set_text_props(color="white", fontweight="bold")
        for row_idx in range(1, len(rows) + 1):
            table[row_idx, 0].set_facecolor("#f2f2f2" if row_idx % 2 == 0 else "white")
            for col_idx in range(1, len(columns)):
                table[row_idx, col_idx].set_facecolor("#f2f2f2" if row_idx % 2 == 0 else "white")

        ax.set_title(
            f"Classification Report: {DISPLAY_NAMES[classifier]}\n(aggregated over {int(support.sum())} validation predictions, 25 CV folds)",
            fontweight="bold",
            pad=16,
        )
        out_path = out_dir / f"classification_report_{classifier}.png"
        fig.savefig(out_path, dpi=300, bbox_inches="tight")
        plt.close(fig)
        saved.append(out_path)

    return saved


# ---------------------------------------------------------------------------
# H. Per-fold accuracy line chart
# ---------------------------------------------------------------------------


def generate_fold_accuracy_plot(per_fold_df: pd.DataFrame, out_path: Path) -> Path:
    df = per_fold_df.copy()
    fold_keys = sorted(df[["repeat", "fold"]].drop_duplicates().itertuples(index=False, name=None))
    fold_index_map = {key: i + 1 for i, key in enumerate(fold_keys)}
    df["cv_fold_index"] = df.apply(lambda r: fold_index_map[(r["repeat"], r["fold"])], axis=1)

    fig, ax = plt.subplots(figsize=(11, 5.5))
    for classifier in CLASSIFIER_ORDER:
        subset = df[df["classifier"] == classifier].sort_values("cv_fold_index")
        if subset.empty:
            continue
        ax.plot(
            subset["cv_fold_index"],
            subset["accuracy"],
            marker="o",
            markersize=4,
            linewidth=1.5,
            color=CLASSIFIER_COLORS[classifier],
            label=DISPLAY_NAMES[classifier],
        )

    ax.set_xlabel("CV Fold (1-25, across 5 repeats x 5 folds)")
    ax.set_ylabel("Accuracy")
    ax.set_title("Per-Fold Accuracy Across Repeated Cross-Validation", fontweight="bold")
    ax.set_xticks(range(1, len(fold_keys) + 1))
    ax.legend(loc="best", fontsize=9.5)
    ax.set_ylim(0, 1.05)
    ax.grid(True, alpha=0.3)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out_path


# ---------------------------------------------------------------------------
# Orchestration
# ---------------------------------------------------------------------------


def run_visualization(config: Dict[str, Any]) -> Dict[str, Any]:
    output_dir = Path(config["paths"]["output_dir"])
    plots_dir = output_dir / "plots"
    plots_dir.mkdir(parents=True, exist_ok=True)

    per_fold_df = pd.read_csv(output_dir / "per_fold_metrics.csv")
    summary_df = pd.read_csv(output_dir / "summary_metrics.csv")
    confusion_df = pd.read_csv(output_dir / "confusion_matrix.csv")
    predictions_df = pd.read_csv(output_dir / "predictions.csv")
    roc_curve_df = pd.read_csv(output_dir / "roc_curve_data.csv")

    generated: List[Path] = []

    generated.append(generate_summary_table(summary_df, plots_dir / "summary_metrics_table.png"))
    generated.extend(generate_confusion_matrix_heatmaps(confusion_df, plots_dir))
    generated.append(generate_roc_curve_comparison(roc_curve_df, summary_df, plots_dir / "roc_curve_comparison.png"))
    generated.extend(generate_bar_charts(summary_df, plots_dir))
    generated.append(generate_radar_chart(summary_df, plots_dir / "overall_performance_radar.png"))
    generated.extend(generate_feature_importance_charts(config, plots_dir))
    generated.extend(generate_classification_report_tables(predictions_df, plots_dir))
    generated.append(generate_fold_accuracy_plot(per_fold_df, plots_dir / "accuracy_per_fold.png"))

    manifest_path = output_dir / "run_manifest.json"
    manifest = load_json(manifest_path) if manifest_path.exists() else {}
    manifest["visualizations"] = sorted(str(p.relative_to(output_dir)).replace("\\", "/") for p in generated)
    save_json(manifest, manifest_path)

    logger.info(f"Generated {len(generated)} visualization file(s) under {plots_dir}")
    return {"generated_files": generated, "manifest_path": manifest_path}
