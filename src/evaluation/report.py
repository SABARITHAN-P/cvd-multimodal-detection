"""
Cross-Fold Result Aggregation & Reporting
============================================
Aggregates per-fold metrics across all repeated cross-validation folds
(mean, standard deviation, 95% confidence interval) and renders ROC curve
plots.
"""

from pathlib import Path
from typing import List, Union

import numpy as np
import pandas as pd
from scipy import stats

from src.utils.logger import get_logger

logger = get_logger("evaluation_report")

METRIC_COLUMNS = ["accuracy", "precision", "recall", "specificity", "f1_score", "roc_auc", "balanced_accuracy", "mcc"]


def aggregate_metrics(per_fold_df: pd.DataFrame, confidence_level: float = 0.95) -> pd.DataFrame:
    """
    Aggregates per-fold metrics into per-classifier mean / std / confidence
    interval summaries, using the t-distribution (appropriate for the small,
    ~25-fold sample size of repeated cross-validation).
    """
    records = []
    for classifier_name, group in per_fold_df.groupby("classifier"):
        record = {"classifier": classifier_name, "n_folds": len(group)}
        for metric in METRIC_COLUMNS:
            values = group[metric].dropna().to_numpy(dtype=np.float64)
            n = len(values)
            mean = float(np.mean(values)) if n > 0 else float("nan")
            std = float(np.std(values, ddof=1)) if n > 1 else 0.0

            if n > 1:
                sem = std / np.sqrt(n)
                margin = sem * stats.t.ppf((1 + confidence_level) / 2.0, df=n - 1)
            else:
                margin = 0.0

            record[f"{metric}_mean"] = mean
            record[f"{metric}_std"] = std
            record[f"{metric}_ci_lower"] = mean - margin
            record[f"{metric}_ci_upper"] = mean + margin

        records.append(record)

    return pd.DataFrame(records)


def save_confusion_matrices(confusion_records: List[dict], out_path: Union[str, Path]) -> Path:
    """Writes the long-format per-fold, per-classifier confusion matrix table."""
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(confusion_records).to_csv(out_path, index=False)
    return out_path


def plot_roc_curves(roc_curve_df: pd.DataFrame, output_dir: Union[str, Path]) -> List[Path]:
    """
    Plots one mean ROC curve (with +/-1 std band across folds) per
    classifier, interpolated onto a common false-positive-rate grid.
    Requires matplotlib; imported lazily so plotting stays optional.
    """
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    saved_paths = []

    mean_fpr = np.linspace(0.0, 1.0, 100)

    for classifier_name, group in roc_curve_df.groupby("classifier"):
        interpolated_tprs = []
        for (_, _), fold_group in group.groupby(["repeat", "fold"]):
            fold_group = fold_group.sort_values("fpr")
            tpr_interp = np.interp(mean_fpr, fold_group["fpr"], fold_group["tpr"])
            tpr_interp[0] = 0.0
            interpolated_tprs.append(tpr_interp)

        if not interpolated_tprs:
            continue

        mean_tpr = np.mean(interpolated_tprs, axis=0)
        mean_tpr[-1] = 1.0
        std_tpr = np.std(interpolated_tprs, axis=0)

        fig, ax = plt.subplots(figsize=(6, 6))
        ax.plot(mean_fpr, mean_tpr, label=f"{classifier_name} (mean ROC)")
        ax.fill_between(mean_fpr, np.clip(mean_tpr - std_tpr, 0, 1), np.clip(mean_tpr + std_tpr, 0, 1), alpha=0.2)
        ax.plot([0, 1], [0, 1], linestyle="--", color="gray", label="Chance")
        ax.set_xlabel("False Positive Rate")
        ax.set_ylabel("True Positive Rate")
        ax.set_title(f"ROC Curve: {classifier_name} (across CV folds)")
        ax.legend(loc="lower right")

        out_path = output_dir / f"roc_curve_{classifier_name}.png"
        fig.savefig(out_path, dpi=150, bbox_inches="tight")
        plt.close(fig)
        saved_paths.append(out_path)

    logger.info(f"Saved {len(saved_paths)} ROC curve plot(s) to {output_dir}")
    return saved_paths
