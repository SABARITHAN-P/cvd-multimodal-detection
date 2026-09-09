"""
Hyperparameter Tuning -- Per-Classifier Summary Figures
============================================================
Produces exactly one figure per classifier (Decision Tree, Random Forest,
SVM, KNN). Each figure compares Baseline/Hybrid/RGB, before vs after
nested-CV hyperparameter tuning, on ROC-AUC, MCC, and Balanced Accuracy.

This is a deliberately small companion to hyperparameter_tuning_visualization.py:
the thesis already has extensive performance tables, so these four figures
exist only to summarize -- at a glance -- that tuning produced little or no
improvement, especially for the Hybrid (24-D) + KNN configuration that is
the thesis's final model. It reads only the already-completed pre-tuning
(frozen on main) and post-tuning (hyperparameter tuning study) evaluation
outputs -- outputs/evaluation/{fundus,fundus_hybrid,fundus_rgb}/summary_metrics.csv
and outputs/evaluation/{fundus,fundus_hybrid,fundus_rgb}_tuned/summary_metrics.csv
-- and never re-runs evaluation or the tuning search. Every plotted number
is read directly from those CSVs at render time.

Each figure is written into the `plots/` subfolder of every one of the
three *_tuned/ evaluation directories, not a separate comparison folder,
because each figure spans all three representations and does not belong
to any single one of them.
"""

from pathlib import Path
from typing import Any, Dict, List

from src.evaluation.hyperparameter_tuning_visualization import (
    DISPLAY_NAMES,
    METRIC_LABELS,
    POST_COLOR,
    PRE_COLOR,
    SAVE_FORMATS,
    _bar_value_label,
    load_summary,
)
from src.utils.logger import get_logger

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

logger = get_logger("hyperparameter_tuning_classifier_figures")

FIGURE_BASENAMES = {
    "decision_tree": "decision_tree_tuning_before_after",
    "random_forest": "random_forest_tuning_before_after",
    "svm": "svm_tuning_before_after",
    "knn": "knn_tuning_before_after",
}


def _savefig_to_all_dirs(fig, out_dirs: List[Path], basename: str) -> List[Path]:
    """Saves the figure (PNG/PDF/SVG) into every directory in out_dirs, since
    a cross-representation figure does not belong to any single representation's
    own output directory."""
    paths = []
    for out_dir in out_dirs:
        out_dir.mkdir(parents=True, exist_ok=True)
        for ext in SAVE_FORMATS:
            p = out_dir / f"{basename}.{ext}"
            fig.savefig(p, bbox_inches="tight")
            paths.append(p)
    plt.close(fig)
    return paths


def generate_classifier_tuning_comparison(
    reps: List[Dict[str, Any]], classifier: str, metrics: List[str], out_dirs: List[Path]
) -> List[Path]:
    """One figure for `classifier`: one subplot per metric (grid layout), grouped
    Before/After bars per representation, with the exact plotted value on every bar."""
    n_cols = 4
    n_rows = int(np.ceil(len(metrics) / n_cols))
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(5.0 * n_cols, 4.6 * n_rows))
    axes = np.atleast_1d(axes).flatten()

    rep_names = [r["name"] for r in reps]
    x = np.arange(len(rep_names))
    width = 0.32

    for i, metric in enumerate(metrics):
        ax = axes[i]
        pre_vals, pre_sds, post_vals, post_sds = [], [], [], []
        for rep in reps:
            pre_s = load_summary(rep["pre_dir"])
            post_s = load_summary(rep["post_dir"])
            pre_vals.append(pre_s.loc[classifier, f"{metric}_mean"])
            pre_sds.append(pre_s.loc[classifier, f"{metric}_std"])
            post_vals.append(post_s.loc[classifier, f"{metric}_mean"])
            post_sds.append(post_s.loc[classifier, f"{metric}_std"])

        bars_pre = ax.bar(x - width / 2, pre_vals, width, yerr=pre_sds, capsize=3.5, label="Before tuning", color=PRE_COLOR, edgecolor="black", linewidth=0.6)
        bars_post = ax.bar(x + width / 2, post_vals, width, yerr=post_sds, capsize=3.5, label="After tuning", color=POST_COLOR, edgecolor="black", linewidth=0.6)
        for bar, v, sd in zip(bars_pre, pre_vals, pre_sds):
            _bar_value_label(ax, bar, v, yerr=sd, fmt="{:.3f}")
        for bar, v, sd in zip(bars_post, post_vals, post_sds):
            _bar_value_label(ax, bar, v, yerr=sd, fmt="{:.3f}")

        ax.set_xticks(x)
        ax.set_xticklabels(rep_names, fontsize=8.5, rotation=15, ha="right")
        lo = min(0, min(v - s for v, s in zip(pre_vals, pre_sds)), min(v - s for v, s in zip(post_vals, post_sds))) - 0.06
        hi = max(max(v + s for v, s in zip(pre_vals, pre_sds)), max(v + s for v, s in zip(post_vals, post_sds))) + 0.13
        ax.set_ylim(lo, hi)
        ax.axhline(0, color="black", linewidth=0.6)
        ax.set_ylabel(METRIC_LABELS[metric], fontsize=10)
        ax.set_title(METRIC_LABELS[metric], fontweight="bold", fontsize=11.5)
        ax.tick_params(axis="y", labelsize=8.5)
        if i == 0:
            ax.legend(loc="upper left", fontsize=8)

    for j in range(len(metrics), len(axes)):
        axes[j].axis("off")

    fig.suptitle(
        f"{DISPLAY_NAMES[classifier]}: Hyperparameter Tuning Before vs After\n(Baseline / Hybrid / RGB, mean ± SD across 25 CV folds)",
        fontweight="bold",
        fontsize=15,
        y=1.02,
    )
    fig.tight_layout()
    return _savefig_to_all_dirs(fig, out_dirs, FIGURE_BASENAMES[classifier])


def run_classifier_tuning_figures(config: Dict[str, Any]) -> Dict[str, Any]:
    reps = config["representations"]
    classifiers = config["classifiers"]
    metrics = config["metrics"]
    out_dirs = [Path(d) for d in config["plot_output_dirs"]]

    generated: List[Path] = []
    for classifier in classifiers:
        generated += generate_classifier_tuning_comparison(reps, classifier, metrics, out_dirs)

    logger.info(f"Generated {len(classifiers)} figure(s) x {len(SAVE_FORMATS)} format(s) x {len(out_dirs)} directories = {len(generated)} file(s)")
    return {"generated_files": generated}
