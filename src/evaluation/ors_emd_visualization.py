"""
ORS-EMD Experiment -- Publication-Quality Per-Representation Figures
=========================================================================
Pure reporting layer over the already-completed frozen (old) and ORS-EMD
(new) evaluation outputs. Never re-runs feature extraction, evaluation, or
the ORS-EMD pairwise-EMD experiment itself -- it only reads existing
outputs/evaluation/{fundus,fundus_hybrid,fundus_rgb}/summary_metrics.csv
(old) and outputs/evaluation/fundus_ors_emd/{baseline,hybrid,rgb}/
experiment_{a,b}_summary_metrics.csv + representatives_per_fold.csv (new),
and renders matplotlib figures from them, in PNG (>=300 dpi), vector PDF,
and SVG, one representation at a time -- mirroring the per-representation
plots/ layout already used by the frozen evaluation pipeline
(outputs/evaluation/fundus/plots/, fundus_hybrid/plots/, fundus_rgb/plots/).

Every plotted number is read directly from those CSV files at render
time -- nothing is invented, estimated, interpolated, or normalized.
Reuses the colourblind-safe palette, metric labels, and bar-plotting
helpers from hyperparameter_tuning_visualization.py unmodified.
"""

from pathlib import Path
from typing import Any, Dict, List

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.core.exceptions import FeatureExtractionError
from src.evaluation.hyperparameter_tuning_visualization import (
    ALL_METRICS,
    CLASSIFIER_ORDER,
    DISPLAY_NAMES,
    METRIC_LABELS,
    POST_COLOR,
    PRE_COLOR,
    SAVE_FORMATS,
    _bar_value_label,
    _savefig,
)
from src.utils.logger import get_logger

logger = get_logger("ors_emd_visualization")

REP_DIR_TO_FROZEN_DIR = {
    "baseline": "outputs/evaluation/fundus",
    "hybrid": "outputs/evaluation/fundus_hybrid",
    "rgb": "outputs/evaluation/fundus_rgb",
}
REP_DISPLAY_NAMES = {"baseline": "Baseline (12D)", "hybrid": "Hybrid (24D)", "rgb": "RGB (36D)"}


def _load_summary(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FeatureExtractionError(f"Missing summary metrics file: {path}")
    return pd.read_csv(path).set_index("classifier")


def generate_experiment_a_before_after(
    representation_dir: str, ors_emd_dir: str, classifiers: List[str], metrics: List[str], out_dir: Path
) -> List[Path]:
    """Old (each frozen classifier) vs New (single ORS-EMD Experiment A result, repeated
    across classifier columns since it is not itself classifier-specific)."""
    frozen = _load_summary(Path(REP_DIR_TO_FROZEN_DIR[representation_dir]) / "summary_metrics.csv")
    ors_a = _load_summary(Path(ors_emd_dir) / "experiment_a_summary_metrics.csv")
    ors_a_row = ors_a.loc["ors_emd_representative"]

    n_cols = 4
    n_rows = int(np.ceil(len(metrics) / n_cols))
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(5.0 * n_cols, 4.6 * n_rows))
    axes = np.atleast_1d(axes).flatten()

    x = np.arange(len(classifiers))
    width = 0.32

    for i, metric in enumerate(metrics):
        ax = axes[i]
        pre_vals = [frozen.loc[c, f"{metric}_mean"] for c in classifiers]
        pre_sds = [frozen.loc[c, f"{metric}_std"] for c in classifiers]
        post_vals = [ors_a_row[f"{metric}_mean"]] * len(classifiers)
        post_sds = [ors_a_row[f"{metric}_std"]] * len(classifiers)

        bars_pre = ax.bar(x - width / 2, pre_vals, width, yerr=pre_sds, capsize=3.5, label="Old (frozen)", color=PRE_COLOR, edgecolor="black", linewidth=0.6)
        bars_post = ax.bar(x + width / 2, post_vals, width, yerr=post_sds, capsize=3.5, label="New (ORS-EMD)", color=POST_COLOR, edgecolor="black", linewidth=0.6)
        for bar, v, sd in zip(bars_pre, pre_vals, pre_sds):
            _bar_value_label(ax, bar, v, yerr=sd, fmt="{:.3f}")
        for bar, v, sd in zip(bars_post, post_vals, post_sds):
            _bar_value_label(ax, bar, v, yerr=sd, fmt="{:.3f}")

        ax.set_xticks(x)
        ax.set_xticklabels([DISPLAY_NAMES[c] for c in classifiers], fontsize=8.5, rotation=15, ha="right")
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

    rep_label = REP_DISPLAY_NAMES[representation_dir]
    fig.suptitle(f"{rep_label}: Experiment A (ORS-EMD) vs Each Frozen Classifier", fontweight="bold", fontsize=15, y=1.02)
    fig.tight_layout()
    return _savefig(fig, out_dir, "experiment_a_before_after")


def generate_experiment_b_before_after(
    representation_dir: str, ors_emd_dir: str, classifiers: List[str], metrics: List[str], out_dir: Path
) -> List[Path]:
    """Old (frozen classifier on raw features) vs New (same classifier on 2-D
    EMD-representative features), matched classifier-to-classifier."""
    frozen = _load_summary(Path(REP_DIR_TO_FROZEN_DIR[representation_dir]) / "summary_metrics.csv")
    ors_b = _load_summary(Path(ors_emd_dir) / "experiment_b_summary_metrics.csv")

    n_cols = 4
    n_rows = int(np.ceil(len(metrics) / n_cols))
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(5.0 * n_cols, 4.6 * n_rows))
    axes = np.atleast_1d(axes).flatten()

    x = np.arange(len(classifiers))
    width = 0.32

    for i, metric in enumerate(metrics):
        ax = axes[i]
        pre_vals = [frozen.loc[c, f"{metric}_mean"] for c in classifiers]
        pre_sds = [frozen.loc[c, f"{metric}_std"] for c in classifiers]
        post_vals = [ors_b.loc[c, f"{metric}_mean"] for c in classifiers]
        post_sds = [ors_b.loc[c, f"{metric}_std"] for c in classifiers]

        bars_pre = ax.bar(x - width / 2, pre_vals, width, yerr=pre_sds, capsize=3.5, label="Old (frozen)", color=PRE_COLOR, edgecolor="black", linewidth=0.6)
        bars_post = ax.bar(x + width / 2, post_vals, width, yerr=post_sds, capsize=3.5, label="New (ORS-EMD feat.)", color=POST_COLOR, edgecolor="black", linewidth=0.6)
        for bar, v, sd in zip(bars_pre, pre_vals, pre_sds):
            _bar_value_label(ax, bar, v, yerr=sd, fmt="{:.3f}")
        for bar, v, sd in zip(bars_post, post_vals, post_sds):
            _bar_value_label(ax, bar, v, yerr=sd, fmt="{:.3f}")

        ax.set_xticks(x)
        ax.set_xticklabels([DISPLAY_NAMES[c] for c in classifiers], fontsize=8.5, rotation=15, ha="right")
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

    rep_label = REP_DISPLAY_NAMES[representation_dir]
    fig.suptitle(f"{rep_label}: Experiment B (EMD-Representative Features) vs Frozen, Matched Classifier", fontweight="bold", fontsize=15, y=1.02)
    fig.tight_layout()
    return _savefig(fig, out_dir, "experiment_b_before_after")


def generate_representative_stability(representation_dir: str, ors_emd_dir: str, out_dir: Path) -> List[Path]:
    """Bar chart of how often each patient was selected as R_Normal / R_Abnormal
    across the 25 outer folds for this representation."""
    reps_path = Path(ors_emd_dir) / "representatives_per_fold.csv"
    if not reps_path.exists():
        raise FeatureExtractionError(f"Missing representatives file: {reps_path}")
    reps_df = pd.read_csv(reps_path)
    n_folds = len(reps_df)

    normal_counts = reps_df["r_normal"].value_counts()
    abnormal_counts = reps_df["r_abnormal"].value_counts()

    fig, (ax_n, ax_a) = plt.subplots(1, 2, figsize=(11, 5))
    for ax, counts, title, color in (
        (ax_n, normal_counts, "R_Normal selection frequency", PRE_COLOR),
        (ax_a, abnormal_counts, "R_Abnormal selection frequency", POST_COLOR),
    ):
        bars = ax.bar(counts.index.astype(str), counts.values, color=color, edgecolor="black", linewidth=0.6)
        for bar, v in zip(bars, counts.values):
            ax.text(bar.get_x() + bar.get_width() / 2, v + 0.3, str(int(v)), ha="center", fontsize=9, fontweight="bold")
        ax.set_ylabel(f"Folds selected (of {n_folds})")
        ax.set_title(title, fontweight="bold", fontsize=12)
        ax.set_ylim(0, n_folds + 2)
        plt.setp(ax.get_xticklabels(), rotation=30, ha="right", fontsize=9)

    rep_label = REP_DISPLAY_NAMES[representation_dir]
    fig.suptitle(f"{rep_label}: Representative Stability Across {n_folds} Outer Folds", fontweight="bold", fontsize=14, y=1.03)
    fig.tight_layout()
    return _savefig(fig, out_dir, "representative_stability")


def run_ors_emd_visualization_for_representation(representation_dir: str, config: Dict[str, Any]) -> Dict[str, Any]:
    ors_emd_dir = config["representations"][representation_dir]["ors_emd_dir"]
    classifiers = config["classifiers"]
    metrics = config.get("metrics", ALL_METRICS)
    out_dir = Path(config["representations"][representation_dir]["plot_output_dir"])

    generated: List[Path] = []
    generated += generate_experiment_a_before_after(representation_dir, ors_emd_dir, classifiers, metrics, out_dir)
    generated += generate_experiment_b_before_after(representation_dir, ors_emd_dir, classifiers, metrics, out_dir)
    generated += generate_representative_stability(representation_dir, ors_emd_dir, out_dir)

    logger.info(f"[{representation_dir}] Generated {len(generated)} file(s) -> {out_dir}")
    return {"generated_files": generated}


def run_ors_emd_visualization(config: Dict[str, Any]) -> Dict[str, Any]:
    results = {}
    for representation_dir in config["representations"]:
        results[representation_dir] = run_ors_emd_visualization_for_representation(representation_dir, config)
    return results
