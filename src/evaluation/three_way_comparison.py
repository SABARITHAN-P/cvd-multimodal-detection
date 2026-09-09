"""
Three-Way Representation Comparison: Baseline vs Hybrid vs RGB
==================================================================
Reads the already-completed Phase 2 evaluation outputs for the three
fundus feature representations (12-D green-channel baseline, 24-D hybrid,
36-D full RGB) and produces the cross-representation comparison figures
used in the ablation study report: per-metric grouped bar charts, a
feature-dimensionality comparison, a statistical-significance summary
heatmap, a radar chart for the best-performing classifier, and a Nemenyi
Critical Difference diagram.

This module never re-runs feature extraction or model evaluation -- it
only reads existing outputs/evaluation/*/{summary_metrics,per_fold_metrics}.csv
files (plus each representation's outputs/features/*/repeat_0/fold_0/
train_features.csv header, solely to report dimensionality). Runtime figures
are not measurable from those files (wall-clock time is not persisted
anywhere), so they are supplied via config, sourced from the measured
extraction-run logs at the time each ablation was executed -- see the
`runtime_minutes` comment in configs/evaluation/three_way_comparison.yaml.

Reuses, unmodified: CLASSIFIER_ORDER, DISPLAY_NAMES, CLASSIFIER_COLORS,
METRIC_ORDER, METRIC_LABELS from fundus_visualization.py, so classifier
naming/coloring/ordering stays consistent with every other plot in the
project.
"""

from pathlib import Path
from typing import Any, Dict, List

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

from src.core.exceptions import FeatureExtractionError
from src.evaluation.fundus_visualization import (
    CLASSIFIER_COLORS,
    CLASSIFIER_ORDER,
    DISPLAY_NAMES,
    METRIC_LABELS,
    METRIC_ORDER,
)
from src.utils.logger import get_logger

logger = get_logger("three_way_comparison")

NEMENYI_Q_ALPHA_K3 = 2.343  # Nemenyi critical value, k=3 representations, alpha=0.05 (Demsar 2006, Table 5(b))

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11, "figure.dpi": 300, "savefig.dpi": 300})


def load_representations(representations: List[Dict[str, Any]]) -> Dict[str, Dict[str, pd.DataFrame]]:
    """
    Loads each representation's summary_metrics.csv and per_fold_metrics.csv.
    `representations` is the config's list of {name, color, evaluation_dir}.
    """
    loaded = {}
    for rep in representations:
        name, eval_dir = rep["name"], Path(rep["evaluation_dir"])
        summary_path = eval_dir / "summary_metrics.csv"
        fold_path = eval_dir / "per_fold_metrics.csv"
        if not summary_path.exists() or not fold_path.exists():
            raise FeatureExtractionError(
                f"Representation '{name}': missing evaluation outputs at {eval_dir}. "
                f"Run the corresponding ablation pipeline first (this module never re-runs evaluation)."
            )
        loaded[name] = {
            "summary": pd.read_csv(summary_path).set_index("classifier"),
            "per_fold": pd.read_csv(fold_path),
            "color": rep["color"],
        }
    return loaded


def get_feature_dimensionality(representations: List[Dict[str, Any]]) -> Dict[str, int]:
    """Reads each representation's feature column count from its already-generated fold-0 CSV (no re-extraction)."""
    dims = {}
    for rep in representations:
        features_root = Path(rep["evaluation_dir"].replace("evaluation", "features"))
        sample_path = features_root / "repeat_0" / "fold_0" / "train_features.csv"
        if not sample_path.exists():
            raise FeatureExtractionError(f"Representation '{rep['name']}': missing feature table at {sample_path}")
        cols = [c for c in pd.read_csv(sample_path, nrows=0).columns if c not in ("patient_id", "label")]
        dims[rep["name"]] = len(cols)
    return dims


def generate_metric_bar_comparison(loaded: Dict[str, Dict[str, Any]], metric: str, out_path: Path) -> Path:
    """Grouped bar chart: one group per classifier, one bar per representation, for a single metric."""
    fig, ax = plt.subplots(figsize=(9, 5.5))
    x = np.arange(len(CLASSIFIER_ORDER))
    n_reps = len(loaded)
    width = 0.8 / n_reps

    for i, (rep_name, data) in enumerate(loaded.items()):
        summary = data["summary"]
        means = [summary.loc[c, f"{metric}_mean"] for c in CLASSIFIER_ORDER]
        stds = [summary.loc[c, f"{metric}_std"] for c in CLASSIFIER_ORDER]
        offset = (i - (n_reps - 1) / 2) * width
        bars = ax.bar(x + offset, means, width, yerr=stds, capsize=4, label=rep_name, color=data["color"], edgecolor="black", linewidth=0.6)
        for bar, m in zip(bars, means):
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.01, f"{m:.2f}", ha="center", va="bottom", fontsize=8)

    ax.set_xticks(x)
    ax.set_xticklabels([DISPLAY_NAMES[c] for c in CLASSIFIER_ORDER])
    ax.set_ylabel(METRIC_LABELS.get(metric, metric))
    ax.set_ylim(0, 1.05)
    ax.set_title(f"{METRIC_LABELS.get(metric, metric)}: " + " vs ".join(loaded.keys()) + "\n(mean ± SD across 25 CV folds)", fontweight="bold")
    ax.legend(loc="upper left", fontsize=9)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return out_path


def generate_runtime_comparison(runtime_minutes: Dict[str, float], colors: Dict[str, str], out_path: Path) -> Path:
    fig, ax = plt.subplots(figsize=(6.5, 5))
    names = list(runtime_minutes.keys())
    values = [runtime_minutes[n] for n in names]
    bars = ax.bar(names, values, color=[colors[n] for n in names], edgecolor="black", linewidth=0.6)
    for bar, v in zip(bars, values):
        ax.text(bar.get_x() + bar.get_width() / 2, v + max(values) * 0.02, f"{v:.1f} min", ha="center", fontweight="bold")
    ax.set_ylabel("Feature extraction wall-clock time (minutes, 25 folds)")
    ax.set_title("Runtime Comparison: Feature Extraction Cost", fontweight="bold")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return out_path


def generate_dimensionality_comparison(dims: Dict[str, int], colors: Dict[str, str], out_path: Path) -> Path:
    fig, ax = plt.subplots(figsize=(6.5, 5))
    names = list(dims.keys())
    values = [dims[n] for n in names]
    bars = ax.bar(names, values, color=[colors[n] for n in names], edgecolor="black", linewidth=0.6)
    for bar, v in zip(bars, values):
        ax.text(bar.get_x() + bar.get_width() / 2, v + 0.5, str(v), ha="center", fontweight="bold")
    ax.set_ylabel("Feature vector dimensionality")
    ax.set_title("Feature Dimensionality Comparison", fontweight="bold")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return out_path


def generate_significance_summary(
    loaded: Dict[str, Dict[str, Any]], baseline_name: str, metrics: List[str], out_path: Path
) -> Path:
    """Heatmap(s) of Wilcoxon signed-rank -log10(p) for every non-baseline representation vs the baseline."""
    other_names = [n for n in loaded if n != baseline_name]
    baseline_fold = loaded[baseline_name]["per_fold"]

    fig, axes = plt.subplots(1, len(other_names), figsize=(6.5 * len(other_names), 5.2))
    if len(other_names) == 1:
        axes = [axes]
    fig.subplots_adjust(wspace=0.55)

    im = None
    for ax, rep_name in zip(axes, other_names):
        rep_fold = loaded[rep_name]["per_fold"]
        mat = np.zeros((len(metrics), len(CLASSIFIER_ORDER)))
        p_display = np.zeros_like(mat)
        for ci, clf in enumerate(CLASSIFIER_ORDER):
            b = baseline_fold[baseline_fold.classifier == clf].sort_values(["repeat", "fold"])
            r = rep_fold[rep_fold.classifier == clf].sort_values(["repeat", "fold"])
            for mi, m in enumerate(metrics):
                bv, rv = b[m].to_numpy(), r[m].to_numpy()
                mask = ~(np.isnan(bv) | np.isnan(rv))
                p = stats.wilcoxon(rv[mask], bv[mask]).pvalue
                p_display[mi, ci] = p
                mat[mi, ci] = -np.log10(p + 1e-12)

        im = ax.imshow(mat, cmap="YlOrRd", vmin=0, vmax=2.5, aspect="auto")
        ax.set_xticks(range(len(CLASSIFIER_ORDER)))
        ax.set_xticklabels([DISPLAY_NAMES[c] for c in CLASSIFIER_ORDER], rotation=30, ha="right")
        ax.set_yticks(range(len(metrics)))
        ax.set_yticklabels(metrics)
        ax.set_title(f"{rep_name} vs {baseline_name}", fontweight="bold", pad=10)
        for i in range(mat.shape[0]):
            for j in range(mat.shape[1]):
                marker = "*" if p_display[i, j] < 0.05 else ""
                color = "black" if mat[i, j] < 1.3 else "white"
                ax.text(j, i, f"p={p_display[i, j]:.3f}{marker}", ha="center", va="center", fontsize=8.3, color=color)

    fig.colorbar(im, ax=axes, label="-log10(p), Wilcoxon signed-rank", fraction=0.025, pad=0.02)
    fig.suptitle("Statistical Significance Summary (* = p<0.05)", fontweight="bold", y=1.03)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return out_path


def generate_radar_for_classifier(loaded: Dict[str, Dict[str, Any]], classifier: str, out_path: Path) -> Path:
    angles = np.linspace(0, 2 * np.pi, len(METRIC_ORDER), endpoint=False).tolist()
    angles += angles[:1]

    fig, ax = plt.subplots(figsize=(7, 7), subplot_kw={"projection": "polar"})
    for rep_name, data in loaded.items():
        summary = data["summary"]
        values = [summary.loc[classifier, f"{m}_mean"] for m in METRIC_ORDER]
        values += values[:1]
        ax.plot(angles, values, label=rep_name, color=data["color"], linewidth=2)
        ax.fill(angles, values, color=data["color"], alpha=0.08)

    ax.set_xticks(angles[:-1])
    ax.set_xticklabels([METRIC_LABELS[m] for m in METRIC_ORDER])
    ax.set_ylim(0, 1)
    ax.set_title(f"{DISPLAY_NAMES[classifier]} Performance Radar: " + " vs ".join(loaded.keys()), fontweight="bold", pad=30)
    ax.legend(loc="upper right", bbox_to_anchor=(1.3, 1.1))

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return out_path


def compute_average_ranks(loaded: Dict[str, Dict[str, Any]], metric: str) -> "pd.Series":
    """Average rank (1=best) of each representation, pooling every (classifier, repeat, fold) as one instance."""
    per_fold = pd.concat([data["per_fold"].assign(representation=name) for name, data in loaded.items()], ignore_index=True)
    wide = per_fold.pivot_table(index=["classifier", "repeat", "fold"], columns="representation", values=metric)
    ranks = wide.rank(axis=1, ascending=False)
    return ranks.mean().sort_values(), len(wide)


def generate_critical_difference_diagram(loaded: Dict[str, Dict[str, Any]], metric: str, out_path: Path) -> Path:
    avg_ranks, n = compute_average_ranks(loaded, metric)
    k = len(loaded)
    cd = NEMENYI_Q_ALPHA_K3 * np.sqrt(k * (k + 1) / (6 * n)) if k == 3 else float("nan")

    fig, ax = plt.subplots(figsize=(8, 3.6))
    y_line = 0.35
    ax.hlines(y_line, 1, k, color="black", linewidth=1.2)
    for tick in range(1, k + 1):
        ax.vlines(tick, y_line - 0.04, y_line + 0.04, color="black")
        ax.text(tick, y_line - 0.13, str(tick), ha="center", fontsize=10)

    label_heights = np.linspace(0.55, 0.95, k)
    for (rep_name, rank_val), h in zip(avg_ranks.items(), label_heights):
        color = loaded[rep_name]["color"]
        ax.plot([rank_val, rank_val], [y_line, h - 0.05], color=color, linewidth=1, linestyle=":")
        ax.plot(rank_val, y_line, "o", color=color, markersize=11, zorder=3)
        ax.text(rank_val, h, f"{rep_name}\navg rank = {rank_val:.3f}", ha="center", va="bottom", fontsize=9.5, color=color, fontweight="bold")

    if not np.isnan(cd):
        cd_x0 = 1.0
        ax.plot([cd_x0, cd_x0 + cd], [1.12, 1.12], color="dimgray", linewidth=2.5, solid_capstyle="butt")
        ax.plot([cd_x0, cd_x0], [1.09, 1.15], color="dimgray", linewidth=1.5)
        ax.plot([cd_x0 + cd, cd_x0 + cd], [1.09, 1.15], color="dimgray", linewidth=1.5)
        ax.text(cd_x0 + cd / 2, 1.17, f"CD = {cd:.3f}", ha="center", fontsize=9.5, color="dimgray")

    ax.set_xlim(0.7, k + 0.3)
    ax.set_ylim(0, 1.3)
    ax.axis("off")
    ax.set_title(
        f"Critical Difference Diagram -- {METRIC_LABELS.get(metric, metric)} ranks (Nemenyi, alpha=0.05, N={n} classifier x fold pairs)",
        fontweight="bold",
        fontsize=11,
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return out_path


def run_three_way_comparison(config: Dict[str, Any]) -> Dict[str, Any]:
    """Orchestrates every comparison figure from config, reading only already-completed evaluation outputs."""
    representations = config["representations"]
    output_dir = Path(config["output_dir"])
    baseline_name = representations[0]["name"]
    radar_classifier = config.get("radar_classifier", "knn")
    significance_metrics = config.get("significance_metrics", ["roc_auc", "mcc", "balanced_accuracy", "recall"])
    nemenyi_metric = config.get("nemenyi_metric", "roc_auc")

    loaded = load_representations(representations)
    colors = {rep["name"]: rep["color"] for rep in representations}
    dims = get_feature_dimensionality(representations)
    runtime_minutes = config["runtime_minutes"]

    generated: List[Path] = []
    for metric, filename in [
        ("roc_auc", "roc_auc_three_way_comparison.png"),
        ("mcc", "mcc_three_way_comparison.png"),
        ("balanced_accuracy", "balanced_accuracy_three_way_comparison.png"),
    ]:
        generated.append(generate_metric_bar_comparison(loaded, metric, output_dir / filename))

    generated.append(generate_runtime_comparison(runtime_minutes, colors, output_dir / "runtime_comparison.png"))
    generated.append(generate_dimensionality_comparison(dims, colors, output_dir / "feature_dimensionality_comparison.png"))
    generated.append(generate_significance_summary(loaded, baseline_name, significance_metrics, output_dir / "statistical_significance_summary.png"))
    generated.append(generate_radar_for_classifier(loaded, radar_classifier, output_dir / f"radar_three_way_{radar_classifier}.png"))
    generated.append(generate_critical_difference_diagram(loaded, nemenyi_metric, output_dir / "critical_difference_diagram.png"))

    logger.info(f"Generated {len(generated)} three-way comparison figure(s) under {output_dir}")
    return {"generated_files": generated, "dimensionality": dims}
