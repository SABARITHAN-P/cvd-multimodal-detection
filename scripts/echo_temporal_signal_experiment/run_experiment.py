"""
Echo Temporal-Signal Experiment Driver (CLI)
================================================
Runs the view-ablation (A4C-only / A2C-only / A4C+A2C) x temporal-signal-config
(scripts.echo_temporal_signal_experiment.temporal_signals.SIGNAL_CONFIGS)
combinatorial study, writing:
    outputs/features/echo_experiment/<view_arm>/<signal_config>/repeat_0/fold_*/...
    outputs/evaluation/echo_experiment/<view_arm>/<signal_config>/...
    outputs/evaluation/echo_experiment/combined_summary.csv   (every arm/config/classifier, for comparison)

Never writes to outputs/features/echo/ or outputs/evaluation/echo/ (the frozen
pipeline's own output locations).

Usage (staged, as agreed with the supervisor-equivalent decision for this
session: A4C+A2C arm first, then the two single-view ablation arms):
    python -m scripts.echo_temporal_signal_experiment.run_experiment --arms A4C+A2C
    python -m scripts.echo_temporal_signal_experiment.run_experiment --arms A4C A2C
    python -m scripts.echo_temporal_signal_experiment.run_experiment --arms A4C A2C A4C+A2C
"""

import argparse
from pathlib import Path
from typing import List

import pandas as pd

from src.utils.logger import get_logger
from src.utils.seed_manager import seed_everything

from scripts.echo_temporal_signal_experiment.classifiers import available_classifier_names
from scripts.echo_temporal_signal_experiment.evaluate import run_experimental_evaluation
from scripts.echo_temporal_signal_experiment.feature_pipeline import run_experimental_cv_feature_extraction
from scripts.echo_temporal_signal_experiment.patient_cohorts import (
    load_a2c_only_cohort,
    load_a4c_only_cohort,
    load_two_view_cohort,
)
from scripts.echo_temporal_signal_experiment.temporal_signals import SIGNAL_CONFIGS
from scripts.echo_temporal_signal_experiment.topology_feature_pipeline import run_topology_cv_feature_extraction
from scripts.echo_temporal_signal_experiment.dtw_feature_pipeline import run_dtw_cv_feature_extraction

logger = get_logger("echo_experiment_runner")

SEED = 42
N_SPLITS = 5
FEATURES_ROOT = Path("outputs/features/echo_experiment")
EVALUATION_ROOT = Path("outputs/evaluation/echo_experiment")

COHORT_LOADERS = {
    "A4C": load_a4c_only_cohort,
    "A2C": load_a2c_only_cohort,
    "A4C+A2C": load_two_view_cohort,
}


def run_one_arm_one_config(
    view_arm: str, signal_config_name: str, classifier_names: List[str],
    regional: bool = False, cycle_restricted: bool = False, topology: bool = False, dtw: bool = False,
) -> pd.DataFrame:
    if topology and dtw:
        raise ValueError("--topology and --dtw are mutually exclusive methodologies")
    patients_df = COHORT_LOADERS[view_arm]()
    config_label = signal_config_name
    if regional:
        config_label = f"regional_{config_label}"
    if cycle_restricted:
        config_label = f"cycle_{config_label}"
    if topology:
        config_label = f"topology_{config_label}"
    if dtw:
        config_label = f"dtw_{config_label}"
    features_dir = FEATURES_ROOT / view_arm.replace("+", "_") / config_label
    eval_dir = EVALUATION_ROOT / view_arm.replace("+", "_") / config_label

    if topology:
        extraction_fn = run_topology_cv_feature_extraction
    elif dtw:
        extraction_fn = run_dtw_cv_feature_extraction
    else:
        extraction_fn = run_experimental_cv_feature_extraction
    extraction_fn(
        patients_df, view_arm=view_arm, signal_config_name=signal_config_name,
        n_splits=N_SPLITS, seed=SEED, output_dir=features_dir,
        regional=regional, cycle_restricted=cycle_restricted,
    )
    return run_experimental_evaluation(
        features_dir, eval_dir, classifier_names,
        view_arm=view_arm, signal_config_name=config_label, seed=SEED,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Echo temporal-signal x view-ablation experiment")
    parser.add_argument("--arms", nargs="+", choices=["A4C", "A2C", "A4C+A2C"], default=["A4C+A2C"])
    parser.add_argument("--signal-configs", nargs="+", choices=list(SIGNAL_CONFIGS), default=list(SIGNAL_CONFIGS))
    parser.add_argument("--classifiers", nargs="+", default=available_classifier_names())
    parser.add_argument("--regional", action="store_true", help="Use 6 geometric sector regions per channel instead of the whole sector.")
    parser.add_argument("--cycle", action="store_true", help="Sample frames only from each video's annotated cardiac-cycle window instead of the whole clip.")
    parser.add_argument("--topology", action="store_true", help="Use direct per-patient graph-topology features instead of HIM-distance-to-healthy-reference.")
    parser.add_argument("--dtw", action="store_true", help="Use DTW distance to Normal/Abnormal class prototypes instead of HVG-based features.")
    args = parser.parse_args()

    seed_everything(SEED)
    logger.info(
        f"Running arms={args.arms} signal_configs={args.signal_configs} "
        f"classifiers={args.classifiers} regional={args.regional} cycle={args.cycle} "
        f"topology={args.topology} dtw={args.dtw}"
    )

    all_summaries: List[pd.DataFrame] = []
    EVALUATION_ROOT.mkdir(parents=True, exist_ok=True)
    existing_combined = EVALUATION_ROOT / "combined_summary.csv"
    if existing_combined.exists():
        all_summaries.append(pd.read_csv(existing_combined))

    for view_arm in args.arms:
        for signal_config_name in args.signal_configs:
            summary_df = run_one_arm_one_config(view_arm, signal_config_name, args.classifiers, args.regional, args.cycle, args.topology, args.dtw)
            all_summaries.append(summary_df)

    combined = pd.concat(all_summaries, ignore_index=True)
    combined = combined.drop_duplicates(subset=["view_arm", "signal_config", "classifier"], keep="last")
    combined.to_csv(existing_combined, index=False)

    best = combined.sort_values("accuracy_mean", ascending=False).head(10)
    logger.info("Top 10 (view_arm, signal_config, classifier) by mean accuracy:\n" + best.to_string())
    logger.info(f"Combined summary written to {existing_combined}")


if __name__ == "__main__":
    main()
