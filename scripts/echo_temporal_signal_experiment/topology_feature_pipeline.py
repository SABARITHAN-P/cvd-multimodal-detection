"""
Topology-Feature CV Pipeline (new methodology: direct graph descriptors, no healthy reference)
====================================================================================================
Companion to feature_pipeline.py, for the direct graph-topology methodology
(graph_topology_features.py) instead of the HIM-distance-to-healthy-reference
methodology. Structurally simpler: because each patient's topology features
depend ONLY on their own video (no healthy reference, no other patient's
data), there is no reference-building step and nothing that can leak across
the train/val boundary via feature construction -- the only leakage surface
left is the fold split itself, guarded by the same reused
iter_folds/assert_train_val_disjoint helpers the HIM-distance pipeline uses.

Reused UNMODIFIED: echo_cv_feature_pipeline.{iter_folds, assert_train_val_disjoint}
(generic over patients_df), hvg.build_hvg, temporal_resampling.resample_to_fixed_length,
graph_topology_features.compute_graph_topology_features.

Writes the same repeat_R/fold_F/{train,val}_features.csv layout as feature_pipeline.py,
so evaluate.py's run_experimental_evaluation (generic CSV-column reader) needs no
changes to consume this methodology's output.
"""

from pathlib import Path
from typing import Dict, List, Union

import numpy as np
import pandas as pd

from src.core.exceptions import FeatureExtractionError
from src.feature_extraction.echo.echo_cv_feature_pipeline import assert_train_val_disjoint, iter_folds
from src.feature_extraction.echo.hvg import build_hvg
from src.feature_extraction.echo.temporal_resampling import resample_to_fixed_length
from src.utils.logger import get_logger

from scripts.echo_temporal_signal_experiment.feature_pipeline import CYCLE_COLUMNS, VIEW_PATH_COLUMNS
from scripts.echo_temporal_signal_experiment.graph_topology_features import compute_graph_topology_features
from scripts.echo_temporal_signal_experiment.preprocessed_cache import get_preprocessed, get_preprocessed_cycle
from scripts.echo_temporal_signal_experiment.temporal_signals import (
    compute_regional_temporal_sequences,
    compute_temporal_sequences,
)

logger = get_logger("echo_experiment_topology_pipeline")


def _get_sequences(
    row: pd.Series, view: str, signal_config_name: str, repo_root: Union[str, Path],
    regional: bool, cycle_restricted: bool,
) -> Dict[str, np.ndarray]:
    if cycle_restricted:
        start_col, end_col = CYCLE_COLUMNS[view]
        frames, mask = get_preprocessed_cycle(
            row[VIEW_PATH_COLUMNS[view]], patient_id=row["patient_id"], view=view,
            cycle_start=int(row[start_col]), cycle_end=int(row[end_col]), repo_root=repo_root,
        )
    else:
        frames, mask = get_preprocessed(
            row[VIEW_PATH_COLUMNS[view]], patient_id=row["patient_id"], view=view,
            label=str(row["label"]),
            duplicate_group_id=row["dup_group_id"] if pd.notna(row["dup_group_id"]) else None,
            repo_root=repo_root,
        )
    if regional:
        return compute_regional_temporal_sequences(frames, mask, signal_config_name)
    return compute_temporal_sequences(frames, mask, signal_config_name)


def _view_topology_features(sequences: Dict[str, np.ndarray], view_prefix: str) -> Dict[str, float]:
    """For every channel's temporal sequence: resample -> HVG -> topology features
    (reused unmodified), flattened into {"{view_prefix}_{channel}__{topo_feat}": value}."""
    record: Dict[str, float] = {}
    for channel_name, sequence in sequences.items():
        resampled = resample_to_fixed_length(sequence)
        graph = build_hvg(resampled)
        topo = compute_graph_topology_features(graph)
        for feat_name, value in topo.items():
            record[f"{view_prefix}_{channel_name}__{feat_name}"] = value
    return record


def _compute_patient_record(
    row: pd.Series, view_arm: str, signal_config_name: str, repo_root: Union[str, Path],
    regional: bool, cycle_restricted: bool,
) -> Dict[str, float]:
    record: Dict[str, float] = {}
    if view_arm in ("A4C", "A4C+A2C"):
        a4c_sequences = _get_sequences(row, "A4C", signal_config_name, repo_root, regional, cycle_restricted)
        record.update(_view_topology_features(a4c_sequences, "A4C"))
    if view_arm in ("A2C", "A4C+A2C"):
        a2c_sequences = _get_sequences(row, "A2C", signal_config_name, repo_root, regional, cycle_restricted)
        record.update(_view_topology_features(a2c_sequences, "A2C"))
    return record


def _write_split(
    split_df: pd.DataFrame, view_arm: str, signal_config_name: str, repo_root: Union[str, Path],
    out_path: Path, regional: bool, cycle_restricted: bool,
) -> None:
    rows = []
    expected_names: List[str] = None
    for _, row in split_df.iterrows():
        features = _compute_patient_record(row, view_arm, signal_config_name, repo_root, regional, cycle_restricted)
        names = list(features.keys())
        if expected_names is None:
            expected_names = names
        elif names != expected_names:
            raise FeatureExtractionError(f"Feature ordering mismatch for patient '{row['patient_id']}'.")
        features["patient_id"] = row["patient_id"]
        features["label"] = int(row["label"])
        rows.append(features)

    out_df = pd.DataFrame(rows)[["patient_id", "label"] + expected_names]
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_df.to_csv(out_path, index=False)


def run_topology_cv_feature_extraction(
    patients_df: pd.DataFrame, *, view_arm: str, signal_config_name: str, n_splits: int, seed: int,
    output_dir: Union[str, Path], repo_root: Union[str, Path] = ".", n_repeats: int = 1,
    regional: bool = False, cycle_restricted: bool = False,
) -> None:
    """Direct-topology-feature counterpart of feature_pipeline.run_experimental_cv_feature_extraction."""
    if view_arm not in ("A4C", "A2C", "A4C+A2C"):
        raise FeatureExtractionError(f"Unknown view_arm '{view_arm}'")
    output_dir = Path(output_dir)
    logger.info(
        f"Topology-feature CV extraction: view_arm={view_arm} signal_config={signal_config_name} "
        f"cohort={len(patients_df)} n_splits={n_splits} regional={regional} cycle_restricted={cycle_restricted}"
    )

    for repeat_id in range(n_repeats):
        for fold_id, train_df, val_df in iter_folds(patients_df, n_splits, seed, repeat_id):
            assert_train_val_disjoint(train_df, val_df, repeat_id=repeat_id, fold_id=fold_id)
            fold_dir = output_dir / f"repeat_{repeat_id}" / f"fold_{fold_id}"
            _write_split(train_df, view_arm, signal_config_name, repo_root, fold_dir / "train_features.csv", regional, cycle_restricted)
            _write_split(val_df, view_arm, signal_config_name, repo_root, fold_dir / "val_features.csv", regional, cycle_restricted)
            logger.info(f"repeat={repeat_id} fold={fold_id}: wrote {fold_dir}")

    logger.info(f"Topology-feature CV extraction complete: output_dir={output_dir}")
