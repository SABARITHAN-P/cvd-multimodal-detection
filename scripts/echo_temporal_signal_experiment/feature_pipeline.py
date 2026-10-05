"""
Experimental Echo CV Feature Extraction (view-ablation x temporal-signal-config)
=====================================================================================
Mirrors src.feature_extraction.echo.echo_cv_feature_pipeline's leakage-safe
discipline (group-aware stratified folds, training-fold-only Normal healthy
reference, per-channel representative selection, train/val/reference
disjointness assertions) but is a SEPARATE implementation, parameterized by:
  - which view(s) to use ("A4C", "A2C", or "A4C+A2C"),
  - which temporal-signal config to construct (scripts.echo_temporal_signal_experiment
    .temporal_signals.SIGNAL_CONFIGS),
so it can run the view-ablation x signal-config combinatorial study.

Reused UNMODIFIED from the frozen Echo pipeline: hvg.build_hvg,
him_distance.{build_spectral_cache, compute_him_distance, DEFAULT_XI,
DEFAULT_GAMMA}, healthy_reference.select_healthy_representative,
temporal_resampling.resample_to_fixed_length,
view_feature_vector.compute_patient_view_him_features, and the frozen
echo_cv_feature_pipeline's own fold-construction/leakage-assertion helpers
(build_splitter, iter_folds, assert_train_val_disjoint,
assert_reference_not_leaked) -- all generic over patients_df/channel set,
none of them modified here.

NOT reused: patient_feature_vector.py (its EXPECTED_VIEW_LENGTH=31 contract
does not fit experimental signal configs with a different channel count) --
this module's own `_combine_views` below is the experiment-local replacement
for the A4C+A2C arm, a direct, unweighted concatenation with no feature
selection/scaling of its own (same spirit as the frozen module, generalized
to an arbitrary channel count).
"""

from pathlib import Path
from typing import Any, Dict, List, Optional, Union

import numpy as np
import pandas as pd

from src.core.exceptions import FeatureExtractionError
from src.feature_extraction.echo.echo_cv_feature_pipeline import (
    assert_reference_not_leaked,
    assert_train_val_disjoint,
    iter_folds,
)
from src.feature_extraction.echo.healthy_reference import select_healthy_representative
from src.feature_extraction.echo.him_distance import DEFAULT_GAMMA, DEFAULT_XI
from src.feature_extraction.echo.hvg import build_hvg
from src.feature_extraction.echo.temporal_resampling import resample_to_fixed_length
from src.feature_extraction.echo.view_feature_vector import (
    PatientViewHIMFeatures,
    compute_patient_view_him_features,
)
from src.utils.io_handler import save_json
from src.utils.logger import get_logger

from scripts.echo_temporal_signal_experiment.preprocessed_cache import get_preprocessed, get_preprocessed_cycle
from scripts.echo_temporal_signal_experiment.temporal_signals import (
    compute_regional_temporal_sequences,
    compute_temporal_sequences,
)

logger = get_logger("echo_experiment_feature_pipeline")

NORMAL_LABEL = 0
VIEW_PATH_COLUMNS = {"A4C": "a4c_path", "A2C": "a2c_path"}


CYCLE_COLUMNS = {"A4C": ("a4c_cycle_start", "a4c_cycle_end"), "A2C": ("a2c_cycle_start", "a2c_cycle_end")}


def _get_sequences(
    row: pd.Series, view: str, signal_config_name: str, repo_root: Union[str, Path],
    regional: bool, cycle_restricted: bool = False,
) -> Dict[str, np.ndarray]:
    if cycle_restricted:
        start_col, end_col = CYCLE_COLUMNS[view]
        frames, mask = get_preprocessed_cycle(
            row[VIEW_PATH_COLUMNS[view]],
            patient_id=row["patient_id"], view=view,
            cycle_start=int(row[start_col]), cycle_end=int(row[end_col]),
            repo_root=repo_root,
        )
    else:
        frames, mask = get_preprocessed(
            row[VIEW_PATH_COLUMNS[view]],
            patient_id=row["patient_id"],
            view=view,
            label=str(row["label"]),
            duplicate_group_id=row["dup_group_id"] if pd.notna(row["dup_group_id"]) else None,
            repo_root=repo_root,
        )
    if regional:
        return compute_regional_temporal_sequences(frames, mask, signal_config_name)
    return compute_temporal_sequences(frames, mask, signal_config_name)


def _build_healthy_representatives(
    view: str,
    healthy_train_df: pd.DataFrame,
    signal_config_name: str,
    repo_root: Union[str, Path],
    regional: bool,
    cycle_restricted: bool = False,
) -> "tuple[Dict[str, np.ndarray], Dict[str, Any], set]":
    if healthy_train_df.empty:
        raise FeatureExtractionError(
            f"Cannot build {view} healthy representatives from zero Normal training-fold patients."
        )
    contributing_patient_ids = list(healthy_train_df["patient_id"])
    channel_graphs: Dict[str, List[np.ndarray]] = {}

    for _, row in healthy_train_df.iterrows():
        sequences = _get_sequences(row, view, signal_config_name, repo_root, regional, cycle_restricted)
        for channel_name, sequence in sequences.items():
            resampled = resample_to_fixed_length(sequence)
            graph = build_hvg(resampled)
            channel_graphs.setdefault(channel_name, []).append(graph)

    representatives: Dict[str, np.ndarray] = {}
    audit: Dict[str, Any] = {}
    for channel_name, graphs in channel_graphs.items():
        result = select_healthy_representative(graphs, xi=DEFAULT_XI, gamma=DEFAULT_GAMMA)
        representatives[channel_name] = result.representative
        audit[channel_name] = {
            "representative_patient_id": contributing_patient_ids[result.representative_index],
            "n_candidates": len(graphs),
        }
    return representatives, audit, set(contributing_patient_ids)


def _combine_views(
    a4c: Optional[PatientViewHIMFeatures], a2c: Optional[PatientViewHIMFeatures]
) -> "tuple[List[str], np.ndarray]":
    """Experiment-local A4C+A2C concatenation (any channel count), replacing
    the frozen patient_feature_vector.py only because that module hardcodes
    a 31-per-view length. Same rule: dims 1..len(A4C) = A4C, then A2C."""
    names: List[str] = []
    values: List[np.ndarray] = []
    if a4c is not None:
        names += [f"A4C_{n}" for n in a4c.feature_names]
        values.append(a4c.values)
    if a2c is not None:
        names += [f"A2C_{n}" for n in a2c.feature_names]
        values.append(a2c.values)
    if not values:
        raise FeatureExtractionError("Cannot combine views: both A4C and A2C records are None.")
    return names, np.concatenate(values).astype(np.float64)


def _compute_patient_record(
    row: pd.Series,
    view_arm: str,
    signal_config_name: str,
    a4c_representatives: Optional[Dict[str, np.ndarray]],
    a2c_representatives: Optional[Dict[str, np.ndarray]],
    repo_root: Union[str, Path],
    regional: bool,
    cycle_restricted: bool = False,
) -> "tuple[List[str], np.ndarray]":
    canonical_label = str(row["label"])
    a4c_record = a2c_record = None

    if view_arm in ("A4C", "A4C+A2C"):
        a4c_sequences = _get_sequences(row, "A4C", signal_config_name, repo_root, regional, cycle_restricted)
        a4c_record = compute_patient_view_him_features(
            row["patient_id"], "A4C", a4c_sequences, a4c_representatives, label=canonical_label
        )
    if view_arm in ("A2C", "A4C+A2C"):
        a2c_sequences = _get_sequences(row, "A2C", signal_config_name, repo_root, regional, cycle_restricted)
        a2c_record = compute_patient_view_him_features(
            row["patient_id"], "A2C", a2c_sequences, a2c_representatives, label=canonical_label
        )

    if view_arm == "A4C":
        return a4c_record.feature_names, a4c_record.values
    if view_arm == "A2C":
        return a2c_record.feature_names, a2c_record.values
    return _combine_views(a4c_record, a2c_record)


def _write_split(
    split_df: pd.DataFrame,
    view_arm: str,
    signal_config_name: str,
    a4c_representatives: Optional[Dict[str, np.ndarray]],
    a2c_representatives: Optional[Dict[str, np.ndarray]],
    repo_root: Union[str, Path],
    out_path: Path,
    regional: bool,
    cycle_restricted: bool = False,
) -> None:
    records = []
    expected_names: Optional[List[str]] = None
    for _, row in split_df.iterrows():
        names, values = _compute_patient_record(
            row, view_arm, signal_config_name, a4c_representatives, a2c_representatives, repo_root, regional, cycle_restricted
        )
        if expected_names is None:
            expected_names = names
        elif names != expected_names:
            raise FeatureExtractionError(
                f"Feature ordering mismatch for patient '{row['patient_id']}'."
            )
        record = dict(zip(names, values.tolist()))
        record["patient_id"] = row["patient_id"]
        record["label"] = int(row["label"])
        records.append(record)

    out_df = pd.DataFrame(records)[["patient_id", "label"] + expected_names]
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_df.to_csv(out_path, index=False)


def run_experimental_cv_feature_extraction(
    patients_df: pd.DataFrame,
    *,
    view_arm: str,
    signal_config_name: str,
    n_splits: int,
    seed: int,
    output_dir: Union[str, Path],
    repo_root: Union[str, Path] = ".",
    n_repeats: int = 1,
    regional: bool = False,
    cycle_restricted: bool = False,
) -> None:
    """
    Runs leakage-safe CV feature extraction for one (view_arm, signal_config)
    combination over `patients_df` (from scripts.echo_temporal_signal_experiment
    .patient_cohorts), writing repeat_R/fold_F/{train,val}_features.csv under
    `output_dir` -- same layout the frozen Fundus/Echo evaluation readers
    (src.evaluation.cross_validation) already consume unmodified.

    `regional=True` uses temporal_signals.compute_regional_temporal_sequences
    (6 geometric sector regions per channel, see regional_masks.py) instead of
    one whole-sector value per channel.
    """
    if view_arm not in ("A4C", "A2C", "A4C+A2C"):
        raise FeatureExtractionError(f"Unknown view_arm '{view_arm}'")
    if n_splits < 2:
        raise FeatureExtractionError(f"n_splits must be >= 2; got {n_splits}")

    output_dir = Path(output_dir)
    logger.info(
        f"Experimental Echo CV feature extraction: view_arm={view_arm} "
        f"signal_config={signal_config_name} cohort={len(patients_df)} n_splits={n_splits} "
        f"n_repeats={n_repeats} seed={seed} output_dir={output_dir}"
    )

    for repeat_id in range(n_repeats):
        for fold_id, train_df, val_df in iter_folds(patients_df, n_splits, seed, repeat_id):
            assert_train_val_disjoint(train_df, val_df, repeat_id=repeat_id, fold_id=fold_id)
            val_patient_ids = set(val_df["patient_id"])
            val_group_ids = set(val_df["group_id"])

            healthy_train_df = train_df[train_df["label"] == NORMAL_LABEL].reset_index(drop=True)
            if healthy_train_df.empty:
                raise FeatureExtractionError(
                    f"repeat={repeat_id} fold={fold_id}: zero Normal training-fold patients."
                )

            a4c_representatives = a2c_representatives = None
            a4c_audit = a2c_audit = {}
            reference_patient_ids: set = set()

            if view_arm in ("A4C", "A4C+A2C"):
                a4c_representatives, a4c_audit, a4c_ref_ids = _build_healthy_representatives(
                    "A4C", healthy_train_df, signal_config_name, repo_root, regional, cycle_restricted
                )
                reference_patient_ids |= a4c_ref_ids
            if view_arm in ("A2C", "A4C+A2C"):
                a2c_representatives, a2c_audit, a2c_ref_ids = _build_healthy_representatives(
                    "A2C", healthy_train_df, signal_config_name, repo_root, regional, cycle_restricted
                )
                reference_patient_ids |= a2c_ref_ids

            assert_reference_not_leaked(
                reference_patient_ids, train_df, val_patient_ids, val_group_ids,
                repeat_id=repeat_id, fold_id=fold_id,
            )

            fold_dir = output_dir / f"repeat_{repeat_id}" / f"fold_{fold_id}"
            _write_split(train_df, view_arm, signal_config_name, a4c_representatives, a2c_representatives, repo_root, fold_dir / "train_features.csv", regional, cycle_restricted)
            _write_split(val_df, view_arm, signal_config_name, a4c_representatives, a2c_representatives, repo_root, fold_dir / "val_features.csv", regional, cycle_restricted)

            save_json(
                {
                    "repeat": repeat_id, "fold": fold_id, "view_arm": view_arm,
                    "signal_config": signal_config_name,
                    "n_train": int(len(train_df)), "n_val": int(len(val_df)),
                    "n_normal_train": int(len(healthy_train_df)),
                    "healthy_reference_patient_ids": sorted(reference_patient_ids),
                    "a4c": a4c_audit, "a2c": a2c_audit,
                },
                fold_dir / "healthy_reference_manifest.json",
            )
            logger.info(f"repeat={repeat_id} fold={fold_id}: wrote {fold_dir}")

    logger.info(f"Experimental Echo CV feature extraction complete: output_dir={output_dir}")
