"""
DTW Two-Sided-Prototype CV Pipeline (new methodology companion)
=====================================================================
Companion to feature_pipeline.py (HIM-distance) and topology_feature_pipeline.py
(direct graph features), for the DTW methodology (dtw_features.py). Per fold:
builds ONE Normal-class and ONE Abnormal-class DTW prototype sequence per channel
from ONLY the training fold's patients of that label (never validation patients --
same leakage discipline as the frozen healthy_reference.py), then computes each
patient's (distance_to_normal, distance_to_abnormal) for every channel -- 2x the
channel count worth of features.

Reused UNMODIFIED: echo_cv_feature_pipeline.{iter_folds, assert_train_val_disjoint},
temporal_resampling.resample_to_fixed_length, dtw_features.{select_class_prototype,
compute_dtw_prototype_features}.

Writes the same repeat_R/fold_F/{train,val}_features.csv layout every other
methodology in this experiment uses, so evaluate.py needs no changes.
"""

from pathlib import Path
from typing import Dict, List, Union

import numpy as np
import pandas as pd

from src.core.exceptions import FeatureExtractionError
from src.feature_extraction.echo.echo_cv_feature_pipeline import assert_train_val_disjoint, iter_folds
from src.feature_extraction.echo.temporal_resampling import resample_to_fixed_length
from src.utils.io_handler import save_json
from src.utils.logger import get_logger

from scripts.echo_temporal_signal_experiment.dtw_features import (
    compute_dtw_prototype_features,
    select_class_prototype,
)
from scripts.echo_temporal_signal_experiment.feature_pipeline import CYCLE_COLUMNS, VIEW_PATH_COLUMNS
from scripts.echo_temporal_signal_experiment.preprocessed_cache import get_preprocessed, get_preprocessed_cycle
from scripts.echo_temporal_signal_experiment.temporal_signals import (
    compute_regional_temporal_sequences,
    compute_temporal_sequences,
)

logger = get_logger("echo_experiment_dtw_pipeline")

NORMAL_LABEL = 0
ABNORMAL_LABEL = 1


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


def _resampled_sequences_for_view(
    rows: pd.DataFrame, view: str, signal_config_name: str, repo_root: Union[str, Path],
    regional: bool, cycle_restricted: bool,
) -> "Dict[str, Dict[str, np.ndarray]]":
    """{patient_id: {channel_name: 50-sample resampled sequence}} for every row."""
    out: Dict[str, Dict[str, np.ndarray]] = {}
    for _, row in rows.iterrows():
        sequences = _get_sequences(row, view, signal_config_name, repo_root, regional, cycle_restricted)
        out[row["patient_id"]] = {name: resample_to_fixed_length(seq) for name, seq in sequences.items()}
    return out


def _build_view_prototypes(
    train_df: pd.DataFrame, view: str, signal_config_name: str, repo_root: Union[str, Path],
    regional: bool, cycle_restricted: bool,
) -> "tuple[Dict[str, np.ndarray], Dict[str, np.ndarray], Dict[str, dict]]":
    resampled = _resampled_sequences_for_view(train_df, view, signal_config_name, repo_root, regional, cycle_restricted)
    channel_names = next(iter(resampled.values())).keys()

    normal_ids = train_df.loc[train_df["label"] == NORMAL_LABEL, "patient_id"].tolist()
    abnormal_ids = train_df.loc[train_df["label"] == ABNORMAL_LABEL, "patient_id"].tolist()
    if not normal_ids or not abnormal_ids:
        raise FeatureExtractionError(f"{view}: training fold must contain both Normal and Abnormal patients.")

    normal_prototypes: Dict[str, np.ndarray] = {}
    abnormal_prototypes: Dict[str, np.ndarray] = {}
    audit: Dict[str, dict] = {}
    for channel in channel_names:
        normal_seqs = [resampled[pid][channel] for pid in normal_ids]
        abnormal_seqs = [resampled[pid][channel] for pid in abnormal_ids]
        normal_result = select_class_prototype(normal_seqs)
        abnormal_result = select_class_prototype(abnormal_seqs)
        normal_prototypes[channel] = normal_result.prototype
        abnormal_prototypes[channel] = abnormal_result.prototype
        audit[channel] = {
            "normal_prototype_patient": normal_ids[normal_result.prototype_index],
            "abnormal_prototype_patient": abnormal_ids[abnormal_result.prototype_index],
        }
    return normal_prototypes, abnormal_prototypes, audit


def _compute_patient_record(
    patient_id: str, view_arm: str,
    a4c_sequences: "Dict[str, Dict[str, np.ndarray]]", a2c_sequences: "Dict[str, Dict[str, np.ndarray]]",
    a4c_normal_proto: Dict[str, np.ndarray], a4c_abnormal_proto: Dict[str, np.ndarray],
    a2c_normal_proto: Dict[str, np.ndarray], a2c_abnormal_proto: Dict[str, np.ndarray],
) -> Dict[str, float]:
    record: Dict[str, float] = {}
    if view_arm in ("A4C", "A4C+A2C"):
        for channel, seq in a4c_sequences[patient_id].items():
            d_n, d_ab = compute_dtw_prototype_features(seq, a4c_normal_proto[channel], a4c_abnormal_proto[channel])
            record[f"A4C_{channel}__dtw_normal"] = d_n
            record[f"A4C_{channel}__dtw_abnormal"] = d_ab
    if view_arm in ("A2C", "A4C+A2C"):
        for channel, seq in a2c_sequences[patient_id].items():
            d_n, d_ab = compute_dtw_prototype_features(seq, a2c_normal_proto[channel], a2c_abnormal_proto[channel])
            record[f"A2C_{channel}__dtw_normal"] = d_n
            record[f"A2C_{channel}__dtw_abnormal"] = d_ab
    return record


def run_dtw_cv_feature_extraction(
    patients_df: pd.DataFrame, *, view_arm: str, signal_config_name: str, n_splits: int, seed: int,
    output_dir: Union[str, Path], repo_root: Union[str, Path] = ".", n_repeats: int = 1,
    regional: bool = False, cycle_restricted: bool = False,
) -> None:
    if view_arm not in ("A4C", "A2C", "A4C+A2C"):
        raise FeatureExtractionError(f"Unknown view_arm '{view_arm}'")
    output_dir = Path(output_dir)
    logger.info(
        f"DTW CV extraction: view_arm={view_arm} signal_config={signal_config_name} "
        f"cohort={len(patients_df)} n_splits={n_splits}"
    )

    for repeat_id in range(n_repeats):
        for fold_id, train_df, val_df in iter_folds(patients_df, n_splits, seed, repeat_id):
            assert_train_val_disjoint(train_df, val_df, repeat_id=repeat_id, fold_id=fold_id)
            all_df = pd.concat([train_df, val_df], ignore_index=True)

            a4c_normal_proto = a4c_abnormal_proto = a2c_normal_proto = a2c_abnormal_proto = {}
            a4c_sequences = a2c_sequences = {}
            a4c_audit = a2c_audit = {}

            if view_arm in ("A4C", "A4C+A2C"):
                a4c_normal_proto, a4c_abnormal_proto, a4c_audit = _build_view_prototypes(
                    train_df, "A4C", signal_config_name, repo_root, regional, cycle_restricted
                )
                a4c_sequences = _resampled_sequences_for_view(all_df, "A4C", signal_config_name, repo_root, regional, cycle_restricted)
            if view_arm in ("A2C", "A4C+A2C"):
                a2c_normal_proto, a2c_abnormal_proto, a2c_audit = _build_view_prototypes(
                    train_df, "A2C", signal_config_name, repo_root, regional, cycle_restricted
                )
                a2c_sequences = _resampled_sequences_for_view(all_df, "A2C", signal_config_name, repo_root, regional, cycle_restricted)

            for split_name, split_df in (("train", train_df), ("val", val_df)):
                records = []
                expected_names = None
                for _, row in split_df.iterrows():
                    features = _compute_patient_record(
                        row["patient_id"], view_arm, a4c_sequences, a2c_sequences,
                        a4c_normal_proto, a4c_abnormal_proto, a2c_normal_proto, a2c_abnormal_proto,
                    )
                    names = list(features.keys())
                    if expected_names is None:
                        expected_names = names
                    elif names != expected_names:
                        raise FeatureExtractionError(f"Feature ordering mismatch for patient '{row['patient_id']}'.")
                    features["patient_id"] = row["patient_id"]
                    features["label"] = int(row["label"])
                    records.append(features)
                out_df = pd.DataFrame(records)[["patient_id", "label"] + expected_names]
                fold_dir = output_dir / f"repeat_{repeat_id}" / f"fold_{fold_id}"
                fold_dir.mkdir(parents=True, exist_ok=True)
                out_df.to_csv(fold_dir / f"{split_name}_features.csv", index=False)

            save_json(
                {"repeat": repeat_id, "fold": fold_id, "view_arm": view_arm, "signal_config": signal_config_name,
                 "a4c_prototypes": a4c_audit, "a2c_prototypes": a2c_audit},
                output_dir / f"repeat_{repeat_id}" / f"fold_{fold_id}" / "dtw_prototype_manifest.json",
            )
            logger.info(f"repeat={repeat_id} fold={fold_id}: wrote {output_dir / f'repeat_{repeat_id}' / f'fold_{fold_id}'}")

    logger.info(f"DTW CV extraction complete: output_dir={output_dir}")
