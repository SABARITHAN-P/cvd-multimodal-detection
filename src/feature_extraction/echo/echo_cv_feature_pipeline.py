"""
Echo Cross-Validated HIM Feature Extraction Pipeline (leakage-safe orchestration)
====================================================================================
Orchestrates the frozen Echo modules into leakage-free, cross-validated 62-D patient
feature tables, mirroring the Fundus branch's
src/feature_extraction/fundus/fundus_feature_pipeline.py in structure/discipline but
NOT its implementation (Echo's per-channel healthy-representative selection and
duplicate-group fold constraint have no Fundus equivalent).

Per fold:
    1. split patients_df with a group-aware stratified splitter (CLAUDE.md Decision 010:
       StratifiedGroupKFold, groups=group_id, never RepeatedStratifiedKFold/StratifiedKFold);
    2. assert train/val patient_id AND group_id disjointness;
    3. take train_df[label == 0] (Normal, per Decision 011's A4C-only patient label rule)
       as this fold's healthy population -- never validation patients, never the full
       cohort, never a prior fold's population;
    4. for A4C and A2C independently: preprocess each Normal-training patient's video
       (frozen preprocessing.py), extract its 31 temporal channels (frozen
       frame_features.py via preprocessing.py's extract_video_temporal_features),
       resample + build one HVG per channel (frozen temporal_resampling.py/hvg.py), then
       call the frozen healthy_reference.select_healthy_representative once per channel
       -- 31 + 31 = 62 representative selections per fold, never combined across views,
       never averaged/synthesized;
    5. assert no validation patient/group contributed to either reference;
    6. for every train AND validation patient, in both views: preprocess, extract
       temporal sequences, then the frozen view_feature_vector.compute_patient_view_him_features
       against this fold's representatives, then the frozen
       patient_feature_vector.combine_patient_view_features for the final 62-D vector
       (dims 1-31 = A4C, dims 32-62 = A2C, per Decision 009) -- never manually
       reconstructed or reordered;
    7. write repeat_R/fold_F/{train,val}_features.csv (patient_id, label, 62 named
       feature columns -- directly loadable by the existing, unmodified
       src/evaluation/cross_validation.py) and healthy_reference_manifest.json (full
       per-channel selection audit).

No healthy reference is ever cached or reused across folds; each fold's loop iteration
builds its own from scratch. No frozen Echo module (preprocessing, frame_features,
temporal_resampling, hvg, him_distance, healthy_reference, view_feature_vector,
patient_feature_vector) is modified or reimplemented here -- only called through its
existing public interface.

REPEATED CV NOTE: scikit-learn has no RepeatedStratifiedGroupKFold. `n_repeats` > 1 is
supported by re-instantiating StratifiedGroupKFold with a different random_state per
repeat (seed + repeat_index) -- the same externally-visible pattern
RepeatedStratifiedKFold itself uses internally for the non-grouped case, not an invented
technique. `n_repeats` defaults to 1 (a single, non-repeated CV pass) because no existing
Echo configuration or CLAUDE.md decision currently mandates repeated CV for the Echo
branch (unlike Fundus's own n_repeats=5, which is Fundus-specific config).
"""

from pathlib import Path
from typing import Any, Dict, List, Set, Tuple, Union

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

from src.core.exceptions import FeatureExtractionError
from src.feature_extraction.echo.healthy_reference import select_healthy_representative
from src.feature_extraction.echo.him_distance import DEFAULT_GAMMA, DEFAULT_XI
from src.feature_extraction.echo.hvg import build_hvg
from src.feature_extraction.echo.patient_feature_vector import (
    PatientEchoFeatureVector,
    PatientEchoIneligible,
    combine_patient_view_features,
)
from src.feature_extraction.echo.temporal_resampling import resample_to_fixed_length
from src.feature_extraction.echo.view_feature_vector import (
    PatientViewHIMFeatures,
    compute_patient_view_him_features,
)
from src.preprocessing.echo.preprocessing import extract_video_temporal_features, preprocess_video
from src.utils.io_handler import save_json
from src.utils.logger import get_logger

logger = get_logger("echo_cv_feature_pipeline")

VIEW_PATH_COLUMNS = {"A4C": "a4c_path", "A2C": "a2c_path"}
NORMAL_LABEL = 0


def _resolve(repo_root: Union[str, Path], relative_path: str) -> Path:
    return Path(repo_root) / relative_path


def _preprocess_and_extract(
    row: pd.Series,
    view: str,
    frame_features_config: Dict[str, Any],
    repo_root: Union[str, Path],
) -> Dict[str, np.ndarray]:
    """Runs the frozen preprocessing + frame-feature stages for one (patient, view)."""
    video_path = _resolve(repo_root, row[VIEW_PATH_COLUMNS[view]])
    preprocessed = preprocess_video(
        video_path,
        patient_id=row["patient_id"],
        view=view,
        label=str(row["label"]),
        tau_flag=False,
        duplicate_group_id=row["dup_group_id"] if pd.notna(row["dup_group_id"]) else None,
    )
    if preprocessed.qc_status == "rejected" or preprocessed.frames is None:
        raise FeatureExtractionError(
            f"Patient '{row['patient_id']}' view '{view}' was rejected by the frozen "
            f"preprocessing stage: {preprocessed.qc_rejection_reason}. A primary-cohort "
            f"patient must never be silently dropped; investigate the source video."
        )
    return extract_video_temporal_features(preprocessed, frame_features_config)


def _build_view_healthy_representatives(
    view: str,
    healthy_train_df: pd.DataFrame,
    frame_features_config: Dict[str, Any],
    repo_root: Union[str, Path],
) -> Tuple[Dict[str, np.ndarray], Dict[str, Any], Set[str]]:
    """
    Builds this fold's per-channel healthy representatives for ONE view, from ONLY the
    Normal training-fold patients in `healthy_train_df` (caller's responsibility, exactly
    as healthy_reference.py's module docstring requires).

    Returns (representatives, audit_by_channel, contributing_patient_ids).
    """
    if healthy_train_df.empty:
        raise FeatureExtractionError(
            f"Cannot build {view} healthy representatives from zero Normal training-fold "
            f"patients for this fold."
        )

    contributing_patient_ids: List[str] = list(healthy_train_df["patient_id"])
    channel_graphs: Dict[str, List[np.ndarray]] = {}

    for _, row in healthy_train_df.iterrows():
        sequences = _preprocess_and_extract(row, view, frame_features_config, repo_root)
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
            "representative_index": result.representative_index,
            "average_distances": [
                None if np.isnan(d) else float(d) for d in result.average_distances.tolist()
            ],
            "xi_used": result.xi_used,
            "gamma_used": result.gamma_used,
            "n_candidates": len(graphs),
        }

    return representatives, audit, set(contributing_patient_ids)


def _compute_patient_vector(
    row: pd.Series,
    a4c_representatives: Dict[str, np.ndarray],
    a2c_representatives: Dict[str, np.ndarray],
    frame_features_config: Dict[str, Any],
    repo_root: Union[str, Path],
) -> PatientEchoFeatureVector:
    a4c_sequences = _preprocess_and_extract(row, "A4C", frame_features_config, repo_root)
    a2c_sequences = _preprocess_and_extract(row, "A2C", frame_features_config, repo_root)

    # Both view records are given the SAME canonical patient-level label (Decision 011),
    # never the (possibly disagreeing) raw per-view video label, so
    # combine_patient_view_features' conflicting-label check never fires spuriously.
    canonical_label = str(row["label"])

    a4c_features: PatientViewHIMFeatures = compute_patient_view_him_features(
        row["patient_id"], "A4C", a4c_sequences, a4c_representatives, label=canonical_label
    )
    a2c_features: PatientViewHIMFeatures = compute_patient_view_him_features(
        row["patient_id"], "A2C", a2c_sequences, a2c_representatives, label=canonical_label
    )

    combined = combine_patient_view_features(a4c_features, a2c_features)
    if isinstance(combined, PatientEchoIneligible):
        raise FeatureExtractionError(
            f"Patient '{row['patient_id']}' unexpectedly ineligible for a 62-D vector inside "
            f"the primary two-view cohort: {combined.reason}. This should be impossible for a "
            f"patient that passed echo_patient_universe's primary-cohort filter."
        )
    return combined


def _write_split(
    split_df: pd.DataFrame,
    a4c_representatives: Dict[str, np.ndarray],
    a2c_representatives: Dict[str, np.ndarray],
    frame_features_config: Dict[str, Any],
    repo_root: Union[str, Path],
    out_path: Path,
) -> None:
    records = []
    expected_names: List[str] = []
    for _, row in split_df.iterrows():
        vector = _compute_patient_vector(row, a4c_representatives, a2c_representatives, frame_features_config, repo_root)
        if not expected_names:
            expected_names = vector.feature_names
        elif vector.feature_names != expected_names:
            raise FeatureExtractionError(
                f"Feature ordering mismatch for patient '{vector.patient_id}': expected "
                f"{expected_names}, got {vector.feature_names}."
            )
        record = dict(zip(vector.feature_names, vector.values.tolist()))
        record["patient_id"] = vector.patient_id
        record["label"] = int(row["label"])
        records.append(record)

    out_df = pd.DataFrame(records)[["patient_id", "label"] + expected_names]
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_df.to_csv(out_path, index=False)


def build_splitter(n_splits: int, seed: int, repeat_id: int = 0) -> StratifiedGroupKFold:
    """Constructs this repeat's group-aware stratified splitter (Decision 010)."""
    return StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed + repeat_id)


def iter_folds(
    patients_df: pd.DataFrame, n_splits: int, seed: int, repeat_id: int = 0
) -> List[Tuple[int, pd.DataFrame, pd.DataFrame]]:
    """
    Pure fold-construction (no I/O, no video decoding, no feature extraction): splits
    `patients_df` for one repeat using build_splitter, returning
    [(fold_id, train_df, val_df), ...] with reset, contiguous indices. Exposed
    separately from run_echo_cv_feature_extraction so fold assignment, grouping, and
    reproducibility can be tested directly without exercising the (heavy, video-decoding)
    feature-extraction path.
    """
    labels = patients_df["label"].to_numpy()
    groups = patients_df["group_id"].to_numpy()
    splitter = build_splitter(n_splits, seed, repeat_id)
    folds = []
    for fold_id, (train_idx, val_idx) in enumerate(splitter.split(patients_df, labels, groups)):
        train_df = patients_df.iloc[train_idx].reset_index(drop=True)
        val_df = patients_df.iloc[val_idx].reset_index(drop=True)
        folds.append((fold_id, train_df, val_df))
    return folds


def assert_train_val_disjoint(
    train_df: pd.DataFrame, val_df: pd.DataFrame, *, repeat_id: int, fold_id: int
) -> None:
    """Mandatory patient_id AND group_id disjointness check for one fold (Decision 010)."""
    train_patient_ids = set(train_df["patient_id"])
    val_patient_ids = set(val_df["patient_id"])
    overlap_patients = train_patient_ids & val_patient_ids
    if overlap_patients:
        raise FeatureExtractionError(
            f"repeat={repeat_id} fold={fold_id}: patient(s) appear in both train and "
            f"validation: {sorted(overlap_patients)}"
        )

    train_group_ids = set(train_df["group_id"])
    val_group_ids = set(val_df["group_id"])
    overlap_groups = train_group_ids & val_group_ids
    if overlap_groups:
        raise FeatureExtractionError(
            f"repeat={repeat_id} fold={fold_id}: duplicate group(s) split across train "
            f"and validation (Decision 010 violation): {sorted(overlap_groups)}"
        )


def assert_reference_not_leaked(
    reference_patient_ids: Set[str],
    train_df: pd.DataFrame,
    val_patient_ids: Set[str],
    val_group_ids: Set[str],
    *,
    repeat_id: int,
    fold_id: int,
) -> None:
    """
    Runtime leakage assertion (mandatory, Step 4): fails loudly if any validation
    patient, or any patient sharing a duplicate group with a validation patient,
    contributed to the healthy reference. Kept as a standalone function so it is
    directly testable against synthetic reference_patient_ids without needing real
    video decoding.
    """
    leaked_patients = reference_patient_ids & val_patient_ids
    assert not leaked_patients, (
        f"repeat={repeat_id} fold={fold_id}: LEAKAGE -- validation patient(s) "
        f"contributed to the healthy reference: {sorted(leaked_patients)}"
    )

    reference_group_ids = set(
        train_df.loc[train_df["patient_id"].isin(reference_patient_ids), "group_id"]
    )
    leaked_groups = reference_group_ids & val_group_ids
    assert not leaked_groups, (
        f"repeat={repeat_id} fold={fold_id}: LEAKAGE -- a validation patient shares a "
        f"duplicate group with a healthy-reference contributor: {sorted(leaked_groups)}"
    )


def run_echo_cv_feature_extraction(
    patients_df: pd.DataFrame,
    *,
    frame_features_config: Dict[str, Any],
    n_splits: int,
    seed: int,
    output_dir: Union[str, Path],
    repo_root: Union[str, Path] = ".",
    n_repeats: int = 1,
) -> None:
    """
    Runs group-aware, stratified, leakage-safe Echo CV feature extraction over
    `patients_df` (the output of echo_patient_universe.load_patient_universe) and writes
    repeat_R/fold_F/{train,val}_features.csv + healthy_reference_manifest.json under
    `output_dir`, mirroring the Fundus branch's output layout.
    """
    if n_splits < 2:
        raise FeatureExtractionError(f"n_splits must be >= 2; got {n_splits}")
    if n_repeats < 1:
        raise FeatureExtractionError(f"n_repeats must be >= 1; got {n_repeats}")

    output_dir = Path(output_dir)

    logger.info(
        f"Echo CV feature extraction starting: cohort={len(patients_df)} patients, "
        f"n_splits={n_splits}, n_repeats={n_repeats}, seed={seed}, output_dir={output_dir}"
    )

    for repeat_id in range(n_repeats):
        for fold_id, train_df, val_df in iter_folds(patients_df, n_splits, seed, repeat_id):
            assert_train_val_disjoint(train_df, val_df, repeat_id=repeat_id, fold_id=fold_id)

            val_patient_ids = set(val_df["patient_id"])
            val_group_ids = set(val_df["group_id"])

            healthy_train_df = train_df[train_df["label"] == NORMAL_LABEL].reset_index(drop=True)
            if healthy_train_df.empty:
                raise FeatureExtractionError(
                    f"repeat={repeat_id} fold={fold_id}: training fold contains zero Normal "
                    f"(non-MI) patients; cannot build a healthy reference."
                )

            a4c_representatives, a4c_audit, a4c_ref_ids = _build_view_healthy_representatives(
                "A4C", healthy_train_df, frame_features_config, repo_root
            )
            a2c_representatives, a2c_audit, a2c_ref_ids = _build_view_healthy_representatives(
                "A2C", healthy_train_df, frame_features_config, repo_root
            )

            reference_patient_ids = a4c_ref_ids | a2c_ref_ids
            assert_reference_not_leaked(
                reference_patient_ids, train_df, val_patient_ids, val_group_ids,
                repeat_id=repeat_id, fold_id=fold_id,
            )

            fold_dir = output_dir / f"repeat_{repeat_id}" / f"fold_{fold_id}"
            _write_split(train_df, a4c_representatives, a2c_representatives, frame_features_config, repo_root, fold_dir / "train_features.csv")
            _write_split(val_df, a4c_representatives, a2c_representatives, frame_features_config, repo_root, fold_dir / "val_features.csv")

            save_json(
                {
                    "repeat": repeat_id,
                    "fold": fold_id,
                    "n_train": int(len(train_df)),
                    "n_val": int(len(val_df)),
                    "n_normal_train": int(len(healthy_train_df)),
                    "healthy_reference_patient_ids": sorted(reference_patient_ids),
                    "a4c": {"n_channels": len(a4c_audit), "channels": a4c_audit},
                    "a2c": {"n_channels": len(a2c_audit), "channels": a2c_audit},
                },
                fold_dir / "healthy_reference_manifest.json",
            )

            logger.info(
                f"repeat={repeat_id} fold={fold_id}: train={len(train_df)} val={len(val_df)} "
                f"normal_train={len(healthy_train_df)} a4c_selections={len(a4c_audit)} "
                f"a2c_selections={len(a2c_audit)} -> {fold_dir}"
            )

    logger.info(f"Echo CV feature extraction complete: output_dir={output_dir}")
