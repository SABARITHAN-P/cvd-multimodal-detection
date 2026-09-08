"""
Fundus FFT + EMD Feature Extraction Pipeline
=============================================
Orchestrates leakage-safe, cross-validated feature extraction for the fundus
branch:
1. Loads the Excel master file (metadata source of truth) and the frozen
   preprocessing manifest, joining strictly on Patient code / patient_id.
2. Restricts to the 97 VALID preprocessed patients (SRM001, the reserved
   Included ICU patients SRM102-SRM117, MISSING_FOLDER and
   MISSING_REQUIRED_VIEW patients are excluded by construction, since only
   VALID rows carry usable OD/OS/DG/SG paths).
3. Runs patient-level Repeated Stratified K-Fold cross-validation.
4. For every (repeat, fold): builds a healthy reference pool from *only* the
   Normal-labeled training-fold patients, asserts no validation patient
   leaked into that pool, then extracts the 12-D feature vector for every
   train and validation patient against that fold's reference.
5. Serializes per-fold train/val feature tables and a healthy-reference
   manifest under outputs/features/fundus/.
"""

from pathlib import Path
from typing import Any, Dict, List, Union

import pandas as pd
from sklearn.model_selection import RepeatedStratifiedKFold

from src.core.exceptions import FeatureExtractionError
from src.feature_extraction.fundus.feature_vector import feature_names
from src.feature_extraction.fundus.fundus_fft_emd_extractor import FundusFftEmdExtractor
from src.feature_extraction.fundus.fundus_healthy_reference import FundusHealthyReferenceManager
from src.utils.io_handler import save_json
from src.utils.logger import get_logger
from src.utils.seed_manager import seed_everything

logger = get_logger("fundus_feature_pipeline")

REQUIRED_VIEWS = ["OD", "OS", "DG", "SG"]
VIEW_PATH_COLUMNS = {"OD": "od_path", "OS": "os_path", "DG": "dg_path", "SG": "sg_path"}


def load_patient_universe(
    excel_path: Union[str, Path],
    preprocessing_manifest_path: Union[str, Path],
    label_column: str = "Status",
    healthy_value: str = "Normal",
    patient_code_column: str = "Patient code",
) -> pd.DataFrame:
    """
    Builds the leakage-safe patient universe: the 97 VALID preprocessed
    patients, each joined to its Excel label by Patient code (never by name).
    """
    excel_path = Path(excel_path)
    manifest_path = Path(preprocessing_manifest_path)

    if not excel_path.exists():
        raise FeatureExtractionError(f"Excel metadata file not found: {excel_path}")
    if not manifest_path.exists():
        raise FeatureExtractionError(f"Preprocessing manifest not found: {manifest_path}")

    excel_df = pd.read_excel(excel_path)
    if patient_code_column not in excel_df.columns:
        raise FeatureExtractionError(f"Excel file missing required column '{patient_code_column}'")
    excel_df["patient_id"] = excel_df[patient_code_column].astype(str).str.strip().str.upper()

    manifest_df = pd.read_csv(manifest_path)
    manifest_df["patient_id"] = manifest_df["patient_id"].astype(str).str.strip().str.upper()

    valid_df = manifest_df[manifest_df["status"] == "VALID"].copy()
    if valid_df.empty:
        raise FeatureExtractionError(f"No VALID patients found in preprocessing manifest: {manifest_path}")

    merged = valid_df.merge(
        excel_df[["patient_id", label_column]],
        on="patient_id",
        how="left",
        validate="one_to_one",
    )

    missing_label = merged[merged[label_column].isna()]
    if not missing_label.empty:
        raise FeatureExtractionError(
            f"VALID preprocessed patients missing an Excel '{label_column}' label: "
            f"{sorted(missing_label['patient_id'].tolist())}"
        )

    normalized_status = merged[label_column].astype(str).str.strip().str.title()
    label_map = {healthy_value.title(): 0, "Abnormal": 1}
    merged["label"] = normalized_status.map(label_map)

    unmapped = merged[merged["label"].isna()]
    if not unmapped.empty:
        bad_values = sorted(normalized_status[merged["label"].isna()].unique().tolist())
        raise FeatureExtractionError(
            f"Unrecognized '{label_column}' values in Excel (expected '{healthy_value}' or 'Abnormal'): {bad_values}"
        )
    merged["label"] = merged["label"].astype(int)

    for view, column in VIEW_PATH_COLUMNS.items():
        missing_paths = merged[merged[column].isna() | (merged[column].astype(str).str.strip() == "")]
        if not missing_paths.empty:
            raise FeatureExtractionError(
                f"VALID patients missing preprocessed '{view}' path: {sorted(missing_paths['patient_id'].tolist())}"
            )

    logger.info(
        f"Loaded patient universe: {len(merged)} VALID patients "
        f"({int((merged['label'] == 0).sum())} Normal, {int((merged['label'] == 1).sum())} Abnormal)."
    )
    return merged.reset_index(drop=True)


def build_view_paths(row: pd.Series) -> Dict[str, str]:
    """Extracts the {view: preprocessed_image_path} mapping for one patient row."""
    return {view: str(row[column]) for view, column in VIEW_PATH_COLUMNS.items()}


def run_cv_feature_extraction(
    patients_df: pd.DataFrame,
    config: Dict[str, Any],
    output_dir: Union[str, Path],
) -> None:
    """
    Runs Repeated Stratified K-Fold cross-validation and writes leakage-safe,
    fold-scoped 12-D feature tables for every repeat/fold to output_dir.
    """
    bands_config = config["frequency_bands"]
    views = config.get("views", REQUIRED_VIEWS)
    aggregation = config.get("healthy_reference", {}).get("aggregation", "mean")
    cv_cfg = config.get("cross_validation", {})
    n_splits = int(cv_cfg.get("n_splits", 5))
    n_repeats = int(cv_cfg.get("n_repeats", 5))
    seed = int(cv_cfg.get("seed", 42))

    seed_everything(seed)

    output_dir = Path(output_dir)
    names = feature_names(views, [band["name"] for band in bands_config])

    splitter = RepeatedStratifiedKFold(n_splits=n_splits, n_repeats=n_repeats, random_state=seed)
    labels = patients_df["label"].to_numpy()

    for split_index, (train_idx, val_idx) in enumerate(splitter.split(patients_df, labels)):
        repeat_id = split_index // n_splits
        fold_id = split_index % n_splits

        train_df = patients_df.iloc[train_idx]
        val_df = patients_df.iloc[val_idx]

        healthy_df = train_df[train_df["label"] == 0]
        if healthy_df.empty:
            raise FeatureExtractionError(
                f"repeat={repeat_id} fold={fold_id}: training fold contains zero Normal "
                f"patients; cannot build a healthy reference pool."
            )

        healthy_view_paths = {row["patient_id"]: build_view_paths(row) for _, row in healthy_df.iterrows()}
        reference = FundusHealthyReferenceManager(healthy_view_paths, bands_config, views=views)

        val_patient_ids = set(val_df["patient_id"])
        leaked = set(reference.healthy_patient_ids) & val_patient_ids
        if leaked:
            raise FeatureExtractionError(
                f"repeat={repeat_id} fold={fold_id}: data leakage detected -- validation "
                f"patients present in the healthy reference pool: {sorted(leaked)}"
            )

        extractor = FundusFftEmdExtractor(reference, config={"healthy_reference": {"aggregation": aggregation}})

        fold_dir = output_dir / f"repeat_{repeat_id}" / f"fold_{fold_id}"
        for split_name, split_df in (("train", train_df), ("val", val_df)):
            _extract_and_write_split(extractor, split_df, names, fold_dir / f"{split_name}_features.csv")

        save_json(
            {
                "repeat": repeat_id,
                "fold": fold_id,
                "n_train": int(len(train_df)),
                "n_val": int(len(val_df)),
                "healthy_patient_ids": reference.healthy_patient_ids,
            },
            fold_dir / "healthy_reference_manifest.json",
        )

        logger.info(
            f"repeat={repeat_id} fold={fold_id}: train={len(train_df)} val={len(val_df)} "
            f"healthy_ref={len(healthy_df)} -> {fold_dir}"
        )


def _extract_and_write_split(
    extractor: FundusFftEmdExtractor,
    split_df: pd.DataFrame,
    expected_names: List[str],
    out_path: Path,
) -> None:
    records = []
    for _, row in split_df.iterrows():
        vector, names = extractor.extract_patient(build_view_paths(row))
        if names != expected_names:
            raise FeatureExtractionError(
                f"Feature ordering mismatch for patient {row['patient_id']}: "
                f"expected {expected_names}, got {names}"
            )
        record = dict(zip(names, vector.tolist()))
        record["patient_id"] = row["patient_id"]
        record["label"] = int(row["label"])
        records.append(record)

    out_df = pd.DataFrame(records)[["patient_id", "label"] + expected_names]
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_df.to_csv(out_path, index=False)
