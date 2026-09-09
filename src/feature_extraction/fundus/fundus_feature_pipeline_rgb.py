"""
RGB Ablation: Fold-Safe Feature Extraction (Phase 1 RGB Investigation)
=========================================================================
Runs the identical leakage-safe Repeated Stratified 5x5 cross-validation
protocol as `fundus_feature_pipeline.py`, but over 12 pseudo-views
(4 views x {R, G, B} channels, materialized by rgb_channel_materializer.py)
instead of 4 single (green-channel/grayscale) views -- producing a 36-D
feature vector (12 pseudo-views x 3 bands) per patient instead of 12-D.

Reuses, unmodified: FundusHealthyReferenceManager, FundusFftEmdExtractor,
feature_vector.feature_names, load_patient_universe, and seed_everything.
The only new logic is the pseudo-view path bookkeeping, since the frozen
4-view naming (VIEW_PATH_COLUMNS) does not generalize to 12 pseudo-views.
"""

from pathlib import Path
from typing import Any, Dict, List

import pandas as pd
from sklearn.model_selection import RepeatedStratifiedKFold

from src.core.exceptions import FeatureExtractionError
from src.feature_extraction.fundus.feature_vector import feature_names
from src.feature_extraction.fundus.fundus_feature_pipeline import load_patient_universe
from src.feature_extraction.fundus.fundus_fft_emd_extractor import FundusFftEmdExtractor
from src.feature_extraction.fundus.fundus_healthy_reference import FundusHealthyReferenceManager
from src.feature_extraction.fundus.rgb_channel_materializer import rgb_pseudo_views
from src.utils.io_handler import save_json
from src.utils.logger import get_logger
from src.utils.seed_manager import seed_everything

logger = get_logger("fundus_feature_pipeline_rgb")


def run_cv_feature_extraction_rgb(
    patients_df: pd.DataFrame,
    patient_pseudo_view_paths: Dict[str, Dict[str, str]],
    config: Dict[str, Any],
    output_dir: str,
) -> None:
    """
    Same leakage-safe fold loop as run_cv_feature_extraction, but keyed on
    12 RGB pseudo-views instead of 4 single-channel views.
    """
    bands_config = config["frequency_bands"]
    views = rgb_pseudo_views()
    aggregation = config.get("healthy_reference", {}).get("aggregation", "mean")
    cv_cfg = config.get("cross_validation", {})
    n_splits = int(cv_cfg.get("n_splits", 5))
    n_repeats = int(cv_cfg.get("n_repeats", 5))
    seed = int(cv_cfg.get("seed", 42))

    seed_everything(seed)

    output_dir_path = Path(output_dir)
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
                f"repeat={repeat_id} fold={fold_id}: training fold contains zero Normal patients."
            )

        healthy_view_paths = {row["patient_id"]: patient_pseudo_view_paths[row["patient_id"]] for _, row in healthy_df.iterrows()}
        reference = FundusHealthyReferenceManager(healthy_view_paths, bands_config, views=views)

        val_patient_ids = set(val_df["patient_id"])
        leaked = set(reference.healthy_patient_ids) & val_patient_ids
        if leaked:
            raise FeatureExtractionError(
                f"repeat={repeat_id} fold={fold_id}: data leakage -- validation patients in healthy reference: {sorted(leaked)}"
            )

        extractor = FundusFftEmdExtractor(reference, config={"healthy_reference": {"aggregation": aggregation}})

        fold_dir = output_dir_path / f"repeat_{repeat_id}" / f"fold_{fold_id}"
        for split_name, split_df in (("train", train_df), ("val", val_df)):
            _extract_and_write_split(extractor, split_df, patient_pseudo_view_paths, names, fold_dir / f"{split_name}_features.csv")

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
            f"[RGB] repeat={repeat_id} fold={fold_id}: train={len(train_df)} val={len(val_df)} "
            f"healthy_ref={len(healthy_df)} -> {fold_dir}"
        )


def _extract_and_write_split(
    extractor: FundusFftEmdExtractor,
    split_df: pd.DataFrame,
    patient_pseudo_view_paths: Dict[str, Dict[str, str]],
    expected_names: List[str],
    out_path: Path,
) -> None:
    records = []
    for _, row in split_df.iterrows():
        view_paths = patient_pseudo_view_paths[row["patient_id"]]
        vector, names = extractor.extract_patient(view_paths)
        if names != expected_names:
            raise FeatureExtractionError(f"Feature ordering mismatch for patient {row['patient_id']}")
        record = dict(zip(names, vector.tolist()))
        record["patient_id"] = row["patient_id"]
        record["label"] = int(row["label"])
        records.append(record)

    out_df = pd.DataFrame(records)[["patient_id", "label"] + expected_names]
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_df.to_csv(out_path, index=False)
