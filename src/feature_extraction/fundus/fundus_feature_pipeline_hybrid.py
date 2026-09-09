"""
Hybrid Ablation: Fold-Safe Feature Extraction (24-D)
=======================================================
Implements the scientifically-motivated hybrid representation identified by
the RGB investigation: OD and OS are genuine color fundus photographs with
low inter-channel correlation (~0.18-0.78, measured), so they keep
independent R/G/B channels; DG and SG are already near-monochrome
acquisitions (>0.9998 inter-channel correlation, measured), so they keep the
frozen single-channel pipeline unchanged.

Hybrid views (8 total, in this fixed order):
    OD_R, OD_G, OD_B   (from rgb_channel_materializer.py, views=["OD"])
    OS_R, OS_G, OS_B   (from rgb_channel_materializer.py, views=["OS"])
    DG                 (frozen preprocessing output, manifest `dg_path`)
    SG                 (frozen preprocessing output, manifest `sg_path`)
-> 8 pseudo-views x 3 bands = 24-D patient vector.

This module duplicates no FFT, EMD, or evaluation logic: it reuses
FundusHealthyReferenceManager and FundusFftEmdExtractor (both unmodified,
exactly as used by the 12-D baseline and the 36-D RGB ablation) by simply
feeding them 8 pseudo-view names instead of 4 or 12. The only new code is
the fold loop's path bookkeeping, mirroring
fundus_feature_pipeline_rgb.run_cv_feature_extraction_rgb (itself not
modified, per the "do not touch baseline/RGB" constraint -- see the module
docstring there for why this loop is not shared via a common helper).

Reused, unmodified, from elsewhere in the codebase:
    - FundusHealthyReferenceManager, FundusFftEmdExtractor (fundus_healthy_reference.py, fundus_fft_emd_extractor.py)
    - feature_vector.feature_names
    - fundus_feature_pipeline.load_patient_universe
    - rgb_channel_materializer.materialize_dataset_rgb_channels (called with views=["OD","OS"] only)
    - seed_manager.seed_everything
"""

from pathlib import Path
from typing import Any, Dict, List

import pandas as pd
from sklearn.model_selection import RepeatedStratifiedKFold

from src.core.exceptions import FeatureExtractionError
from src.feature_extraction.fundus.feature_vector import feature_names
from src.feature_extraction.fundus.fundus_fft_emd_extractor import FundusFftEmdExtractor
from src.feature_extraction.fundus.fundus_healthy_reference import FundusHealthyReferenceManager
from src.feature_extraction.fundus.rgb_channel_materializer import materialize_dataset_rgb_channels
from src.utils.io_handler import save_json
from src.utils.logger import get_logger
from src.utils.seed_manager import seed_everything

logger = get_logger("fundus_feature_pipeline_hybrid")

HYBRID_RGB_VIEWS = ["OD", "OS"]  # views materialized as independent R/G/B channels
HYBRID_MONO_VIEWS = ["DG", "SG"]  # views kept as the frozen single-channel pipeline
HYBRID_VIEWS = ["OD_R", "OD_G", "OD_B", "OS_R", "OS_G", "OS_B", "DG", "SG"]


def build_hybrid_view_paths(manifest_df: pd.DataFrame, rgb_channels_dir: Path) -> Dict[str, Dict[str, str]]:
    """
    Materializes OD/OS per-channel images (reusing rgb_channel_materializer.py
    unmodified, restricted to views=["OD","OS"] so DG/SG are never touched)
    and combines them with the frozen manifest's dg_path/sg_path to produce,
    per patient, the 8 hybrid pseudo-view paths.
    """
    valid_df = manifest_df[manifest_df["status"] == "VALID"]

    rgb_paths = materialize_dataset_rgb_channels(
        manifest_df=manifest_df,
        output_root=rgb_channels_dir,
        views=HYBRID_RGB_VIEWS,
    )

    hybrid_paths: Dict[str, Dict[str, str]] = {}
    for _, row in valid_df.iterrows():
        patient_id = row["patient_id"]
        if patient_id not in rgb_paths:
            continue
        paths = dict(rgb_paths[patient_id])  # OD_R, OD_G, OD_B, OS_R, OS_G, OS_B
        paths["DG"] = row["dg_path"]
        paths["SG"] = row["sg_path"]
        hybrid_paths[patient_id] = paths

    return hybrid_paths


def run_cv_feature_extraction_hybrid(
    patients_df: pd.DataFrame,
    patient_hybrid_view_paths: Dict[str, Dict[str, str]],
    config: Dict[str, Any],
    output_dir: str,
) -> None:
    """Same leakage-safe fold loop as the baseline/RGB pipelines, keyed on the 8 hybrid pseudo-views."""
    bands_config = config["frequency_bands"]
    views = HYBRID_VIEWS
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

        healthy_view_paths = {row["patient_id"]: patient_hybrid_view_paths[row["patient_id"]] for _, row in healthy_df.iterrows()}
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
            _extract_and_write_split(extractor, split_df, patient_hybrid_view_paths, names, fold_dir / f"{split_name}_features.csv")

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
            f"[Hybrid] repeat={repeat_id} fold={fold_id}: train={len(train_df)} val={len(val_df)} "
            f"healthy_ref={len(healthy_df)} -> {fold_dir}"
        )


def _extract_and_write_split(
    extractor: FundusFftEmdExtractor,
    split_df: pd.DataFrame,
    patient_hybrid_view_paths: Dict[str, Dict[str, str]],
    expected_names: List[str],
    out_path: Path,
) -> None:
    records = []
    for _, row in split_df.iterrows():
        view_paths = patient_hybrid_view_paths[row["patient_id"]]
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
