"""
Hybrid Ablation runner (24-D): OD/OS independent R/G/B channels + frozen
single-channel DG/SG, motivated by the measured RGB-investigation finding
that OD/OS carry genuine, low-correlation chromatic information while
DG/SG's channels are >0.9998 redundant with each other.
"""

from pathlib import Path

import pandas as pd

from src.evaluation.fundus_evaluation_pipeline import run_evaluation
from src.evaluation.fundus_visualization import run_visualization
from src.feature_extraction.fundus.fundus_feature_pipeline import load_patient_universe
from src.feature_extraction.fundus.fundus_feature_pipeline_hybrid import (
    build_hybrid_view_paths,
    run_cv_feature_extraction_hybrid,
)
from src.utils.config_parser import load_yaml_config
from src.utils.logger import get_logger

logger = get_logger("run_fundus_hybrid_ablation")


def main():
    feature_config = load_yaml_config("configs/features/fundus_features_hybrid.yaml")
    eval_config = load_yaml_config("configs/evaluation/fundus_hybrid_evaluation.yaml")

    manifest_path = feature_config["paths"]["preprocessing_manifest"]
    manifest_df = pd.read_csv(manifest_path)
    manifest_df["patient_id"] = manifest_df["patient_id"].astype(str).str.strip().str.upper()

    patients_df = load_patient_universe(
        excel_path=feature_config["paths"]["excel_metadata"],
        preprocessing_manifest_path=manifest_path,
        label_column=feature_config["healthy_reference_labels"]["label_column"],
        healthy_value=feature_config["healthy_reference_labels"]["healthy_value"],
        patient_code_column=feature_config["healthy_reference_labels"]["patient_code_column"],
    )

    logger.info("Building hybrid view paths (OD/OS per-channel + frozen DG/SG)...")
    hybrid_view_paths = build_hybrid_view_paths(manifest_df, Path(feature_config["paths"]["rgb_channels_dir"]))
    hybrid_view_paths = {pid: paths for pid, paths in hybrid_view_paths.items() if pid in set(patients_df["patient_id"])}

    logger.info("Running leakage-safe 25-fold Hybrid feature extraction...")
    run_cv_feature_extraction_hybrid(
        patients_df=patients_df,
        patient_hybrid_view_paths=hybrid_view_paths,
        config=feature_config,
        output_dir=feature_config["paths"]["output_dir"],
    )

    logger.info("Running classical ML evaluation on Hybrid features...")
    run_evaluation(eval_config)

    logger.info("Generating visualization plots (identical style/naming to baseline)...")
    run_visualization(eval_config)

    logger.info("Hybrid ablation complete.")


if __name__ == "__main__":
    main()
