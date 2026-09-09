"""
Phase 1 RGB Investigation: end-to-end ablation runner.
Materializes per-channel (R, G, B) preprocessed images from the frozen
pipeline's saved color originals, extracts 36-D FFT+EMD features under the
identical leakage-safe Repeated Stratified 5x5 CV protocol, then runs the
unmodified Phase 2 evaluation pipeline against them -- producing results
directly comparable to the 12-D green-channel baseline.
"""

from pathlib import Path

import pandas as pd

from src.evaluation.fundus_evaluation_pipeline import run_evaluation
from src.feature_extraction.fundus.fundus_feature_pipeline import load_patient_universe
from src.feature_extraction.fundus.fundus_feature_pipeline_rgb import run_cv_feature_extraction_rgb
from src.feature_extraction.fundus.rgb_channel_materializer import materialize_dataset_rgb_channels
from src.utils.config_parser import load_yaml_config
from src.utils.logger import get_logger

logger = get_logger("run_fundus_rgb_ablation")


def main():
    feature_config = load_yaml_config("configs/features/fundus_features_rgb.yaml")
    eval_config = load_yaml_config("configs/evaluation/fundus_rgb_evaluation.yaml")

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

    logger.info("Materializing per-channel (R,G,B) preprocessed images...")
    pseudo_view_paths = materialize_dataset_rgb_channels(
        manifest_df=manifest_df,
        output_root=Path(feature_config["paths"]["rgb_channels_dir"]),
    )
    # keep only VALID/labeled patients present in patients_df
    pseudo_view_paths = {pid: paths for pid, paths in pseudo_view_paths.items() if pid in set(patients_df["patient_id"])}

    logger.info("Running leakage-safe 25-fold RGB feature extraction...")
    run_cv_feature_extraction_rgb(
        patients_df=patients_df,
        patient_pseudo_view_paths=pseudo_view_paths,
        config=feature_config,
        output_dir=feature_config["paths"]["output_dir"],
    )

    logger.info("Running classical ML evaluation on RGB features...")
    run_evaluation(eval_config)

    logger.info("RGB ablation complete.")


if __name__ == "__main__":
    main()
