"""
Fundus Pipeline Orchestrator.
Encapsulates preprocessing verification and cross-validated FFT + EMD feature
extraction. Classifier training and evaluation are not yet implemented
(Phase 1 continuation, see PROJECT_STATE.md) and are not invoked here.
"""

from pathlib import Path
from typing import Any, Dict

from src.core.exceptions import ConfigurationError
from src.feature_extraction.fundus.fundus_feature_pipeline import (
    load_patient_universe,
    run_cv_feature_extraction,
)
from src.utils.config_parser import load_yaml_config
from src.utils.logger import get_logger

logger = get_logger("fundus_pipeline")


class FundusPipeline:
    """Orchestrates the Fundus branch: verified preprocessing -> FFT + EMD feature extraction."""

    def __init__(self, config_path: str = "configs/fundus.yaml"):
        self.config_path = config_path
        self.config: Dict[str, Any] = load_yaml_config(config_path)

    def _verify_preprocessing_stage(self) -> Path:
        """
        Verifies the frozen preprocessing stage has already produced its
        manifest. Preprocessing is not re-run here: it is validated and
        frozen, and this pipeline must not silently re-invoke or alter it.
        """
        prep_cfg = self.config.get("preprocessing", {})
        manifest_path = Path(prep_cfg.get("manifest_path", "datasets/processed/fundus/manifest_fundus_processed.csv"))

        if not manifest_path.exists():
            raise ConfigurationError(
                f"Preprocessing manifest not found at {manifest_path}. "
                f"The Fundus preprocessing stage must be run first: "
                f"python -m src.preprocessing.fundus.fundus_pipeline"
            )

        logger.info(f"Verified frozen preprocessing outputs (manifest: {manifest_path}).")
        return manifest_path

    def run(self) -> None:
        """Executes the Fundus branch: verify preprocessing, then run FFT + EMD feature extraction."""
        logger.info(f"Executing FundusPipeline with config: {self.config_path}")

        manifest_path = self._verify_preprocessing_stage()

        feature_cfg_path = self.config.get("feature_extraction", {}).get(
            "config_path", "configs/features/fundus_features.yaml"
        )
        feature_config = load_yaml_config(feature_cfg_path)

        patients_df = load_patient_universe(
            excel_path=feature_config["paths"]["excel_metadata"],
            preprocessing_manifest_path=manifest_path,
            label_column=feature_config["healthy_reference"]["label_column"],
            healthy_value=feature_config["healthy_reference"]["healthy_value"],
            patient_code_column=feature_config["healthy_reference"]["patient_code_column"],
        )

        run_cv_feature_extraction(
            patients_df=patients_df,
            config=feature_config,
            output_dir=feature_config["paths"]["output_dir"],
        )

        logger.info("FundusPipeline completed: feature extraction stage finished successfully.")
