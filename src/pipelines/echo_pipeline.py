"""
Echo Pipeline Orchestrator.
Thin orchestrator mirroring src/pipelines/fundus_pipeline.py's structure: loads
configuration, builds the leakage-free patient universe, then invokes the Echo CV
feature-extraction pipeline. All actual CV/leakage/reference-construction logic lives in
src/feature_extraction/echo/echo_cv_feature_pipeline.py, not here.
"""

from typing import Any, Dict

from src.feature_extraction.echo.echo_cv_feature_pipeline import run_echo_cv_feature_extraction
from src.feature_extraction.echo.echo_patient_universe import load_patient_universe
from src.utils.config_parser import load_yaml_config
from src.utils.logger import get_logger

logger = get_logger("echo_pipeline")


class EchoPipeline:
    """Orchestrates the Echo branch: patient universe -> leakage-safe CV feature extraction."""

    def __init__(self, config_path: str = "configs/echo.yaml"):
        self.config_path = config_path
        self.config: Dict[str, Any] = load_yaml_config(config_path)

    def run(self) -> None:
        logger.info(f"Executing EchoPipeline with config: {self.config_path}")

        cv_config_path = self.config.get("feature_extraction", {}).get(
            "cv_config_path", "configs/features/echo_cv.yaml"
        )
        cv_config = load_yaml_config(cv_config_path)

        paths = cv_config.get("paths", {})
        manifest_path = paths.get("manifest_path", "outputs/reports/echo_hmcqu/patient_manifest.csv")
        frame_features_config_path = paths.get(
            "frame_features_config", "configs/features/echo_frame_features.yaml"
        )
        output_dir = paths.get("output_dir", "outputs/features/echo")

        patients_df = load_patient_universe(manifest_path)

        frame_features_config = load_yaml_config(frame_features_config_path)
        cross_validation = cv_config.get("cross_validation", {})

        run_echo_cv_feature_extraction(
            patients_df,
            frame_features_config=frame_features_config,
            n_splits=int(cross_validation.get("n_splits", 5)),
            n_repeats=int(cross_validation.get("n_repeats", 1)),
            seed=int(cross_validation.get("seed", 42)),
            output_dir=output_dir,
        )

        logger.info("EchoPipeline completed: Echo CV feature extraction finished successfully.")
