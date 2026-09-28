"""
Echo Phase 2 evaluation runner script.
Runs the classical ML evaluation pipeline (StandardScaler -> ANOVA -> PCA ->
SMOTE -> Classifier) across every Echo cross-validation fold (Decision 012/013).
"""

from src.evaluation.echo_evaluation_pipeline import run_evaluation
from src.utils.config_parser import load_yaml_config


def main():
    config = load_yaml_config("configs/evaluation/echo_evaluation.yaml")
    run_evaluation(config)


if __name__ == "__main__":
    main()
