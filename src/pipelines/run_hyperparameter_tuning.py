"""
Leakage-safe nested-CV hyperparameter tuning runner (experiment branch only).
Tunes ANOVA's k and each classifier's hyperparameters for all three fundus
feature representations (Baseline/Hybrid/RGB), reusing the already-extracted,
frozen Phase 1 feature tables. Does not re-run preprocessing or feature
extraction, and does not modify the thesis pipeline's own evaluation outputs
(writes to separate *_tuned/ directories).
"""

from src.evaluation.hyperparameter_tuning import run_hyperparameter_tuning
from src.utils.config_parser import load_yaml_config


def main():
    config = load_yaml_config("configs/evaluation/hyperparameter_search_space.yaml")
    run_hyperparameter_tuning(config)


if __name__ == "__main__":
    main()
