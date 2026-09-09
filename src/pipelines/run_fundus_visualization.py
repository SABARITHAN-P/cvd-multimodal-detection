"""
Fundus Phase 2 visualization runner script.
Reads the already-computed outputs/evaluation/fundus/*.csv files and renders
publication-quality tables and figures to outputs/evaluation/fundus/plots/.
Does not modify preprocessing, feature extraction, or evaluation logic.
"""

from src.evaluation.fundus_visualization import run_visualization
from src.utils.config_parser import load_yaml_config


def main():
    config = load_yaml_config("configs/evaluation/fundus_evaluation.yaml")
    run_visualization(config)


if __name__ == "__main__":
    main()
