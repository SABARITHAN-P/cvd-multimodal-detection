"""
Three-way (Baseline/Hybrid/RGB) comparison figure runner.
Reads the already-completed evaluation outputs for all three fundus feature
representations and regenerates every cross-representation comparison
figure. Does not re-run feature extraction or model evaluation.
"""

from src.evaluation.three_way_comparison import run_three_way_comparison
from src.utils.config_parser import load_yaml_config


def main():
    config = load_yaml_config("configs/evaluation/three_way_comparison.yaml")
    run_three_way_comparison(config)


if __name__ == "__main__":
    main()
