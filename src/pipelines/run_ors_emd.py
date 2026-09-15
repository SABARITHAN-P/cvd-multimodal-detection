"""
ORS-EMD (Optimal Representative Selection via Pairwise EMD) experiment
runner. Runs Experiment A (pure representative-based classification) and
Experiment B (EMD-representative features through the frozen classifier
pipeline) for all three fundus feature representations. Does not modify
the frozen production pipeline, its configs, or its results -- writes only
to outputs/evaluation/fundus_ors_emd/.
"""

from src.evaluation.ors_emd import run_ors_emd_experiment
from src.utils.config_parser import load_yaml_config


def main():
    config = load_yaml_config("configs/evaluation/ors_emd.yaml")
    run_ors_emd_experiment(config)


if __name__ == "__main__":
    main()
