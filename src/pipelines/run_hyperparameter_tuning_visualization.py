"""
Hyperparameter tuning study -- thesis figure runner.
Reads the already-completed pre-tuning and post-tuning evaluation outputs
and regenerates every publication-quality thesis/mentor figure. Does not
re-run feature extraction, evaluation, or the tuning search.
"""

from src.evaluation.hyperparameter_tuning_visualization import run_hyperparameter_tuning_visualization
from src.utils.config_parser import load_yaml_config


def main():
    config = load_yaml_config("configs/evaluation/hyperparameter_tuning_visualization.yaml")
    result = run_hyperparameter_tuning_visualization(config)

    for rep_check in result["validation"]["patient_counts"]:
        if rep_check["mismatches"]:
            print(f"WARNING -- patient-count mismatch for {rep_check['representation']}: {rep_check['mismatches']}")

    sig = result["validation"]["significance"]
    print(f"Significant comparisons: {sig['n_significant']} / {sig['n_total']} (non-significant: {sig['n_not_significant']})")
    print(f"Generated {len(result['generated_files'])} file(s).")


if __name__ == "__main__":
    main()
