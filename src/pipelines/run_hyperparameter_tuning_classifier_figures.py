"""
Per-classifier hyperparameter tuning summary figure runner.
Generates exactly four figures (one per classifier), each comparing
Baseline/Hybrid/RGB before vs after tuning on ROC-AUC, MCC, and Balanced
Accuracy. Reads only already-completed evaluation outputs; never re-runs
evaluation or the tuning search.
"""

from src.evaluation.hyperparameter_tuning_classifier_figures import run_classifier_tuning_figures
from src.utils.config_parser import load_yaml_config


def main():
    config = load_yaml_config("configs/evaluation/hyperparameter_tuning_classifier_figures.yaml")
    result = run_classifier_tuning_figures(config)
    print(f"Generated {len(result['generated_files'])} file(s).")


if __name__ == "__main__":
    main()
