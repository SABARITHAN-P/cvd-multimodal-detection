"""
ORS-EMD per-representation figure runner. Reads the already-completed
frozen (old) and ORS-EMD (new) evaluation outputs and writes a plots/
folder under each of outputs/evaluation/fundus_ors_emd/{baseline,hybrid,rgb}/.
Does not re-run feature extraction, evaluation, or the ORS-EMD experiment.
"""

from src.evaluation.ors_emd_visualization import run_ors_emd_visualization
from src.utils.config_parser import load_yaml_config


def main():
    config = load_yaml_config("configs/evaluation/ors_emd_visualization.yaml")
    result = run_ors_emd_visualization(config)
    total = sum(len(r["generated_files"]) for r in result.values())
    print(f"Generated {total} file(s) across {len(result)} representation(s).")


if __name__ == "__main__":
    main()
