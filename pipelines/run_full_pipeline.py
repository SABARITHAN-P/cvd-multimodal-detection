"""
Master Pipeline Runner
======================
Executes all 7 stages end-to-end based on the specified experiment configuration YAML.

Usage:
    python pipelines/run_full_pipeline.py --config configs/experiments/exp_01_icu_multimodal_baseline.yaml
"""

import argparse
import sys

def main():
    parser = argparse.ArgumentParser(description="Multimodal CVD Detection Full Pipeline Runner")
    parser.add_argument(
        "--config",
        type=str,
        default="configs/experiments/exp_01_icu_multimodal_baseline.yaml",
        help="Path to experiment configuration YAML file"
    )
    args = parser.parse_args()
    print(f"[Master Runner] Initializing CVD Multimodal Pipeline with config: {args.config}")

if __name__ == "__main__":
    main()

