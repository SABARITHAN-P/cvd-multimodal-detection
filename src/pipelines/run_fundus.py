"""
Fundus pipeline runner script.
Invokes FundusPipeline.run(): verifies frozen preprocessing outputs, then runs
cross-validated FFT + EMD feature extraction.
"""

from src.pipelines.fundus_pipeline import FundusPipeline


def main():
    pipeline = FundusPipeline()
    pipeline.run()


if __name__ == "__main__":
    main()
