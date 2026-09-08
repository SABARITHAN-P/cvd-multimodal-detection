"""
Fundus Feature Extractor: 2D FFT -> Frequency Bands -> Multi-Healthy EMD
========================================================================
Implements the strict fundus feature extraction methodology:
1. 2D Fast Fourier Transform (FFT) on preprocessed fundus images.
2. Radial frequency band decomposition into distinct frequency bands (Low, Mid, High).
3. Compares each frequency band distribution against a Multi-Sample Healthy Reference pool.
4. Computes the Earth Mover's Distance (EMD / 1-Wasserstein) for each band.
5. Produces the final Fundus Feature Vector: [EMD_low, EMD_mid, EMD_high].

Strictly prohibits generic handcrafted descriptors (no GLCM, LBP, morphology, statistics).
"""

from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union
import cv2
import numpy as np

from src.core.base_extractor import BaseFeatureExtractor
from src.feature_extraction.fundus.fundus_healthy_reference import FundusHealthyReferenceManager
from src.utils.logger import get_logger

logger = get_logger("fundus_fft_emd_extractor")


class FundusFftEmdExtractor(BaseFeatureExtractor):
    """
    Extracts purely frequency-domain Earth Mover's Distance (EMD) features from retinal fundus images:
    - 2D FFT -> Radial Band Decomposition -> EMD vs Multi-Sample Healthy Reference Pool.
    """

    def __init__(self, config: Optional[Dict[str, Any]] = None):
        super().__init__(config or {})

        bands_cfg = self.config.get("frequency_bands", [
            {"name": "low", "r_min": 0.00, "r_max": 0.15, "bins": 20},
            {"name": "mid", "r_min": 0.15, "r_max": 0.50, "bins": 30},
            {"name": "high", "r_min": 0.50, "r_max": 1.00, "bins": 30}
        ])
        ref_cfg = self.config.get("emd_reference", {})
        ref_dir = ref_cfg.get("reference_dir", "data/reference/healthy_fundus")
        manifest_path = ref_cfg.get("manifest_path", "data/processed/manifest.csv")
        max_healthy = int(ref_cfg.get("max_healthy_samples", 20))

        # Initialize multi-sample healthy reference pool
        self.healthy_reference = FundusHealthyReferenceManager(
            bands_config=bands_cfg,
            reference_dir=ref_dir,
            manifest_path=manifest_path,
            max_healthy_samples=max_healthy
        )

        self.bands = bands_cfg
        self.feature_names = [f"fundus_emd_{b['name']}" for b in self.bands]

    def extract(self, input_data: Union[np.ndarray, str, Path]) -> Tuple[np.ndarray, List[str]]:
        """
        Extracts band-wise EMD features for a single fundus image.

        Args:
            input_data: 2D/3D numpy array or file path to fundus image.

        Returns:
            Tuple[np.ndarray, List[str]]: [EMD_low, EMD_mid, EMD_high] and feature names.
        """
        # 1. Compute 2D FFT and decompose into radial frequency band distributions
        band_dists = self.healthy_reference.compute_band_distributions(input_data)

        # 2. Compute Earth Mover's Distance against the multi-sample healthy reference pool
        emd_dict = self.healthy_reference.compute_emd(band_dists)

        values = [emd_dict.get(f"emd_{b['name']}", 0.0) for b in self.bands]
        return np.array(values, dtype=np.float64), self.feature_names

    def extract_patient_features(self, patient_dir: Path) -> Tuple[np.ndarray, List[str]]:
        """
        Extracts patient-level fundus feature vector by aggregating (mean pooling)
        across all available fundus images (OD, OS, follow-ups) for the patient.

        Args:
            patient_dir: Directory containing preprocessed fundus images for the patient.

        Returns:
            Tuple[np.ndarray, List[str]]: Unified patient-level fundus feature vector.
        """
        # Search for images in final/ or directly in patient directory
        image_files = sorted(
            list((patient_dir / "final").glob("*.png"))
            if (patient_dir / "final").exists()
            else list(patient_dir.glob("*.png")) + list(patient_dir.glob("*.jpg"))
        )

        if not image_files:
            logger.warning(f"No fundus images found for patient in {patient_dir}")
            return np.zeros(len(self.feature_names), dtype=np.float64), self.feature_names

        image_vectors = []
        for img_path in image_files:
            try:
                vec, _ = self.extract(img_path)
                image_vectors.append(vec)
            except Exception as e:
                logger.warning(f"Failed fundus extraction on {img_path}: {e}")

        if not image_vectors:
            return np.zeros(len(self.feature_names), dtype=np.float64), self.feature_names

        # Mean pooling across multiple fundus acquisitions (OD/OS)
        patient_vector = np.mean(image_vectors, axis=0)
        return patient_vector, self.feature_names

