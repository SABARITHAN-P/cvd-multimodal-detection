"""
Fundus Feature Extractor: 2D FFT -> Radial Frequency Bands -> EMD vs Fold-Scoped Healthy Reference
====================================================================================================
Implements the approved fundus feature extraction methodology:
1. 2D FFT on a preprocessed fundus view image, log-magnitude, normalized.
2. Radial-only frequency band decomposition (Low, Mid, High) -- no angular partitioning.
3. Earth Mover's Distance (1-Wasserstein) against a fold-scoped, Normal-only healthy
   reference pool, computed independently per view (OD, OS, DG, SG never mixed).
4. Assembles the fixed 12-dimensional patient feature vector:
   [OD_low, OD_mid, OD_high, OS_low, OS_mid, OS_high, DG_low, DG_mid, DG_high, SG_low, SG_mid, SG_high]

Strictly excludes generic handcrafted descriptors (no GLCM, LBP, morphology, statistics).

A FundusFftEmdExtractor instance is bound to a single FundusHealthyReferenceManager,
which itself is bound to a single cross-validation fold's Normal training patients.
A new extractor (and a new reference manager) must be constructed for every fold.
"""

from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np

from src.core.base_extractor import BaseFeatureExtractor
from src.core.exceptions import ConfigurationError, FeatureExtractionError
from src.feature_extraction.fundus.emd import compute_emd_to_pool
from src.feature_extraction.fundus.feature_vector import assemble_patient_vector
from src.feature_extraction.fundus.fft import load_preprocessed_view_image
from src.feature_extraction.fundus.frequency_partition import compute_band_histograms_from_image
from src.feature_extraction.fundus.fundus_healthy_reference import FundusHealthyReferenceManager
from src.utils.logger import get_logger

logger = get_logger("fundus_fft_emd_extractor")

ViewInput = Tuple[Union[str, Path, np.ndarray], str]


class FundusFftEmdExtractor(BaseFeatureExtractor):
    """
    Extracts frequency-domain EMD features from a single fundus view image
    against a fold-scoped healthy reference pool, and assembles the full
    12-dimensional (4 views x 3 bands) patient-level feature vector.
    """

    def __init__(
        self,
        healthy_reference: FundusHealthyReferenceManager,
        config: Optional[Dict[str, Any]] = None,
    ):
        super().__init__(config or {})
        self.healthy_reference = healthy_reference
        # Bands must match exactly what the reference pool was built with.
        self.bands = healthy_reference.bands
        self.band_names: List[str] = [band["name"] for band in self.bands]
        self.views: List[str] = healthy_reference.views
        self.aggregation = self.config.get("healthy_reference", {}).get("aggregation", "mean")

    def extract(self, input_data: ViewInput) -> Tuple[np.ndarray, List[str]]:
        """
        Extracts band-wise EMD features for a single fundus view image.

        Args:
            input_data: (image, view) where image is a file path or a 2D
                numpy array, and view is one of the configured views
                (OD/OS/DG/SG). The view determines which reference pool the
                image is compared against -- views are never mixed.

        Returns:
            Tuple[np.ndarray, List[str]]: [EMD_low, EMD_mid, EMD_high] (in
            band-config order) and matching "{view}_{band}" feature names.
        """
        image, view = input_data
        if view not in self.views:
            raise ConfigurationError(f"Unknown view '{view}'; expected one of {self.views}")

        image_array = load_preprocessed_view_image(image) if isinstance(image, (str, Path)) else image
        band_histograms = compute_band_histograms_from_image(image_array, self.bands)

        values: List[float] = []
        names: List[str] = []
        for band in self.bands:
            name = band["name"]
            pool = self.healthy_reference.pool(view, name)
            emd_value = compute_emd_to_pool(band_histograms[name], pool, aggregation=self.aggregation)
            values.append(emd_value)
            names.append(f"{view}_{name}")

        return np.array(values, dtype=np.float64), names

    def extract_patient(self, view_image_paths: Dict[str, Union[str, Path]]) -> Tuple[np.ndarray, List[str]]:
        """
        Extracts the full 12-dimensional patient-level feature vector by
        computing EMD independently for every required view, then assembling
        them in fixed [OD_low..OD_high, OS_low..OS_high, DG_low..DG_high,
        SG_low..SG_high] order. Views are never aggregated/mean-pooled
        together -- each view's 3 EMD values pass through untouched.

        Args:
            view_image_paths: mapping of view name (OD/OS/DG/SG) to the
                patient's preprocessed image path for that view.

        Returns:
            Tuple[np.ndarray, List[str]]: 12-D feature vector and names.
        """
        emd_by_view_band: Dict[str, Dict[str, float]] = {}

        for view in self.views:
            path = view_image_paths.get(view)
            if path is None:
                raise FeatureExtractionError(f"Missing preprocessed image path for required view '{view}'")

            values, names = self.extract((path, view))
            # Slice by the known view-name length rather than splitting on "_",
            # since a view name may itself contain an underscore (e.g. the RGB
            # ablation's pseudo-views "OD_R", "OD_G", ...).
            emd_by_view_band[view] = {
                name[len(view) + 1:]: float(value) for name, value in zip(names, values)
            }

        return assemble_patient_vector(emd_by_view_band, views=self.views, band_names=self.band_names)
