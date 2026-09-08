"""
Fundus Healthy Reference Pool (Fold-Scoped)
============================================
Builds the multi-sample healthy reference distribution pool used for EMD
comparisons. To prevent data leakage, a manager instance must be constructed
fresh for each cross-validation fold from an explicit mapping of *only* the
Normal-labeled patients in that fold's training split. It never reads a
global manifest or Excel file itself, and it never falls back to a
synthetic/fabricated baseline if the pool would otherwise be empty -- both
of those would silently reintroduce leakage or mask a configuration bug.
"""

from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple, Union

import numpy as np

from src.core.exceptions import ConfigurationError, FeatureExtractionError
from src.feature_extraction.fundus.fft import load_preprocessed_view_image
from src.feature_extraction.fundus.frequency_partition import compute_band_histograms_from_image
from src.utils.logger import get_logger

logger = get_logger("fundus_healthy_reference")

BandHistogram = Tuple[np.ndarray, np.ndarray]
ViewPaths = Dict[str, Union[str, Path]]


class FundusHealthyReferenceManager:
    """
    Holds, per view, per frequency band, the pool of healthy (Normal,
    training-fold-only) patients' spectral histograms used as the EMD
    reference distribution.
    """

    def __init__(
        self,
        healthy_patient_view_paths: Dict[str, ViewPaths],
        bands_config: List[Dict[str, Any]],
        views: Sequence[str] = ("OD", "OS", "DG", "SG"),
    ):
        if not healthy_patient_view_paths:
            raise FeatureExtractionError(
                "Cannot build a healthy reference pool from zero Normal training-fold "
                "patients. This must not silently fall back to a synthetic baseline."
            )

        self.bands = bands_config
        self.views = list(views)
        self._healthy_patient_ids = sorted(healthy_patient_view_paths.keys())
        self._pools: Dict[str, Dict[str, List[BandHistogram]]] = {
            view: {band["name"]: [] for band in self.bands} for view in self.views
        }

        self._build(healthy_patient_view_paths)

    def _build(self, healthy_patient_view_paths: Dict[str, ViewPaths]) -> None:
        for patient_id in self._healthy_patient_ids:
            view_paths = healthy_patient_view_paths[patient_id]
            for view in self.views:
                path = view_paths.get(view)
                if path is None or not Path(path).exists():
                    raise FeatureExtractionError(
                        f"Healthy reference patient '{patient_id}' is missing its "
                        f"preprocessed '{view}' view image: {path}"
                    )
                image = load_preprocessed_view_image(path)
                band_histograms = compute_band_histograms_from_image(image, self.bands)
                for band in self.bands:
                    name = band["name"]
                    self._pools[view][name].append(band_histograms[name])

        logger.info(
            f"Built fold-scoped healthy reference pool from "
            f"{len(self._healthy_patient_ids)} Normal training-fold patients "
            f"across {len(self.views)} views and {len(self.bands)} frequency bands."
        )

    @property
    def healthy_patient_ids(self) -> List[str]:
        """Patient IDs contributing to this fold's reference pool (for leakage audits)."""
        return list(self._healthy_patient_ids)

    def pool(self, view: str, band_name: str) -> List[BandHistogram]:
        """Returns the list of reference histograms for a given view and frequency band."""
        if view not in self._pools:
            raise ConfigurationError(f"Unknown view '{view}'; expected one of {self.views}")
        if band_name not in self._pools[view]:
            raise ConfigurationError(f"Unknown frequency band '{band_name}' for view '{view}'")
        return self._pools[view][band_name]
