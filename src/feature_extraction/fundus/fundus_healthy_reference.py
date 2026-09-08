"""
Fundus Multi-Sample Healthy Reference Manager
=============================================
Manages a pool of healthy retinal fundus reference samples for frequency-band
Earth Mover's Distance (EMD) comparisons.

Supports dynamic reference pools:
1. User-supplied reference images in a dedicated folder.
2. Automatic discovery of normal/healthy patients (Label == 0) from the master manifest.
3. Canonical healthy retinal spectral power baselines for fallback/testing.
4. Adding new healthy reference samples dynamically at runtime without code modification.
"""

from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union
import cv2
import numpy as np
import pandas as pd
from scipy import stats

from src.utils.logger import get_logger

logger = get_logger("fundus_healthy_reference")


class FundusHealthyReferenceManager:
    """
    Maintains and computes spectral distributions from multiple healthy fundus samples,
    evaluating Earth Mover's Distance (1-Wasserstein) for frequency bands.
    """

    def __init__(
        self,
        bands_config: Optional[List[Dict[str, Any]]] = None,
        reference_dir: Optional[Union[str, Path]] = None,
        manifest_path: Optional[Union[str, Path]] = None,
        max_healthy_samples: int = 20
    ):
        self.bands = bands_config or [
            {"name": "low", "r_min": 0.00, "r_max": 0.15, "bins": 20},
            {"name": "mid", "r_min": 0.15, "r_max": 0.50, "bins": 30},
            {"name": "high", "r_min": 0.50, "r_max": 1.00, "bins": 30}
        ]
        self.reference_dir = Path(reference_dir) if reference_dir else Path("data/reference/healthy_fundus")
        self.manifest_path = Path(manifest_path) if manifest_path else Path("data/processed/manifest.csv")
        self.max_healthy_samples = max_healthy_samples

        # In-memory store: band_name -> list of 1D reference probability distributions
        # Each entry in list is a tuple: (x_coordinates, probability_weights)
        self._reference_distributions: Dict[str, List[Tuple[np.ndarray, np.ndarray]]] = {
            b["name"]: [] for b in self.bands
        }

        # Initialize reference samples
        self.load_healthy_references()

    def _prepare_image(self, input_data: Union[np.ndarray, str, Path]) -> np.ndarray:
        """Loads and normalizes fundus image to 2D uint8 array."""
        if isinstance(input_data, (str, Path)):
            p = Path(input_data)
            if not p.exists():
                raise FileNotFoundError(f"Fundus reference image not found: {p}")
            img = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)
            if img is None:
                raise ValueError(f"Failed to read image from {p}")
            return img

        if isinstance(input_data, np.ndarray):
            if input_data.ndim == 3:
                if input_data.shape[-1] == 3:
                    return cv2.cvtColor(input_data, cv2.COLOR_BGR2GRAY)
                return input_data[:, :, 0]
            return input_data.astype(np.uint8)

        raise TypeError(f"Unsupported image type: {type(input_data)}")

    def compute_band_distributions(self, image: np.ndarray) -> Dict[str, Tuple[np.ndarray, np.ndarray]]:
        """
        Performs 2D FFT and extracts 1D radial spectral energy distributions
        for each frequency band.
        """
        img = self._prepare_image(image)
        h, w = img.shape

        # 2D FFT and Log Magnitude
        f_transform = np.fft.fftshift(np.fft.fft2(img.astype(np.float64)))
        magnitude = np.abs(f_transform)
        log_mag = np.log1p(magnitude)

        # Normalized Radial Coordinate Grid [0, 1]
        center_y, center_x = h / 2.0, w / 2.0
        y_coords, x_coords = np.ogrid[:h, :w]
        r_dist = np.sqrt((x_coords - center_x) ** 2 + (y_coords - center_y) ** 2)
        r_max = min(h, w) / 2.0
        r_norm = np.clip(r_dist / r_max, 0.0, 1.0)

        band_distributions = {}

        for band in self.bands:
            name = band["name"]
            r_min = band["r_min"]
            r_max_b = band["r_max"]
            n_bins = int(band.get("bins", 20))

            # Mask frequencies inside this band
            mask = (r_norm >= r_min) & (r_norm < r_max_b)
            r_vals = r_norm[mask]
            mag_vals = log_mag[mask]

            # Linear coordinates of bins for Wasserstein distance
            bin_edges = np.linspace(r_min, r_max_b, n_bins + 1)
            x_coords_bins = 0.5 * (bin_edges[:-1] + bin_edges[1:])

            if len(r_vals) == 0 or np.sum(mag_vals) == 0:
                weights = np.ones(n_bins) / float(n_bins)
            else:
                bin_indices = np.clip(
                    np.digitize(r_vals, bin_edges) - 1,
                    0,
                    n_bins - 1
                )
                weights = np.bincount(bin_indices, weights=mag_vals, minlength=n_bins).astype(np.float64)
                total_w = np.sum(weights)
                weights = weights / total_w if total_w > 0 else np.ones(n_bins) / float(n_bins)

            band_distributions[name] = (x_coords_bins, weights)

        return band_distributions

    def add_reference_sample(self, image: Union[np.ndarray, str, Path]) -> None:
        """Adds a single healthy fundus image into the healthy reference pool."""
        try:
            band_dists = self.compute_band_distributions(image)
            for name, dist_tuple in band_dists.items():
                self._reference_distributions[name].append(dist_tuple)
        except Exception as e:
            logger.warning(f"Could not add healthy fundus sample to reference pool: {e}")

    def load_healthy_references(self) -> int:
        """
        Populates the reference pool from:
        1. Reference folder (data/reference/healthy_fundus)
        2. Master manifest (Label == 0 / Normal)
        3. Synthetic biological retinal baseline (fallback)
        """
        loaded_count = 0

        # Source 1: Check reference folder
        if self.reference_dir.exists():
            image_files = sorted(
                list(self.reference_dir.glob("*.jpg"))
                + list(self.reference_dir.glob("*.png"))
                + list(self.reference_dir.glob("*.jpeg"))
            )
            for img_file in image_files[: self.max_healthy_samples]:
                self.add_reference_sample(img_file)
                loaded_count += 1

        # Source 2: Auto-discover healthy patients from manifest
        if loaded_count < self.max_healthy_samples and self.manifest_path.exists():
            try:
                df = pd.read_csv(self.manifest_path)
                normal_df = df[(df["Label"] == 0.0) | (df["Status"].astype(str).str.lower() == "normal")]

                for _, row in normal_df.iterrows():
                    if loaded_count >= self.max_healthy_samples:
                        break
                    # Try preprocessed fundus first
                    pid = str(row["PatientID"])
                    processed_final = Path("data/processed/fundus") / pid / "final"
                    found_img = None
                    if processed_final.exists():
                        p_imgs = list(processed_final.glob("*.png"))
                        if p_imgs:
                            found_img = p_imgs[0]

                    # If not found, try raw paths
                    if not found_img:
                        raw_str = str(row.get("Fundus_Paths", ""))
                        for p in raw_str.split(";"):
                            if p.strip() and Path(p.strip()).exists():
                                found_img = Path(p.strip())
                                break

                    if found_img:
                        self.add_reference_sample(found_img)
                        loaded_count += 1
            except Exception as e:
                logger.warning(f"Manifest discovery for healthy fundus failed: {e}")

        # Source 3: Baseline Fallback if zero healthy files on disk
        if loaded_count == 0:
            logger.info("Initializing canonical healthy retinal spectral decay baseline.")
            self._create_canonical_baselines()
            loaded_count = 1

        logger.info(f"Loaded {loaded_count} healthy reference samples across {len(self.bands)} frequency bands.")
        return loaded_count

    def _create_canonical_baselines(self) -> None:
        """
        Generates canonical healthy baseline distributions following natural
        retinal vascular 1/f^alpha spectral power scaling.
        """
        for band in self.bands:
            name = band["name"]
            r_min = band["r_min"]
            r_max_b = band["r_max"]
            n_bins = int(band.get("bins", 20))

            bin_edges = np.linspace(r_min, r_max_b, n_bins + 1)
            x_coords = 0.5 * (bin_edges[:-1] + bin_edges[1:])

            # Power law decay 1 / (1 + 10 * r)^1.5
            decay_weights = 1.0 / (1.0 + 10.0 * x_coords) ** 1.5
            decay_weights /= np.sum(decay_weights)

            self._reference_distributions[name].append((x_coords, decay_weights))

    def compute_emd(self, patient_band_distributions: Dict[str, Tuple[np.ndarray, np.ndarray]]) -> Dict[str, float]:
        """
        Computes Earth Mover's Distance (1-Wasserstein) for each frequency band
        against the multi-sample healthy reference pool.

        Returns:
            Dict[str, float]: {band_name: mean_emd_distance}
        """
        results = {}

        for band in self.bands:
            name = band["name"]
            if name not in patient_band_distributions:
                results[f"emd_{name}"] = 0.0
                continue

            u_coords, u_weights = patient_band_distributions[name]
            ref_list = self._reference_distributions.get(name, [])

            if not ref_list:
                results[f"emd_{name}"] = 0.0
                continue

            emd_values = []
            for v_coords, v_weights in ref_list:
                dist = stats.wasserstein_distance(
                    u_coords,
                    v_coords,
                    u_weights=u_weights,
                    v_weights=v_weights
                )
                emd_values.append(float(dist))

            # Average EMD against all healthy reference samples
            results[f"emd_{name}"] = float(np.mean(emd_values))

        return results

