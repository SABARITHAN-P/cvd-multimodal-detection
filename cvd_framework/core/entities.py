"""
Core Domain Entities & Value Objects
====================================
Defines immutable data contracts used across all pipeline stages.
"""

from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Any
import numpy as np


@dataclass(frozen=True)
class ModalityPaths:
    """Paths to raw and intermediate files for a given patient."""
    patient_id: str
    fundus_paths: List[Path]
    echo_dicom_path: Optional[Path] = None
    ecg_pdf_path: Optional[Path] = None
    preprocessed_fundus_paths: List[Path] = field(default_factory=list)
    preprocessed_echo_frames_dir: Optional[Path] = None


@dataclass
class PatientRecord:
    """Represents a unified patient entity across any dataset (ICU or Mixed)."""
    patient_id: str
    label: int  # 0: Healthy / Normal, 1: CVD / Abnormal
    cohort: str  # "icu" or "mixed"
    clinical_data: Dict[str, Any] = field(default_factory=dict)
    modalities: Optional[ModalityPaths] = None

    @property
    def has_multimodal_pair(self) -> bool:
        """Returns True if patient has both Fundus and Echo data available."""
        if not self.modalities:
            return False
        has_fundus = len(self.modalities.fundus_paths) > 0
        has_echo = self.modalities.echo_dicom_path is not None and self.modalities.echo_dicom_path.exists()
        return has_fundus and has_echo


@dataclass
class FeatureBundle:
    """Holds extracted feature vectors for a patient."""
    patient_id: str
    label: int
    fundus_features: Optional[np.ndarray] = None
    echo_features: Optional[np.ndarray] = None
    fused_features: Optional[np.ndarray] = None
    optimized_features: Optional[np.ndarray] = None
    feature_names: List[str] = field(default_factory=list)


@dataclass
class EvaluationMetrics:
    """Standard clinical evaluation metrics."""
    accuracy: float
    sensitivity: float
    specificity: float
    f1_score: float
    roc_auc: float
    confusion_matrix: np.ndarray
    classifier_name: str

