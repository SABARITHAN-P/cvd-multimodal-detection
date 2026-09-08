"""
Domain-Specific Exceptions
==========================
Custom exceptions to enforce Clean Architecture boundaries and clear error diagnostics.
"""

class CVDDomainError(Exception):
    """Base exception for all domain errors."""
    pass


class PatientMappingNotFoundError(CVDDomainError):
    """Raised when an ICU patient's name in ECG PDF cannot be matched to any DICOM file."""
    pass


class IncompleteModalityError(CVDDomainError):
    """Raised when a multimodal pipeline requires both Fundus and Echo, but one is missing."""
    pass


class InvalidDICOMError(CVDDomainError):
    """Raised when a DICOM file is corrupted or lacks expected cine frames."""
    pass


class FeatureDimensionMismatchError(CVDDomainError):
    """Raised when feature matrices have inconsistent dimensions across modalities."""
    pass


class ConfigurationError(CVDDomainError):
    """Raised when a required configuration key or file is missing or invalid."""
    pass

