"""Custom exceptions for the XAI experiment."""


class XAIExperimentError(Exception):
    """Base exception for XAI experiment errors."""
    pass


class ModelLoadError(XAIExperimentError):
    """Raised when the model fails to load."""
    pass


class ImageLoadError(XAIExperimentError):
    """Raised when an image fails to load or is corrupted."""
    pass


class AttributionError(XAIExperimentError):
    """Raised when attribution computation fails."""
    pass