"""Platform-wide exception hierarchy.

Catching ``AlphaEngineError`` at pipeline boundaries lets orchestration
code distinguish our failures from third-party bugs.
"""


class AlphaEngineError(Exception):
    """Base class for all platform errors."""


class ProviderError(AlphaEngineError):
    """A data provider failed after exhausting retries."""


class DataQualityError(AlphaEngineError):
    """Data failed validation badly enough to abort a pipeline step."""


class ConfigurationError(AlphaEngineError):
    """Configuration is missing or invalid."""
