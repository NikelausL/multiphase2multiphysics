"""
astromultiphase: characteristic scales ruling astrophysical multiphase gas.

Computes the time scales, length scales and dimensionless numbers (Damkohler,
Reynolds, Field, Knudsen, ...) of a cold structure, its hot surroundings and
the mixing layer between them, and draws regime maps of the dominant physics.

Reference: Ledos, Gronke, Gaspari et al., "The critical scales ruling
astrophysical multiphase gas: application to the cosmic evolution of the
circum-galactic medium" (PASA, in preparation).
"""
from importlib.metadata import PackageNotFoundError, version

from .config import ModelConfig
from .model import MultiphaseModel

# Single source of truth for the version: pyproject.toml
try:
    __version__ = version("astromultiphase")
except PackageNotFoundError:   # running from a source tree that is not installed
    __version__ = "unknown"

__all__ = ["ModelConfig", "MultiphaseModel", "__version__"]
