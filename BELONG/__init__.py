"""BELONG: ontology-grounded open-set single-cell annotation."""

from .config import Config
from .BELONG import BELONG, run

__all__ = [
    "Config",
    "BELONG",
    "run",
]
__version__ = "1.0.0"
