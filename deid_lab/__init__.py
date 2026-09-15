"""
DEID Lab: Medical imaging de-identification virtual lab.

A comprehensive toolkit for de-identifying DICOM and NIfTI medical imaging files
following customizable recipe-based rules, with support for:
- Metadata de-identification
- Burned-in text detection and redaction via PaddleOCR + GLiNER
- Batch job management with audit logging and reporting
"""

from deid_lab.logging_config import configure_logging

__version__ = "0.1.0"
__author__ = "Research Triangle Institute"
# NOTE: the submodule names here are not imported, so `from deid_lab import *`
# raises.  Phase 9 fixes that; configure_logging below *is* imported, so a
# surface can reach it as `from deid_lab import configure_logging`.
__all__ = [
    "configure_logging",
    "recipe",
    "processors",
    "pipeline",
    "redaction",
    "audit",
]
