"""
DEID Lab: Medical imaging de-identification virtual lab.

A comprehensive toolkit for de-identifying DICOM and NIfTI medical imaging files
following customizable recipe-based rules, with support for:
- Metadata de-identification
- Burned-in text detection and redaction via PaddleOCR + GLiNER
- Batch job management with audit logging and reporting
"""

__version__ = "0.1.0"
__author__ = "Research Triangle Institute"
__all__ = ["recipe", "processors", "pipeline", "redaction", "audit"]
