"""NIfTI file processing and de-identification."""
from __future__ import annotations

import logging
import json
import os
import time
from typing import Optional

import nibabel as nib

from deid_lab.types import Recipe, FileAuditLog

logger = logging.getLogger(__name__)

# Default fields to remove from NIfTI BIDS sidecars
DEFAULT_NIFTI_REMOVE_FIELDS = [
    "PatientName",
    "PatientID",
    "PatientBirthDate",
    "InstitutionName",
    "InstitutionAddress",
    "DeviceSerialNumber",
    "AcquisitionDate",
    "AcquisitionDateTime",
    "StudyDate",
    "SeriesDate",
    "OperatorName",
    "ReferringPhysicianName",
    "PerformingPhysicianName",
]

# Fields to keep (not removed)
NIFTI_KEEP_FIELDS = ["PatientSex", "PatientAge", "PatientWeight", "PatientSize"]


class NIfTIProcessor:
    """Process and de-identify NIfTI files."""

    def __init__(self, recipe: Optional[Recipe] = None):
        """
        Initialize NIfTI processor.

        Args:
            recipe: De-identification recipe (currently not used for NIfTI)
        """
        self.recipe = recipe

    def process_file(self, input_path: str, output_path: str) -> FileAuditLog:
        """
        De-identify a NIfTI file and its sidecars.

        Args:
            input_path: Path to input .nii or .nii.gz file
            output_path: Path to output de-identified file

        Returns:
            Audit log for the file
        """
        # perf_counter, not the wall clock -- see defect #28.
        start_time = time.perf_counter()
        audit = FileAuditLog(
            file_path=input_path,
            file_type="nifti",
            input_hash=self._compute_file_hash(input_path),
        )

        try:
            # Load NIfTI
            nifti = nib.load(input_path)

            # De-identify header
            self._de_identify_header(nifti, audit)

            # Save output
            nib.save(nifti, output_path)
            audit.output_hash = self._compute_file_hash(output_path)

            # Process BIDS sidecar JSON if it exists
            sidecar_path = self._get_sidecar_path(input_path)
            output_sidecar_path = self._get_sidecar_path(output_path)

            if os.path.exists(sidecar_path):
                self._process_sidecar(sidecar_path, output_sidecar_path, audit)

            audit.success = True

        except Exception as e:
            logger.error(f"Error processing {input_path}: {e}")
            audit.errors.append(str(e))
            audit.success = False

        audit.processing_time_sec = time.perf_counter() - start_time
        return audit

    def _de_identify_header(self, nifti: nib.Nifti1Image, audit: FileAuditLog):
        """
        De-identify NIfTI header fields.

        NIfTI headers have limited support for metadata; focus on removing common PII if present.
        """
        header = nifti.header

        # Remove/blank description-like fields
        fields_to_blank = ["descrip", "aux_file", "intent_name"]

        for field in fields_to_blank:
            if field in header._field_names:
                try:
                    header[field] = b""
                    audit.tags_blanked.append(f"header.{field}")
                except Exception as e:
                    logger.debug(f"Could not blank header.{field}: {e}")

        # Note: NIfTI headers don't store much metadata; this is minimal.
        # Most DICOM-style metadata is in the BIDS JSON sidecar.

    def _get_sidecar_path(self, nifti_path: str) -> str:
        """Get the expected BIDS JSON sidecar path."""
        base = nifti_path.replace(".nii.gz", "").replace(".nii", "")
        return f"{base}.json"

    def _process_sidecar(self, sidecar_path: str, output_path: str, audit: FileAuditLog):
        """
        De-identify BIDS JSON sidecar.

        Removes sensitive fields while keeping non-identifying acquisition parameters.
        """
        try:
            with open(sidecar_path, "r", encoding="utf-8") as f:
                sidecar = json.load(f)

            de_identified = {}

            for key, value in sidecar.items():
                if key in DEFAULT_NIFTI_REMOVE_FIELDS:
                    audit.tags_blanked.append(f"sidecar.{key}")
                elif key in NIFTI_KEEP_FIELDS:
                    de_identified[key] = value
                else:
                    # Keep acquisition parameters and other non-PII
                    de_identified[key] = value

            # Write de-identified sidecar
            with open(output_path, "w", encoding="utf-8") as f:
                json.dump(de_identified, f, indent=2)

        except Exception as e:
            logger.warning(f"Error processing sidecar {sidecar_path}: {e}")

    @staticmethod
    def _compute_file_hash(file_path: str) -> str:
        """Compute SHA256 hash of file."""
        import hashlib

        sha256_hash = hashlib.sha256()
        with open(file_path, "rb") as f:
            for byte_block in iter(lambda: f.read(4096), b""):
                sha256_hash.update(byte_block)
        return sha256_hash.hexdigest()
