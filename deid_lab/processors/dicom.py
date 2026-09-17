"""DICOM file processing and de-identification."""
from __future__ import annotations

import hashlib
import io
import logging
import os
import re
import threading
from datetime import datetime
from difflib import SequenceMatcher
from typing import Optional, Tuple

import pydicom
from pydicom.dataset import Dataset
import numpy as np

from deid_lab.types import (
    Recipe,
    ActionType,
    FileAuditLog,
    BoundingBoxRule,
    FillColor,
)
from deid_lab.ids import (
    IdResolution,
    Rule,
    require_usable_table,
    resolve_ids,
)
from deid_lab.recipe.tag_patterns import compile_tag_pattern
from deid_lab.redaction.fill import image_fill_context, resolve_fill
from deid_lab.redaction.ocr_pii import PixelRedactor, OCREngine, PIIDetector
from deid_lab.redaction.tag_based_boxes import (
    load_rules_from_json as load_box_rules_from_json,
)
from deid_lab.utils.dicom_detection import has_dicom_magic

logger = logging.getLogger(__name__)

# Serialises every call into pydicom's pixel-data encoders.
#
# Compressing from several threads at once killed the interpreter with
# 0xC0000005 -- a Windows access violation.  Python raises nothing for this:
# no traceback, no exception, no audit entry, the process simply vanishes
# mid-run.  Serialising the call made the same workload complete 48/48.
#
# The mechanism is a native one.  In this environment JPEG 2000 has exactly
# one encoder plugin available -- pylibjpeg, over pylibjpeg-openjpeg, over
# the OpenJPEG C library -- so concurrent entry corrupts state somewhere in
# that native path.  (The crash and the fix are measured; blaming OpenJPEG's
# global state specifically is inference from "serialising it fixed it".)
#
# Nothing in the library threads compression today, and the planned
# architecture never will: Phase 8a is *process* parallelism, where each
# worker has its own address space and its own encoder state.  This is
# therefore insurance, not a fix for a live defect -- but it guards a cheap
# mistake with an expensive failure mode.  ParallelS3Pipeline's docstring
# warns that GLiNER and PaddleOCR are not thread-safe and says nothing about
# the encoder, and the notebook already imports ThreadPoolExecutor, so
# wrapping process_dicom_bytes in a thread pool is the obvious first move
# when a run feels slow.  Do that with compression="jpeg2000" and the process
# dies with no diagnostic at all.
#
# The cost is a small serialisation on a call that is not the bottleneck, and
# only when compression is enabled at all.
_ENCODE_LOCK = threading.Lock()


def apply_windowing(pixel_array: np.ndarray, window_center, window_width) -> np.ndarray:
    """Apply windowing to pixel array.
    
    Args:
        pixel_array: Input pixel array
        window_center: Window center value or array of values
        window_width: Window width value or array of values
    
    Returns:
        Windowed pixel array
    """
    # Handle MultiValue or array of values - use first value
    if hasattr(window_center, '__iter__') and not isinstance(window_center, str):
        window_center = float(window_center[0])
    else:
        window_center = float(window_center)
    
    if hasattr(window_width, '__iter__') and not isinstance(window_width, str):
        window_width = float(window_width[0])
    else:
        window_width = float(window_width)
    
    lower = window_center - window_width / 2
    upper = window_center + window_width / 2
    return np.clip(pixel_array, lower, upper)


def monochrome_to_rgb(ds: Dataset, pixel_array: np.ndarray) -> np.ndarray:
    """Convert monochrome image to RGB with proper normalization.
    
    Args:
        ds: DICOM dataset containing metadata
        pixel_array: Monochrome pixel array
    
    Returns:
        RGB pixel array (uint8)
    """
    # Apply RescaleSlope and RescaleIntercept if present
    if 'RescaleSlope' in ds and 'RescaleIntercept' in ds:
        pixel_array = pixel_array * ds.RescaleSlope + ds.RescaleIntercept
    
    # Apply windowing if present
    if 'WindowCenter' in ds and 'WindowWidth' in ds:
        pixel_array = apply_windowing(pixel_array, ds.WindowCenter, ds.WindowWidth)
    
    # Normalize to 0-255
    min_val = np.min(pixel_array)
    max_val = np.max(pixel_array)
    if max_val > min_val:
        pixel_array = (pixel_array - min_val) / (max_val - min_val) * 255
    else:
        pixel_array = np.zeros_like(pixel_array, dtype=np.float32)
    
    # Convert to uint8 and stack to RGB
    return np.stack((pixel_array.astype(np.uint8),) * 3, axis=-1)


class DICOMProcessor:
    """Process and de-identify DICOM files."""

    def __init__(
        self,
        recipe: Recipe,
        enable_ocr: bool = True,
        use_gpu: bool = False,
        compression: Optional[str] = None,
        lookup_table: Optional[str] = None,
        lookup_table_dict: Optional[dict] = None,
        mark_pii_mode: bool = False,
        custom_pii_patterns: Optional[str] = None,
        bounding_box_rules: Optional[list[BoundingBoxRule]] = None,
        bounding_box_rules_path: Optional[str] = None,
        detect_all_text: bool = False,
        ocr_all_frames: bool = False,
        smart_frame_sampling: bool = False,
        smart_sampling_config: Optional[dict] = None,
        match_patient_tags: bool = False,
        fuzzy_lookup: bool = False,
        skip_unmatched: bool = False,
        replace_header_ids: bool = True,
        enhanced_small_text: bool = False,
        ocr_enhanced_config: Optional[dict] = None,
        use_gliner: bool = True,
        use_builtin_patterns: bool = True,
        fill_color: FillColor = FillColor.WHITE,
    ):
        """
        Initialize DICOM processor.

        Args:
            recipe: De-identification recipe
            fill_color: Colour of the redaction box -- ``FillColor.WHITE``
                (default, matching previous behaviour) or ``FillColor.BLACK``.
                Resolved per image, so it renders correctly on MONOCHROME1,
                MONOCHROME2, RGB and YBR, at any dtype and BitsStored.
            mark_pii_mode: If True, draw boxes around PII instead of redacting
            enable_ocr: Enable OCR-based pixel redaction
            use_gpu: Use GPU for OCR (not recommended for large batches)
            compression: Compression method ('none', 'jpeg', 'jpeg2000', 'rle')
            lookup_table: Path to lookup table TSV file for PatientID/PatientName replacement
            custom_pii_patterns: Path to JSON file of custom regex PII patterns
            bounding_box_rules: Pre-built list of BoundingBoxRule objects that
                draw custom boxes on images based on DICOM tag values.
            bounding_box_rules_path: Path to a JSON file defining bounding-box
                rules.  Ignored when *bounding_box_rules* is provided.
            detect_all_text: If True, record *all* OCR-detected text in the
                audit log (``detected_text`` field), not only PII.  Requires
                ``mark_pii_mode=True``.
            ocr_all_frames: If True, run OCR on every frame of multi-frame
                images in redact mode (slower but catches per-frame text).
                Scan mode always OCRs all frames regardless of this setting.
            smart_frame_sampling: If True, detect layout transitions in
                multi-frame images using block-wise pixel comparison and
                OCR only the transition frames.  Each transition frame's
                results are applied to all frames until the next transition.
                Ignored when ``ocr_all_frames`` is True.
            match_patient_tags: If True, fuzzy-match OCR text against the
                original PatientName and PatientID DICOM tags and treat
                matches as PII before running the standard PII detector.
            fuzzy_lookup: If True, enable partial/substring matching when
                looking up PatientID against the lookup table.  When an
                exact match fails, checks whether any lookup table key
                appears as a substring of the PatientID (case-insensitive,
                longest match wins).
            skip_unmatched: If True, skip files whose PatientID is not
                found in the lookup table (exact or fuzzy).  The file
                will not be pixel-processed or written to output.
                Ignored when no lookup table is supplied -- with nothing to
                match against, nothing is unmatched.
            replace_header_ids: If True (the default, and today's behaviour),
                write the lookup value into PatientID and PatientName on a
                match.  Set False to use the lookup table purely as a cohort
                filter: matching and ``skip_unmatched`` still apply, but no
                ID is rewritten.  Independent of ``replace_path_ids`` on
                :class:`~deid_lab.pipeline.batch.BatchPipeline`, which
                governs the output path; see :mod:`deid_lab.ids`.
            enhanced_small_text: Request the two-pass small-text OCR path
                (detection on an upscaled image, then several recognition
                variants per box, unioned).  Recovers burned-in text near the
                OCR resolution floor -- roughly 10px-tall overlays -- that the
                single-pass default misses entirely.

                Requires ``ocr_enhanced_config`` as well; either argument
                alone leaves the standard path in place and logs a warning.
            ocr_enhanced_config: Settings for the enhanced path, passed to
                OCREngine: ``det_upscale``, ``det_invert``,
                ``det_drop_score``, ``rec_target_height``, ``rec_pad``,
                ``rec_variants``.  For the calibrated small-text settings::

                    from deid_lab.redaction.ocr_pii import (
                        TESTED_SMALL_TEXT_CONFIG)
                    DICOMProcessor(..., enhanced_small_text=True,
                                   ocr_enhanced_config=TESTED_SMALL_TEXT_CONFIG)

                That configuration is slower and detects more text overall,
                so it raises the false-positive rate.  Validate against
                known-good files first.
            use_gliner: Load and use the GLiNER model for PII detection.
                Set False for a purely regex-driven run; the model is then
                not loaded at all.  GLiNER labels short numeric strings
                (e.g. "5.08", "2.13") as dates, so disabling it markedly
                reduces false positives on images dense with measurements.
            use_builtin_patterns: Use the built-in regex set.  ``ZIP``
                matches any 5-digit number and ``MRN`` any 6-10 digit
                number, which is broad on burned-in overlays.  Set False to
                rely solely on ``custom_pii_patterns``.
        """
        self.recipe = recipe
        self.fill_color = FillColor(fill_color)
        self.enable_ocr = enable_ocr
        self.mark_pii_mode = mark_pii_mode
        self.detect_all_text = detect_all_text
        self.ocr_all_frames = ocr_all_frames
        self.smart_frame_sampling = smart_frame_sampling
        self.smart_sampling_config = smart_sampling_config or {}
        self.match_patient_tags = match_patient_tags
        self.fuzzy_lookup = fuzzy_lookup
        self.skip_unmatched = skip_unmatched
        self.replace_header_ids = replace_header_ids
        self.compression = (compression or "none").lower()
        self._validate_compression_method()
        
        # Load lookup table if provided (prefer pre-parsed dict)
        self.lookup_table_dict = {}
        if lookup_table_dict:
            self.lookup_table_dict = dict(lookup_table_dict)
        elif lookup_table:
            self._load_lookup_table(lookup_table)
            # Checked here rather than inside the loader, which returns early
            # on some malformed files without reaching its own tail.
            require_usable_table(self.lookup_table_dict, lookup_table)

        # --- Bounding-box rules (tag-based) --------------------------------
        if bounding_box_rules is not None:
            self.bounding_box_rules: list[BoundingBoxRule] = list(bounding_box_rules)
        elif bounding_box_rules_path is not None:
            self.bounding_box_rules = load_box_rules_from_json(bounding_box_rules_path)
        else:
            self.bounding_box_rules = []

        if self.bounding_box_rules:
            logger.info(
                "✓ Loaded %d tag-based bounding-box rule(s)",
                len(self.bounding_box_rules),
            )

        if enable_ocr:
            logger.info("✓ Initializing PII detector...")
            self.pii_detector = PIIDetector(
                custom_patterns_path=custom_pii_patterns,
                use_gliner=use_gliner,
                use_builtin_patterns=use_builtin_patterns,
            )
            logger.info(
                "✓ PII detector initialized (GLiNER: %s, built-in patterns: %s, "
                "custom patterns: %d)",
                self.pii_detector.use_gliner,
                self.pii_detector.use_builtin_patterns,
                len(self.pii_detector.custom_pii_patterns),
            )
            logger.info("✓ Initializing OCR engine...")
            self.ocr_engine = OCREngine(
                use_gpu=use_gpu,
                enhanced_small_text=enhanced_small_text,
                enhanced_config=ocr_enhanced_config,
            )
            logger.info(
                "✓ OCR engine initialized (enhanced path active: %s)",
                self.ocr_engine.enhanced_small_text,
            )
        else:
            self.ocr_engine = None
            self.pii_detector = None

    def _validate_compression_method(self):
        """Validate that the requested compression method is supported."""
        valid_methods = {"none", "jpeg", "jpeg2000", "rle"}
        if self.compression not in valid_methods:
            raise ValueError(
                f"Invalid compression method '{self.compression}'. "
                f"Must be one of: {', '.join(sorted(valid_methods))}"
            )
    
    def _load_lookup_table(self, lookup_table_path: str):
        """Load lookup table from a CSV or TSV file.

        Auto-detects the delimiter by inspecting the first line. Uses
        ``DictReader`` so column order does not matter — it looks for the
        first two columns by position when no well-known column names are
        found.

        Args:
            lookup_table_path: Path to CSV or TSV file with a header row.
                The first column is treated as the original PatientID and
                the second as the replacement/lookup ID.
        """
        import csv as _csv

        try:
            with open(lookup_table_path, 'r', encoding='utf-8-sig') as f:
                sample = f.read(4096)

            # Auto-detect delimiter
            try:
                dialect = _csv.Sniffer().sniff(sample, delimiters='\t,;|')
            except _csv.Error:
                dialect = None

            with open(lookup_table_path, 'r', encoding='utf-8-sig', newline='') as f:
                if dialect:
                    reader = _csv.DictReader(f, dialect=dialect)
                else:
                    delimiter = '\t' if '\t' in sample else ','
                    reader = _csv.DictReader(f, delimiter=delimiter)

                fieldnames = reader.fieldnames or []
                if len(fieldnames) < 2:
                    logger.warning(
                        f"Lookup table {lookup_table_path} has fewer than 2 columns"
                    )
                    return

                # Use first column as key, second as value
                id_col = fieldnames[0]
                mapped_col = fieldnames[1]

                logger.info(
                    f"Lookup table: using '{id_col}' -> '{mapped_col}' "
                    f"(columns: {fieldnames})"
                )

                for row in reader:
                    patient_id = (row.get(id_col) or "").strip()
                    lookup_id = (row.get(mapped_col) or "").strip()
                    if patient_id:
                        self.lookup_table_dict[patient_id] = lookup_id

            logger.info(f"✓ Loaded {len(self.lookup_table_dict)} entries from lookup table")

        except Exception as e:
            logger.error(f"Error loading lookup table {lookup_table_path}: {e}")
            raise

    @staticmethod
    def _warn_if_not_dicom(header: bytes, label: str) -> None:
        """Warn when the DICM prefix is absent, without refusing the file.

        Extension-less, preamble-less DICOM is common in this data, so the
        check is advisory rather than a rejection.

        It is also not a predictor of success, and callers must not treat it
        as one: a file whose prefix is *corrupted* rather than absent warns
        here and then fails at write time, because ``force=True`` reads the
        128-byte preamble region as dataset content and yields Command Set
        elements ``(0000,eeee)`` that ``dcmwrite`` refuses.  The warning flags
        suspicion, not outcome.
        """
        if not has_dicom_magic(header):
            logger.warning(
                "File %s does not have DICM magic bytes at offset 128 — "
                "it may not be a valid DICOM file",
                label,
            )

    def process_file(
        self,
        input_path: str,
        output_path: str,
        *,
        source_path: Optional[str] = None,
    ) -> FileAuditLog:
        """
        De-identify a DICOM file.

        Accepts preamble-less DICOM, matching :meth:`process_bytes`.  The two
        entry points used to disagree: this one read without ``force=True``,
        so pydicom raised ``InvalidDicomError`` on a file with no 128-byte
        preamble and the same content passed through ``process_bytes``
        without complaint.  Since such files are common here, and are
        discovered by content rather than by name, the strict reading meant
        real DICOM went un-de-identified -- recorded as a failure, but only
        for whoever read the audit.

        Args:
            input_path: Path to input DICOM file
            output_path: Path to output de-identified DICOM file
            source_path: Path used for patient-ID resolution, defaulting to
                *input_path* -- which genuinely is this file's path, unlike
                :meth:`process_bytes`'s label.  A caller that knows the input
                root should still pass the path relative to it, so that the ID
                resolved here is the one the caller uses to place the output:
                an absolute path works, but carries components above the root
                that could coincidentally match a lookup-table key.

        Returns:
            Audit log for the file
        """
        start_time = datetime.now()
        source_path = source_path if source_path is not None else input_path
        audit = FileAuditLog(
            file_path=input_path,
            file_type="dicom",
            input_hash=self._compute_file_hash(input_path),
        )

        try:
            # Read DICOM.  force=True and the advisory magic-byte check keep
            # this identical to process_bytes -- see _warn_if_not_dicom.
            with open(input_path, "rb") as handle:
                self._warn_if_not_dicom(handle.read(132), input_path)
            dcm = pydicom.dcmread(input_path, force=True)

            # Capture original patient tags before header de-identification
            patient_tokens = (
                self._extract_patient_tokens(dcm)
                if self.match_patient_tags else None
            )

            # Apply header de-identification
            should_continue = self._apply_header_actions(dcm, audit, source_path)
            if not should_continue:
                audit.success = False
                audit.processing_time_sec = (datetime.now() - start_time).total_seconds()
                return audit

            # Apply tag-based bounding boxes (before OCR so the boxes don't
            # get picked up by the text detector).
            tag_modified = False
            if self.bounding_box_rules and self._has_pixel_data(dcm):
                tag_modified = self._apply_tag_based_boxes(dcm, audit)

            # Apply pixel redaction if needed
            pixel_modified = False
            if self.enable_ocr and self._has_pixel_data(dcm):
                pixel_modified = self._apply_pixel_redaction(
                    dcm, audit, input_path, patient_tokens=patient_tokens
                )

            # If any step modified pixels (tag-based boxes, OCR, etc.) the raw
            # bytes were written back to PixelData.  The transfer syntax must
            # be switched to uncompressed so pydicom can save the file.
            pixel_already_raw = pixel_modified or tag_modified
            if self._has_pixel_data(dcm):
                self._decompress_if_needed(dcm, pixel_already_raw=pixel_already_raw)

            # Apply compression if requested
            if self.compression != "none":
                self._apply_compression(dcm)

            # Save de-identified DICOM.  Creating the directory here, as
            # process_bytes already did, means a caller need not pre-create
            # it for a file that may turn out to be skipped.
            parent = os.path.dirname(output_path)
            if parent:
                os.makedirs(parent, exist_ok=True)
            dcm.save_as(output_path, enforce_file_format=True)
            audit.output_hash = self._compute_file_hash(output_path)
            audit.success = True

        except Exception as e:
            logger.error(f"Error processing {input_path}: {e}")
            audit.errors.append(str(e))
            audit.success = False

        audit.processing_time_sec = (datetime.now() - start_time).total_seconds()
        return audit

    def process_bytes(
        self,
        data: bytes,
        file_label: str,
        output_path: Optional[str] = None,
        *,
        source_path: Optional[str] = None,
    ) -> Tuple[FileAuditLog, Optional[bytes]]:
        """Process a DICOM file from raw bytes without requiring disk I/O.

        This method mirrors :meth:`process_file` but accepts the file content
        as a ``bytes`` object (e.g. streamed from S3).  When *output_path* is
        ``None`` the processed DICOM is returned as bytes; otherwise it is
        written to *output_path* on disk.

        Args:
            data: Raw DICOM file bytes.
            file_label: Human-readable label used in the audit log (e.g. the
                S3 key or original filename).
            output_path: Optional filesystem path.  When provided the
                processed DICOM is saved here **and** returned as bytes.
            source_path: Path used for patient-ID resolution.  **Not**
                defaulted from *file_label*: a label is whatever the caller
                found readable, commonly a whole ``s3://bucket/key`` URI, and
                treating one as a path puts the bucket and every prefix
                component in scope for ID detection.  With ``fuzzy_lookup``
                on, a bucket named ``imaging-001234-prod`` then resolves as
                patient ``001234`` and the file is skipped as an ID conflict
                -- never de-identified, whatever ``skip_unmatched`` says.

                Pass the path relative to the input root or prefix to enable
                path-based resolution.  Without it the header alone decides,
                which is how this entry point behaved before Phase 3.

        Returns:
            A 2-tuple ``(audit, output_bytes)`` where *output_bytes* is the
            serialised DICOM (or ``None`` when processing fails).
        """
        start_time = datetime.now()

        input_hash = hashlib.sha256(data).hexdigest()
        audit = FileAuditLog(
            file_path=file_label,
            file_type="dicom",
            input_hash=input_hash,
        )

        output_bytes: Optional[bytes] = None

        try:
            # Read DICOM from bytes
            self._warn_if_not_dicom(data, file_label)
            dcm = pydicom.dcmread(io.BytesIO(data), force=True)

            # Capture original patient tags before header de-identification
            patient_tokens = (
                self._extract_patient_tokens(dcm)
                if self.match_patient_tags else None
            )

            # Apply header de-identification
            should_continue = self._apply_header_actions(dcm, audit, source_path)
            if not should_continue:
                audit.success = False
                audit.processing_time_sec = (datetime.now() - start_time).total_seconds()
                return audit, output_bytes

            # Apply tag-based bounding boxes
            tag_modified = False
            if self.bounding_box_rules and self._has_pixel_data(dcm):
                tag_modified = self._apply_tag_based_boxes(dcm, audit)

            # Apply pixel redaction / marking
            pixel_modified = False
            if self.enable_ocr and self._has_pixel_data(dcm):
                pixel_modified = self._apply_pixel_redaction(
                    dcm, audit, file_label, patient_tokens=patient_tokens
                )

            pixel_already_raw = pixel_modified or tag_modified
            if self._has_pixel_data(dcm):
                self._decompress_if_needed(dcm, pixel_already_raw=pixel_already_raw)

            if self.compression != "none":
                self._apply_compression(dcm)

            # Serialise processed DICOM to bytes
            buf = io.BytesIO()
            dcm.save_as(buf, enforce_file_format=True)
            output_bytes = buf.getvalue()

            # Optionally persist to disk as well
            if output_path:
                os.makedirs(os.path.dirname(output_path), exist_ok=True)
                with open(output_path, "wb") as fh:
                    fh.write(output_bytes)

            audit.output_hash = hashlib.sha256(output_bytes).hexdigest()
            audit.success = True

        except Exception as e:
            logger.error(f"Error processing {file_label}: {e}")
            audit.errors.append(str(e))
            audit.success = False

        audit.processing_time_sec = (datetime.now() - start_time).total_seconds()
        return audit, output_bytes

    def _apply_id_resolution(
        self,
        dcm: Dataset,
        audit: FileAuditLog,
        source_path: Optional[str] = None,
    ) -> IdResolution:
        """Resolve this file's patient ID and rewrite the header accordingly.

        The decision itself lives in :mod:`deid_lab.ids`, which is pure and
        carries the whole table of rules; this method only applies it.  The
        skip reason is appended to ``audit.errors`` here rather than by each
        caller, because the message belongs to the decision -- the two entry
        points used to spell out the same string separately, which is how
        three distinct reasons would have become six call sites.

        ``replace_path_ids`` is deliberately not passed: this method rewrites
        no paths, and the resolver guarantees that neither replacement flag
        can change which rule fires or whether the file is skipped.  So the
        header decision made here and the output-path decision made by the
        caller that owns the input root are the same decision.

        Args:
            source_path: The file's path, used to resolve an ID from the
                folder structure when the header carries none, and to detect
                a header/path disagreement.  Surfaces that know an input root
                should pass the path *relative* to it.
        """
        # Truthiness of the raw value decides present vs absent, exactly as
        # before: a whitespace-only PatientID is present and then fails to
        # match, rather than being treated as anonymous.
        raw_patient_id = getattr(dcm, "PatientID", None)
        resolution = resolve_ids(
            str(raw_patient_id) if raw_patient_id else None,
            source_path,
            self.lookup_table_dict,
            fuzzy=self.fuzzy_lookup,
            replace_header_ids=self.replace_header_ids,
            skip_unmatched=self.skip_unmatched,
        )

        audit.id_resolution = resolution.as_audit_dict()

        if resolution.error:
            audit.errors.append(resolution.error)

        if resolution.skip:
            logger.warning("Skipping %s -- %s", audit.file_path, resolution.error)
            return resolution

        if resolution.conflict:
            # Proceeds, but the file carries the header's blinded ID while
            # its folder named someone else: worth seeing in the log, not
            # only in the audit.
            logger.warning(
                "ID conflict on %s: path '%s' vs header '%s' -- the header "
                "wins, so the output ID is '%s'",
                audit.file_path, resolution.path_id, resolution.header_id,
                resolution.replacement,
            )

        if resolution.rewrite_header and resolution.replacement:
            try:
                dcm.PatientID = resolution.replacement
                dcm.PatientName = resolution.replacement
                audit.tags_replaced["PatientID"] = resolution.replacement
                audit.tags_replaced["PatientName"] = resolution.replacement
                if resolution.matched_key == resolution.header_id:
                    logger.info(
                        "Replaced PatientID '%s' with '%s'",
                        resolution.header_id, resolution.replacement,
                    )
                else:
                    logger.info(
                        "Fuzzy lookup: PatientID '%s' partially matched key "
                        "'%s' -> '%s'",
                        resolution.header_id, resolution.matched_key,
                        resolution.replacement,
                    )
            except Exception as e:
                # The ID did not get blinded, so record it in the audit as
                # well as the log; the old code logged and moved on.
                logger.warning("Error replacing PatientID/PatientName: %s", e)
                audit.errors.append(f"PatientID replacement failed: {e}")
        elif resolution.rule is Rule.PATH_ONLY:
            logger.info(
                "No PatientID in the header; resolved '%s' from the path, "
                "and the header stays empty", resolution.path_id,
            )
        elif resolution.rule is Rule.UNMATCHED:
            logger.warning(
                "PatientID '%s' not found in lookup table; it passes through "
                "unchanged", resolution.header_id,
            )
        elif resolution.rule is Rule.UNIDENTIFIABLE:
            logger.warning(
                "No PatientID in the header and no path component matched "
                "the lookup table; no ID was blinded"
            )

        return resolution

    def _apply_header_actions(
        self,
        dcm: Dataset,
        audit: FileAuditLog,
        source_path: Optional[str] = None,
    ) -> bool:
        """Apply header de-identification actions.

        Args:
            source_path: Passed through to :meth:`_apply_id_resolution`.

        Returns:
            True if processing should continue, False if the file should be
            skipped.  On False the reason is already in ``audit.errors``.
        """
        if self._apply_id_resolution(dcm, audit, source_path).skip:
            return False
        # Apply BLANK and REPLACE actions
        for action in self.recipe.header_actions:
            try:
                if not hasattr(dcm, action.tag_name):
                    continue

                if action.action_type == ActionType.BLANK:
                    setattr(dcm, action.tag_name, None)
                    audit.tags_blanked.append(action.tag_name)

                elif action.action_type == ActionType.REPLACE:
                    if action.value == "func:set_year":
                        # Scrub date to year only
                        current_value = getattr(dcm, action.tag_name, None)
                        if current_value:
                            scrubbed = self._scrub_date_to_year(current_value)
                            setattr(dcm, action.tag_name, scrubbed)
                            audit.tags_replaced[action.tag_name] = scrubbed

            except Exception as e:
                logger.warning(f"Error applying action to {action.tag_name}: {e}")

        # Apply REMOVE (tag-spec or regex tag removal)
        for removal in self.recipe.regex_removals:
            try:
                # Compiled once per removal, not once per tag, and applied
                # with fullmatch -- see deid_lab.recipe.tag_patterns.
                matcher = compile_tag_pattern(removal.pattern)
                tags_to_remove = []
                for tag in dcm.keys():
                    # Match against the bare hex form, e.g. '00500010'
                    tag_hex = f"{tag.group:04x}{tag.elem:04x}"
                    if matcher.fullmatch(tag_hex):
                        tags_to_remove.append(tag)

                for tag in tags_to_remove:
                    del dcm[tag]
                    audit.tags_removed.append(str(tag))

            except Exception as e:
                logger.warning(f"Error applying regex removal '{removal.pattern}': {e}")

        return True

    def _apply_tag_based_boxes(self, dcm: Dataset, audit: FileAuditLog) -> bool:
        """Draw custom bounding boxes on the image based on DICOM header tags.

        Evaluates every :class:`BoundingBoxRule` against the dataset.  For each
        rule whose conditions match, the specified boxes are drawn on the pixel
        data in either ``filled`` (obscure) or ``outline`` mode.

        Returns:
            True if pixel data was modified, False otherwise.
        """
        try:
            pixel_array = self._safe_pixel_array(dcm)
            if pixel_array is None or pixel_array.size == 0:
                return False

            # Determine multi-frame layout
            multi_frame = False
            n_frames = 1
            if pixel_array.ndim == 4:
                # Multi-frame + multi-channel (e.g. N×H×W×3 RGB cine)
                multi_frame = True
                n_frames = pixel_array.shape[0]
            elif pixel_array.ndim == 3 and pixel_array.shape[-1] not in (3, 4):
                # Multi-frame grayscale (N×H×W)
                multi_frame = True
                n_frames = pixel_array.shape[0]

            # Evaluate rules once (tag conditions are the same for all frames)
            from deid_lab.redaction.tag_based_boxes import evaluate_rules, draw_boxes
            matched = evaluate_rules(dcm, self.bounding_box_rules)
            if not matched:
                return False

            # Apply boxes to every frame (draw_boxes returns a copy)
            if multi_frame:
                for fi in range(n_frames):
                    pixel_array[fi] = draw_boxes(pixel_array[fi], matched)
                final = pixel_array
            else:
                final = draw_boxes(pixel_array, matched)

            # Build audit entries
            audit_entries: list[dict] = []
            for rule in matched:
                for box in rule.boxes:
                    audit_entries.append(
                        {
                            "rule_name": rule.name,
                            "mode": rule.mode.value,
                            "x": box.x,
                            "y": box.y,
                            "width": box.width,
                            "height": box.height,
                            "color": list(rule.color),
                        }
                    )

            dcm.PixelData = final.tobytes()

            # Record in audit log
            if not hasattr(audit, "tag_based_boxes_drawn"):
                audit.tag_based_boxes_drawn = []
            audit.tag_based_boxes_drawn = audit_entries  # type: ignore[attr-defined]

            logger.info(
                "Tag-based bounding boxes: drew %d box(es)", len(audit_entries)
            )
            return True

        except Exception as exc:
            logger.warning("Error applying tag-based bounding boxes: %s", exc)
            return False

    # ------------------------------------------------------------------
    # Patient-tag matching helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _extract_patient_tokens(dcm: Dataset) -> dict[str, str]:
        """Extract lowercased tokens from PatientName and PatientID.

        Returns a dict mapping each token (lowercase, len >= 2) to a PII
        label (``"PATIENT_NAME"`` or ``"PATIENT_ID"``).
        """
        tokens: dict[str, str] = {}

        patient_name = getattr(dcm, "PatientName", None)
        if patient_name:
            # PatientName uses '^' as component separator
            for part in str(patient_name).replace("^", " ").split():
                part_lower = part.strip().lower()
                if len(part_lower) >= 2:
                    tokens[part_lower] = "PATIENT_NAME"

        patient_id = getattr(dcm, "PatientID", None)
        if patient_id:
            pid = str(patient_id).strip().lower()
            if len(pid) >= 2:
                tokens[pid] = "PATIENT_ID"

        return tokens

    @staticmethod
    def _apply_patient_tag_matching(
        text_boxes,
        patient_tokens: dict[str, str],
        threshold: float = 0.75,
    ) -> None:
        """Pre-set ``pii_type`` on text boxes that fuzzy-match patient tokens.

        Only boxes whose ``pii_type`` is still ``None`` are considered.
        """
        if not patient_tokens:
            return
        for box in text_boxes:
            if box.pii_type is not None:
                continue
            box_text = box.text.strip().lower()
            if len(box_text) < 2:
                continue
            for token, label in patient_tokens.items():
                ratio = SequenceMatcher(None, box_text, token).ratio()
                if ratio >= threshold:
                    box.pii_type = label
                    break

    def _apply_pixel_redaction(
        self,
        dcm: Dataset,
        audit: FileAuditLog,
        input_path: str,
        patient_tokens: Optional[dict[str, str]] = None,
    ) -> bool:
        """Apply pixel-level redaction using OCR and PII detection.
        
        Supports two modes:
        - Redaction mode (default): Fill detected PII regions with a fill value
        - Marking mode: Draw boxes around detected PII and collect data for spreadsheet

        Args:
            patient_tokens: Optional dict of lowercased patient-tag tokens
                (from ``_extract_patient_tokens``) to fuzzy-match against
                OCR text before the standard PII detector runs.
        
        Returns:
            True if pixel data was modified, False otherwise
        """
        if not self.ocr_engine or not self.pii_detector:
            return False

        # OCR detail is DEBUG-level, so let the log level decide whether it
        # is emitted.  This used to be gated on the input being named
        # "0_original.dcm" -- leftover scaffolding that made the detail
        # unreachable for every real file.
        debug_ocr = logger.isEnabledFor(logging.DEBUG)

        try:
            # Extract pixel data
            original_array = self._safe_pixel_array(dcm)
            if original_array is None or original_array.size == 0:
                return False

            # Determine multi-frame layout
            multi_frame = False
            n_frames = 1
            if original_array.ndim == 4:
                # Multi-frame + multi-channel (e.g. N×H×W×3 RGB cine)
                multi_frame = True
                n_frames = original_array.shape[0]
            elif original_array.ndim == 3 and original_array.shape[-1] not in (3, 4):
                # Multi-frame grayscale (N×H×W)
                multi_frame = True
                n_frames = original_array.shape[0]

            if self.mark_pii_mode:
                # Scanning / marking mode: OCR frames and draw boxes on
                # detected PII, aggregating findings into the audit log.
                # When ocr_all_frames is True (or single-frame), scan every
                # frame; when False, scan only frame 0.
                try:
                    all_detected_pii = []
                    all_detected_text = []
                    final_array = original_array.copy()

                    if multi_frame and self.ocr_all_frames:
                        frames_to_scan = range(n_frames)
                    elif multi_frame and self.smart_frame_sampling and n_frames > 1:
                        transitions = self._detect_layout_transitions(
                            original_array,
                            dropped_transitions=audit.transitions_dropped,
                            **self.smart_sampling_config,
                        )
                        pre_margin = self.smart_sampling_config.get("pre_transition_frames", 1)
                        frames_to_scan = sorted(set(
                            t_frame
                            for t in transitions
                            for t_frame in range(max(0, t - pre_margin), t + 1)
                        ))
                    elif multi_frame:
                        frames_to_scan = [0]
                    else:
                        frames_to_scan = [None]
                    for fi in frames_to_scan:
                        frame = final_array[fi] if fi is not None else final_array
                        frame_idx = fi if fi is not None else 0

                        ocr_input = frame
                        if ocr_input.dtype != np.uint8:
                            ocr_input = self._normalize_to_uint8(ocr_input)

                        text_boxes = self.ocr_engine.extract_text_boxes(ocr_input)
                        if patient_tokens:
                            self._apply_patient_tag_matching(text_boxes, patient_tokens)
                        if debug_ocr:
                            logger.debug(
                                "OCR debug for %s frame %d: %d text boxes detected",
                                input_path, frame_idx, len(text_boxes),
                            )
                        if not text_boxes:
                            continue

                        # Classify once before drawing so draw_boxes_on_pii
                        # hits the pre-classified fast path for every box.
                        PixelRedactor.classify_boxes(text_boxes, self.pii_detector)

                        marked_frame, detected_pii = PixelRedactor.draw_boxes_on_pii(
                            frame,
                            text_boxes,
                            self.pii_detector,
                            detect_all_text=self.detect_all_text,
                            fill_context=image_fill_context(dcm, frame),
                        )
                        if fi is not None:
                            final_array[fi] = marked_frame
                        else:
                            final_array = marked_frame

                        for box in detected_pii:
                            all_detected_pii.append(
                                {
                                    "text": box.text,
                                    "pii_type": box.pii_type,
                                    "frame": frame_idx,
                                    "x": box.x,
                                    "y": box.y,
                                    "width": box.width,
                                    "height": box.height,
                                }
                            )

                        if self.detect_all_text:
                            for box in text_boxes:
                                all_detected_text.append(
                                    {
                                        "text": box.text,
                                        "pii_type": box.pii_type,
                                        "is_pii": box.pii_type is not None,
                                        "frame": frame_idx,
                                        "x": box.x,
                                        "y": box.y,
                                        "width": box.width,
                                        "height": box.height,
                                    }
                                )

                        if debug_ocr:
                            for box in detected_pii:
                                logger.debug(
                                    "OCR box: text='%s' frame=%d x=%d y=%d w=%d h=%d pii=%s",
                                    box.text, frame_idx,
                                    box.x, box.y, box.width, box.height,
                                    box.pii_type,
                                )

                    audit.detected_pii = all_detected_pii
                    if self.detect_all_text:
                        audit.detected_text = all_detected_text

                    if not all_detected_pii and not all_detected_text:
                        return False

                    dcm.PixelData = final_array.tobytes()
                    return True

                except Exception as e:
                    logger.warning(f"Error during PII marking: {e}")
                    return False
            else:
                # Redaction mode: by default OCR frame 0 and apply the same
                # redaction to all frames.  When ocr_all_frames is enabled,
                # run OCR on every frame independently.
                sample_frame = original_array[0] if multi_frame else original_array

                # Resolve the fill in this image's own pixel space.  dtype
                # alone is not enough: MONOCHROME1 inverts the scale, YBR
                # white is (max, mid, mid) rather than all-channels-max, and
                # BitsStored may be narrower than the container.
                fill_value = resolve_fill(
                    self.fill_color, **image_fill_context(dcm, sample_frame)
                )

                if self.ocr_all_frames and multi_frame:
                    # --- Per-frame OCR redaction ---
                    all_redacted_boxes = []
                    all_detected_pii = []
                    all_detected_text = []
                    final_array = original_array.copy()

                    for fi in range(n_frames):
                        frame = final_array[fi]
                        ocr_input = frame
                        if ocr_input.dtype != np.uint8:
                            ocr_input = self._normalize_to_uint8(ocr_input)

                        text_boxes = self.ocr_engine.extract_text_boxes(ocr_input)
                        if patient_tokens:
                            self._apply_patient_tag_matching(text_boxes, patient_tokens)
                        if debug_ocr:
                            logger.debug(
                                "OCR debug for %s frame %d: %d text boxes detected",
                                input_path, fi, len(text_boxes),
                            )
                        if not text_boxes:
                            continue

                        # Classify once, then redact in-place (no copy)
                        PixelRedactor.classify_boxes(text_boxes, self.pii_detector)
                        redacted_boxes = PixelRedactor.redact_preclassified(
                            frame, text_boxes, fill_value=fill_value
                        )
                        # frame is a view into final_array[fi], modified in-place

                        for x, y, w, h in redacted_boxes:
                            all_redacted_boxes.append(
                                {"frame": fi, "x": x, "y": y, "width": w, "height": h}
                            )
                        for box in text_boxes:
                            if box.pii_type is not None:
                                all_detected_pii.append(
                                    {
                                        "text": box.text, "pii_type": box.pii_type,
                                        "frame": fi,
                                        "x": box.x, "y": box.y,
                                        "width": box.width, "height": box.height,
                                    }
                                )
                        if self.detect_all_text:
                            for box in text_boxes:
                                all_detected_text.append(
                                    {
                                        "text": box.text, "pii_type": box.pii_type,
                                        "is_pii": box.pii_type is not None,
                                        "frame": fi,
                                        "x": box.x, "y": box.y,
                                        "width": box.width, "height": box.height,
                                    }
                                )

                    audit.pixel_regions_redacted = all_redacted_boxes
                    audit.detected_pii = all_detected_pii
                    if self.detect_all_text:
                        audit.detected_text = all_detected_text

                    if not all_redacted_boxes:
                        return False

                    dcm.PixelData = final_array.tobytes()
                    return True

                elif self.smart_frame_sampling and multi_frame and n_frames > 1:
                    # --- Smart frame sampling: OCR transition frames only ---
                    transitions = self._detect_layout_transitions(
                        original_array,
                        dropped_transitions=audit.transitions_dropped,
                        **self.smart_sampling_config,
                    )
                    pre_margin = self.smart_sampling_config.get("pre_transition_frames", 1)
                    # Build segments: each transition owns frames until the next,
                    # shifted back by pre_margin so pre-transition frames get
                    # the upcoming layout's OCR boxes applied.
                    segments = []
                    for idx, t in enumerate(transitions):
                        seg_start = t if idx == 0 else max(transitions[idx - 1], t - pre_margin)
                        seg_end = (transitions[idx + 1] - pre_margin) if idx + 1 < len(transitions) else n_frames
                        segments.append((t, range(seg_start, seg_end)))

                    all_redacted_boxes = []
                    all_detected_pii = []
                    all_detected_text = []
                    # original_array is already owned (from dcm.pixel_array);
                    # redact_preclassified modifies in-place, no copy needed.
                    final_array = original_array

                    for rep_frame, frame_range in segments:
                        frame = final_array[rep_frame]
                        ocr_input = frame
                        if ocr_input.dtype != np.uint8:
                            ocr_input = self._normalize_to_uint8(ocr_input)

                        text_boxes = self.ocr_engine.extract_text_boxes(ocr_input)
                        if patient_tokens:
                            self._apply_patient_tag_matching(text_boxes, patient_tokens)
                        if debug_ocr:
                            logger.debug(
                                "OCR debug for %s frame %d: %d text boxes detected",
                                input_path, rep_frame, len(text_boxes),
                            )
                        if not text_boxes:
                            continue

                        # Classify once for this segment, then apply to all frames
                        PixelRedactor.classify_boxes(text_boxes, self.pii_detector)
                        for fi in frame_range:
                            redacted_boxes = PixelRedactor.redact_preclassified(
                                final_array[fi], text_boxes,
                                fill_value=fill_value
                            )

                            for x, y, w, h in redacted_boxes:
                                all_redacted_boxes.append(
                                    {"frame": fi, "x": x, "y": y, "width": w, "height": h}
                                )

                        # Record PII from the representative frame
                        for box in text_boxes:
                            if box.pii_type is not None:
                                all_detected_pii.append(
                                    {
                                        "text": box.text, "pii_type": box.pii_type,
                                        "frame": rep_frame,
                                        "x": box.x, "y": box.y,
                                        "width": box.width, "height": box.height,
                                    }
                                )
                        if self.detect_all_text:
                            for box in text_boxes:
                                all_detected_text.append(
                                    {
                                        "text": box.text, "pii_type": box.pii_type,
                                        "is_pii": box.pii_type is not None,
                                        "frame": rep_frame,
                                        "x": box.x, "y": box.y,
                                        "width": box.width, "height": box.height,
                                    }
                                )

                    audit.pixel_regions_redacted = all_redacted_boxes
                    audit.detected_pii = all_detected_pii
                    if self.detect_all_text:
                        audit.detected_text = all_detected_text

                    if not all_redacted_boxes:
                        return False

                    dcm.PixelData = final_array.tobytes()
                    return True

                else:
                    # --- Frame-0 OCR, apply to all frames ---
                    ocr_array = original_array[0] if multi_frame else original_array

                    ocr_input = ocr_array
                    if ocr_input.dtype != np.uint8:
                        ocr_input = self._normalize_to_uint8(ocr_input)

                    text_boxes = self.ocr_engine.extract_text_boxes(ocr_input)
                    if patient_tokens:
                        self._apply_patient_tag_matching(text_boxes, patient_tokens)
                    if debug_ocr:
                        logger.debug(
                            "OCR debug for %s: %d text boxes detected",
                            input_path,
                            len(text_boxes),
                        )
                    if not text_boxes:
                        return False

                    # Classify once, then redact in-place
                    PixelRedactor.classify_boxes(text_boxes, self.pii_detector)
                    redacted_boxes = PixelRedactor.redact_preclassified(
                        ocr_array, text_boxes, fill_value=fill_value
                    )

                    if debug_ocr:
                        for box in text_boxes:
                            logger.debug(
                                "OCR box: text='%s' x=%d y=%d w=%d h=%d pii=%s",
                                box.text,
                                box.x,
                                box.y,
                                box.width,
                                box.height,
                                box.pii_type,
                            )
                        logger.debug(
                            "OCR debug for %s: %d boxes redacted",
                            input_path,
                            len(redacted_boxes),
                        )

                    if multi_frame:
                        # original_array is already owned (from dcm.pixel_array)
                        for fi in range(1, n_frames):
                            PixelRedactor.redact_preclassified(
                                original_array[fi], text_boxes,
                                fill_value=fill_value
                            )
                        final_array = original_array
                    else:
                        final_array = original_array

                    audit.pixel_regions_redacted = [
                        {"frame": 0, "x": x, "y": y, "width": w, "height": h}
                        for x, y, w, h in redacted_boxes
                    ]

                    audit.detected_pii = [
                        {
                            "text": box.text, "pii_type": box.pii_type,
                            "frame": 0,
                            "x": box.x, "y": box.y,
                            "width": box.width, "height": box.height,
                        }
                        for box in text_boxes if box.pii_type is not None
                    ]
                    if self.detect_all_text:
                        audit.detected_text = [
                            {
                                "text": box.text, "pii_type": box.pii_type,
                                "is_pii": box.pii_type is not None,
                                "frame": 0,
                                "x": box.x, "y": box.y,
                                "width": box.width, "height": box.height,
                            }
                            for box in text_boxes
                        ]

                    dcm.PixelData = final_array.tobytes()
                    return True

        except Exception as e:
            logger.warning(f"Error during pixel redaction: {e}")
            return False

    @staticmethod
    def _detect_layout_transitions(
        frames: "np.ndarray",
        grid: tuple = (8, 8),
        threshold: float = 30.0,
        min_segment_length: int = 1,
        min_changed_fraction: float = 0.10,
        anchor_to_transition: bool = False,
        lookback: int = 10,
        pre_transition_frames: int = 1,
        dropped_transitions: Optional[list] = None,
    ) -> list:
        """Detect frame indices where the image layout changes significantly.

        Divides each frame into a spatial grid of blocks, computes the mean
        pixel intensity per block, and flags frames where a sufficient
        *fraction* of blocks differ by more than *threshold*.

        Using a fraction-of-blocks criterion (rather than a single-block
        max) distinguishes real layout changes — which affect many blocks
        simultaneously (text overlays, panel rearrangements) — from
        localised cardiac motion that only changes a few blocks per frame.

        The default comparison mode uses a **lookback window**: each frame
        is compared against the *average* of the preceding *lookback*
        frames (with the history reset after each detected transition).
        This detects gradual transitions (spread over several frames)
        that would be missed by single-frame consecutive comparison,
        while remaining immune to slow cardiac-motion drift.

        Alternative modes (selected via *anchor_to_transition*):
        - ``anchor_to_transition=True``: compare against the last
          confirmed transition frame (anchor mode).
        - ``lookback=1``: equivalent to consecutive-frame comparison.

        After initial detection, transitions that create segments shorter
        than *min_segment_length* frames are merged into the preceding
        segment to suppress noise.

        Args:
            frames: Pixel array of shape ``(N, H, W)`` or ``(N, H, W, C)``.
            grid: ``(rows, cols)`` block grid for spatial comparison.
            threshold: Per-block mean-intensity difference above which a
                block is considered "changed".  Default 30 is calibrated
                for 8-bit (0-255) pixel data.  Block-mean differences are
                automatically scaled to the 8-bit range regardless of the
                input dtype (e.g. uint16 values are divided by 257 before
                comparison).
            min_segment_length: Minimum number of frames between one kept
                transition and the next.  A candidate closer than this to the
                last kept transition is discarded, merging its frames into the
                preceding segment.  **Default 1, i.e. keep everything.**

                The trade is badly asymmetric: keeping a spurious transition
                costs one OCR call, while dropping a real one means a layout
                is never OCR'd and its frames inherit the previous layout's
                boxes -- so burned-in PHI that appears only in that layout is
                missed, and the run still reports success.  The default was 5,
                which silently discarded genuine layout changes on short
                clips.  Duration-based noise suppression belongs in
                *threshold* and *min_changed_fraction*, which decide whether a
                change is real in the first place.
            dropped_transitions: Optional list; each discarded transition is
                appended to it as a dict, for the caller to record in the
                audit.  Left as an out-parameter so the return type stays a
                plain list of frame indices.
            min_changed_fraction: Minimum fraction of grid blocks that must
                exceed *threshold* for a frame to be flagged as a layout
                transition.  Default 0.10 (i.e. at least 10% of blocks
                must change significantly).  Higher values make detection
                less sensitive to localised motion.
            anchor_to_transition: If True, compare each frame against the
                last confirmed transition frame (anchor mode).  If False
                (default), use the lookback-window averaging mode.
            lookback: Number of preceding frames to average as the
                reference when *anchor_to_transition* is False.  After
                each detected transition the history resets so the new
                reference reflects the new layout.  Default 10.  Set to 1
                for strict consecutive-frame comparison.

        Returns:
            Sorted list of frame indices where layout transitions occur.
            Always includes frame 0.
        """
        n_frames = frames.shape[0]
        if n_frames <= 1:
            return [0]

        # Scale block-mean differences to 8-bit range so that the
        # threshold works consistently regardless of input bit depth.
        if np.issubdtype(frames.dtype, np.integer):
            scale = 255.0 / max(np.iinfo(frames.dtype).max, 1)
        else:
            scale = 1.0

        logger.debug(
            "Smart frame sampling: dtype=%s, scale=%.6f, min_changed_fraction=%.2f, "
            "anchor_to_transition=%s, lookback=%d",
            frames.dtype, scale, min_changed_fraction, anchor_to_transition, lookback,
        )

        from collections import deque

        h, w = frames.shape[1], frames.shape[2]
        gr, gc = grid
        bh, bw = h // gr, w // gc
        n_blocks = gr * gc

        # Pre-compute block-means for ALL frames in one vectorized pass
        if frames.ndim == 4:
            gray = frames[:, : gr * bh, : gc * bw].mean(axis=3)
        else:
            gray = frames[:, : gr * bh, : gc * bw].astype(np.float64)
        all_block_means = gray.reshape(n_frames, gr, bh, gc, bw).mean(axis=(2, 4))

        transitions = [0]
        first_block = all_block_means[0]
        # Bounded history of block-means since last transition (for lookback averaging)
        history: deque = deque([first_block], maxlen=lookback)
        # For anchor mode, keep a single reference frame
        anchor = first_block
        # Track top candidate fractions for diagnostic logging
        top_candidates: list[tuple[int, float]] = []

        for i in range(1, n_frames):
            curr = all_block_means[i]

            if anchor_to_transition:
                # Anchor mode: compare against last transition frame
                ref = anchor
            else:
                # Lookback window mode: compare against average of recent history
                ref = np.mean(list(history), axis=0)

            block_diffs = np.abs(curr - ref) * scale
            changed_fraction = np.sum(block_diffs > threshold) / n_blocks
            if changed_fraction >= min_changed_fraction:
                logger.debug(
                    "Smart frame sampling: transition at frame %d "
                    "(changed_fraction=%.3f, max_block_diff=%.1f)",
                    i, changed_fraction, block_diffs.max(),
                )
                transitions.append(i)
                # Reset references for new segment
                anchor = curr
                history = deque([curr], maxlen=lookback)
            else:
                if not anchor_to_transition:
                    history.append(curr)
                # Keep top-5 near-miss frames for diagnostics
                if len(top_candidates) < 5 or changed_fraction > top_candidates[-1][1]:
                    top_candidates.append((i, changed_fraction))
                    top_candidates.sort(key=lambda x: x[1], reverse=True)
                    top_candidates = top_candidates[:5]

        if top_candidates:
            near_miss_str = ", ".join(
                f"frame {f}={frac:.3f}" for f, frac in top_candidates
            )
            logger.debug(
                "Smart frame sampling: top near-miss fractions: %s",
                near_miss_str,
            )

        # Merge segments shorter than min_segment_length
        if min_segment_length > 1 and len(transitions) > 1:
            merged = [transitions[0]]
            for t in transitions[1:]:
                # Measured from the last transition we KEPT, not from the next
                # candidate.  The old form looked forward into the original
                # list, so a candidate that was itself about to be dropped
                # still shortened its predecessor's measurement -- raw
                # [0, 5, 8] over 40 frames kept 8 and dropped 5, when 5 is the
                # transition that actually starts a long enough segment.
                seg_len = t - merged[-1]
                if seg_len >= min_segment_length:
                    merged.append(t)
                else:
                    # A dropped transition is a layout that never gets OCR'd:
                    # its frames inherit the previous layout's boxes.  Loud,
                    # and recorded, because the cost is missed PHI.
                    logger.warning(
                        "Smart frame sampling: dropping transition at frame %d "
                        "(%d frames since the last kept transition, "
                        "min_segment_length=%d). Frames %d-%d will be covered "
                        "by frame %d's boxes.",
                        t, seg_len, min_segment_length, t, t + seg_len - 1,
                        merged[-1],
                    )
                    if dropped_transitions is not None:
                        dropped_transitions.append(
                            {
                                "frame": int(t),
                                "frames_since_kept": int(seg_len),
                                "covered_by_frame": int(merged[-1]),
                            }
                        )
            transitions = merged

        logger.debug(
            "Smart frame sampling: final transitions: %s (%d segments in %d frames)",
            transitions,
            len(transitions),
            n_frames,
        )
        return transitions

    @staticmethod
    def _safe_pixel_array(dcm: Dataset) -> np.ndarray:
        """Return ``dcm.pixel_array``, falling back to manual frame extraction.

        pydicom's encapsulation parser requires well-formed Basic Offset
        Table items (tag ``(FFFE,E000)``).  Some DICOM files contain
        unexpected tags at that position, causing ``pixel_array`` to fail
        even though the compressed stream is intact.

        This method catches that specific failure and manually scans the
        raw ``PixelData`` for codec-appropriate markers, then decodes
        each frame with Pillow (JPEG/JPEG 2000) or pylibjpeg.
        """
        try:
            return dcm.pixel_array
        except Exception as exc:
            err_msg = str(exc)
            # Only handle encapsulation / offset-table parse errors
            if "Offset Table" not in err_msg and "unexpected tag" not in err_msg.lower():
                raise

            logger.warning(
                "pixel_array failed due to malformed encapsulation (%s); "
                "attempting manual frame extraction",
                err_msg,
            )

            from PIL import Image as _PILImage

            raw = bytes(dcm["PixelData"].value)

            # Determine codec from transfer syntax
            ts_uid = ""
            if hasattr(dcm, "file_meta") and hasattr(dcm.file_meta, "TransferSyntaxUID"):
                ts_uid = str(dcm.file_meta.TransferSyntaxUID)

            j2k_syntaxes = {
                "1.2.840.10008.1.2.4.90",  # JPEG 2000 Lossless
                "1.2.840.10008.1.2.4.91",  # JPEG 2000
            }

            # --- Extract raw frame byte sequences ---
            raw_frames: list[bytes] = []

            if ts_uid in j2k_syntaxes:
                # JPEG 2000 codestream: SOC = FF 4F, EOC = FF D9
                search_start = 0
                while True:
                    soc = raw.find(b"\xff\x4f", search_start)
                    if soc == -1:
                        break
                    eoc = raw.find(b"\xff\xd9", soc + 2)
                    if eoc == -1:
                        break
                    raw_frames.append(raw[soc : eoc + 2])
                    search_start = eoc + 2
            else:
                # JPEG / JPEG-LS: SOI = FF D8, EOI = FF D9
                search_start = 0
                while True:
                    soi = raw.find(b"\xff\xd8", search_start)
                    if soi == -1:
                        break
                    eoi = raw.find(b"\xff\xd9", soi + 2)
                    if eoi == -1:
                        break
                    raw_frames.append(raw[soi : eoi + 2])
                    search_start = eoi + 2

            # --- Decode each frame ---
            frames: list[np.ndarray] = []
            for idx, frame_bytes in enumerate(raw_frames):
                # Try Pillow first (handles JPEG, JPEG 2000, many others)
                try:
                    img = _PILImage.open(io.BytesIO(frame_bytes))
                    frames.append(np.asarray(img))
                    continue
                except Exception:
                    pass

                # Fallback: try pylibjpeg (handles JPEG-LS and edge cases)
                try:
                    import pylibjpeg  # noqa: F401 - registers handler
                    from pylibjpeg import decode as _pyjpeg_decode

                    arr = _pyjpeg_decode(frame_bytes)
                    frames.append(arr)
                    continue
                except Exception:
                    pass

                logger.debug(
                    "Frame %d: all decoders failed, skipping (%d bytes)",
                    idx,
                    len(frame_bytes),
                )

            if not frames:
                raise RuntimeError(
                    "Manual frame extraction found no decodable frames in PixelData"
                ) from exc

            if len(frames) == 1:
                result = frames[0]
            else:
                result = np.stack(frames, axis=0)

            logger.info(
                "Manual frame extraction succeeded: %d frame(s), shape %s",
                len(frames),
                result.shape,
            )
            return result

    @staticmethod
    def _decompress_if_needed(dcm: Dataset, pixel_already_raw: bool = False):
        """Decompress to uncompressed transfer syntax if needed after pixel modification.
        
        When pixel data is modified in a DICOM with compressed transfer syntax,
        pydicom requires proper encapsulation. The simplest solution is to switch
        to an uncompressed transfer syntax.

        Args:
            dcm: DICOM dataset.
            pixel_already_raw: If True, a prior step (e.g. pixel redaction or
                tag-based bounding boxes) already decoded the pixel data and
                wrote raw bytes to ``dcm.PixelData``.  In that case, only the
                transfer syntax header needs updating — no decompression is
                attempted.
        """
        from pydicom.uid import ExplicitVRLittleEndian
        
        # Check if current transfer syntax is compressed BEFORE overwriting
        if not hasattr(dcm, 'file_meta') or not hasattr(dcm.file_meta, 'TransferSyntaxUID'):
            # No transfer syntax info, assume uncompressed
            return
            
        ts_uid = dcm.file_meta.TransferSyntaxUID
        
        # List of common compressed transfer syntaxes
        compressed_ts = [
            '1.2.840.10008.1.2.4.50',   # JPEG Baseline (Process 1)
            '1.2.840.10008.1.2.4.51',   # JPEG Extended (Process 2 & 4)
            '1.2.840.10008.1.2.4.57',   # JPEG Lossless, Non-Hierarchical (Process 14)
            '1.2.840.10008.1.2.4.70',   # JPEG Lossless, Non-Hierarchical, First-Order Prediction
            '1.2.840.10008.1.2.4.80',   # JPEG-LS Lossless
            '1.2.840.10008.1.2.4.81',   # JPEG-LS Lossy (Near-Lossless)
            '1.2.840.10008.1.2.4.90',   # JPEG 2000 Lossless Only
            '1.2.840.10008.1.2.4.91',   # JPEG 2000
            '1.2.840.10008.1.2.5',      # RLE Lossless
        ]
        
        if str(ts_uid) in compressed_ts:
            if pixel_already_raw:
                # Prior step already decoded and wrote raw bytes to PixelData;
                # just update the transfer syntax header to match.
                dcm.file_meta.TransferSyntaxUID = ExplicitVRLittleEndian
                logger.info(
                    "Pixel data already decompressed by prior step; "
                    "updated TransferSyntaxUID to ExplicitVRLittleEndian"
                )
                return

            logger.info(f"Decompressing from {ts_uid.name} to ExplicitVRLittleEndian")
            # Decompress pixel data by accessing pixel_array and reassigning as raw bytes
            try:
                pixel_array = DICOMProcessor._safe_pixel_array(dcm)
                dcm.PixelData = pixel_array.tobytes()
                dcm.file_meta.TransferSyntaxUID = ExplicitVRLittleEndian
                logger.debug("Pixel data decompressed successfully")
            except Exception as e:
                logger.warning(f"Failed to decompress pixel data: {e}. Leaving as-is.")
        else:
            # Already uncompressed — just ensure consistent transfer syntax
            dcm.file_meta.TransferSyntaxUID = ExplicitVRLittleEndian

    def _prepare_for_compression(self, dcm: Dataset):
        """Prepare DICOM image for compression by converting to RGB if needed.
        
        JPEG2000 works best with RGB images. This converts grayscale to RGB with
        proper windowing/rescaling, and converts YBR color spaces to RGB.
        """
        if not self._has_pixel_data(dcm):
            return
        
        try:
            # Only prepare for JPEG2000
            if self.compression != "jpeg2000":
                return
            
            # Get current photometric interpretation
            photo_interp = getattr(dcm, 'PhotometricInterpretation', 'MONOCHROME2')
            
            # Convert YBR color spaces to RGB using pydicom's built-in conversion
            if photo_interp == 'YBR_FULL' or photo_interp == 'YBR_FULL_422':
                logger.info(f"Converting {photo_interp} to RGB for JPEG2000 compression")
                
                try:
                    # Try to get pixel array - pydicom may auto-convert YBR to RGB
                    try:
                        image = DICOMProcessor._safe_pixel_array(dcm)
                    except Exception as pixel_err:
                        # If pixel_array fails due to size mismatch, the data might already be RGB
                        # Try reading it as RGB directly
                        logger.info(f"Pixel array access failed ({pixel_err}), trying as RGB...")
                        # Temporarily change the photometric interpretation
                        dcm.PhotometricInterpretation = "RGB"
                        image = DICOMProcessor._safe_pixel_array(dcm)
                        # Don't change it back since we're keeping it as RGB
                    
                    # Ensure uint8
                    if image.dtype != np.uint8:
                        # Normalize to 0-255
                        img_min = image.min()
                        img_max = image.max()
                        if img_max > img_min:
                            image = ((image.astype(float) - img_min) / (img_max - img_min) * 255).astype(np.uint8)
                        else:
                            image = np.zeros_like(image, dtype=np.uint8)
                    
                    # Update pixel data and tags
                    dcm.PixelData = image.tobytes()
                    dcm.PhotometricInterpretation = "RGB"
                    dcm.SamplesPerPixel = 3
                    dcm.BitsAllocated = 8
                    dcm.BitsStored = 8
                    dcm.HighBit = 7
                    dcm.PlanarConfiguration = 0
                    dcm.PixelRepresentation = 0
                    dcm.WindowCenter = 128
                    dcm.WindowWidth = 256
                    
                    logger.info(f"{photo_interp} image converted to RGB")
                    
                except Exception as e:
                    logger.warning(f"Failed to convert {photo_interp} to RGB: {e}. Skipping compression for this file.")
                    # Don't compress if we can't convert
                    return
                    
            # Convert MONOCHROME to RGB with proper windowing and rescaling
            elif photo_interp == 'MONOCHROME1' or photo_interp == 'MONOCHROME2':
                logger.info(f"Converting {photo_interp} to RGB for JPEG2000 compression")
                
                # Get pixel array
                image = DICOMProcessor._safe_pixel_array(dcm)
                
                # Invert MONOCHROME1
                if photo_interp == 'MONOCHROME1':
                    image = np.max(image) - image
                
                # Convert to RGB with proper windowing and rescaling
                image = monochrome_to_rgb(dcm, image)
                
                # Update pixel data
                dcm.PixelData = image.tobytes()
                
                # Update DICOM tags for RGB
                dcm.PhotometricInterpretation = "RGB"
                dcm.SamplesPerPixel = 3
                dcm.BitsAllocated = 8
                dcm.BitsStored = 8
                dcm.HighBit = 7
                dcm.PlanarConfiguration = 0
                dcm.PixelRepresentation = 0
                dcm.WindowCenter = 128
                dcm.WindowWidth = 256
                
                logger.info("MONOCHROME image converted to RGB with windowing/rescaling")
                
            # RGB files are already compatible with JPEG2000
            elif photo_interp == 'RGB':
                logger.info("Image is already RGB - ready for JPEG2000 compression")
                # No conversion needed, will compress as-is
                
            else:
                logger.warning(f"Unsupported photometric interpretation for JPEG2000: {photo_interp}")
                return
                
        except Exception as e:
            logger.warning(f"Failed to prepare image for compression: {e}. Proceeding with original format.")
    
    def _apply_compression(self, dcm: Dataset):
        """Apply compression to the DICOM file using pydicom.
        
        Args:
            dcm: pydicom Dataset to compress
        """
        from pydicom.uid import (
            JPEG2000Lossless,
            JPEGBaseline8Bit,
            RLELossless,
            ExplicitVRLittleEndian,
        )
        from pydicom.pixels import compress
        
        if not self._has_pixel_data(dcm):
            return
        
        # Map compression methods to UIDs
        compression_map = {
            "jpeg": JPEGBaseline8Bit,
            "jpeg2000": JPEG2000Lossless,
            "rle": RLELossless,
            "none": ExplicitVRLittleEndian,
        }
        
        try:
            if self.compression == "none":
                return
            
            # Prepare image for compression if needed
            self._prepare_for_compression(dcm)
            
            target_uid = compression_map.get(self.compression, ExplicitVRLittleEndian)
            
            logger.info(
                f"Applying {self.compression} compression using pydicom.pixels.compress"
            )
            
            # Use pydicom's compress() function which handles encoding and
            # encapsulation.  Serialised: see _ENCODE_LOCK.
            with _ENCODE_LOCK:
                compress(dcm, target_uid)
            logger.debug(f"Transfer syntax set to {target_uid.name}")
            
        except Exception as e:
            logger.warning(
                f"Could not apply {self.compression} compression: {e}. "
                f"Keeping file uncompressed."
            )
            # Fallback: keep it uncompressed
            dcm.file_meta.TransferSyntaxUID = ExplicitVRLittleEndian

    @staticmethod
    def _has_pixel_data(dcm: Dataset) -> bool:
        """Check if DICOM has pixel data."""
        return hasattr(dcm, "PixelData") and dcm.PixelData is not None

    @staticmethod
    def _normalize_to_uint8(array: np.ndarray) -> np.ndarray:
        """Normalize array to uint8 range.

        Args:
            array: Input array to normalize.
        """
        if array.size == 0:
            return array
        min_val = array.min()
        max_val = array.max()
        if max_val > min_val:
            normalized = ((array - min_val) / (max_val - min_val) * 255).astype(np.uint8)
        else:
            normalized = np.zeros_like(array, dtype=np.uint8)
        return normalized

    @staticmethod
    def _scrub_date_to_year(value) -> str:
        """Scrub a date field to first of the year (YYYYMMDD format).
        
        Converts dates to January 1st of the original year to comply with
        DICOM VR DA format (YYYYMMDD) while maintaining year-level privacy.

        **Any** four-digit year is preserved, not only ``19xx`` and ``20xx``.
        DICOM DA legitimately carries dates outside that window -- a birth
        date of ``18991231`` scrubs to ``18990101``.  Restricting the match
        to the modern window did not merely fail to scrub such a value, it
        replaced it with ``00000101``, discarding the real year while
        reporting the tag as successfully replaced.

        Args:
            value: Date value (string or any type)

        Returns:
            Date in YYYYMMDD format (first of year), or '00000101' when the
            value contains no four-digit run at all.
        """
        value_str = str(value)
        # First run of four digits: the year in YYYYMMDD, and also in the
        # separated forms OCR and sidecars produce (e.g. '1976-06-16').
        match = re.search(r"\d{4}", value_str)
        if match:
            return f"{match.group(0)}0101"  # First of the year, YYYYMMDD
        return "00000101"  # No year found at all

    @staticmethod
    def _compute_file_hash(file_path: str) -> str:
        """Compute SHA256 hash of file."""
        import hashlib

        sha256_hash = hashlib.sha256()
        with open(file_path, "rb") as f:
            for byte_block in iter(lambda: f.read(4096), b""):
                sha256_hash.update(byte_block)
        return sha256_hash.hexdigest()
