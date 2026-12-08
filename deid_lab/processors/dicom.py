"""DICOM file processing and de-identification."""
from __future__ import annotations

import hashlib
import io
import logging
import os
import re
import time
from difflib import SequenceMatcher
from typing import Mapping, Optional, Tuple

import pydicom
from pydicom.dataset import Dataset
from pydicom.multival import MultiValue
import numpy as np

from deid_lab.types import (
    Recipe,
    ActionType,
    FileAuditLog,
    BoundingBoxRule,
    FillColor,
    FrameSampling,
    HeaderMode,
    PixelMode,
    PixelScope,
)
from deid_lab.ids import (
    IdResolution,
    Rule,
    load_lookup_table,
    require_usable_table,
    resolve_ids,
)
from deid_lab.processors import compression, frames, pixels
from deid_lab.processors.detections import DetectionLog
from deid_lab.processors.header_gliner import (HeaderTagSet, preview_dataset,
                                               scan_dataset)
from deid_lab.recipe.tag_patterns import compile_tag_pattern
from deid_lab.recipe.replacements import (
    implemented_values,
    resolve as resolve_replacement,
    set_year,
)
from deid_lab.redaction.fill import image_fill_context, resolve_fill
from deid_lab.redaction.ocr_pii import (GLINER_LABELS, GLINER_THRESHOLD,
                                        PixelRedactor, OCREngine, PIIDetector)
from deid_lab.redaction.tag_based_boxes import (
    box_audit_entries,
    draw_boxes,
    evaluate_rules,
    load_rules_from_json as load_box_rules_from_json,
)
from deid_lab.uid_lookup import (
    FILE_META_FOLLOWERS,
    GENERATED_WHEN_UNMATCHED,
    NO_UID_LOOKUP,
    generated_uid,
    load_uid_tables,
    read_uid_secret,
)
from deid_lab.utils.dicom_detection import has_dicom_magic

logger = logging.getLogger(__name__)

# The encode lock's body and its rationale moved to processors/compression.py
# in Phase 5c. This name stays because it is the canonical spelling:
# observer.py cites ``dicom._ENCODE_LOCK`` in its docstring and
# tests/test_encode_lock.py reads it off this module six times. It is the
# *same object* -- two locks would serialise nothing while looking correct.
_ENCODE_LOCK = compression._ENCODE_LOCK

# Re-exported for anything that imported them from here before 5c.
apply_windowing = pixels.apply_windowing
monochrome_to_rgb = pixels.monochrome_to_rgb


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
        header_mode: HeaderMode = HeaderMode.REDACT,
        pixel_mode: Optional[PixelMode] = None,
        pixel_scope: Optional[PixelScope] = None,
        frame_sampling: Optional[FrameSampling] = None,
        torch_threads: Optional[int] = 6,
        gliner_labels: Tuple[str, ...] = GLINER_LABELS,
        gliner_threshold: float = GLINER_THRESHOLD,
        uid_lookup: Mapping[str, str] = NO_UID_LOOKUP,
        uid_lookup_tables: Optional[Mapping[str, Mapping[str, str]]] = None,
        header_gliner: bool = False,
        header_gliner_add_tags: Tuple[str, ...] = (),
        header_gliner_skip_tags: Tuple[str, ...] = (),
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
            use_builtin_patterns: Seed the pattern set with
                ``DEFAULT_PII_PATTERNS``, a small example set.  There is one
                dictionary, not two: a pattern supplied under the same name
                replaces an example rather than sitting beside it.  ``ZIP``
                matches any 5-digit number and ``MRN`` any 6-10 digit
                number, which is broad on burned-in overlays -- narrow either
                by supplying a pattern of the same name, or set this False to
                start from nothing.
            torch_threads: Threads torch gives GLiNER, set immediately before
                every classification call -- PaddleOCR leaves torch at one
                thread after each OCR call, so a count set once does not
                stick. Default 6, as the PDF review uses. A full redact run
                over the 30-file corpus measured GLiNER at 83.5% of the run,
                every call on one thread, before this existed. None leaves
                torch's count alone. Logged once, when the detector is built.
            gliner_labels: What GLiNER is asked to find in each OCR'd string.
                Default :data:`~deid_lab.redaction.ocr_pii.GLINER_LABELS`, the
                27 it was always asked for. DICOM only: the PDF review keeps
                the constant. The detector refuses an empty list, a blank or
                non-string label, or a repeated one (``ValueError``).
            gliner_threshold: GLiNER's score threshold, ``0 < t <= 1``.
                Default 0.5. Both are logged once, beside the thread count.
            uid_lookup: One lookup table per UID tag, ``{tag: table path}``;
                the tag a keyword (``StudyInstanceUID``) or hex
                (``0020000D``). Each table is two columns, original UID and
                masked UID, CSV or TSV, read by the patient-ID table's parser.
                Only tags given a table are touched; a value with no row in
                its tag's table is **blanked** and counted, and the file is
                processed as normal -- except ``SOPInstanceUID``, which gets
                a newly generated UID instead (counted as generated): random,
                or derived from the original when the ``DEID_UID_SECRET``
                environment variable is set, read once here (see
                :func:`deid_lab.uid_lookup.generated_uid`).
                ``SOPInstanceUID`` takes the file meta's
                ``MediaStorageSOPInstanceUID`` with it. **Top-level elements
                only** -- a UID inside a sequence is not looked at. Runs
                before the recipe, under ``header_mode=redact``; ``review``
                records what it would do. Refused here, with ``ValueError``,
                on anything preflight check 26 reports. See
                :mod:`deid_lab.uid_lookup`.
            uid_lookup_tables: The same, already loaded --
                ``{keyword: {original: masked}}``, as ``BatchPipeline`` hands
                over so the files are read once. Wins over ``uid_lookup``.

                ``compression`` re-encodes through pydicom's ``compress()``,
                which assigns a fresh ``SOPInstanceUID``; a ``SOPInstanceUID``
                this lookup masked or generated is kept through it instead.
            header_gliner: Scan the free text left in the header with GLiNER,
                after the recipe, and replace each entity with ``[label]``
                (``header_mode=redact``) or record it only
                (``header_mode=review``). Default off. The run's own
                ``gliner_labels`` and ``gliner_threshold``; GLiNER is loaded
                for it even with ``use_gliner=False``, which is about OCR
                text. See :mod:`deid_lab.processors.header_gliner`.
            header_gliner_add_tags: Tags scanned beyond the shipped list, as
                keywords, ``(gggg,eeee)`` or ``ggggeeee``.
                PatientID and PatientName are refused (``ValueError``): the ID
                lookup writes the masked ID there, and they are never scanned.
            header_gliner_skip_tags: Tags of the list not to scan, same forms.
                Both lists are checked here whether or not the scan is on.
        """
        self.recipe = recipe
        self.torch_threads = torch_threads
        self.gliner_labels = gliner_labels
        self.gliner_threshold = gliner_threshold
        self.header_gliner = bool(header_gliner)
        # Built -- and so checked -- whether or not the scan is on: adding
        # PatientID is refused here as well as in preflight, because without
        # --strict a run starts despite a preflight error. Checked as given
        # (a bare string is refused, not read one character at a time).
        self.header_tags = HeaderTagSet(
            add=() if header_gliner_add_tags is None else header_gliner_add_tags,
            skip=() if header_gliner_skip_tags is None else header_gliner_skip_tags)
        self.header_gliner_add_tags = tuple(header_gliner_add_tags or ())
        self.header_gliner_skip_tags = tuple(header_gliner_skip_tags or ())
        self.fill_color = FillColor(fill_color)
        self.header_mode = HeaderMode(header_mode)

        # The two pixel axes (7d). ``mark_pii_mode`` and ``detect_all_text``
        # are the older spellings, so each derives its axis when the axis was
        # not given -- one reconciliation, here, mirroring RunConfig's. They
        # are then written back from the axis rather than left as independent
        # switches that can disagree, which is how ``mode`` and
        # ``mark_pii_mode`` drifted apart.
        #
        # ⚠️ ``enable_ocr`` does **not** derive the mode. It says which
        # detector runs; ``enable_ocr=False`` with bounding-box rules is the
        # box-only redaction path, which is still a redaction.
        if pixel_mode is None:
            pixel_mode = PixelMode.MARK if mark_pii_mode else PixelMode.REDACT
        self.pixel_mode = PixelMode(pixel_mode)
        if pixel_scope is not None:
            self.pixel_scope = PixelScope(pixel_scope)
        elif detect_all_text and self.pixel_mode is PixelMode.MARK:
            # See RunConfig._resolve_axes for why this is per-mode.
            self.pixel_scope = PixelScope.ALL_TEXT
        else:
            self.pixel_scope = PixelScope.PII

        # ⚠️ 7d-i only: REVIEW is carried but still acts as MARK, and the
        # scope still reaches only marking and the report -- exactly what
        # ``detect_all_text`` did. 7d-ii makes the action a no-op for REVIEW
        # and teaches redaction the scope. Pinned by test so the change shows.
        self.mark_pii_mode = self.pixel_mode is PixelMode.MARK
        # Reporting follows the wider of the two. `detect_all_text` lists
        # every OCR box without widening what is acted on -- which is what it
        # has always meant -- and an ALL_TEXT scope implies it, because a run
        # obscuring every text region wants every region listed.
        self.detect_all_text = (
            detect_all_text or self.pixel_scope is PixelScope.ALL_TEXT
        )
        self.enable_ocr = enable_ocr and self.pixel_mode is not PixelMode.OFF
        # An axis given explicitly wins; otherwise it comes from the two
        # booleans that used to express it (7l). They are then written back
        # from the axis, so nothing downstream can read a pair that disagrees
        # with it -- the way `mode` and `mark_pii_mode` drifted before 7d.
        self.frame_sampling = (
            FrameSampling(frame_sampling) if frame_sampling is not None
            else FrameSampling.from_legacy(
                ocr_all_frames=ocr_all_frames,
                smart_frame_sampling=smart_frame_sampling)
        )
        for name, value in self.frame_sampling.as_legacy().items():
            setattr(self, name, value)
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

        # UID tables, one per tag -- pre-loaded when the pipeline built us,
        # read here otherwise. Copied either way, so the caller's dicts are
        # never the ones consulted.
        if uid_lookup_tables is not None:
            self.uid_lookup_tables = {
                keyword: dict(table)
                for keyword, table in uid_lookup_tables.items()}
        else:
            self.uid_lookup_tables = load_uid_tables(uid_lookup)
        for keyword, table in self.uid_lookup_tables.items():
            logger.info("✓ UID lookup: %d entries for %s", len(table), keyword)
        # Read once, so one run uses one key. ⚠️ Never logged or audited:
        # only whether it was set reaches the audit.
        self._uid_secret = read_uid_secret()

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

        if self.enable_ocr:
            logger.info("✓ Initializing PII detector...")
            self.pii_detector = PIIDetector(
                custom_patterns_path=custom_pii_patterns,
                use_gliner=use_gliner,
                use_builtin_patterns=use_builtin_patterns,
                torch_threads=torch_threads,
                gliner_labels=gliner_labels,
                gliner_threshold=gliner_threshold,
            )
            # One pattern count, because there is one dictionary. Reporting
            # "custom patterns: 8" when none were supplied -- which is what
            # this said once the two dicts merged -- reads as a loaded file.
            # The thread count is here, once per run, rather than in every
            # audit record (operator, 2026-11-20); so are the label count and
            # the threshold (2026-12-01).
            logger.info(
                "✓ PII detector initialized (GLiNER: %s, GLiNER torch "
                "threads: %s, GLiNER labels: %d, GLiNER threshold: %s, "
                "%d PII regex pattern(s), default examples: %s)",
                self.pii_detector.use_gliner,
                "not set" if torch_threads is None else torch_threads,
                len(gliner_labels),
                gliner_threshold,
                len(self.pii_detector.custom_pii_patterns),
                self.pii_detector.use_builtin_patterns,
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

        self.header_detector = self._header_detector()

    def _header_detector(self) -> Optional[PIIDetector]:
        """The detector the GLiNER header scan asks, or None when it is off.

        The OCR path's own detector when it has GLiNER loaded -- one model,
        the same labels and threshold -- else one built for the header alone
        (``use_gliner=False`` is about OCR text, not the header). A scan that
        was asked for and cannot run refuses to start rather than letting
        every file through unscanned. None under ``header_mode=off``: no
        header work at all.
        """
        if not self.header_gliner or self.header_mode is HeaderMode.OFF:
            return None
        detector = self.pii_detector
        if detector is None or not (detector.use_gliner and detector.model):
            detector = PIIDetector(
                use_gliner=True,
                use_builtin_patterns=False,
                torch_threads=self.torch_threads,
                gliner_labels=self.gliner_labels,
                gliner_threshold=self.gliner_threshold,
            )
        if not (detector.use_gliner and detector.model):
            raise RuntimeError(
                "header_gliner is on but GLiNER did not load (see the log), so "
                "the header's free text cannot be scanned; turn header_gliner "
                "off or fix the GLiNER install")
        logger.info(
            "✓ GLiNER header scan on (header_mode=%s): %d listed tag(s), %d "
            "added, %d skipped, GLiNER labels: %d, GLiNER threshold: %s",
            self.header_mode.value, len(self.header_tags.listed),
            len(self.header_tags.add), len(self.header_tags.skip),
            len(detector.gliner_labels), detector.gliner_threshold,
        )
        return detector


    # ---- pixel codec: aliases, not reimplementations (Phase 5c) --------
    # Bodies live in processors/pixels.py and processors/compression.py.
    # These names stay bound because tools/audit_layout_coverage.py and
    # tools/validate_enhanced_ocr.py call them off the class as unbound
    # statics, and because a reader following a traceback should land on the
    # real function rather than on a wrapper. test_pixel_modules.py asserts
    # each one *is* the module function, so a divergent copy cannot reappear.
    _safe_pixel_array = staticmethod(pixels.safe_pixel_array)
    _decompress_if_needed = staticmethod(pixels.decompress_if_needed)
    _normalize_to_uint8 = staticmethod(pixels.normalize_to_uint8)
    _has_pixel_data = staticmethod(pixels.has_pixel_data)

    # tools/audit_layout_coverage.py calls this off the class, unbound.
    _detect_layout_transitions = staticmethod(frames.detect_layout_transitions)

    def _needs_uncompressed(self, dcm: Dataset, pixel_already_raw: bool) -> bool:
        """Whether this file's pixels have to be brought to a raw encoding.

        Defect #23. This used to be ``self._has_pixel_data(dcm)`` alone, so
        **every** file with pixels went through ``decompress_if_needed``
        whether or not anything had touched them.  On a compressed input that
        decoded the pixels and wrote them back raw, which:

        * made a header-only run (``enable_ocr=False``, no box rules) rewrite
          the pixel data it was asked not to touch -- measured over the corpus
          at **94.7 MB in, 1.64 GB out across 18 JPEG Baseline files, a 17x
          inflation**, with the original encoded bytes gone for good; and
        * did the same in an ordinary redaction run to every compressed file
          OCR cleared, because ``_redact_every_frame`` returns ``False``
          without writing ``PixelData`` when it finds nothing.

        No error, no warning, run reports success.

        There are exactly two reasons to need raw pixels, and neither is "the
        file has some":

        ``pixel_already_raw``
            a prior step decoded and wrote them back, so the transfer syntax
            now lies about the content and must be corrected.
        ``self.compression != "none"``
            ``apply_compression`` re-encodes via ``pydicom.pixels.compress``,
            which needs an uncompressed source.

        When neither holds, the dataset is left exactly as it was read --
        including its transfer syntax, which the old path rewrote to Explicit
        VR Little Endian even for files that were already uncompressed.
        """
        if not self._has_pixel_data(dcm):
            return False
        return pixel_already_raw or self.compression != "none"

    def _validate_compression_method(self):
        """See :func:`deid_lab.processors.compression.validate_compression_method`."""
        compression.validate_compression_method(self.compression)

    def _prepare_for_compression(self, dcm: Dataset):
        """See :func:`deid_lab.processors.compression.prepare_for_compression`."""
        compression.prepare_for_compression(dcm, self.compression)

    def _apply_compression(self, dcm: Dataset,
                           audit: Optional[FileAuditLog] = None):
        """See :func:`deid_lab.processors.compression.apply_compression`.

        With *audit*, a ``SOPInstanceUID`` that :meth:`_apply_uid_lookup`
        masked or generated in this file is kept through compression rather
        than replaced by ``compress()``'s fresh one.
        """
        compression.apply_compression(
            dcm, self.compression,
            keep_instance_uid=self._instance_uid_came_from_lookup(dcm, audit))

    @staticmethod
    def _instance_uid_came_from_lookup(
            dcm: Dataset, audit: Optional[FileAuditLog]) -> bool:
        """Did the UID lookup write this file's ``SOPInstanceUID``, and is
        there still one to keep?

        A recipe ``BLANK`` runs after the lookup and wins; a blanked
        ``SOPInstanceUID`` is then left to ``compress()`` to fill, exactly as
        before UID lookup existed -- keeping it empty would leave a file that
        cannot be written as Part 10.
        """
        if audit is None or not (
                "SOPInstanceUID" in audit.uids_masked
                or "SOPInstanceUID" in audit.uids_generated):
            return False
        return bool(str(dcm.get("SOPInstanceUID", "") or "").strip())

    def _load_lookup_table(self, lookup_table_path: str):
        """Load lookup table from a CSV or TSV file.

        Parsing is :func:`deid_lab.ids.load_lookup_table` -- shared with
        ``BatchPipeline``, which held an 81%-identical copy before Phase 5b.
        What stays here is this class's own reporting: which columns were
        used, how many entries landed, and the error wording on failure.

        Args:
            lookup_table_path: Path to CSV or TSV file with a header row.
                The first column is treated as the original PatientID and
                the second as the replacement/lookup ID.
        """
        try:
            mapping, fieldnames = load_lookup_table(lookup_table_path)

            if len(fieldnames) < 2:
                logger.warning(
                    f"Lookup table {lookup_table_path} has fewer than 2 columns"
                )
                return

            logger.info(
                f"Lookup table: using '{fieldnames[0]}' -> '{fieldnames[1]}' "
                f"(columns: {fieldnames})"
            )
            self.lookup_table_dict.update(mapping)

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
        # perf_counter, not the wall clock: monotonic, and 0.1 us against
        # datetime.now()'s ~1 ms -- which reported 0.0 for any file that
        # finished inside a tick (defect #28).
        start_time = time.perf_counter()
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
                audit.processing_time_sec = time.perf_counter() - start_time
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
            if self._needs_uncompressed(dcm, pixel_already_raw):
                self._decompress_if_needed(dcm, pixel_already_raw=pixel_already_raw)

            # Apply compression if requested
            if self.compression != "none":
                self._apply_compression(dcm, audit)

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

        audit.processing_time_sec = time.perf_counter() - start_time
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
        # perf_counter, not the wall clock: monotonic, and 0.1 us against
        # datetime.now()'s ~1 ms -- which reported 0.0 for any file that
        # finished inside a tick (defect #28).
        start_time = time.perf_counter()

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
                audit.processing_time_sec = time.perf_counter() - start_time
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
            if self._needs_uncompressed(dcm, pixel_already_raw):
                self._decompress_if_needed(dcm, pixel_already_raw=pixel_already_raw)

            if self.compression != "none":
                self._apply_compression(dcm, audit)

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

        audit.processing_time_sec = time.perf_counter() - start_time
        return audit, output_bytes

    def _apply_id_resolution(
        self,
        dcm: Dataset,
        audit: FileAuditLog,
        source_path: Optional[str] = None,
        *,
        rewrite_header: bool = True,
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

        if resolution.rewrite_header and resolution.replacement and not rewrite_header:
            # header_mode is review or off: the decision is still recorded in
            # the audit and still drives the output path, but nothing is
            # written into this dataset.
            logger.info(
                "header_mode=%s: PatientID '%s' resolves to '%s' and is left "
                "unchanged", self.header_mode.value,
                resolution.header_id, resolution.replacement,
            )
        elif resolution.rewrite_header and resolution.replacement:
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

    def _record_header_values(self, dcm: Dataset, audit: FileAuditLog) -> None:
        """Record what the recipe's tags currently hold, changing nothing.

        ``header_mode="review"``. The tags are the ones the recipe already
        names -- every BLANK, REPLACE and the ``PatientID``/``PatientName``
        pair -- because "the headers we care about" is a question the recipe
        has already answered, and asking it twice is how two lists drift.

        A tag the file does not carry is recorded as absent rather than
        omitted: for a survey, "this tag is empty across the batch" and "we
        never looked" are different answers, and 6a's whole lesson is that
        merging them is worse than saying nothing.

        ⚠️ These are original values. See ``FileAuditLog.header_values``.
        """
        names = ["PatientID", "PatientName"]
        names += [a.tag_name for a in self.recipe.header_actions]
        for name in dict.fromkeys(names):          # de-duplicated, order kept
            if name in dcm:
                value = getattr(dcm, name, None)
                audit.header_values[name] = "" if value is None else str(value)
            else:
                audit.header_values[name] = None   # absent, not empty

    def _apply_uid_lookup(self, dcm: Dataset, audit: FileAuditLog) -> None:
        """Mask each UID tag that has a table, from that table.

        ``header_mode=redact``: a value in the table is replaced by its masked
        UID; a value with **no row is blanked**, counted in
        ``audit.uids_blanked``, logged, and the file carries on -- it is never
        skipped for this (operator: "it shouldn't occur, but if it does it
        shouldn't stop the processing of the file"). A multi-valued element
        is masked only if every value has a row; otherwise the whole element
        is blanked, so no original value survives beside masked ones.

        **Except** ``SOPInstanceUID`` (:data:`GENERATED_WHEN_UNMATCHED`): a
        value with no row gets a newly generated UID instead, counted in
        ``audit.uids_generated`` (operator, 2026-12-02). An empty one cannot
        be written as a conformant Part 10 file -- pydicom refuses an empty
        ``MediaStorageSOPInstanceUID``. With ``DEID_UID_SECRET`` set the new
        UID is derived from the original, so it is the same in every file
        and run, and ``audit.uids_generated_from_secret`` is True; unset, it
        is random and differs per file.

        ``SOPInstanceUID`` takes ``MediaStorageSOPInstanceUID`` with it,
        masked or generated, or the file meta contradicts the dataset. A
        dataset with no ``file_meta`` at all is masked without one.

        ``review`` changes nothing and records ``mask`` / ``generate`` /
        ``blank`` / ``absent`` per tag in ``audit.uid_lookup_review``; ``off``
        does nothing. **Top-level elements only**: a UID inside a sequence is
        not looked at, by the operator's decision.

        No UID is logged or audited -- tag keywords and counts only.
        """
        if not self.uid_lookup_tables or self.header_mode is HeaderMode.OFF:
            return
        reviewing = self.header_mode is HeaderMode.REVIEW
        for keyword, table in self.uid_lookup_tables.items():
            if keyword not in dcm or dcm.data_element(keyword).is_empty:
                if reviewing:
                    audit.uid_lookup_review[keyword] = "absent"
                continue
            value = dcm.data_element(keyword).value
            values = list(value) if isinstance(value, MultiValue) else [value]
            masked = [table.get(str(v).strip()) for v in values]
            matched = all(m is not None for m in masked)
            # VM 1 by definition; a multi-valued element keeps the blank rule.
            generate = (not matched and keyword in GENERATED_WHEN_UNMATCHED
                        and not isinstance(value, MultiValue))

            if reviewing:
                audit.uid_lookup_review[keyword] = (
                    "mask" if matched else "generate" if generate else "blank")
                continue

            if matched:
                new_value = masked if isinstance(value, MultiValue) else masked[0]
                counts = audit.uids_masked
            elif generate:
                new_value = generated_uid(str(value).strip(), self._uid_secret)
                counts = audit.uids_generated
                audit.uids_generated_from_secret = self._uid_secret is not None
                logger.warning(
                    "%s: %s has no row in its UID lookup table, so a new UID "
                    "was generated; the rest of the file is processed as "
                    "normal", audit.file_path, keyword,
                )
            else:
                new_value = None
                counts = audit.uids_blanked
                logger.warning(
                    "%s: %s has no row in its UID lookup table, so it is "
                    "blanked; the rest of the file is processed as normal",
                    audit.file_path, keyword,
                )
            setattr(dcm, keyword, new_value)
            counts[keyword] = counts.get(keyword, 0) + 1

            follower = FILE_META_FOLLOWERS.get(keyword)
            file_meta = getattr(dcm, "file_meta", None)
            if follower and file_meta is not None:
                setattr(file_meta, follower,
                        new_value if new_value is not None else "")

    def _apply_header_actions(
        self,
        dcm: Dataset,
        audit: FileAuditLog,
        source_path: Optional[str] = None,
    ) -> bool:
        """Apply header de-identification actions.

        Args:
            source_path: Passed through to :meth:`_apply_id_resolution`.

        Honours ``self.header_mode`` (7d). Before that this ran on every path
        with no switch, so "redact the pixels and leave the headers alone" was
        not expressible at all -- the only way to skip header work was to hand
        the pipeline a recipe with no ``%header`` section.

        ⚠️ **ID resolution runs under all three modes.** It decides whether the
        file is skipped and what its output path is, neither of which is a
        header edit; only the write into ``PatientID``/``PatientName`` is
        gated. Doing otherwise would make ``header_mode`` quietly change which
        files a run processes and where they land.

        UID masking (:meth:`_apply_uid_lookup`) comes next, before any recipe
        action, so a recipe that blanks a masked tag still wins.

        With ``header_gliner`` on, the GLiNER header scan runs **after** the
        recipe (redact: findings are rewritten as ``[label]``) or over a copy
        of the scanned tags with the recipe applied to it (review: findings
        are recorded, nothing is written). Its failure raises and fails the
        file. It never reads ``PatientID``/``PatientName``, so the ID write
        above is the whole of what happens to them.

        Returns:
            True if processing should continue, False if the file should be
            skipped.  On False the reason is already in ``audit.errors``.
        """
        redacting = self.header_mode is HeaderMode.REDACT
        if self._apply_id_resolution(
                dcm, audit, source_path, rewrite_header=redacting).skip:
            return False

        # UID masking first, before any recipe action -- as the operator's
        # original pipeline ordered it -- so a recipe that blanks the same
        # tag still wins. Governs itself by header_mode.
        self._apply_uid_lookup(dcm, audit)

        if self.header_mode is HeaderMode.REVIEW:
            self._record_header_values(dcm, audit)
            if self.header_detector is not None:
                # What a redact run would find: the recipe applied to copies
                # of the scanned tags, never to the file, and nothing written.
                preview = preview_dataset(dcm, self.header_tags)
                self._apply_recipe(preview, FileAuditLog(
                    file_path=audit.file_path, file_type=audit.file_type,
                    input_hash=""))
                self._scan_header_text(preview, audit, rewrite=False)
        if not redacting:
            return True

        self._apply_recipe(dcm, audit)
        # After the recipe, so a tag it blanked or removed is never read.
        if self.header_detector is not None:
            self._scan_header_text(dcm, audit, rewrite=True)
        return True

    def _scan_header_text(self, dcm: Dataset, audit: FileAuditLog, *,
                          rewrite: bool) -> None:
        """The GLiNER header scan over *dcm*, recorded in ``audit.header_gliner``.

        Raises :class:`~deid_lab.processors.header_gliner.HeaderScanError` when
        GLiNER fails, which fails the file: it is not written unscanned.
        """
        record = scan_dataset(dcm, self.header_detector, self.header_tags,
                              rewrite=rewrite, mode=self.header_mode.value)
        audit.header_gliner = record
        if record["findings"]:
            # Tags and counts only: the values are what is being removed.
            logger.info(
                "GLiNER header scan (%s): %d finding(s) in %d of %d value(s) -- "
                "%s%s", record["mode"],
                sum(f["count"] for f in record["findings"]),
                record["values_with_findings"], record["values_scanned"],
                ", ".join(sorted({f["keyword"] or f["tag"] for f in record["findings"]})),
                "" if rewrite else "; nothing rewritten",
            )
        for cut in record["truncated"]:
            logger.warning(
                "GLiNER header scan: %d masked value(s) of %s cut to %s's "
                "%d-character limit", cut["count"], cut["keyword"] or cut["tag"],
                cut["vr"], cut["max_length"],
            )

    def _apply_recipe(self, dcm: Dataset, audit: FileAuditLog) -> None:
        """The recipe's BLANK, REPLACE and REMOVE actions, applied to *dcm*."""
        # Apply BLANK and REPLACE actions
        for action in self.recipe.header_actions:
            try:
                if not hasattr(dcm, action.tag_name):
                    continue

                if action.action_type == ActionType.BLANK:
                    setattr(dcm, action.tag_name, None)
                    audit.tags_blanked.append(action.tag_name)

                elif action.action_type == ActionType.REPLACE:
                    # One dispatch table, in recipe/replacements.py, so the
                    # conformance check and the processor cannot disagree
                    # about what is implemented.
                    replacement = resolve_replacement(action.value)
                    if replacement is None:
                        # No else branch here used to mean silence: the value
                        # parsed, was carried in the Recipe, and did nothing.
                        logger.warning(
                            "REPLACE %s %s: no such replacement function, so "
                            "the tag keeps its original value. Implemented: %s",
                            action.tag_name, action.value,
                            ", ".join(sorted(implemented_values())),
                        )
                        continue
                    current_value = getattr(dcm, action.tag_name, None)
                    if current_value:
                        scrubbed = replacement(current_value)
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

    def _commit_pixels(self, dcm: Dataset, array, *, changed: bool) -> bool:
        """Write *array* back to the dataset -- unless this run only reports.

        7d-ii. The one place a modified frame becomes a modified file, so
        ``review`` has a single thing to refuse rather than four branch tails
        to remember. Every branch used to end in ``dcm.PixelData = ...``,
        which is why "report without touching the pixels" had nowhere to live.

        Returns True when the dataset was modified, which is what the caller
        passes on as ``pixel_modified`` -- and therefore what decides whether
        the file gets decompressed (defect #23).
        """
        if not changed:
            return False
        if self.pixel_mode is PixelMode.REVIEW:
            logger.info(
                "pixel_mode=review: regions were found and recorded; the "
                "pixel data is left unchanged"
            )
            return False
        dcm.PixelData = array.tobytes()
        pixels.label_as_decoded(dcm)     # a YBR input decoded to RGB
        return True

    def _apply_tag_based_boxes(self, dcm: Dataset, audit: FileAuditLog) -> bool:
        """Draw custom bounding boxes on the image based on DICOM header tags.

        Evaluates every :class:`BoundingBoxRule` against the dataset.  For each
        rule whose conditions match, the specified boxes are drawn on the pixel
        data in either ``filled`` (obscure) or ``outline`` mode.

        **Only under ``pixel_mode=redact``.** These rules are a redaction
        mechanism: ``FILLED`` is the default and is what
        ``triage.rule_for_group`` and ``triage.rules_from_recipe`` both emit,
        so a rule that fires obscures part of the image. Running them during a
        review destroys the thing being reviewed. Before 7d they were drawn
        under every mode, because they hung off ``bounding_box_rules`` being
        supplied rather than off what the run was for.

        ``BoxMode.OUTLINE`` goes with them. It is the one tag-box use that is
        marking rather than redaction, but nothing in the project generates it
        and ``tools/check_box_rules.py`` is what checks where boxes land.

        The skip is logged and recorded in the audit rather than being silent,
        because "no boxes were drawn" and "boxes were not attempted" are the
        kind of pair this project has repeatedly found merged.

        Returns:
            True if pixel data was modified, False otherwise.
        """
        if self.pixel_mode is not PixelMode.REDACT:
            logger.info(
                "pixel_mode=%s: %d bounding-box rule(s) not evaluated -- they "
                "redact, and this run does not",
                self.pixel_mode.value, len(self.bounding_box_rules or []),
            )
            audit.tag_based_boxes_skipped = self.pixel_mode.value
            return False
        try:
            pixel_array = self._safe_pixel_array(dcm)
            if pixel_array is None or pixel_array.size == 0:
                return False

            stack = frames.FrameStack.of(pixel_array)

            # Evaluate rules once (tag conditions are the same for all frames)
            matched = evaluate_rules(dcm, self.bounding_box_rules)
            if not matched:
                return False

            # Apply boxes to every frame (draw_boxes returns a copy).
            #
            # *dcm* is not optional here.  draw_boxes resolves each rule's
            # colour in this image's own pixel space, and without the dataset
            # it assumes MONOCHROME2 at full dtype width -- which inverts
            # MONOCHROME1 (0 is white), tints YBR (white is max luma with
            # neutral chroma, not all channels max) and writes out of range
            # when BitsStored is narrower than BitsAllocated.  Dropping it was
            # bug #15: this method used to re-implement evaluate_and_draw's
            # body, so bug #11's fix reached that function and never reached
            # the one DICOMProcessor calls.
            if stack.multi_frame:
                for fi in range(stack.n_frames):
                    pixel_array[fi] = draw_boxes(pixel_array[fi], matched, dcm)
                final = pixel_array
            else:
                final = draw_boxes(pixel_array, matched, dcm)

            # The frame's own size, so the audit records what was drawn rather
            # than what the rule asked for. They differ whenever a box is
            # edge-anchored or clipped -- see box_audit_entries.
            sample = stack.sample
            audit_entries = box_audit_entries(
                matched, width=sample.shape[1], height=sample.shape[0])

            if not audit_entries:
                # #23's mechanism by a second route. A rule can match and
                # still draw nothing -- it may carry no boxes, or every box
                # may resolve to nothing against this frame, which is what an
                # edge-anchored CTP box does on an image smaller than itself.
                # 6b already logs "was not drawn" and keeps it out of the
                # audit; writing PixelData anyway then decompressed the file
                # for a change that did not happen. Measured over the corpus
                # at the same 11.9x as a real redaction.
                #
                # `matched` being non-empty is not the same question as
                # anything having been drawn, and the audit is the record of
                # the second one.
                logger.info(
                    "Rules matched for this file but drew nothing; leaving "
                    "pixel data untouched"
                )
                return False

            dcm.PixelData = final.tobytes()
            pixels.label_as_decoded(dcm)     # a YBR input decoded to RGB
            audit.tag_based_boxes_drawn = audit_entries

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

        Only boxes whose ``pii_type`` is still ``None`` are considered. A box
        is flagged by either of two checks, each at ``threshold``:

        1. the whole box text against each token -- the original check, run
           first and unchanged, so whatever it caught keeps its label;
        2. failing that, each word of the box against each token. Words are
           the lowercased text split on anything outside a-z and 0-9, kept
           when two characters or longer (the token minimum). The first token,
           in token order, that any word matches gives the label.

        The word check is there because the whole-box ratio falls the more
        of the name OCR reads: for PatientName ``MOCK TEST^JOHN`` a box
        reading ``MOCK TEST`` scores 0.615 against "mock" and 0.615 against
        "test", so the surname was left on the image. Labels that share a
        word with the name (``TEST PATTERN``) are over-redacted; accepted.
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
            else:
                words = [w for w in re.split(r"[^0-9a-z]+", box_text)
                         if len(w) >= 2]
                for token, label in patient_tokens.items():
                    if any(SequenceMatcher(None, word, token).ratio()
                           >= threshold for word in words):
                        box.pii_type = label
                        break

    def _ocr_frame(
        self,
        frame: "np.ndarray",
        *,
        patient_tokens: Optional[dict[str, str]],
        input_path: str,
        frame_index: Optional[int],
        debug: bool,
    ) -> list:
        """Normalise, OCR, and fuzzy-match one frame. Used by all four branches.

        ``frame_index`` is ``None`` for the single-OCR branch, which logs
        without a frame number -- the only difference between the four copies
        this replaces, and worth keeping because the message is what a
        debugging operator greps.

        The normalisation is not cosmetic: PaddleOCR takes uint8, and a 16-bit
        frame handed over raw reads as noise.
        """
        ocr_input = frame
        if ocr_input.dtype != np.uint8:
            ocr_input = pixels.normalize_to_uint8(ocr_input)

        text_boxes = self.ocr_engine.extract_text_boxes(ocr_input)
        if patient_tokens:
            self._apply_patient_tag_matching(text_boxes, patient_tokens)

        if debug:
            if frame_index is None:
                logger.debug(
                    "OCR debug for %s: %d text boxes detected",
                    input_path, len(text_boxes),
                )
            else:
                logger.debug(
                    "OCR debug for %s frame %d: %d text boxes detected",
                    input_path, frame_index, len(text_boxes),
                )
        return text_boxes

    # ── one coverage plan, one loop ──────────────────────────────────────
    #
    # Phase 7d-iii. These replace four branches -- _scan_and_mark,
    # _redact_every_frame, _redact_by_segment and _redact_from_frame_zero --
    # which differed in three ways and agreed on everything else. Each chose
    # its own frames, each acted on them, each recorded what it did.
    #
    # Two defects lived in that duplication, both pinned as-is rather than
    # fixed, because fixing either in one branch would have widened the gap
    # with the others:
    #
    #   * **scan/redact parity.** _scan_and_mark chose frames with
    #     ``frames.scan_windows`` and _redact_by_segment with
    #     ``frames.redaction_segments``. Same file, same config, different
    #     frames examined -- so a scan reported detections on frames the
    #     redaction pass never OCR'd. One policy leaves it nowhere to live.
    #   * **the frame-zero audit under-report.** _redact_from_frame_zero
    #     overwrote every frame and recorded one region row at frame 0, so a
    #     reviewer counting redactions from the audit saw one entry for a
    #     change applied to all 24. _redact_by_segment already recorded per
    #     applied frame; now everything does.

    def _coverage_plan(
        self,
        stack: frames.FrameStack,
        audit: FileAuditLog,
    ) -> list:
        """Which frames to OCR, and which frames each result covers.

        Returns ``[(frame_to_ocr, frames_it_covers), ...]``. The whole of the
        frame-selection policy, for every mode -- which is what makes scan and
        redact agree by construction rather than by remembering to.

        The three strategies are unchanged; what 7l changed is that they are
        now selected by **one** field, :class:`~deid_lab.types.FrameSampling`,
        rather than by two booleans with a precedence rule living here:

        ``ALL_FRAMES``
            every frame OCR'd, each covering only itself. Thorough and slow.
        ``SMART``
            one frame per detected layout, its result covering that layout's
            whole segment. Redaction has to reach frames it never OCR'd or
            their burned-in text survives, which is why segments cover the
            clip -- see :func:`deid_lab.processors.frames.redaction_segments`.
        ``FIRST_FRAME``
            frame 0, covering the clip.

        ⚠️ **This is the only place either setting is read.** Everything else
        that carries them -- the config, the pipeline, the CLI -- is
        forwarding. That is why the change is a translation in front of this
        function rather than a rewrite of it.
        """
        if not stack.multi_frame:
            return [(0, (0,))]
        if self.frame_sampling is FrameSampling.ALL_FRAMES:
            return [(index, (index,)) for index in range(stack.n_frames)]
        if self.frame_sampling is FrameSampling.SMART and stack.n_frames > 1:
            transitions, pre_margin = frames.transitions_and_margin(
                stack.array,
                self.smart_sampling_config,
                audit.transitions_dropped,
            )
            return list(frames.redaction_segments(
                transitions, pre_margin, stack.n_frames))
        return [(0, range(stack.n_frames))]

    def _act_on_frame(self, frame, text_boxes, dcm, fill_value):
        """Apply this run's pixel mode to one frame.

        Returns ``(replacement_frame_or_None, redacted_regions)``. A
        replacement is returned rather than written because marking produces a
        copy while redaction fills in place, and the caller is the only thing
        that knows where the frame came from.

        Selection goes through :meth:`PixelRedactor.select_boxes` for both
        actions, so "which boxes" has one answer across all three modes.
        """
        if self.pixel_mode is PixelMode.REVIEW:
            return None, []

        if self.pixel_mode is PixelMode.MARK:
            # Nothing selected means nothing drawn, and a frame that was not
            # drawn on must not be written back: a copy assigned for no
            # change still reports pixel_modified=True, which decompresses
            # the file (defect #23).
            if not PixelRedactor.select_boxes(text_boxes, self.pixel_scope):
                return None, []
            marked, _detected = PixelRedactor.draw_boxes_on_pii(
                frame,
                text_boxes,
                self.pii_detector,
                scope=self.pixel_scope,
                fill_context=image_fill_context(dcm, frame),
            )
            return marked, []

        regions = PixelRedactor.redact_preclassified(
            frame, text_boxes, fill_value=fill_value, scope=self.pixel_scope,
        )
        return None, regions

    @staticmethod
    def _frame_at(array, index: int, multi_frame: bool):
        """One frame of *array*, or the whole thing when it is not a cine."""
        return array[index] if multi_frame else array

    def _apply_pixel_work(
        self,
        dcm: Dataset,
        audit: FileAuditLog,
        stack: frames.FrameStack,
        input_path: str,
        patient_tokens: Optional[dict],
        debug_ocr: bool,
        fill_value,
    ) -> bool:
        """OCR the planned frames, act on what they cover, record it.

        ``stack.array`` is used directly rather than copied. It comes from
        ``dcm.pixel_array``, which pydicom decodes fresh, so it is already
        owned -- two of the four branches this replaces said so and the other
        two copied anyway. The corpus differential is what settles it.
        """
        log = DetectionLog(detect_all_text=self.detect_all_text)
        final_array = stack.array
        touched = False

        for representative, covered in self._coverage_plan(stack, audit):
            text_boxes = self._ocr_frame(
                self._frame_at(final_array, representative, stack.multi_frame),
                patient_tokens=patient_tokens,
                input_path=input_path,
                frame_index=representative if stack.multi_frame else None,
                debug=debug_ocr,
            )
            if not text_boxes:
                # A fast path, not a behaviour: with no boxes, classify is a
                # no-op, _act_on_frame selects nothing and add_detections
                # records nothing. Mutation testing confirms removing this
                # changes no output -- kept because skipping a frame's worth
                # of work is worth one line. Same reasoning as the redundant
                # guards in DetectionLog.write_to.
                continue

            # Once per plan entry, not once per covered frame: the boxes are
            # the same for every frame the entry covers, and classification
            # is the expensive half.
            PixelRedactor.classify_boxes(text_boxes, self.pii_detector)

            for index in covered:
                replacement, regions = self._act_on_frame(
                    self._frame_at(final_array, index, stack.multi_frame),
                    text_boxes, dcm, fill_value,
                )
                if replacement is not None:
                    if stack.multi_frame:
                        final_array[index] = replacement
                    else:
                        final_array = replacement
                    touched = True
                if regions:
                    touched = True
                    log.add_regions(regions, index)

            # Regions are recorded at the frames they touched; detections at
            # the one frame that was actually read. Two different indices, on
            # purpose.
            log.add_detections(text_boxes, representative)

            if debug_ocr:
                for box in text_boxes:
                    logger.debug(
                        "OCR box: text='%s' frame=%d x=%d y=%d w=%d h=%d pii=%s",
                        box.text, representative,
                        box.x, box.y, box.width, box.height, box.pii_type,
                    )

        # ``pixel_regions_redacted`` means regions *obscured*. Marking outlines
        # and review touches nothing, so neither claims any -- which is what
        # the old scan branch meant by include_regions=False.
        log.write_to(
            audit, include_regions=self.pixel_mode is PixelMode.REDACT)

        return self._commit_pixels(dcm, final_array, changed=touched)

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
            original_array = self._safe_pixel_array(dcm)
            if original_array is None or original_array.size == 0:
                return False
            stack = frames.FrameStack.of(original_array)

            # Resolve the fill in this image's own pixel space.  dtype alone
            # is not enough: MONOCHROME1 inverts the scale, YBR white is
            # (max, mid, mid) rather than all-channels-max, and BitsStored may
            # be narrower than the container.  Resolved for every mode now,
            # though only REDACT uses it -- one line beats a second branch.
            fill_value = resolve_fill(
                self.fill_color, **image_fill_context(dcm, stack.sample)
            )

            # 7d-iii: no branch here. Which frames is _coverage_plan's
            # question and what to do with them is _act_on_frame's, so the
            # mode no longer chooses a code path -- which is what stopped
            # scan and redact examining different frames.
            return self._apply_pixel_work(
                dcm, audit, stack, input_path, patient_tokens, debug_ocr,
                fill_value,
            )

        except Exception as e:
            logger.warning(f"Error during pixel redaction: {e}")
            return False




    



    @staticmethod
    def _scrub_date_to_year(value) -> str:
        """Deprecated alias for :func:`deid_lab.recipe.replacements.set_year`.

        Kept so nothing that reached for it by name breaks; the implementation
        moved to the ``func:`` registry in Phase 4c, where the conformance
        check can see it.
        """
        return set_year(value)

    @staticmethod
    def _compute_file_hash(file_path: str) -> str:
        """Compute SHA256 hash of file."""
        import hashlib

        sha256_hash = hashlib.sha256()
        with open(file_path, "rb") as f:
            for byte_block in iter(lambda: f.read(4096), b""):
                sha256_hash.update(byte_block)
        return sha256_hash.hexdigest()
