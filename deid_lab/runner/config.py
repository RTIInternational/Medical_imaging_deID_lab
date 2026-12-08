"""``RunConfig`` -- one validated schema for the CLI, the notebook and the API.

The same run is currently expressed three times: 27 ``BatchPipeline`` keyword
arguments, 31 click options, and 45 module-level globals in one 188-line
notebook cell. Every setting that exists in one and not the others is a
capability some operator cannot reach -- nine of the 27 kwargs have no CLI
option at all, which is why "every notebook run is expressible as one terminal
command" has never been true.

**This is a carrier, not a redesign.** Every field's default is the default
the corresponding ``BatchPipeline`` parameter already has, so constructing a
pipeline through ``RunConfig`` cannot change behaviour. The two fields that
are genuinely new -- ``allow_overwrite`` and ``mode`` -- affect validation and
dispatch only, never de-identification. Phase 4f moves execution here; this
module moves nothing.

``validate()`` is the other half. **Sixteen** ways a run can be misconfigured
such that it completes, reports success, and protects less than it looks like
it did. It reports rather than raises, runs before any model loads, and folds
in :mod:`deid_lab.recipe.conformance`'s findings so one report covers the
whole configuration.

Fifteen come from the plan's table. The sixteenth --
``in-place-blinding-not-repeatable`` -- came from running the in-place
workflow twice while testing this module, and discovering that the second pass
skips every file.
"""
from __future__ import annotations

import logging
import os
from dataclasses import dataclass, field
from typing import Any, Dict, Optional, Tuple

from deid_lab.findings import ERROR, INFO, WARN, Finding, Report
from deid_lab.recipe.conformance import check_recipe
from deid_lab.redaction.ocr_pii import (GLINER_LABELS, GLINER_THRESHOLD,
                                        check_gliner_labels,
                                        check_gliner_threshold)
from deid_lab.processors.header_gliner import check_header_tags
from deid_lab.runner.discovery import path_is_excluded
from deid_lab.types import (FillColor, FrameSampling, HeaderMode,
                            PixelMode, PixelScope)
from deid_lab.uid_lookup import (UID_SECRET_ENV, UID_SECRET_MIN_LENGTH,
                                  normalise_uid_lookup, read_uid_secret,
                                  uid_lookup_problems)

logger = logging.getLogger(__name__)

#: What a run does. ``scan`` marks and reports PII; ``redact`` removes it.
MODES = ("scan", "redact")

#: ``BatchPipeline.__init__``'s parameter names, in its own order. Asserted
#: against the real signature by test, so a new pipeline parameter that
#: ``RunConfig`` cannot express fails the suite rather than going unnoticed.
PIPELINE_FIELDS: Tuple[str, ...] = (
    "recipe_path", "enable_ocr", "use_gpu", "compression", "lookup_table",
    "mark_pii_mode", "pii_output_file", "custom_pii_patterns",
    "replace_path_ids", "preserve_archive_format", "aws_access_key_id",
    "aws_secret_access_key", "aws_region", "detect_all_text",
    "bounding_box_rules", "ocr_all_frames", "smart_frame_sampling",
    "smart_sampling_config", "match_patient_tags", "fuzzy_lookup",
    "skip_unmatched", "replace_header_ids", "enhanced_small_text",
    "ocr_enhanced_config", "use_gliner", "use_builtin_patterns", "fill_color",
    "header_mode", "pixel_mode", "pixel_scope", "frame_sampling",
    "torch_threads", "gliner_labels", "gliner_threshold", "uid_lookup",
    "header_gliner", "header_gliner_add_tags", "header_gliner_skip_tags",
)

#: Keys ``_detect_layout_transitions`` accepts. ``smart_sampling_config`` is
#: splatted into it at two call sites, so an unknown key is a ``TypeError``
#: mid-run -- after the models have loaded and some files are already written.
SMART_SAMPLING_KEYS = frozenset({
    "grid", "threshold", "min_segment_length", "min_changed_fraction",
    "anchor_to_transition", "lookback", "pre_transition_frames",
})

#: Above this many ``io_workers`` preflight warns (check 22). At ~40 ms a
#: request, 128 threads is ~3,200 GETs a second -- most of the 5,500 a second
#: S3 documents per prefix before it answers ``503 SlowDown``.
IO_WORKERS_WARN_ABOVE = 128


@dataclass
class RunConfig:
    """Everything one de-identification run needs to know.

    Grouped by what it answers: what to read, what to do, where to put it.
    """

    # ── what to read ──────────────────────────────────────────────────────
    recipe_path: str
    input_path: str = ""
    mode: str = "redact"
    exclude_dir: Optional[str] = None
    probe_magic: bool = True
    #: Concurrent S3 requests: the magic-byte probe during discovery, on both
    #: surfaces, and the size of the client's connection pool. Not a pipeline
    #: setting -- ``BatchPipeline`` processes one file at a time -- and not a
    #: selection one: it changes how fast files are found, never which.
    #: ~40 ms a request means 480,844 unrecognised keys take ~40 minutes at
    #: the old 8 and ~10 at 32. ``validate()`` refuses < 1 and warns above
    #: :data:`IO_WORKERS_WARN_ABOVE`, where S3 starts to throttle.
    io_workers: int = 32

    # selection, applied after discovery and in this order
    path_filter: Tuple[str, ...] = ()
    require_all_filters: bool = True
    start_index: int = 0
    max_files: Optional[int] = None
    file_indices: Optional[str] = None

    # ── credentials ───────────────────────────────────────────────────────
    # The secret is kept out of ``repr`` so printing a config -- which a
    # notebook does constantly, and which lands in the saved .ipynb -- cannot
    # put it in a file. It was a plain parameter in a 27-argument signature.
    aws_access_key_id: Optional[str] = None
    aws_secret_access_key: Optional[str] = field(default=None, repr=False)
    aws_region: str = "us-east-1"

    # ── where to put it ───────────────────────────────────────────────────
    output: Optional[str] = None
    audit: Optional[str] = None
    log_dir: Optional[str] = None
    pii_output_file: Optional[str] = None
    preserve_archive_format: bool = True

    #: Acknowledge that output will land on top of input. Not a pipeline
    #: setting -- nothing reads it but ``validate()``. In-place overwrite is a
    #: legitimate and used workflow (it is what prefix-relative output keys
    #: exist for), but it is irreversible without bucket versioning, so it
    #: should be asked for rather than arrived at.
    allow_overwrite: bool = False

    # ── header de-identification ──────────────────────────────────────────
    lookup_table: Optional[str] = None
    fuzzy_lookup: bool = False
    skip_unmatched: bool = False
    replace_header_ids: bool = True
    replace_path_ids: bool = False
    match_patient_tags: bool = False
    #: One lookup table per UID tag: ``{"StudyInstanceUID": "study.csv"}``.
    #: Keys may be keywords or hex (``"0020000D"``, ``"(0020,000D)"``) and are
    #: normalised to keywords on construction, into a copy. Each table is two
    #: columns, original UID and masked UID. Only these tags are masked; a
    #: value with no row is blanked and counted, never skipped -- except
    #: ``SOPInstanceUID``, which gets a newly generated UID. Empty (the
    #: default) leaves every UID as it is. ``validate()`` check 26.
    uid_lookup: Dict[str, str] = field(default_factory=dict)

    # ── pixel de-identification ───────────────────────────────────────────
    enable_ocr: bool = True
    use_gpu: bool = False
    detect_all_text: bool = False
    ocr_all_frames: bool = False
    smart_frame_sampling: bool = False
    smart_sampling_config: Optional[Dict[str, Any]] = None
    enhanced_small_text: bool = False
    ocr_enhanced_config: Optional[Dict[str, Any]] = None
    use_gliner: bool = True
    use_builtin_patterns: bool = True
    custom_pii_patterns: Optional[str] = None
    bounding_box_rules: Optional[str] = None
    fill_color: FillColor = FillColor.WHITE
    #: Threads torch gives GLiNER, set before every classification call --
    #: PaddleOCR leaves torch at one thread after each OCR call. A full redact
    #: run over the 30-file corpus measured GLiNER at 83.5% of the run, every
    #: call on one thread, before this existed (2026-11-20). ``validate()``
    #: refuses anything but a whole number of 1 or more.
    torch_threads: int = 6
    #: What GLiNER is asked to find in each OCR'd string, and the score it
    #: must reach (2026-12-01). The defaults are the 27 labels and the 0.5
    #: GLiNER was always asked for, so a run that sets neither is unchanged.
    #: DICOM only: the PDF review keeps the constants. ``validate()`` refuses
    #: an empty list, a blank, non-string or repeated label (check 24), and a
    #: threshold that is not a number above 0 and at most 1 (check 25).
    gliner_labels: Tuple[str, ...] = GLINER_LABELS
    gliner_threshold: float = GLINER_THRESHOLD
    #: GLiNER over the free text the header still holds after the recipe
    #: (2026-12-02): every entity in a listed tag's value becomes ``[label]``
    #: under ``header_mode=redact`` and is only recorded under ``review``.
    #: Off by default. The run's own labels and threshold. The list is the
    #: shipped 294 tags (``deid_lab/data/header_scan_tags.csv``) plus
    #: ``header_gliner_add_tags`` minus ``header_gliner_skip_tags``, each a
    #: keyword, ``(gggg,eeee)`` or ``ggggeeee``.
    #: ``validate()`` refuses adding PatientID or PatientName (never scanned:
    #: the ID lookup writes the masked ID there), an unknown keyword, a
    #: private or non-text tag (checks 27, 28), and warns when they would do
    #: nothing (check 29).
    header_gliner: bool = False
    header_gliner_add_tags: Tuple[str, ...] = ()
    header_gliner_skip_tags: Tuple[str, ...] = ()

    # ── the two axes (7d) ─────────────────────────────────────────────────
    # What this run does to headers, and what it does to pixels, asked
    # separately. ``None`` means "derive from the legacy settings", which is
    # what every caller written before 7d supplies -- so nothing changes for
    # them and the defaults stay wherever they already were.
    header_mode: Optional[HeaderMode] = None
    pixel_mode: Optional[PixelMode] = None
    pixel_scope: Optional[PixelScope] = None
    #: Which frames of a multi-frame image get OCR'd (7l). ``None``
    #: derives it from ``ocr_all_frames`` / ``smart_frame_sampling``.
    frame_sampling: Optional[FrameSampling] = None

    # ── output encoding ───────────────────────────────────────────────────
    compression: Optional[str] = None

    # ── preflight ─────────────────────────────────────────────────────────
    strict_recipe: bool = False

    def __post_init__(self):
        if self.mode not in MODES:
            raise ValueError(
                f"mode must be one of {MODES}, not {self.mode!r}")
        # click gives a tuple, a notebook gives a list, a caller gives a str.
        if isinstance(self.path_filter, str):
            self.path_filter = (self.path_filter,)
        else:
            self.path_filter = tuple(self.path_filter)
        # click gives a tuple, a notebook a list: one run, so one type. Any
        # other shape is left as given for validate() to name.
        if isinstance(self.gliner_labels, list):
            self.gliner_labels = tuple(self.gliner_labels)
        # Hex keys become keywords, so the CLI, the notebook and validate()
        # all see the same spelling. A copy: the caller's dict is not ours.
        self.uid_lookup = normalise_uid_lookup(self.uid_lookup)
        if isinstance(self.header_gliner_add_tags, list):
            self.header_gliner_add_tags = tuple(self.header_gliner_add_tags)
        if isinstance(self.header_gliner_skip_tags, list):
            self.header_gliner_skip_tags = tuple(self.header_gliner_skip_tags)
        self._resolve_axes()

    # ── the two axes ──────────────────────────────────────────────────────
    def _resolve_axes(self) -> None:
        """Settle the three axis fields, however the caller spelled them.

        Two kinds of caller have to keep working, and the rule is the same for
        both: **an axis given explicitly wins; otherwise it is derived from the
        older setting that used to express it.** The older setting is then
        written back so the pipeline is handed one answer rather than two that
        can disagree -- which is exactly how ``mode`` and ``mark_pii_mode``
        drifted apart in the first place.

        ==================  ===============================================
        ``pixel_mode``      from ``mode``: *scan* marked, *redact* obscured.
                            (``mark_pii_mode`` is a property, never an input,
                            so ``mode`` is the only older spelling there is.)
        ``pixel_scope``     from ``detect_all_text``
        ``header_mode``     no older setting -- header work was unconditional
        ==================  ===============================================

        ``mode`` stays. It names the subcommand and chooses report wording,
        which is not the same question as what the run does to pixels.

        ⚠️ ``enable_ocr`` is deliberately **not** consulted. It says which
        detector runs, not what the run is for: ``enable_ocr=False`` with
        bounding-box rules is box-only redaction, the fallback for burned-in
        text OCR cannot reach, and it is still a ``REDACT`` run. An earlier
        draft derived ``OFF`` from it and disabled that path -- twenty-one
        tests caught it. ``OFF`` is the one direction that does constrain the
        detector, because no pixel work at all means no OCR either.
        """
        if self.pixel_mode is None:
            self.pixel_mode = (
                PixelMode.MARK if self.mode == "scan" else PixelMode.REDACT
            )
        else:
            self.pixel_mode = PixelMode(self.pixel_mode)
        if self.pixel_mode is PixelMode.OFF:
            self.enable_ocr = False

        # ⚠️ `pixel_scope` is NOT derived from `detect_all_text`, and this is
        # the one place 7d-i's first draft was wrong. They are different
        # questions: the scope says what the action *covers*, the old flag
        # says what the report *lists*. Today `redact --detect-all-text`
        # obscures PII and logs everything, and folding the two would silently
        # turn it into "obscure everything" -- over-redaction arriving through
        # a flag whose meaning nobody changed. A test that pinned the old
        # behaviour is what caught it.
        #
        # So the default is PII whatever the old flag says, and asking for
        # all-text redaction is an explicit `pixel_scope`. Reporting then
        # follows the wider of the two, because a run acting on all text
        # obviously wants all of it listed -- the processor does that OR.
        # ⚠️ The legacy flag is asymmetric, and that asymmetry is the mess
        # this axis exists to retire. `detect_all_text` widened the action for
        # MARK -- bug #12 was that scan drew PII-only regardless of it -- and
        # never widened it for REDACT, where `redact_preclassified` tested
        # `box.pii_type` inline with no parameter to pass. So the bridge has
        # to be per-mode, or one of the two changes behaviour silently:
        # folding it in everywhere turns `redact --detect-all-text` from
        # "obscure PII, log everything" into "obscure everything", and folding
        # it in nowhere stops `scan --detect-all-text` outlining all text.
        #
        # An explicit `pixel_scope` is symmetric and means exactly what it
        # says. This branch is only for callers that have not moved yet.
        if self.pixel_scope is not None:
            self.pixel_scope = PixelScope(self.pixel_scope)
        elif self.detect_all_text and self.pixel_mode is PixelMode.MARK:
            self.pixel_scope = PixelScope.ALL_TEXT
        else:
            self.pixel_scope = PixelScope.PII

        self.header_mode = (
            HeaderMode.REDACT if self.header_mode is None
            else HeaderMode(self.header_mode)
        )

        # ── which frames (7l) ─────────────────────────────────────────────
        # The same shape as the three axes above: explicit wins, otherwise
        # derive from the older settings, then write them back so the
        # pipeline is handed one answer.
        #
        # ⚠️ `ocr_all_frames` and `smart_frame_sampling` were never
        # independent -- `_coverage_plan` tested the first and returned, so
        # `(True, True)` and `(True, False)` were the same run and nothing
        # said so. `FrameSampling.from_legacy` keeps that precedence exactly;
        # the write-back is what makes the dead flag visibly dead.
        self.frame_sampling = (
            FrameSampling(self.frame_sampling) if self.frame_sampling is not None
            else FrameSampling.from_legacy(
                ocr_all_frames=self.ocr_all_frames,
                smart_frame_sampling=self.smart_frame_sampling)
        )
        for _name, _value in self.frame_sampling.as_legacy().items():
            setattr(self, _name, _value)

    # ── derived ───────────────────────────────────────────────────────────
    @property
    def mark_pii_mode(self) -> bool:
        """Mark PII rather than removing it.

        A property, not a field: it was a separate boolean the CLI derived
        from the subcommand and the notebook derived from ``PIPELINE_MODE``,
        and two sources for one fact is how they came to disagree.

        It now reads the pixel axis rather than ``mode``. For a caller that
        passes neither axis the answer is identical, because ``pixel_mode`` is
        derived from ``mode`` -- but a run can now mark pixels without the
        subcommand having been ``scan``.
        """
        return self.pixel_mode is PixelMode.MARK

    @property
    def is_s3_input(self) -> bool:
        return self.input_path.startswith("s3://")

    @property
    def is_s3_output(self) -> bool:
        return bool(self.output) and self.output.startswith("s3://")

    def to_pipeline_kwargs(self) -> Dict[str, Any]:
        """The 27 arguments ``BatchPipeline`` takes, and nothing else.

        Built by name from :data:`PIPELINE_FIELDS` rather than written out, so
        a field this config gains is forwarded automatically and a pipeline
        parameter it lacks is a test failure rather than a silent default.
        """
        return {name: getattr(self, name) for name in PIPELINE_FIELDS}

    def selection(self) -> Dict[str, Any]:
        """Which files a run processes, as :meth:`RunPlan.filter` takes it.

        ⚠️ **The only place the five selection settings are read** (defect
        #30). ``DeidRunner.select`` and ``BatchSource.from_config`` both call
        ``plan.filter(**cfg.selection())``, so the notebook's review and the
        run cannot select different files. Before this, the runner read the
        fields itself and ``from_config`` forwarded none of them: with
        ``path_filter`` narrowed to 8 of 5,000 patients, the review read 5,000
        headers, printed 5,000 patients' IDs and sampled none of the 8.

        ``tests/test_batch_source.py::TestSelectionIsReadInOnePlace`` fails if
        any other function reads these fields, and if this one stops reading
        all five. Written out by hand rather than built from a name list, as
        :meth:`to_pipeline_kwargs` is, because the keys are ``filter``'s
        parameter names, not the fields' -- ``path_filter`` is ``terms``.
        """
        return {
            "terms": self.path_filter,
            "require_all": self.require_all_filters,
            "start_index": self.start_index,
            "max_files": self.max_files,
            "indices": self.file_indices,
        }

    # ── validation ────────────────────────────────────────────────────────
    def validate(self, *, check_recipe_conformance: bool = True) -> Report:
        """Report every way this configuration is likely to disappoint.

        Never raises on a finding. The caller decides: the CLI prints the
        report and, with ``--strict``, refuses to start. That split exists
        because several findings are legitimate in context -- built-in
        patterns are right for most modalities and wrong for ultrasound, and
        only the operator knows which.

        Cheap by construction: no model loads, no S3 calls, no pixel decode.
        The recipe is parsed, which is the most expensive thing here.

        Args:
            check_recipe_conformance: Fold in
                :func:`deid_lab.recipe.conformance.check_recipe`'s findings.
                Off when the caller has already run it and does not want the
                findings twice.

        Returns:
            A :class:`~deid_lab.findings.Report` sourced on the input path.
        """
        findings: list = []
        for check in _CHECKS:
            findings.extend(check(self))

        if check_recipe_conformance and os.path.exists(self.recipe_path):
            findings.extend(check_recipe(self.recipe_path).findings)

        return Report(source=self.input_path or self.recipe_path,
                      findings=tuple(findings))


# ─────────────────────────────────────────────────────── the fifteen checks
# Each takes a RunConfig and returns findings. Ordered as the plan's table is,
# so a row can be traced to the function that implements it.

def _lookup_table_is_loadable(cfg: RunConfig):
    """Row 1. A table that loads but yields nothing used to pass every ID.

    ``require_usable_table`` raises at construction now, so this is reported
    at preflight to say so *before* the models load rather than after.
    """
    if not cfg.lookup_table:
        return []
    if not os.path.exists(cfg.lookup_table):
        return [Finding(
            "missing-lookup-table", ERROR,
            f"lookup_table {cfg.lookup_table!r} does not exist, so the "
            f"loader will raise FileNotFoundError",
            remedy="Correct the path, or clear lookup_table.",
        )]
    try:
        from deid_lab.ids import load_lookup_table, require_usable_table

        # Phase 5b: this used to build a ``BatchPipeline.__new__`` shell and
        # call its bound loader unbound, because the parsing lived on the
        # pipeline. Preflight reaching into the pipeline for a CSV parse was
        # the wrong dependency direction, and it is also why the loader had to
        # tolerate an object with nothing but ``lookup_table_dict`` on it.
        table, _fieldnames = load_lookup_table(cfg.lookup_table)
        require_usable_table(table, cfg.lookup_table)
    except ValueError as exc:
        return [Finding(
            "empty-lookup-table", ERROR, str(exc),
            remedy="Check the file has two columns and one or more data rows.",
        )]
    except Exception as exc:                            # pragma: no cover
        return [Finding(
            "unreadable-lookup-table", ERROR,
            f"lookup_table {cfg.lookup_table!r} could not be read: {exc}",
            remedy="Check the file is readable CSV or TSV.",
        )]
    return []


def _path_rewriting_does_not_overwrite_in_place(cfg: RunConfig):
    """Row 2. Rule 3 relocates files, so in-place would strand the originals.

    ``replace_path_ids`` moves a file from ``0575/`` to ``BLIND_0001/``. With
    output equal to input the blinded copy appears at the new key and the
    original stays where it was -- still carrying PHI, now beside a
    de-identified twin, and nothing reports it.
    """
    if cfg.replace_path_ids and _same_location(cfg):
        return [Finding(
            "in-place-path-rewrite", ERROR,
            "replace_path_ids=True writes to a different key than it read, "
            "so with output equal to input the originals are left in place, "
            "un-redacted and unreported",
            remedy="Send output to a different prefix, or set "
                   "replace_path_ids=False.",
        )]
    return []


def _pii_detection_can_detect_something(cfg: RunConfig):
    """Row 4. Every detector off means a redaction run that redacts nothing."""
    if not cfg.enable_ocr:
        return []
    if cfg.use_gliner or cfg.use_builtin_patterns or cfg.custom_pii_patterns:
        return []
    return [Finding(
        "no-pii-detectors", ERROR,
        "use_gliner=False, use_builtin_patterns=False and no "
        "custom_pii_patterns: OCR will run and find text, nothing will "
        "classify any of it as PII, and the run will report success having "
        "redacted nothing",
        remedy="Supply custom_pii_patterns, or re-enable a detector.",
    )]


def _the_run_does_something(cfg: RunConfig):
    """Row 17 (7d). Both axes off is a run that reads every file and changes none.

    Newly expressible: before the axes there was no way to turn header work
    off at all, so this combination could not be asked for. It is not a typo
    every time -- ``header_mode=off`` with ``pixel_mode=off`` and an output is
    a copy pass, which is a real thing to want -- so it is a warning that
    names what will happen, not an error that refuses.
    """
    if cfg.header_mode is not HeaderMode.OFF:
        return []
    if cfg.pixel_mode is not PixelMode.OFF:
        return []
    if cfg.bounding_box_rules:
        return []
    return [Finding(
        "run-changes-nothing", WARN,
        "header_mode=off and pixel_mode=off with no bounding_box_rules: "
        "every file will be read, hashed and audited, and none will be "
        "de-identified in any way",
        remedy="Set header_mode or pixel_mode to 'redact', or to 'review' to "
               "report without changing anything.",
    )]


def _audit_goes_somewhere_writable(cfg: RunConfig):
    """Row 20 (#27). ``audit`` is a local directory, not an S3 prefix.

    ``AuditLogger`` writes with ``pathlib`` and ``open``. Handed
    ``s3://bucket/audit/`` it creates a **local directory literally named
    ``s3:``** and writes there -- no error, and the operator looks in the
    bucket. The input and output may be S3 URIs, so reaching for one here is
    the obvious mistake to make.
    """
    if cfg.audit and str(cfg.audit).startswith("s3://"):
        return [Finding(
            "audit-cannot-be-an-s3-uri", ERROR,
            f"audit={cfg.audit!r} is an S3 URI, and the audit log is written "
            f"to the local filesystem -- this would create a directory named "
            f"'s3:' beside the working directory",
            remedy="Give audit a local directory and upload it afterwards.",
        )]
    return []


def _audit_is_not_inside_the_output(cfg: RunConfig):
    """Row 21 (#27). The audit carries PHI; the output is the deliverable.

    ``audit.jsonl`` holds ``detected_pii`` -- the burned-in text the run
    exists to remove -- and, under ``header_mode=review``, the original tag
    values. The output directory is what gets packed and sent. A mutation in
    Phase 5h put the audit inside an output ZIP exactly this way, and the
    filesystem assertion covering it did not notice because the archive's
    staging directory is deleted after packing.

    A warning rather than an error: writing both to the same place is
    legitimate when nothing is delivered from it, and only the operator knows.
    """
    if not cfg.audit or not cfg.output or cfg.is_s3_output:
        return []
    try:
        audit = os.path.abspath(str(cfg.audit))
        output = os.path.abspath(str(cfg.output))
    except (OSError, ValueError):                           # pragma: no cover
        return []
    if os.path.normcase(audit) != os.path.normcase(output) and not \
            os.path.normcase(audit).startswith(
                os.path.normcase(output) + os.sep):
        return []
    return [Finding(
        "audit-inside-output", WARN,
        f"audit={cfg.audit!r} is inside output={cfg.output!r}, and "
        f"audit.jsonl carries detected_pii -- every string OCR read off the "
        f"images, plus the original tag values under header_mode=review",
        remedy="Point audit somewhere outside the output tree; anything in "
               "the output directory travels with the de-identified files.",
    )]


def _io_workers_is_a_usable_thread_count(cfg: RunConfig):
    """Row 22. The probe's thread count, and the client's pool with it.

    **Below one is an error**: ``probe_s3_keys`` hands it to
    ``ThreadPoolExecutor``, which raises ``ValueError`` on 0 -- mid-discovery,
    after the listing has paged through the whole prefix. A non-integer is
    the same error by another route, and ⚠️ ``True`` is an ``int`` to Python:
    a notebook writing ``io_workers=True`` would get one thread and no
    complaint, so a bool is refused explicitly.

    **Above** :data:`IO_WORKERS_WARN_ABOVE` **is a warning**: S3 answers a
    prefix pushed past ~5,500 GETs a second with ``503 SlowDown``, and the
    probe reads *any* failed request as "not DICOM" -- by design, so one
    Glacier object cannot abort a listing. Throttling therefore does not
    fail the run; it quietly moves real DICOMs into ``skipped``. A warning
    rather than an error, because a bucket spread over many prefixes, or one
    behind a slow link, can genuinely use more.
    """
    n = cfg.io_workers
    if isinstance(n, bool) or not isinstance(n, int) or n < 1:
        return [Finding(
            "invalid-io-workers", ERROR,
            f"io_workers={n!r} is not a thread count of 1 or more, and the "
            f"magic-byte probe raises ValueError on it mid-discovery",
            remedy="Set io_workers to a whole number of 1 or more; the "
                   "default is 32.",
        )]
    if n > IO_WORKERS_WARN_ABOVE:
        return [Finding(
            "io-workers-may-be-throttled", WARN,
            f"io_workers={n} concurrent requests can exceed S3's per-prefix "
            f"rate, and a throttled probe request reads as 'not DICOM' -- "
            f"real files would be counted as skipped, not reported as errors",
            remedy=f"Keep io_workers at {IO_WORKERS_WARN_ABOVE} or below "
                   f"unless the keys are spread across many prefixes.",
        )]
    return []


def _torch_threads_is_a_usable_thread_count(cfg: RunConfig):
    """Row 23. GLiNER's thread count (2026-11-20).

    An error, because the detector raises ``ValueError`` on a bad count when
    it is built -- after preflight, during the model load. ⚠️ ``True`` is an
    ``int`` to Python and would mean one thread, so a bool is refused
    explicitly; so is ``None``, which the CLI cannot express (every notebook
    run must be one command).
    """
    n = cfg.torch_threads
    if isinstance(n, bool) or not isinstance(n, int) or n < 1:
        return [Finding(
            "invalid-torch-threads", ERROR,
            f"torch_threads={n!r} is not a thread count of 1 or more, and the "
            f"PII detector refuses it when the models load",
            remedy="Set torch_threads to a whole number of 1 or more; the "
                   "default is 6.",
        )]
    return []


def _gliner_labels_are_a_usable_list(cfg: RunConfig):
    """Row 24. GLiNER's labels for the DICOM path (2026-12-01).

    An error, because the detector raises ``ValueError`` on the same values
    when it is built -- after preflight, during the model load. The rule is
    :func:`~deid_lab.redaction.ocr_pii.check_gliner_labels`, shared with the
    detector: one or more non-blank strings, none repeated. An empty list
    would ask GLiNER for nothing, and the run would look like it had looked.
    """
    try:
        check_gliner_labels(cfg.gliner_labels)
    except ValueError as exc:
        return [Finding(
            "invalid-gliner-labels", ERROR,
            f"gliner_labels is not a usable label list ({exc}), and the PII "
            f"detector refuses it when the models load",
            remedy="Set gliner_labels to one or more distinct, non-blank "
                   "labels, e.g. --gliner-labels \"name,date,date of "
                   "birth\"; the default is the 27 built-in labels.",
        )]
    return []


def _gliner_threshold_is_a_usable_score(cfg: RunConfig):
    """Row 25. GLiNER's score threshold for the DICOM path (2026-12-01).

    An error, for the reason row 24 is. ⚠️ ``True`` is ``1`` to Python and
    would pass a range test, so a bool is refused explicitly (in
    :func:`~deid_lab.redaction.ocr_pii.check_gliner_threshold`).
    """
    try:
        check_gliner_threshold(cfg.gliner_threshold)
    except ValueError as exc:
        return [Finding(
            "invalid-gliner-threshold", ERROR,
            f"gliner_threshold={cfg.gliner_threshold!r} is not a usable "
            f"score threshold ({exc}), and the PII detector refuses it when "
            f"the models load",
            remedy="Set gliner_threshold to a number above 0 and at most 1; "
                   "the default is 0.5.",
        )]
    return []
def _uid_lookup_tables_are_usable(cfg: RunConfig):
    """Row 26. The UID tables, one per tag (2026-12-01).

    Every finding is an error, because the processor refuses the same things
    with ``ValueError`` when the tables load -- after preflight, and before
    any file. Refused: a tag that is not a DICOM UID attribute (VR UI); a
    *type* UID -- ``SOPClassUID``, ``TransferSyntaxUID`` and the like, which
    say what kind of file it is rather than whose; ``MediaStorageSOPInstanceUID``
    named directly, which follows ``SOPInstanceUID`` on its own; a missing,
    unreadable or empty table; a masked value that is not a valid UID; an
    original listed twice with different masked values. The rules live in
    :mod:`deid_lab.uid_lookup` so the loader and this cannot disagree.

    Messages name the tag, the file and a row number -- never a UID.
    """
    if not cfg.uid_lookup:
        return []
    return [Finding(check, ERROR, message, remedy=remedy)
            for check, message, remedy in uid_lookup_problems(cfg.uid_lookup)]


def _header_gliner_add_tags_are_usable(cfg: RunConfig):
    """Row 27. Tags added to the GLiNER header scan's list (2026-12-02).

    An error, because the processor refuses the same values when it is built
    -- after preflight. ⚠️ **PatientID and PatientName are refused** in every
    spelling: the ID lookup writes the masked ID into exactly those two, and
    a scan rewriting them would change that write (operator). So are an
    unknown keyword, a private tag and a tag whose VR is not free text. The
    rule is :func:`~deid_lab.processors.header_gliner.check_header_tags`.
    """
    try:
        check_header_tags(cfg.header_gliner_add_tags, adding=True)
    except ValueError as exc:
        return [Finding(
            "invalid-header-gliner-add-tags", ERROR,
            f"header_gliner_add_tags cannot be used ({exc}), and the DICOM "
            f"processor refuses it when the pipeline is built",
            remedy="List free-text tags as keywords or (gggg,eeee), never "
                   "PatientID or PatientName, e.g. --header-gliner-add-tags "
                   "\"SoftwareVersions,(0018,1020)\".",
        )]
    return []


def _header_gliner_skip_tags_are_usable(cfg: RunConfig):
    """Row 28. Tags taken off the GLiNER header scan's list (2026-12-02).

    An error for the reason row 27 is: a keyword pydicom does not know, or a
    malformed number, would otherwise be refused mid-construction -- and a
    typo here means a tag the operator meant to skip is scanned after all.
    """
    try:
        check_header_tags(cfg.header_gliner_skip_tags, adding=False)
    except ValueError as exc:
        return [Finding(
            "invalid-header-gliner-skip-tags", ERROR,
            f"header_gliner_skip_tags cannot be used ({exc}), and the DICOM "
            f"processor refuses it when the pipeline is built",
            remedy="List tags as keywords or (gggg,eeee), e.g. "
                   "--header-gliner-skip-tags \"StudyDescription\".",
        )]
    return []


def _header_gliner_settings_take_effect(cfg: RunConfig):
    """Row 29. GLiNER header-scan settings that would do nothing (2026-12-02).

    Warnings, in row 17's spirit: tags given while the scan is off, and the
    scan asked for with ``header_mode=off``, which does no header work at all.
    Neither is wrong to run; each is likely not what was meant.
    """
    found = []
    if not cfg.header_gliner and (cfg.header_gliner_add_tags or cfg.header_gliner_skip_tags):
        found.append(Finding(
            "header-gliner-tags-ignored", WARN,
            "header_gliner_add_tags / header_gliner_skip_tags are set but "
            "header_gliner is off, so no header text is scanned",
            remedy="Set header_gliner (--header-gliner), or clear the tag lists.",
        ))
    if cfg.header_gliner and cfg.header_mode is HeaderMode.OFF:
        found.append(Finding(
            "header-gliner-without-header-work", WARN,
            "header_gliner is on but header_mode=off does no header work, so "
            "the scan does not run",
            remedy="Set header_mode to 'redact' to mask what it finds, or "
                   "'review' to record it without changing anything.",
        ))
    return found


def _generated_uids_are_repeatable(cfg: RunConfig):
    """Row 30. Where a generated ``SOPInstanceUID`` comes from (2026-12-07).

    Only with a ``SOPInstanceUID`` table under ``header_mode=redact``, the
    one case that generates a UID. ``DEID_UID_SECRET`` unset: a note that a
    file with no row gets a random UID, different every run. Set but shorter
    than :data:`~deid_lab.uid_lookup.UID_SECRET_MIN_LENGTH`: a warning, since
    the derived UID is only as hard to work back from as the key is to guess.

    ⚠️ Reports the key's length bound, never the key.
    """
    if ("SOPInstanceUID" not in cfg.uid_lookup
            or cfg.header_mode is not HeaderMode.REDACT):
        return []
    secret = read_uid_secret()
    if secret is None:
        return [Finding(
            "generated-uids-are-random", INFO,
            f"{UID_SECRET_ENV} is not set, so a file whose SOPInstanceUID has "
            f"no row in its uid_lookup table gets a random new UID: a "
            f"different one in every run, and in every file sharing that "
            f"original",
            remedy=f"Set the {UID_SECRET_ENV} environment variable to a long "
                   f"random key, kept outside the config, to derive the same "
                   f"new UID from the same original every time.",
        )]
    if len(secret) < UID_SECRET_MIN_LENGTH:
        return [Finding(
            "uid-secret-is-short", WARN,
            f"{UID_SECRET_ENV} is shorter than {UID_SECRET_MIN_LENGTH} "
            f"characters. A generated SOPInstanceUID is derived from it, and "
            f"anyone who can guess the key can check a guessed original UID "
            f"against the new one",
            remedy=f"Use a random key of {UID_SECRET_MIN_LENGTH} or more "
                   f"characters, e.g. from python -c \"import secrets; "
                   f"print(secrets.token_urlsafe(32))\". Changing it changes "
                   f"every generated UID.",
        )]
    return []


def _redacting_all_text_obscures_the_image(cfg: RunConfig):
    """Row 19 (7d-ii). ``redact`` + ``all_text`` blanks every text region.

    A wanted mode -- it is the right answer for a batch where OCR is trusted
    more than the classifier -- and a destructive one, because measurements,
    scale bars and orientation labels are text too. Nothing before 7d-ii could
    express it, so nobody can have arrived here by habit; but the difference
    between this and PII-scoped redaction is invisible in the report, which is
    the shape of finding this project keeps hitting.
    """
    if cfg.pixel_mode is not PixelMode.REDACT:
        return []
    if cfg.pixel_scope is not PixelScope.ALL_TEXT:
        return []
    return [Finding(
        "redacting-all-text", WARN,
        "pixel_mode=redact with pixel_scope=all_text obscures EVERY text "
        "region OCR finds, not only the PII -- including measurements, scale "
        "bars and orientation labels",
        remedy="Use pixel_scope=pii to obscure only classified regions, or "
               "pixel_mode=mark to see what all_text would cover before "
               "committing to it.",
    )]


def _header_review_records_phi(cfg: RunConfig):
    """Row 18 (7d). A review run's audit carries original header values.

    Not a misconfiguration -- it is what ``review`` is for -- but the audit
    stops being safe to move around, and that is worth saying once at
    preflight rather than being discovered from a file.
    """
    if cfg.header_mode is not HeaderMode.REVIEW:
        return []
    return [Finding(
        "header-review-audit-carries-phi", INFO,
        "header_mode=review records the original value of every tag the "
        "recipe names into the audit, which is PHI by construction",
        remedy="Keep the audit directory inside the secure environment, and "
               "out of any repository.",
    )]


def _patient_identifiers_are_handled(cfg: RunConfig):
    """Row 5. Neither the recipe nor a table touches PatientID or PatientName.

    The production recipe omits both **deliberately** so the lookup table can
    rewrite them -- that is what keeps a re-processing run's blinded IDs
    stable. Without a table the same recipe passes them straight through.
    """
    if cfg.lookup_table or not os.path.exists(cfg.recipe_path):
        return []
    try:
        from deid_lab.recipe.parser import RecipeParser

        recipe = RecipeParser().parse(cfg.recipe_path)
    except Exception:                                    # pragma: no cover
        return []
    named = {a.tag_name for a in recipe.header_actions}
    if named & {"PatientID", "PatientName"}:
        return []
    return [Finding(
        "patient-identifiers-untouched", ERROR,
        f"{os.path.basename(cfg.recipe_path)} has no action on PatientID or "
        f"PatientName and no lookup_table is set, so both pass through "
        f"unchanged",
        remedy="Supply a lookup table, or add the tags to the recipe.",
    )]


def _exclude_dir_does_not_exclude_everything(cfg: RunConfig):
    """Row 6. ``exclude_dir`` is a substring test against the whole key.

    A value that also appears in the prefix rejects every object, and the run
    reports "0 candidate DICOM objects" -- which reads as an empty bucket.
    """
    if not cfg.exclude_dir or not cfg.input_path:
        return []
    # The same matcher discovery uses, local and S3 alike (#32, #33). A raw
    # `in` would miss "data/batch" against a Windows "C:\data\batch", pass
    # preflight, and then report an empty batch.
    if path_is_excluded(cfg.input_path, cfg.exclude_dir):
        return [Finding(
            "self-excluding-prefix", ERROR,
            f"exclude_dir {cfg.exclude_dir!r} appears in the input path "
            f"{cfg.input_path!r} and is matched against the whole key, so "
            f"every file is excluded and the run finds nothing",
            remedy="Narrow it to a segment below the prefix, or clear it.",
        )]
    return []


def _smart_sampling_config_keys_are_known(cfg: RunConfig):
    """Row 7. The dict is splatted, so an unknown key is a mid-run TypeError.

    Mid-run is the problem: it surfaces after both models have loaded and
    after earlier files have already been written.
    """
    if not cfg.smart_sampling_config:
        return []
    unknown = sorted(set(cfg.smart_sampling_config) - SMART_SAMPLING_KEYS)
    if not unknown:
        return []
    return [Finding(
        "unknown-sampling-key", ERROR,
        f"smart_sampling_config has key(s) {unknown} that "
        f"_detect_layout_transitions does not accept, which raises "
        f"TypeError mid-run",
        remedy=f"Use only: {', '.join(sorted(SMART_SAMPLING_KEYS))}.",
    )]


def _in_place_overwrite_was_asked_for(cfg: RunConfig):
    """Row 8. Irreversible without bucket versioning, so acknowledge it."""
    if _same_location(cfg) and not cfg.allow_overwrite:
        return [Finding(
            "unacknowledged-overwrite", ERROR,
            f"output {cfg.output!r} is the input location, so every "
            f"original is replaced by its redacted version -- irreversible "
            f"without bucket versioning",
            remedy="Set allow_overwrite=True if that is intended, or send "
                   "output elsewhere.",
        )]
    return []


def _enhanced_small_text_has_a_config(cfg: RunConfig):
    """Row 9. Either argument alone leaves the standard path in place."""
    findings = []
    if cfg.enhanced_small_text and not cfg.ocr_enhanced_config:
        findings.append(Finding(
            "enhanced-without-config", WARN,
            "enhanced_small_text=True without ocr_enhanced_config, so the "
            "standard OCR path runs",
            remedy="Pass redaction.ocr_pii.TESTED_SMALL_TEXT_CONFIG for a "
                   "calibrated set.",
        ))
    if cfg.ocr_enhanced_config and not cfg.enhanced_small_text:
        findings.append(Finding(
            "config-without-enhanced", WARN,
            "ocr_enhanced_config is set but enhanced_small_text=False, so "
            "the config is ignored",
            remedy="Set enhanced_small_text=True as well; both are required.",
        ))
    return findings


def _compression_has_an_encoder(cfg: RunConfig):
    """Rows 10 and 14. Two different failures, both ending in silent fallback.

    Row 14 is the one that matters: pydicom 3.0.2 has **no**
    ``JPEGBaseline8Bit`` encoder at all, so ``compression="jpeg"`` can never
    work in any install. Row 10 is the weaker case -- an encoder exists but
    its plugin is not installed here -- which is per-environment and fixable.
    Both end with ``compress()`` raising, the exception being caught, and
    uncompressed output written with only a warning.
    """
    if not cfg.compression or cfg.compression == "none":
        return []
    try:
        from pydicom.pixels.encoders.base import get_encoder
        from pydicom.uid import (
            JPEG2000Lossless, JPEGBaseline8Bit, RLELossless,
        )
    except ImportError:                                  # pragma: no cover
        return []

    uids = {"jpeg": JPEGBaseline8Bit, "jpeg2000": JPEG2000Lossless,
            "rle": RLELossless}
    uid = uids.get(cfg.compression)
    if uid is None:
        return [Finding(
            "unknown-compression", ERROR,
            f"compression={cfg.compression!r} is not a recognised method",
            remedy=f"Use one of {', '.join(sorted(uids))} or 'none'.",
        )]
    try:
        encoder = get_encoder(uid)
    except NotImplementedError:
        return [Finding(
            "impossible-compression", ERROR,
            f"compression={cfg.compression!r} cannot work: pydicom has no "
            f"encoder for {uid.name}, so output silently falls back to "
            f"uncompressed",
            remedy="Use 'rle' or 'jpeg2000' instead, or 'none'.",
        )]
    if not encoder.is_available:
        return [Finding(
            "unavailable-encoder", WARN,
            f"compression={cfg.compression!r} has no encoder plugin "
            f"installed, so output will fall back to uncompressed",
            remedy=f"Install one of: "
                   f"{', '.join(encoder.missing_dependencies)}.",
        )]
    return []


def _skip_unmatched_has_a_table(cfg: RunConfig):
    """Row 11. Not "no effect" -- it skips **every** file.

    "Not in the lookup table" is true of everything when there is no table, so
    the run completes having de-identified nothing. Deliberate at the
    processor (a cohort-restricted run must not quietly process everything
    when its table fails to load) and therefore worth catching here, where it
    costs nothing.
    """
    if cfg.skip_unmatched and not cfg.lookup_table:
        return [Finding(
            "skip-unmatched-without-table", ERROR,
            "skip_unmatched=True with no lookup_table skips every file: "
            "nothing can match, so the run completes having processed "
            "nothing",
            remedy="Supply a lookup_table, or set skip_unmatched=False to "
                   "process without one.",
        )]
    return []


def _min_segment_length_is_not_dropping_transitions(cfg: RunConfig):
    """Row 12. A dropped transition means a layout that never gets OCR'd."""
    config = cfg.smart_sampling_config or {}
    value = config.get("min_segment_length", 1)
    if (cfg.frame_sampling is FrameSampling.SMART
            and isinstance(value, int) and value > 1):
        return [Finding(
            "min-segment-length-drops-transitions", WARN,
            f"min_segment_length={value} discards genuine layout changes "
            f"closer than {value} frames, and their frames inherit the "
            f"previous layout's boxes",
            remedy="Leave it at 1 and use threshold and min_changed_fraction "
                   "to suppress noise instead.",
        )]
    return []


def _builtin_patterns_note(cfg: RunConfig):
    """Row 13. Legitimate, and worth saying once.

    Never an error: the built-ins are right for most modalities. On
    measurement-dense ultrasound the ZIP and MRN regexes classify numbers
    like ``12.5 cm`` and four-digit measurements as identifiers.
    """
    if cfg.enable_ocr and cfg.use_builtin_patterns:
        return [Finding(
            "builtin-patterns-enabled", INFO,
            "Built-in PII patterns are on. ZIP matches any 5 digits and MRN "
            "any 6-10, which flags ultrasound measurements as PII. "
            "use_builtin_patterns=False is the supported setting for "
            "measurement-dense imagery.",
        )]
    return []


def _in_place_blinding_is_repeatable(cfg: RunConfig):
    """Not from the plan's table -- found by running the workflow twice.

    An in-place blinding pass is **not idempotent** unless the table maps its
    own blinded values to themselves. First pass: header ``0575``, folder
    ``0575``, both match, file written back with header ``BLIND_0001``. Second
    pass over the same tree: the header is now ``BLIND_0001``, which is not a
    key, while the folder still says ``0575``, which is -- so rule 5 fires, an
    unmatched header over a matched path, and **every file is skipped**.

    Adding ``BLIND_0001,BLIND_0001`` rows makes the second pass rule 3
    instead, which proceeds. ``warn`` rather than ``error`` because the first
    run is entirely correct and the failure is loud when it comes: every file
    reports an ID conflict and the summary says nothing succeeded. It is here
    because "re-run the blinding pass" is a documented workflow and nothing
    said this about it.
    """
    if not cfg.lookup_table or not _same_location(cfg):
        return []
    if cfg.replace_path_ids:
        return []  # row 2 already refuses this combination
    try:
        from deid_lab.ids import load_lookup_table

        table, _fieldnames = load_lookup_table(cfg.lookup_table)
    except Exception:
        return []  # row 1 already reported whatever went wrong
    if not table:
        return []
    unmapped = sorted({v for v in table.values() if v not in table})
    if not unmapped:
        return []
    shown = ", ".join(unmapped[:3]) + ("..." if len(unmapped) > 3 else "")
    return [Finding(
        "in-place-blinding-not-repeatable", WARN,
        f"output is the input location and {len(unmapped)} blinded value(s) "
        f"are not themselves keys ({shown}), so a second pass over this tree "
        f"sees a blinded header against an original folder name, reads it as "
        f"an ID conflict, and skips every file",
        remedy="Add identity rows mapping each blinded value to itself, or "
               "run once only.",
    )]


def _compression_breaks_reproducibility_note(cfg: RunConfig):
    """Row 15. ``compress()`` assigns a fresh SOPInstanceUID per call.

    So the same input compressed twice gives different bytes and a different
    ``audit.output_hash``. Only matters to a verify-by-rerun workflow, hence
    a note.

    Not for a ``SOPInstanceUID`` masked from its ``uid_lookup`` table: the
    processor keeps that through compression, so those files compress the
    same way every time. One with no row gets a generated UID, also kept,
    which differs per run unless ``DEID_UID_SECRET`` is set (row 30) -- then
    only a file with no top-level ``SOPInstanceUID`` at all is affected,
    because ``compress()`` gives it one.
    """
    if cfg.compression and cfg.compression != "none":
        if "SOPInstanceUID" in cfg.uid_lookup:
            if read_uid_secret() is not None:
                detail = (
                    "only for a file with no top-level SOPInstanceUID, which "
                    "compression gives one. With a SOPInstanceUID table and "
                    f"{UID_SECRET_ENV} set, every other file is reproducible.")
            else:
                detail = (
                    "for every file whose SOPInstanceUID has no row in its "
                    "uid_lookup table (it gets a random generated UID; set "
                    f"{UID_SECRET_ENV} to derive it repeatably). A file whose "
                    "SOPInstanceUID has a row keeps the masked UID through "
                    "compression and is reproducible.")
        else:
            detail = "for every file."
        return [Finding(
            "compression-is-not-reproducible", INFO,
            f"compression={cfg.compression!r} assigns a fresh "
            f"SOPInstanceUID per call, so output bytes and audit.output_hash "
            f"differ between runs of the same input -- {detail} Compare "
            f"decoded pixels, not hashes. Uncompressed output is "
            f"reproducible.",
        )]
    return []


def _same_location(cfg: RunConfig) -> bool:
    """Would output land on top of input?

    Compared after normalising a trailing slash and, for local paths, case and
    separators -- ``out/`` and ``out`` are the same directory, and on Windows
    so are ``C:\\Out`` and ``c:/out``.
    """
    if not cfg.output or not cfg.input_path:
        return False
    if cfg.is_s3_input != cfg.is_s3_output:
        return False
    if cfg.is_s3_input:
        return cfg.output.rstrip("/") == cfg.input_path.rstrip("/")
    return (os.path.normcase(os.path.abspath(cfg.output))
            == os.path.normcase(os.path.abspath(cfg.input_path)))


_CHECKS = (
    _lookup_table_is_loadable,                      # 1
    _path_rewriting_does_not_overwrite_in_place,    # 2
    # 3 -- every REMOVE pattern compiles -- is the conformance check's
    _pii_detection_can_detect_something,            # 4
    _patient_identifiers_are_handled,               # 5
    _exclude_dir_does_not_exclude_everything,       # 6
    _smart_sampling_config_keys_are_known,          # 7
    _in_place_overwrite_was_asked_for,              # 8
    _enhanced_small_text_has_a_config,              # 9
    _compression_has_an_encoder,                    # 10 and 14
    _skip_unmatched_has_a_table,                    # 11
    _min_segment_length_is_not_dropping_transitions,  # 12
    _builtin_patterns_note,                         # 13
    _compression_breaks_reproducibility_note,       # 15
    _in_place_blinding_is_repeatable,               # 16 -- not in the table
    _the_run_does_something,                        # 17 -- 7d, newly possible
    _header_review_records_phi,                     # 18 -- 7d
    _redacting_all_text_obscures_the_image,         # 19 -- 7d-ii
    _audit_goes_somewhere_writable,                 # 20 -- defect #27
    _audit_is_not_inside_the_output,                # 21 -- defect #27
    _io_workers_is_a_usable_thread_count,           # 22 -- io_workers
    _torch_threads_is_a_usable_thread_count,        # 23 -- torch_threads
    _gliner_labels_are_a_usable_list,               # 24 -- gliner_labels
    _gliner_threshold_is_a_usable_score,            # 25 -- gliner_threshold
    _uid_lookup_tables_are_usable,                  # 26 -- uid_lookup
    _header_gliner_add_tags_are_usable,             # 27 -- header_gliner_add_tags
    _header_gliner_skip_tags_are_usable,            # 28 -- header_gliner_skip_tags
    _header_gliner_settings_take_effect,            # 29 -- header_gliner
    _generated_uids_are_repeatable,                 # 30 -- DEID_UID_SECRET
)
