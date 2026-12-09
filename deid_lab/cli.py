"""Command-line interface for DEID Lab.

Provides ``scan`` and ``redact`` subcommands that mirror the
functionality of the unified Jupyter notebook, plus a ``report``
command and a deprecated ``run`` alias for backward compatibility.

``pdf-review`` (PDF pipeline 6-3) is the PDF review's command line, the
counterpart of ``examples/review_pdfs.ipynb``: a dry run by default, the
review with ``--run``. It replaced ``tools/pdf_review.py``.
"""
from __future__ import annotations

import json
import logging
import os
import sys
import time
from datetime import datetime

import click

from deid_lab import __version__
from deid_lab.logging_config import configure_logging
from deid_lab.observer import TqdmObserver
# ⚠️ Not deid_lab.pdf.command: it loads pypdfium2 and pypdf, about a second
# on every command, DICOM's included (7-1a). pdf_review imports it when it
# runs. PdfReviewConfig stays -- the options read their defaults from it --
# and must stay light: tests/test_pdf_review_command.py checks both.
from deid_lab.pdf.config import PdfReviewConfig
from deid_lab.pdf.progress import TqdmPdfObserver
from deid_lab.runner import DeidRunner, RunConfig
from deid_lab.audit.logger import ReportGenerator, summary_detail_lines
from deid_lab.code_version import describe as describe_code_version
from deid_lab.utils.run_stamp import new_run_id
from deid_lab.types import FillColor, HeaderMode, PixelMode, PixelScope
from deid_lab.uid_lookup import normalise_uid_tag

logger = logging.getLogger(__name__)

# ────────────────────────────────────────────────────────────
# Helpers — moved into the library in Phase 4f, unaliased in 7k
# ────────────────────────────────────────────────────────────
# Eleven helpers were defined here until Phase 4f moved them into
# deid_lab.runner, because the runner cannot import from a command-line
# surface. They stayed bound to their old private names -- _list_s3_objects
# and friends -- so Phase 0b's 58 contract tests ran completely unchanged
# against the relocated code, which is the evidence that the move preserved
# behaviour.
#
# 7k removed them. That evidence is in the history; what the aliases did
# afterwards was let 52 test call sites keep addressing library functions
# through the CLI. Those call sites now name discovery/processing/export
# directly. See tests/test_runner.py::TestTheCliIsOnlyASurface, which pins
# both halves: the aliases are gone and the functions are not.
#
# 9c removed the last one, ``ARCHIVE_EXTENSIONS``. 7k had kept it because
# removing a public name was a frozen-API break; the freeze was lifted for
# Phase 9. Nothing read it. ``discovery.ARCHIVE_EXTENSIONS`` is the
# definition and the only spelling now.


# ────────────────────────────────────────────────────────────
# Helpers — structured logging
# ────────────────────────────────────────────────────────────
def _setup_structured_logging(log_dir: str, mode: str, run_id: str,
                              verbosity: int = 0):
    """Create per-run log files and configure the deid_lab logger.

    Delegates to :func:`deid_lab.logging_config.configure_logging`, which owns
    handler setup and third-party quieting alike -- this used to build a
    handler by hand and call a separate ``_silence_library_loggers`` that knew
    the names of four dependencies.

    *run_id* comes from the caller rather than being minted here, so this
    run's log sits beside its audit and its CSV under one name. It used to
    compute its own ``datetime.now()``, which meant the log and the audit
    carried different identities for the same run -- and the audit's was a
    ``uuid4`` with no time in it at all.
    """
    os.makedirs(log_dir, exist_ok=True)
    debug_path = os.path.join(log_dir, f"{mode}_{run_id}_debug.log")
    errors_path = os.path.join(log_dir, f"{mode}_{run_id}_errors.jsonl")

    deid_logger = configure_logging(verbosity=verbosity, log_file=debug_path)
    file_handler = next(
        (h for h in deid_logger.handlers if isinstance(h, logging.FileHandler)), None
    )

    return debug_path, errors_path, file_handler


# ────────────────────────────────────────────────────────────
# Helpers — CSV export
# ────────────────────────────────────────────────────────────


# ────────────────────────────────────────────────────────────
# Helpers — error tracking
# ────────────────────────────────────────────────────────────
class _ErrorTracker:
    """Lightweight structured error logger for CLI runs."""

    def __init__(self, errors_path: str):
        self.errors_path = errors_path
        self.count = 0

    def log(self, error_type: str, message: str, context: dict | None = None):
        import traceback as tb

        self.count += 1
        entry = {
            "timestamp": datetime.now().isoformat(),
            "error_type": error_type,
            "message": message,
            "traceback": tb.format_exc(),
        }
        if context:
            entry["context"] = context
        with open(self.errors_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(entry) + "\n")


# ────────────────────────────────────────────────────────────
# Shared Click option decorators
# ────────────────────────────────────────────────────────────
class JsonObject(click.ParamType):
    """A JSON object given inline on the command line.

    ``smart_sampling_config`` and ``ocr_enhanced_config`` are small dicts of a
    few keys. A file path -- the shape ``--custom-pii-patterns`` and
    ``--bounding-box-rules`` use, because those are large -- would make the
    command not self-contained, and this project's acceptance criterion is
    that a whole run is expressible as *one* terminal command.

    Only the JSON is validated here. Which *keys* are meaningful is
    ``validate()``'s sixteenth check, which compares them against the real
    function's signature, and it reports rather than raising -- a typo should
    surface with the other preflight findings, not as a usage error.
    """

    name = "json"

    def convert(self, value, param, ctx):
        if value is None or isinstance(value, dict):
            return value
        try:
            parsed = json.loads(value)
        except ValueError as exc:
            self.fail(f"not valid JSON: {exc}", param, ctx)
        if not isinstance(parsed, dict):
            self.fail(
                f"expected a JSON object, got {type(parsed).__name__}. "
                f'For example: \'{{"key": 1}}\'', param, ctx)
        return parsed


JSON_OBJECT = JsonObject()


class CommaSeparated(click.ParamType):
    """A comma-separated list given inline, as a tuple of stripped items.

    ``--gliner-labels "name, date ,date of birth"`` is
    ``("name", "date", "date of birth")``. Labels contain spaces, so commas
    separate them and only the spaces around each one are dropped. An empty
    item -- a stray comma -- is kept, so preflight names it rather than the
    parser quietly losing it. A tuple or list (the default, or a caller
    invoking the command from Python) passes through as a tuple.
    """

    name = "list"

    def convert(self, value, param, ctx):
        if value is None:
            return value
        if isinstance(value, (tuple, list)):
            return tuple(value)
        return tuple(item.strip() for item in value.split(","))


COMMA_SEPARATED = CommaSeparated()
class UidLookupPair(click.ParamType):
    """``TAG=FILE`` for ``--uid-lookup``: a UID tag and its lookup table.

    TAG is a keyword (``StudyInstanceUID``) or hex (``0020000D``,
    ``(0020,000D)``), normalised to the keyword here. Only the shape is a
    usage error, plus a missing file -- as ``click.Path(exists=True)`` makes
    it for ``--lookup-table``. Whether the tag may carry a table, and whether
    the table's rows are valid, is preflight's check 26, with the other
    findings.
    """

    name = "TAG=FILE"

    def convert(self, value, param, ctx):
        if isinstance(value, tuple):
            return value
        tag, sep, path = str(value).partition("=")
        tag, path = tag.strip(), path.strip()
        if not sep or not tag or not path:
            self.fail(
                "expected TAG=FILE, e.g. StudyInstanceUID=study_uids.csv",
                param, ctx)
        if not os.path.exists(path):
            self.fail(f"File {path!r} does not exist.", param, ctx)
        return normalise_uid_tag(tag), path


def _uid_lookup_dict(ctx, param, pairs):
    """The repeated ``--uid-lookup`` pairs as RunConfig's ``{keyword: path}``."""
    out = {}
    for keyword, path in pairs or ():
        if keyword in out:
            raise click.BadParameter(
                f"{keyword} is given more than once; one table per tag",
                ctx=ctx, param=param)
        out[keyword] = path
    return out


class TagList(CommaSeparated):
    """A comma-separated list of DICOM tags: a comma inside parentheses is
    part of a tag, not a separator.

    ``--header-gliner-add-tags "SoftwareVersions,(0018,1020),00181030"`` is
    ``("SoftwareVersions", "(0018,1020)", "00181030")``. Each item is stripped;
    an empty one is kept for preflight to name, as :class:`CommaSeparated`
    does. Whether each is a tag is preflight's question (checks 27 and 28).
    """

    name = "tags"

    def convert(self, value, param, ctx):
        if value is None or isinstance(value, (tuple, list)):
            return super().convert(value, param, ctx)
        items, depth, current = [], 0, []
        for char in value:
            if char == "," and depth == 0:
                items.append("".join(current).strip())
                current = []
                continue
            depth += {"(": 1, ")": -1}.get(char, 0)
            current.append(char)
        items.append("".join(current).strip())
        return tuple(items)


TAG_LIST = TagList()


def _shared_options(fn):
    """Options common to both scan and redact commands."""
    decorators = [
        click.option("--recipe", required=True, type=click.Path(exists=True),
                      help="Path to de-identification recipe file"),
        click.option("--input", "input_path", required=True, type=str,
                      help="Local directory/file OR s3://bucket/prefix/"),
        click.option("--audit", type=click.Path(file_okay=False), default=None,
                      help="Audit log directory"),
        click.option("--enable-ocr/--no-ocr", default=True,
                      help="Enable OCR-based pixel de-identification (default: enabled)"),
        click.option("--use-gpu/--no-gpu", default=False,
                      help="Use GPU for OCR (default: CPU)"),
        click.option("--compression",
                      type=click.Choice(["none", "jpeg", "jpeg2000", "rle"], case_sensitive=False),
                      default="none", help="Output DICOM compression (default: none)"),
        click.option("--lookup-table", type=click.Path(exists=True), default=None,
                      help="Lookup table TSV for PatientID/PatientName replacement"),
        click.option("--custom-pii-patterns", type=click.Path(exists=True), default=None,
                      help="JSON file with custom regex PII patterns"),
        click.option("--detect-all-text/--pii-only", default=False,
                      help="Log ALL OCR text vs PII-only (default: PII-only)"),
        click.option("--pii-output", type=click.Path(), default=None,
                      help="CSV file for detected text/PII export"),
        click.option("--start-index", type=int, default=0,
                      help="First file index to process (default: 0)"),
        click.option("--max-files", type=int, default=None,
                      help="Max number of files to process (default: all)"),
        click.option("--file-indices", type=str, default=None,
                      help="Comma-separated file indices, e.g. '217,273,367' (overrides start-index/max-files)"),
        click.option("--path-filter", multiple=True,
                      help="Filter paths containing this term (repeatable)"),
        click.option("--require-all-filters/--require-any-filter", default=True,
                      help="ALL vs ANY path filter matching (default: all)"),
        click.option("--preserve-archive-format/--no-preserve-archive-format", default=True,
                      help="Preserve original archive format on output (default: yes)"),
        click.option("--log-dir", type=click.Path(), default=None,
                      help="Directory for structured run logs (debug, errors)"),
        click.option("--aws-access-key-id", type=str, default=None,
                      envvar="AWS_ACCESS_KEY_ID", help="AWS access key ID (or set env var)"),
        click.option("--aws-secret-access-key", type=str, default=None,
                      envvar="AWS_SECRET_ACCESS_KEY", help="AWS secret access key (or set env var)"),
        click.option("--aws-region", type=str, default="us-east-1",
                      help="AWS region (default: us-east-1)"),
        click.option("--exclude-dir", type=str, default=None,
                      help="Skip S3 keys / local paths containing this segment"),
        click.option("--bounding-box-rules", type=click.Path(exists=True), default=None,
                      help="JSON file with custom bounding box rules for pixel redaction"),
        click.option("--ocr-all-frames/--ocr-first-frame", default=False,
                      help="OCR every frame of multi-frame images in redact mode (default: first frame only)"),
        click.option("--match-patient-tags/--no-match-patient-tags", default=False,
                      help="Fuzzy-match each OCR box, whole and word by word, against PatientName/PatientID to detect PII (default: off)"),
        click.option("--fuzzy-lookup/--no-fuzzy-lookup", default=False,
                      help="Enable partial/substring matching for lookup table PatientID replacement (default: off)"),
        click.option("--skip-unmatched/--no-skip-unmatched", default=False,
                      help="Skip files whose PatientID is not found in the lookup table (default: off)"),
        click.option("--uid-lookup", type=UidLookupPair(), multiple=True,
                      callback=_uid_lookup_dict,
                      help="Mask a UID tag from its own lookup table, "
                           "TAG=FILE (repeatable, one table per tag); TAG is "
                           "a keyword or hex, e.g. StudyInstanceUID or "
                           "0020000D. The table is CSV/TSV: original UID, "
                           "masked UID. A UID with no row is blanked (a "
                           "SOPInstanceUID gets a newly generated UID "
                           "instead: random, or the same every run when the "
                           "DEID_UID_SECRET environment variable holds a key) "
                           "and the file still processed. "
                           "Top-level elements only; "
                           "runs before the recipe (default: no UIDs masked)"),
        click.option("--probe-magic/--no-probe-magic", default=True,
                      help="Range-request unrecognised S3 keys for DICM magic bytes "
                           "(default: on; one 132-byte request per unrecognised key)"),
        # Default read from RunConfig, not restated: two literals for one
        # default is how the CLI and the notebook came to disagree before 4d.
        click.option("--io-workers", type=int,
                      default=RunConfig.io_workers,
                      show_default=True,
                      help="Concurrent S3 requests for the magic-byte probe, "
                           "and the S3 client's connection pool size. "
                           "Network-bound: ~40 ms a request, so 480,844 keys "
                           "take ~40 min at 8 and ~10 at 32. Preflight warns "
                           "above 128, where S3 throttles"),
        click.option("--strict/--no-strict", "strict", default=False,
                      help="Refuse to run when preflight reports any error "
                           "(default: report them and continue)"),
        click.option("--allow-overwrite/--no-allow-overwrite", default=False,
                      help="Acknowledge that output replaces input in place "
                           "(required when --output equals --input)"),

        # ── The gap register, closed in 7b ──────────────────
        # RunConfig could express all 27 pipeline settings and _run_pipeline
        # forwarded them whole, but only 18 had options -- so these nine were
        # reachable from a notebook and not from a terminal, and the project's
        # acceptance criterion ("every notebook run expressible as one
        # deid-lab command") was false by that margin.
        #
        # Every default below is the field's own default, so declaring them
        # changes no behaviour. TestTheGapRegisterStaysClosed compares these
        # names against PIPELINE_FIELDS so a field added later cannot quietly
        # reopen the gap.
        click.option("--replace-header-ids/--no-replace-header-ids", default=True,
                      help="Rewrite PatientID in the header from the lookup "
                           "table (default: on)"),
        click.option("--replace-path-ids/--no-replace-path-ids", default=False,
                      help="Rewrite the patient ID in output paths from the "
                           "lookup table (default: off)"),
        click.option("--smart-frame-sampling/--no-smart-frame-sampling", default=False,
                      help="OCR only frames where the layout changes, rather "
                           "than the first (default: off)"),
        click.option("--frame-sampling",
                      type=click.Choice(["first_frame", "all_frames", "smart"],
                                        case_sensitive=False),
                      default=None,
                      help="Which frames of a multi-frame image to OCR: "
                           "first_frame (frame 0, covering the clip), "
                           "all_frames (every frame; thorough and slow), or "
                           "smart (one per detected layout). Supersedes "
                           "--ocr-all-frames and --smart-frame-sampling, "
                           "which were never independent. Default: "
                           "first_frame"),
        click.option("--smart-sampling-config", type=JSON_OBJECT, default=None,
                      help='JSON object tuning smart sampling, e.g. '
                           '\'{"pre_transition_frames": 1}\''),
        click.option("--enhanced-small-text/--no-enhanced-small-text", default=False,
                      help="Slower OCR pass that finds smaller text (default: off)"),
        click.option("--ocr-enhanced-config", type=JSON_OBJECT, default=None,
                      help="JSON object tuning the enhanced OCR pass "
                           "(ignored unless --enhanced-small-text)"),
        click.option("--use-gliner/--no-gliner", default=True,
                      help="Use the GLiNER model to classify OCR text "
                           "(default: on; the patterns run after it)"),
        click.option("--use-builtin-patterns/--no-builtin-patterns", default=True,
                      help="Seed the PII pattern dictionary with the small "
                           "built-in example set. There is ONE dictionary -- "
                           "these are defaults in it, not a separate class of "
                           "pattern. Turn off for ultrasound, where the "
                           "examples over-match measurements (default: on)"),
        # Default read from RunConfig, as --io-workers does.
        click.option("--torch-threads", type=int,
                      default=RunConfig.torch_threads,
                      show_default=True,
                      help="Threads GLiNER may use, set again before every "
                           "classification because OCR leaves torch at one "
                           "thread each time it runs. Changes speed only, "
                           "never which text is found"),
        # Defaults read from RunConfig too. DICOM only: pdf-review keeps
        # ocr_pii's constants and has no such options (operator, 2026-12-01).
        click.option("--gliner-labels", type=COMMA_SEPARATED,
                      default=RunConfig.gliner_labels,
                      metavar="LABELS",
                      show_default=(f"the {len(RunConfig.gliner_labels)} "
                                    f"built-in labels"),
                      help="What GLiNER is asked to find in OCR'd DICOM "
                           "text, comma-separated, e.g. \"name,date,date of "
                           "birth\". Spaces around each label are dropped. "
                           "Preflight refuses an empty list and a blank or "
                           "repeated label"),
        click.option("--gliner-threshold", type=float,
                      default=RunConfig.gliner_threshold,
                      show_default=True,
                      help="GLiNER's score threshold for DICOM text: above "
                           "0 and at most 1. Lower finds more, and more "
                           "that is not PII"),
        # The GLiNER header scan (2026-12-02). Defaults read from RunConfig.
        click.option("--header-gliner/--no-header-gliner",
                      default=RunConfig.header_gliner,
                      help="Scan the free text left in the DICOM header "
                           "after the recipe with GLiNER (the same labels and "
                           "threshold) and replace each entity with its "
                           "label in brackets, e.g. \"[name] seen on "
                           "[date]\". Under --header-mode review the "
                           "findings are recorded and nothing is changed. "
                           "294 listed tags; PatientID and PatientName are "
                           "never scanned (default: off)"),
        click.option("--header-gliner-add-tags", type=TAG_LIST,
                      default=RunConfig.header_gliner_add_tags,
                      metavar="TAGS",
                      help="Tags to scan beyond the list, comma-separated, "
                           "each a keyword, (gggg,eeee) or ggggeeee, e.g. "
                           "\"SoftwareVersions,(0018,1020)\". "
                           "PatientID and PatientName are refused: the ID "
                           "lookup writes the masked ID there"),
        click.option("--header-gliner-skip-tags", type=TAG_LIST,
                      default=RunConfig.header_gliner_skip_tags,
                      metavar="TAGS",
                      help="Listed tags not to scan, comma-separated, in the "
                           "same forms. A skip wins over an add"),
        # ── the two axes (7d) ───────────────────────────────
        # The subcommand is a preset: `scan` means --pixel-mode review and
        # `redact` means --pixel-mode redact, both with --header-mode redact.
        # These override it, which is the only way to ask for the two
        # combinations no subcommand expresses -- header review, and pixel
        # redaction with the headers left alone.
        click.option("--header-mode",
                      type=click.Choice(["off", "review", "redact"],
                                        case_sensitive=False),
                      default=None,
                      help="What to do to the header: redact (apply the "
                           "recipe), review (change nothing, record the "
                           "recipe's tag values -- these are PHI), or off. "
                           "Default: redact"),
        click.option("--pixel-mode",
                      type=click.Choice(["off", "review", "mark", "redact"],
                                        case_sensitive=False),
                      default=None,
                      help="What to do with the text found in the pixels: "
                           "redact (obscure it), mark (outline it, image "
                           "still legible), review (report it, pixels "
                           "untouched), or off. Default: from the "
                           "subcommand -- scan marks, redact obscures"),
        click.option("--pixel-scope",
                      type=click.Choice(["pii", "all_text"],
                                        case_sensitive=False),
                      default=None,
                      help="Which text --pixel-mode applies to: pii (only "
                           "what the detector classified) or all_text "
                           "(every region OCR found). Supersedes "
                           "--detect-all-text. Default: pii"),
        click.option("--fill-color", type=click.Choice(["black", "white"],
                                                       case_sensitive=False),
                      default="white",
                      help="Colour redaction boxes are filled with, resolved "
                           "into each image's own pixel space (default: white)"),
    ]
    for dec in reversed(decorators):
        fn = dec(fn)
    return fn


# ────────────────────────────────────────────────────────────
# Core pipeline runner (shared by scan & redact)
# ────────────────────────────────────────────────────────────
def _run_pipeline(mode: str, *, input_path, output, recipe, audit,
                  enable_ocr, use_gpu, compression, lookup_table,
                  custom_pii_patterns, detect_all_text, pii_output,
                  start_index, max_files, file_indices, path_filter,
                  require_all_filters, preserve_archive_format, log_dir,
                  aws_access_key_id, aws_secret_access_key, aws_region,
                  exclude_dir, bounding_box_rules, ocr_all_frames,
                  match_patient_tags, fuzzy_lookup, skip_unmatched,
                  replace_header_ids, replace_path_ids, smart_frame_sampling,
                  smart_sampling_config, enhanced_small_text,
                  ocr_enhanced_config, use_gliner, use_builtin_patterns,
                  fill_color, header_mode, pixel_mode, pixel_scope,
                  frame_sampling, io_workers, torch_threads,
                  gliner_labels, gliner_threshold, uid_lookup,
                  header_gliner, header_gliner_add_tags,
                  header_gliner_skip_tags,
                  probe_magic=True, strict=False, allow_overwrite=False):
    """Shared implementation for scan and redact commands."""
    # perf_counter: time.time() is 15.6 ms on Windows and adjustable, so
    # an NTP step mid-run could make this negative (defect #28).
    t0 = time.perf_counter()
    # One identity for everything this invocation writes: the debug log, the
    # errors file, the audit pair and the detections CSV. Minted here, at the
    # top, because it has to exist before the first of them is named -- and
    # handed to DeidRunner rather than letting it mint its own, which is what
    # makes the audit's name match the log's.
    run_id = new_run_id()
    click.echo(f"DEID Lab v{__version__} ({describe_code_version()})  —  mode: {mode}")
    click.echo(f"Recipe : {recipe}")
    click.echo(f"Input  : {input_path}")
    if output:
        click.echo(f"Output : {output}")
    click.echo(f"OCR    : {enable_ocr}   GPU: {use_gpu}   Compression: {compression}")
    click.echo()

    # ── Structured logging ──────────────────────────────────
    file_handler = None
    error_tracker = None
    if log_dir:
        debug_path, errors_path, file_handler = _setup_structured_logging(
            log_dir, mode, run_id)
        error_tracker = _ErrorTracker(errors_path)
        click.echo(f"Logs → {debug_path}")
    else:
        # No log directory: still take ownership of levels and third-party
        # noise, just without a file handler.
        configure_logging()

    # ── One config, validated once ──────────────────────────
    # Every setting the run has, in one object. Built here rather than passed
    # around as 30 parameters so preflight can see the whole configuration at
    # once -- several checks are about *combinations*, and no single parameter
    # is wrong in "skip_unmatched with no lookup table".
    cfg = RunConfig(
        recipe_path=recipe,
        input_path=input_path,
        mode=mode,
        output=output,
        audit=audit,
        log_dir=log_dir,
        pii_output_file=pii_output,
        exclude_dir=exclude_dir,
        probe_magic=probe_magic,
        io_workers=io_workers,
        path_filter=path_filter,
        require_all_filters=require_all_filters,
        start_index=start_index,
        max_files=max_files,
        file_indices=file_indices,
        allow_overwrite=allow_overwrite,
        enable_ocr=enable_ocr,
        use_gpu=use_gpu,
        compression=compression,
        lookup_table=lookup_table,
        custom_pii_patterns=custom_pii_patterns,
        detect_all_text=detect_all_text,
        preserve_archive_format=preserve_archive_format,
        aws_access_key_id=aws_access_key_id,
        aws_secret_access_key=aws_secret_access_key,
        aws_region=aws_region,
        bounding_box_rules=bounding_box_rules,
        ocr_all_frames=ocr_all_frames,
        match_patient_tags=match_patient_tags,
        fuzzy_lookup=fuzzy_lookup,
        skip_unmatched=skip_unmatched,
        uid_lookup=uid_lookup,
        strict_recipe=strict,
        # The nine the CLI could not reach until 7b.
        replace_header_ids=replace_header_ids,
        replace_path_ids=replace_path_ids,
        smart_frame_sampling=smart_frame_sampling,
        frame_sampling=frame_sampling,
        smart_sampling_config=smart_sampling_config,
        enhanced_small_text=enhanced_small_text,
        ocr_enhanced_config=ocr_enhanced_config,
        use_gliner=use_gliner,
        use_builtin_patterns=use_builtin_patterns,
        torch_threads=torch_threads,
        gliner_labels=gliner_labels,
        gliner_threshold=gliner_threshold,
        header_gliner=header_gliner,
        header_gliner_add_tags=header_gliner_add_tags,
        header_gliner_skip_tags=header_gliner_skip_tags,
        fill_color=FillColor(fill_color),
        # None means 'derive from the subcommand'; RunConfig does that.
        header_mode=HeaderMode(header_mode) if header_mode else None,
        pixel_mode=PixelMode(pixel_mode) if pixel_mode else None,
        pixel_scope=PixelScope(pixel_scope) if pixel_scope else None,
    )

    # ── Preflight ───────────────────────────────────────────
    # Before the pipeline, so before OCR and GLiNER load: finding out a run is
    # misconfigured should not cost two model loads first. Reports by default,
    # because several findings are legitimate in context -- built-in patterns
    # are right for most modalities and wrong for ultrasound, and only the
    # operator knows which.
    report = cfg.validate()
    report.log()
    if not report.ok:
        click.echo(report.summary())
        click.echo()
    if strict and report.errors:
        # ClickException rather than a raised error escaping: a config mistake
        # should print a message and exit non-zero, not a traceback that looks
        # like the tool crashed.
        raise click.ClickException(
            f"{len(report.errors)} preflight error(s); re-run with --no-strict "
            f"to proceed anyway"
        )

    # ── Run ─────────────────────────────────────────────────
    # Everything from here to the summary used to live in this function:
    # discovery, the two selection calls, and a processing loop with four
    # near-identical error handlers. It is now DeidRunner, so the notebook
    # gets the same three steps instead of reimplementing them.
    #
    # Errors are tracked by overriding the runner's hook rather than by
    # threading a tracker through every call.
    class _TrackingRunner(DeidRunner):
        def _on_error(self, kind, item, exc):
            if error_tracker:
                error_tracker.log(
                    "ARCHIVE_ERROR" if kind == "archive" else "DICOM_ERROR",
                    str(exc),
                    {"key" if cfg.is_s3_input else "file": item},
                )

    runner = _TrackingRunner(cfg, observer=TqdmObserver(label=mode.title()),
                             run_id=run_id)

    if cfg.is_s3_input:
        click.echo(f"Listing {input_path} …")
    else:
        click.echo(f"Scanning {input_path} …")
    try:
        discovered = runner.discover()
    except NotADirectoryError as exc:
        raise click.BadParameter(str(exc))

    if discovered.matched is not None:
        # #35: --path-filter is applied at listing, so only these were probed.
        click.echo(f"  --path-filter matched {discovered.matched} of "
                   f"{discovered.listed} listed")
    click.echo(f"  Found {len(discovered.dicom)} loose DICOM, "
               f"{len(discovered.archives)} archives")
    if discovered.skipped:
        # Reported, never silent: this is the difference between "the prefix
        # holds nothing" and "the prefix holds 4000 files I did not recognise".
        click.echo(f"  Skipped {discovered.skipped} non-DICOM files")

    plan = runner.select(discovered)
    click.echo(f"  Selected {len(plan.dicom)} loose + {len(plan.archives)} "
               f"archives = {plan.total} work units")
    if plan.is_empty:
        click.secho("Nothing to process.", fg="yellow")
        return

    result = runner.run(plan)
    all_audits = result.audits

    # ── CSV export ─────────────────────────────────────────
    csv_path = pii_output
    if csv_path is None and mode == "scan":
        csv_path = f"detected_text_{run_id}.csv"
    if csv_path:
        n_rows = result.write_csv(csv_path,
                                  detect_all_text=detect_all_text)
        click.echo(f"CSV export: {n_rows} rows → {csv_path}")

    # ── Summary ────────────────────────────────────────────
    elapsed = time.perf_counter() - t0
    ok, fail = result.succeeded, result.failed
    click.echo()
    click.echo("=" * 50)
    click.echo(f"  Mode      : {mode}")
    click.echo(f"  Processed : {ok} succeeded, {fail} failed, {len(all_audits)} total")
    click.echo(f"  Elapsed   : {elapsed:.1f}s")
    if runner.audit_log is not None:
        # Echoed because it was silent: --audit was accepted and discarded for
        # three phases (defect #27), and "it wrote nothing" and "it wrote
        # somewhere I did not look" are indistinguishable without this line.
        #
        # ⚠️ Asked of the runner, not built from `audit` -- the filename
        # carries the run id, so a guessed `audit.jsonl` would name a file
        # that is not there. The first version of this line did exactly that
        # and an AST guard caught it.
        click.echo(f"  Audit     : {runner.audit_log.audit_path}")
    if log_dir:
        click.echo(f"  Logs      : {log_dir}")
    if error_tracker and error_tracker.count:
        click.echo(f"  Errors    : {error_tracker.count} (see {error_tracker.errors_path})")
    click.echo("=" * 50)

    # Cleanup logging handler
    if file_handler:
        logging.getLogger("deid_lab").removeHandler(file_handler)
        file_handler.close()
    # Restore propagation
    logging.getLogger("deid_lab").propagate = True

    if fail > 0:
        click.secho("[WARN] Completed with errors", fg="yellow")
        sys.exit(1)
    else:
        click.secho("[SUCCESS] Completed successfully!", fg="green")


# ════════════════════════════════════════════════════════════
# CLI group
# ════════════════════════════════════════════════════════════
@click.group()
@click.version_option(version=__version__)
def cli():
    """DEID Lab: Medical imaging de-identification tool."""
    pass


# ────────────────────────────────────────────────────────────
# scan
# ────────────────────────────────────────────────────────────
@cli.command()
@_shared_options
@click.option("--output", default=None, type=str,
              help="Optional output dir for marked-up DICOM files (with PII boxes)")
def scan(output, **kwargs):
    """Scan for PII / text without redacting. Outputs a CSV."""
    _run_pipeline("scan", output=output, **kwargs)


# ────────────────────────────────────────────────────────────
# redact
# ────────────────────────────────────────────────────────────
@cli.command()
@_shared_options
@click.option("--output", required=True, type=str,
              help="Output directory or s3:// URI for redacted files")
def redact(output, **kwargs):
    """Redact PII from files. Requires --output."""
    _run_pipeline("redact", output=output, **kwargs)


# ────────────────────────────────────────────────────────────
# run (deprecated alias → redact behaviour)
# ────────────────────────────────────────────────────────────
@cli.command(hidden=True)
@_shared_options
@click.option("--output", required=True, type=str,
              help="Output directory for de-identified files")
@click.option("--mark-pii/--redact-pii", default=False, hidden=True)
def run(mark_pii, output, **kwargs):
    """[DEPRECATED] Use 'scan' or 'redact' instead."""
    click.secho(
        "Warning: 'deid-lab run' is deprecated. Use 'deid-lab scan' or 'deid-lab redact'.",
        fg="yellow", err=True,
    )
    mode = "scan" if mark_pii else "redact"
    _run_pipeline(mode, output=output, **kwargs)


# ────────────────────────────────────────────────────────────
# report
# ────────────────────────────────────────────────────────────
@cli.command()
@click.option("--audit-dir", required=True,
              type=click.Path(exists=True, file_okay=False),
              help="Audit directory")
@click.option("--output", required=True, type=click.Path(),
              help="Output path for report (CSV format)")
def report(audit_dir, output):
    """Generate audit report from logs."""
    try:
        click.echo(f"Generating report from {audit_dir}...")
        report_gen = ReportGenerator(audit_dir)
        report_gen.generate_csv_report(output)
        summary = report_gen.generate_summary()

        click.echo()
        click.echo("Report Summary")
        click.echo("-" * 50)
        click.echo(f"Total files: {summary['total_files']}")
        click.echo(f"Successful: {summary['successful_files']}")
        click.echo(f"Failed: {summary['failed_files']}")
        for line in summary_detail_lines(summary):
            click.echo(line)
        click.echo(f"Report saved to: {output}")

    except Exception as e:
        click.secho(f"Error: {e}", fg="red")
        logger.exception("Report generation error")
        sys.exit(1)


# ────────────────────────────────────────────────────────────
# pdf-review (PDF pipeline 6-3)
# ────────────────────────────────────────────────────────────
# One option per PdfReviewConfig field, spelled as the DICOM commands spell
# theirs (decided 2026-11-06): --input, --x/--no-x pairs, the AWS keys from
# the environment. ⚠️ Every default is read from PdfReviewConfig, never
# restated -- two literals for one default is how the DICOM command line and
# notebook came to disagree before 4d. tests/test_pdf_cli_gap_register.py
# holds every field to an option, every default to the field's, and reads
# the defaults below from the AST to see that they are the dataclass's.
#
# ⚠️ No click.Path(exists=True) anywhere here: its usage error prints the
# path it could not find, and a path is PHI on this side. A pattern file
# that does not load is preflight check 5's to report, by setting name.
def _pdf_review_options(fn):
    """The pdf-review command's options: the settings, then its own three."""
    defaults = PdfReviewConfig
    decorators = [
        # ── what to read, where the review goes ─────────────────
        click.option("--input", "input_path", type=str, default=defaults.input_path,
                     help="A local folder or an s3:// prefix of PDFs and archives"),
        click.option("--review-dir", "review_dir", type=str, required=True,
                     help="Where the ledgers, the audit and the page images go: a "
                          "local folder outside every git checkout and every synced "
                          "folder. Everything written there is PHI"),
        click.option("--exclude-dir", type=str, default=defaults.exclude_dir,
                     help="Skip paths containing this substring (matched against the "
                          "whole path) -- e.g. a review folder under the input"),
        click.option("--probe-magic/--no-probe-magic", default=defaults.probe_magic,
                     show_default=True,
                     help="On S3, read the first bytes of a key whose name does not "
                          "say what it is"),
        click.option("--io-workers", type=int, default=defaults.io_workers, show_default=True,
                     help="Concurrent S3 requests during discovery, and the client's "
                          "pool. Preflight warns above 128"),
        # ── selection, applied after discovery, in this order ───
        click.option("--path-filter", multiple=True, default=defaults.path_filter,
                     help="Keep paths containing this (repeatable)"),
        click.option("--require-all-filters/--require-any-filter",
                     default=defaults.require_all_filters, show_default=True,
                     help="A path must match every --path-filter, or any one"),
        click.option("--start-index", type=int, default=defaults.start_index,
                     show_default=True, help="First unit to review"),
        click.option("--max-files", type=int, default=defaults.max_files,
                     help="Review at most this many units (default: all)"),
        click.option("--file-indices", type=str, default=defaults.file_indices,
                     help="Comma-separated unit indices, e.g. '0,3,7' (no ranges)"),
        # ── credentials (S3 only) ────────────────────────────────
        click.option("--aws-access-key-id", type=str, default=defaults.aws_access_key_id,
                     envvar="AWS_ACCESS_KEY_ID", help="AWS access key ID (or set env var)"),
        click.option("--aws-secret-access-key", type=str,
                     default=defaults.aws_secret_access_key, envvar="AWS_SECRET_ACCESS_KEY",
                     help="AWS secret access key (or set env var)"),
        click.option("--aws-region", type=str, default=defaults.aws_region, show_default=True,
                     help="AWS region"),
        click.option("--census-s3/--no-census-s3", default=defaults.census_s3,
                     show_default=True,
                     help="Count pages before an S3 run: reads every object twice, "
                          "and without it there is no time estimate"),
        click.option("--resume", type=str, default=defaults.resume,
                     help="The run ID of an earlier run in --review-dir to finish"),
        # ── which scans ⚠️ any one off: no document can be clean ─
        click.option("--image-scan/--no-image-scan", default=defaults.image_scan,
                     show_default=True, help="OCR every page's image"),
        click.option("--text-layer-scan/--no-text-layer-scan", default=defaults.text_layer_scan,
                     show_default=True, help="Read the text layer"),
        click.option("--metadata-scan/--no-metadata-scan", default=defaults.metadata_scan,
                     show_default=True, help="Read the document information and XMP"),
        click.option("--annotation-scan/--no-annotation-scan", default=defaults.annotation_scan,
                     show_default=True,
                     help="Read annotations, form fields and attached files' names"),
        # ── how they detect ──────────────────────────────────────
        click.option("--dpi", type=int, default=defaults.dpi, show_default=True,
                     help="Resolution the image scan renders at"),
        click.option("--detect-all-text/--pii-only", default=defaults.detect_all_text,
                     show_default=True,
                     help="Record every line the image scan reads, not only PII"),
        click.option("--lean/--no-lean", default=defaults.lean, show_default=True,
                     help="Patterns only for strings too short for GLiNER; the same "
                          "decisions, faster"),
        click.option("--use-gliner/--no-gliner", default=defaults.use_gliner,
                     show_default=True, help="Classify text with the GLiNER model"),
        click.option("--use-builtin-patterns/--no-builtin-patterns",
                     default=defaults.use_builtin_patterns, show_default=True,
                     help="Seed the pattern dictionary with the built-in examples"),
        click.option("--custom-pii-patterns", type=str, default=defaults.custom_pii_patterns,
                     help="A JSON file of {name: regex}. One that fails to load stops "
                          "--run"),
        click.option("--torch-threads", type=int, default=defaults.torch_threads,
                     show_default=True, help="Threads GLiNER may use"),
        click.option("--batch-size", type=int, default=defaults.batch_size, show_default=True,
                     help="GLiNER's batch for the image scan's OCR lines"),
        click.option("--text-batch-size", type=int, default=defaults.text_batch_size,
                     show_default=True,
                     help="GLiNER's batch for the text-layer, metadata and annotation "
                          "scans"),
        # ── limits ───────────────────────────────────────────────
        click.option("--max-pages-per-document", type=int,
                     default=defaults.max_pages_per_document,
                     help="Scan only the first N pages of each document -- a first "
                          "look, never clean (default: every page)"),
        click.option("--max-file-bytes", type=int, default=defaults.max_file_bytes,
                     show_default=True,
                     help="Size limit for a PDF, loose or in an archive"),
        # ── other ────────────────────────────────────────────────
        click.option("--write-page-images/--no-write-page-images",
                     default=defaults.write_page_images, show_default=True,
                     help="A PNG of each flagged page, findings boxed, under the run ID"),
        click.option("--strict/--no-strict", default=defaults.strict, show_default=True,
                     help="Refuse to start --run on any preflight error. Three refuse "
                          "it either way"),
        # ── the command's own: not settings of a run ─────────────
        click.option("--run", "run", is_flag=True, default=False,
                     help="Do the review: load the models and write the ledgers, the "
                          "audit and the page images (default: a dry run)"),
        click.option("--count-attachments", is_flag=True, default=False,
                     help="In a dry run, also read every document's attachments and "
                          "count them (reads every document a second time)"),
        click.option("--ledgers-dry-run", is_flag=True, default=False,
                     help="In a dry run, also write the six ledgers, headers only, in a "
                          "work folder under the review folder, and remove them"),
    ]
    for dec in reversed(decorators):
        fn = dec(fn)
    return fn


@cli.command("pdf-review")
@_pdf_review_options
def pdf_review(run, count_attachments, ledgers_dry_run, **settings):
    """Review PDFs for PII: a dry run by default, the review with --run.

    The dry run prints the preflight report and counts -- discovery, the
    selection, the census, what cannot be clean before scanning -- and
    loads no model. --run reviews: the models load, the six ledgers and the
    audit are written under a run ID in --review-dir, and a bar on stderr
    counts pages. Either way it prints counts, check IDs, the run ID and
    the run's own file names -- never a path, a file name of the input or
    anything read from a document. Exit status 1 on a preflight error or a
    refused resume.
    """
    # ⚠️ Unlike scan and redact, nothing here echoes --input or
    # --review-dir: on this side a path is PHI, and this output gets pasted
    # into tickets. format_counts is the whole of what is printed.
    from deid_lab.pdf import command    # here, not at the top: see the imports

    cfg = PdfReviewConfig(**settings)
    if run:
        counts = command.review(cfg, observer=TqdmPdfObserver())
    else:
        counts = command.dry_run(cfg, attachments=count_attachments, ledgers=ledgers_dry_run)
    click.echo(command.format_counts(counts))
    if counts["report"].errors or "refused" in counts:
        sys.exit(1)


def main():
    """Entry point."""
    cli()


if __name__ == "__main__":
    main()
