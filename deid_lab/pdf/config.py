"""``PdfReviewConfig`` -- one schema for a PDF review run, and its preflight.

PDF pipeline, Phase 5-1. The DICOM side's :class:`~deid_lab.runner.RunConfig`
is the model: a plain dataclass the notebook, a command line and the Python
API all build, a :meth:`~PdfReviewConfig.selection` that is the **only**
reader of the five selection settings (defect #30), and a
:meth:`~PdfReviewConfig.validate` that reports rather than raises and loads
no model. The two pipelines stay separate: nothing here changes DICOM.

What it adds
------------
:meth:`~PdfReviewConfig.fingerprint`
    One string over every setting that changes what a run finds -- the
    selection, the scans, the detection settings, the limits, the pattern
    file's **content** and the library versions. Resume (5-8) refuses a run
    whose fingerprint changed. Not in it, because they change how fast or
    where, never what: ``io_workers``, the AWS credentials and region,
    ``resume``, ``census_s3``, ``review_dir`` and ``strict``. The observer
    is not a setting at all.

:meth:`~PdfReviewConfig.validate`
    Fourteen numbered checks on the configuration alone (:data:`_CHECKS`)
    and, given the census (5-2), five on what the census counted. Three of
    them stop a run whether or not ``strict`` is set (:data:`STOPS_EVERY_RUN`,
    :meth:`~PdfReviewConfig.run_stoppers`); any other error only under it.
    The runner refuses those three itself as well
    (:class:`~deid_lab.pdf.runner.PreflightRefused`).

Reports carry no path, file name or identity: the report's source is the
string ``"pdf-review"``, and a message names a setting, never its value when
the value is a path. A review folder is PHI territory; a preflight report
gets pasted into tickets.
"""
from __future__ import annotations

import dataclasses
import hashlib
import inspect
import json
import logging
import numbers
import os
import platform
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from deid_lab.audit.logger import AUDIT_NAME
from deid_lab.findings import ERROR, INFO, WARN, Finding, Report
from deid_lab.pdf import memory
from deid_lab.pdf.containers import ArchiveLimits
from deid_lab.redaction.ocr_pii import PIIDetector
from deid_lab.runner.config import IO_WORKERS_WARN_ABOVE
from deid_lab.runner.discovery import path_is_excluded
from deid_lab.utils.output_guard import OutputInsideRepositoryError, refuse_if_in_git_repo
from deid_lab.utils.run_stamp import RUN_ID_RE, stamped

logger = logging.getLogger(__name__)

#: The report's source. Never the input path: that is often PHI.
REPORT_SOURCE = "pdf-review"

#: The four scans, in ledger order, and the field that turns each on.
SCANS: Tuple[str, ...] = ("image", "text_layer", "metadata", "annotations")
_SCAN_FIELDS = {"image": "image_scan", "text_layer": "text_layer_scan",
                "metadata": "metadata_scan", "annotations": "annotation_scan"}

#: Seconds per page of the image scan -- sparse, typewritten, dense -- as
#: projected after Phase 0's speed work (2026-10-05, about +-30% run to run).
#: The run-time estimate (check 18) is a range over these.
ESTIMATE_SECONDS_PER_PAGE: Tuple[int, int, int] = (15, 60, 135)

#: The size limit for a loose file: the same 1 GiB as an archive member
#: (:attr:`~deid_lab.pdf.containers.ArchiveLimits.max_member_bytes`).
MAX_FILE_BYTES = 1024 * 1024 * 1024

#: The lowest DPI the renderer accepts (:mod:`deid_lab.pdf.render`).
MIN_DPI = 72

#: Path components that say a folder is synchronised to a cloud service,
#: lower-cased, matched at the start of a component ("OneDrive - RTI").
_CLOUD_MARKERS = (("onedrive", "OneDrive"), ("dropbox", "Dropbox"),
                  ("google drive", "Google Drive"), ("googledrive", "Google Drive"),
                  ("my drive", "Google Drive"), ("icloud", "iCloud"),
                  ("mobile documents", "iCloud"))

#: The audit a run writes into ``review_dir``, stamped with its run ID -- the
#: DICOM audit's name, one spelling for both (the PDF audit itself is 5-7).
_AUDIT_NAME = AUDIT_NAME

#: Python packages whose versions can change what a run finds.
_RESULT_PACKAGES = ("paddleocr", "paddlepaddle", "gliner", "torch", "transformers",
                    "opencv-python", "opencv-python-headless", "numpy")

S3_SCHEME = "s3://"

#: The GLiNER model a detector loads by default, read once from its signature
#: (which names no constant for it).
_GLINER_MODEL = inspect.signature(PIIDetector.__init__).parameters["model_name"].default

#: The preflight errors that stop a run **whether or not** ``strict`` is set
#: (operator decision 2026-11-02): with any of them "clean" means nothing.
#: Check 1, the review folder inside a git checkout; check 5, a pattern
#: file that fails to load; check 6, no PII detector at all. Every other
#: error stops a run only under ``strict`` (:meth:`PdfReviewConfig.run_stoppers`).
STOPS_EVERY_RUN = frozenset({
    "review-dir-in-repository",             # 1
    "pattern-file-unusable",                # 5
    "no-pii-detector",                      # 6
})


@dataclass
class PdfReviewConfig:
    """Everything one PDF review run needs to know.

    Grouped as DICOM's is: what to read, where the review goes, which scans,
    how they detect, and the limits. ``review_dir`` is the one required
    field -- there is no default place to put PHI.
    """

    # ── where the review goes ────────────────────────────────────────────
    #: A local folder outside every git checkout and every synced folder.
    review_dir: str

    # ── what to read ─────────────────────────────────────────────────────
    input_path: str = ""
    exclude_dir: Optional[str] = None
    probe_magic: bool = True
    #: Concurrent S3 requests during discovery, and the client's pool.
    io_workers: int = 32

    # selection, applied after discovery, in this order (see selection())
    path_filter: Tuple[str, ...] = ()
    require_all_filters: bool = True
    start_index: int = 0
    max_files: Optional[int] = None
    file_indices: Optional[str] = None

    # credentials -- the secret is kept out of repr, as DICOM's is
    aws_access_key_id: Optional[str] = None
    aws_secret_access_key: Optional[str] = field(default=None, repr=False)
    aws_region: str = "us-east-1"
    #: Count pages before an S3 run. Off by default: it reads every object
    #: twice. Without it the run-time estimate and the page-limit count are
    #: not available (operator decision, 2026-10-14).
    census_s3: bool = False

    #: The run ID of an earlier run in ``review_dir`` to resume (5-8).
    resume: Optional[str] = None

    # ── which scans ──────────────────────────────────────────────────────
    image_scan: bool = True
    text_layer_scan: bool = True
    metadata_scan: bool = True
    annotation_scan: bool = True

    # ── how they detect ──────────────────────────────────────────────────
    dpi: int = 200
    detect_all_text: bool = False
    lean: bool = True
    use_gliner: bool = True
    use_builtin_patterns: bool = True
    custom_pii_patterns: Optional[str] = None
    torch_threads: int = 6
    #: GLiNER's batch for the image scan's OCR lines.
    batch_size: int = 16
    #: GLiNER's batch for the text-layer, metadata and annotation scans,
    #: whose texts are long (5-11): at 4 their working memory is +1.3 GB
    #: over the model loaded, at 16 +4.5 GB, for the same findings and no
    #: more time on the public corpus.
    text_batch_size: int = 4

    # ── limits ───────────────────────────────────────────────────────────
    #: Scan only the first N pages of each document (image and text-layer
    #: scans; never metadata or annotations). Each archive member has its
    #: own N. ``None`` is no limit.
    max_pages_per_document: Optional[int] = None
    max_file_bytes: int = MAX_FILE_BYTES

    # ── other ────────────────────────────────────────────────────────────
    write_page_images: bool = False
    #: Refuse to start on any preflight error (the run, 5-6). Three errors
    #: refuse it either way (:data:`STOPS_EVERY_RUN`).
    strict: bool = False

    def __post_init__(self):
        # argparse gives a list, a notebook a list or a str, click a tuple.
        if isinstance(self.path_filter, str):
            self.path_filter = (self.path_filter,)
        else:
            self.path_filter = tuple(self.path_filter)

    # ── derived ───────────────────────────────────────────────────────────
    @property
    def is_s3_input(self) -> bool:
        return str(self.input_path or "").startswith(S3_SCHEME)

    @property
    def counts_pages(self) -> bool:
        """Will the census open the documents? Always for local input; on S3
        only with :attr:`census_s3`, since counting means reading twice."""
        return not self.is_s3_input or self.census_s3 is True

    @property
    def archive_limits(self) -> ArchiveLimits:
        """The archive limits, with ``max_file_bytes`` as the member limit:
        one size limit for a PDF, loose or in an archive."""
        return dataclasses.replace(ArchiveLimits(), max_member_bytes=self.max_file_bytes)

    def scans(self) -> Dict[str, bool]:
        """``{scan: on}`` for the four scans, in :data:`SCANS` order."""
        return {name: bool(getattr(self, _SCAN_FIELDS[name])) for name in SCANS}

    def selection(self) -> Dict[str, Any]:
        """Which units a run processes, with the keys
        :meth:`~deid_lab.runner.RunPlan.filter` takes.

        ⚠️ The only place the five selection settings are read (defect #30),
        as on the DICOM side: the dry run, the census and the run all go
        through this, so they cannot select different files.
        """
        return {
            "terms": self.path_filter,
            "require_all": self.require_all_filters,
            "start_index": self.start_index,
            "max_files": self.max_files,
            "indices": self.file_indices,
        }

    # ── the fingerprint ───────────────────────────────────────────────────
    def fingerprint_items(self) -> Dict[str, Any]:
        """What :meth:`fingerprint` hashes, by name -- so resume (5-8) can say
        which setting changed."""
        items: Dict[str, Any] = {name: getattr(self, name) for name in _FINGERPRINT_FIELDS}
        items["selection"] = {key: (list(value) if isinstance(value, tuple) else value)
                              for key, value in self.selection().items()}
        items["custom_pii_patterns"] = _content_sha256(self.custom_pii_patterns)
        items["memory_policy"] = dataclasses.asdict(memory.MemoryPolicy())
        items["versions"] = _result_versions()
        return items

    def fingerprint(self) -> str:
        """A SHA-256 over every setting that changes what a run finds.

        In: the input and how it is listed, the selection, the four scans,
        DPI, ``detect_all_text``, ``lean``, the detectors, the pattern
        file's content (not its path), ``torch_threads``, ``batch_size``,
        ``text_batch_size`` (GLiNER's scores move in the sixth decimal),
        the page and size limits, ``write_page_images``, the memory policy's
        defaults, the GLiNER model and the library versions.

        Out: ``io_workers``, the credentials and region, ``resume``,
        ``census_s3``, ``review_dir`` and ``strict`` -- speed, access and
        where, never what is found. A test holds every field to one list or
        the other, so a new field has to be placed.
        """
        text = json.dumps(self.fingerprint_items(), sort_keys=True, default=str)
        return hashlib.sha256(text.encode("utf-8")).hexdigest()

    # ── validation ────────────────────────────────────────────────────────
    def validate(self, *, census=None) -> Report:
        """Report every way this configuration is likely to disappoint.

        Never raises on a finding and never loads a model, opens a document
        or calls S3. *census* is :func:`deid_lab.pdf.census.take_census`'s
        result for this configuration; without it only checks 1-14 run.
        """
        findings: List[Finding] = []
        for check in _CHECKS:
            findings.extend(check(self))
        if census is not None:
            findings.extend(_census_checks(self, census))
        return Report(source=REPORT_SOURCE, findings=tuple(findings))

    def memory_estimate_bytes(self) -> int:
        """The commit charge this run may reach (:func:`deid_lab.pdf.memory.
        run_estimate_bytes`): what check 14 warns on and the audit records."""
        scans = self.scans()
        return memory.run_estimate_bytes(
            image_scan=scans["image"], gliner=bool(self.use_gliner),
            text_scans=any(scans[s] for s in ("text_layer", "metadata", "annotations")),
            text_batch_size=self.text_batch_size)

    def run_stoppers(self, report: Report) -> Tuple[str, ...]:
        """The checks in *report* (:meth:`validate`'s) that stop a run of this
        configuration, sorted: every error under ``strict``, otherwise the
        errors in :data:`STOPS_EVERY_RUN`. Empty: the run may start."""
        errors = {finding.check for finding in report.errors}
        return tuple(sorted(errors if self.strict else errors & STOPS_EVERY_RUN))


#: Fields hashed by name. Everything else is in :data:`_NOT_FINGERPRINTED`
#: (or is a selection field, hashed through ``selection()``, or the pattern
#: file, hashed by content).
_FINGERPRINT_FIELDS: Tuple[str, ...] = (
    "input_path", "exclude_dir", "probe_magic",
    "image_scan", "text_layer_scan", "metadata_scan", "annotation_scan",
    "dpi", "detect_all_text", "lean", "use_gliner", "use_builtin_patterns",
    "torch_threads", "batch_size", "text_batch_size", "max_pages_per_document",
    "max_file_bytes", "write_page_images",
)

#: Fields that change how fast, with what access or where -- never what is found.
_NOT_FINGERPRINTED = frozenset({
    "io_workers", "aws_access_key_id", "aws_secret_access_key", "aws_region",
    "resume", "census_s3", "review_dir", "strict",
})


def _content_sha256(path: Optional[str]) -> Optional[str]:
    """The SHA-256 of a file's bytes, ``None`` for no file, or a marker."""
    if not path:
        return None
    try:
        return hashlib.sha256(Path(path).read_bytes()).hexdigest()
    except OSError as exc:
        return f"unreadable:{type(exc).__name__}"


def _package_version(name: str) -> Optional[str]:
    from importlib import metadata

    try:
        return metadata.version(name)
    except metadata.PackageNotFoundError:
        return None


def _result_versions() -> Dict[str, Optional[str]]:
    """The versions that can change what a run finds. Read from package
    metadata -- nothing here imports PaddleOCR, GLiNER or torch."""
    import deid_lab
    from deid_lab.pdf.facts import library_versions

    versions: Dict[str, Optional[str]] = {"deid_lab": deid_lab.__version__,
                                          "python": platform.python_version()}
    versions.update(library_versions())
    for name in _RESULT_PACKAGES:
        versions[name] = _package_version(name)
    versions["gliner_model"] = _GLINER_MODEL
    return versions


# ─────────────────────────────────────────────────── helpers for the checks
def _whole(value) -> bool:
    """A whole number, and not a bool (``True`` is an ``int`` to Python)."""
    return isinstance(value, numbers.Integral) and not isinstance(value, bool)


def _local_review_dir(cfg: PdfReviewConfig) -> Optional[str]:
    """The review folder when it is a usable local path, else ``None``."""
    review = str(cfg.review_dir or "").strip()
    if not review or review.startswith(S3_SCHEME):
        return None
    return review


def _cloud_service(path: str) -> Optional[str]:
    """The cloud service a path's folders say it syncs to, or ``None``."""
    try:
        parts = Path(path).resolve().parts
    except (OSError, ValueError):
        parts = Path(os.path.abspath(path)).parts
    for part in parts:
        lowered = part.lower()
        for marker, service in _CLOUD_MARKERS:
            if lowered.startswith(marker):
                return service
    return None


def _pattern_file_problem(path: str) -> Tuple[Optional[str], int]:
    """``(what is wrong, or None; how many patterns it holds)``.

    The detector's own reading, stricter: a key starting with ``_`` is a
    comment; anything else must be a string that compiles. The detector
    skips a bad pattern with a warning -- here it is an error, because a
    pattern that silently is not there is a detector that silently is not.
    """
    try:
        with open(path, "r", encoding="utf-8") as fh:
            data = json.load(fh)
    except FileNotFoundError:
        return "does not exist", 0
    except (OSError, UnicodeDecodeError) as exc:
        return f"cannot be read ({type(exc).__name__})", 0
    except json.JSONDecodeError as exc:
        return f"is not valid JSON (line {exc.lineno})", 0
    if not isinstance(data, dict):
        return "is not a JSON object of {name: regex}", 0
    count = 0
    for name, pattern in data.items():
        if isinstance(name, str) and name.startswith("_"):
            continue
        if not isinstance(pattern, str) or not pattern:
            return f"pattern {name!r} is not a regular expression string", count
        try:
            re.compile(pattern)
        except re.error as exc:
            return f"pattern {name!r} does not compile ({exc})", count
        count += 1
    return None, count


# ────────────────────────────────────────────────────── the fourteen checks
# Each takes a PdfReviewConfig and returns findings. Numbered as the plan's
# Phase 5 table is; _CHECKS below lists them in that order.

def _review_dir_outside_any_repository(cfg: PdfReviewConfig):
    """1. The review holds PHI; a checkout publishes."""
    review = _local_review_dir(cfg)
    if review is None:
        return []
    try:
        refuse_if_in_git_repo(review, what="the PDF review")
    except OutputInsideRepositoryError:
        return [Finding(
            "review-dir-in-repository", ERROR,
            "review_dir is inside a git working tree; every ledger, page image "
            "and audit of the run carries PHI",
            remedy="Choose a review_dir outside every git checkout.",
        )]
    return []


def _review_dir_is_a_local_folder(cfg: PdfReviewConfig):
    """2. No review folder, or an S3 URI the ledgers cannot be written to."""
    review = str(cfg.review_dir or "").strip()
    if not review:
        return [Finding(
            "no-review-dir", ERROR,
            "review_dir is empty, and the ledgers, audit and work files need "
            "a folder",
            remedy="Set review_dir to a local folder outside every checkout.",
        )]
    if review.startswith(S3_SCHEME):
        return [Finding(
            "review-dir-is-s3", ERROR,
            "review_dir is an S3 URI; the review is written to the local "
            "filesystem and would create a folder named 's3:'",
            remedy="Give review_dir a local folder in the secure environment.",
        )]
    return []


def _review_dir_not_cloud_synced(cfg: PdfReviewConfig):
    """3. PHI sits in the review folder while a run is going (2026-10-06)."""
    review = _local_review_dir(cfg)
    service = _cloud_service(review) if review else None
    if service is None:
        return []
    return [Finding(
        "review-dir-cloud-synced", WARN,
        f"review_dir looks like a folder synced to {service}: the ledgers and "
        f"temporary files hold PHI and would be uploaded as they are written",
        remedy="Use a folder that is not synchronised, inside the secure "
               "environment.",
    )]


def _local_input_is_a_folder(cfg: PdfReviewConfig):
    """4. Discovery walks a folder; anything else finds nothing."""
    if cfg.is_s3_input:
        return []
    if cfg.input_path and os.path.isdir(cfg.input_path):
        return []
    return [Finding(
        "input-not-a-folder", ERROR,
        "input_path is not an existing local folder (or an s3:// prefix), so "
        "discovery has nothing to list",
        remedy="Point input_path at the folder holding the PDFs.",
    )]


def _pattern_file_loads(cfg: PdfReviewConfig):
    """5. A pattern file the detector cannot use is a detector that is not there."""
    if not cfg.custom_pii_patterns:
        return []
    problem, _count = _pattern_file_problem(cfg.custom_pii_patterns)
    if problem is None:
        return []
    return [Finding(
        "pattern-file-unusable", ERROR,
        f"the custom_pii_patterns file {problem}; the detector would skip "
        f"what it cannot use and report nothing about it",
        remedy="Fix the file: a JSON object of {name: regex}, every regex "
               "compiling; keys starting with '_' are comments.",
    )]


def _some_detector_is_on(cfg: PdfReviewConfig):
    """6. No GLiNER and no pattern: every scan reads and nothing is PII."""
    if cfg.use_gliner or cfg.use_builtin_patterns:
        return []
    if cfg.custom_pii_patterns:
        _problem, count = _pattern_file_problem(cfg.custom_pii_patterns)
        if count:
            return []
    return [Finding(
        "no-pii-detector", ERROR,
        "use_gliner=False and use_builtin_patterns=False with no usable "
        "custom_pii_patterns: every scan would read text and find no PII, and "
        "every document would look clean",
        remedy="Turn GLiNER or the built-in patterns on, or supply a pattern "
               "file.",
    )]


def _input_does_not_exclude_itself(cfg: PdfReviewConfig):
    """7. ``exclude_dir`` is a substring of the whole key -- the same matcher
    discovery uses (#32, #33)."""
    if not cfg.exclude_dir or not cfg.input_path:
        return []
    if not path_is_excluded(cfg.input_path, cfg.exclude_dir):
        return []
    return [Finding(
        "self-excluding-input", ERROR,
        "exclude_dir appears in input_path itself and is matched against the "
        "whole path, so every file is excluded and the run finds nothing",
        remedy="Narrow exclude_dir to a folder below the input, or clear it.",
    )]


def _io_workers_is_a_thread_count(cfg: PdfReviewConfig):
    """8. As DICOM's check 22: < 1 raises mid-discovery, > 128 throttles."""
    n = cfg.io_workers
    if not _whole(n) or n < 1:
        return [Finding(
            "invalid-io-workers", ERROR,
            f"io_workers={n!r} is not a thread count of 1 or more",
            remedy="Set io_workers to a whole number of 1 or more; the default "
                   "is 32.",
        )]
    if n > IO_WORKERS_WARN_ABOVE:
        return [Finding(
            "io-workers-may-be-throttled", WARN,
            f"io_workers={n} concurrent requests can exceed S3's per-prefix "
            f"rate, and a throttled probe reads as 'unreadable'",
            remedy=f"Keep io_workers at {IO_WORKERS_WARN_ABOVE} or below.",
        )]
    return []


def _page_limit_is_valid(cfg: PdfReviewConfig):
    """9. ``None`` or a whole number of pages, at least one (Plan Rev. 10)."""
    n = cfg.max_pages_per_document
    if n is None:
        return []
    if _whole(n) and n >= 1:
        return []
    return [Finding(
        "invalid-page-limit", ERROR,
        f"max_pages_per_document={n!r} is not a whole number of pages of 1 "
        f"or more. 0 would scan no page and mark every document incomplete",
        remedy="Use a whole number of 1 or more, or None for no limit.",
    )]


def _dpi_is_valid(cfg: PdfReviewConfig):
    """10. The renderer takes whole DPI from 72."""
    if _whole(cfg.dpi) and cfg.dpi >= MIN_DPI:
        return []
    return [Finding(
        "invalid-dpi", ERROR,
        f"dpi={cfg.dpi!r} is not a whole number of {MIN_DPI} or more",
        remedy="Use 200, the measured default, unless there is a reason not to.",
    )]


def _scans_are_on(cfg: PdfReviewConfig):
    """11. A scan turned off makes every document incomplete (2026-10-14)."""
    scans = cfg.scans()
    off = [name for name, on in scans.items() if not on]
    if len(off) == len(scans):
        return [Finding(
            "every-scan-off", ERROR,
            "every scan is turned off: the run would read nothing",
            remedy="Turn at least one scan on.",
        )]
    if off:
        return [Finding(
            "scan-off", WARN,
            f"{len(off)} scan(s) off ({', '.join(off)}): no document can be "
            f"complete, and none will be reported clean",
            remedy="Turn every scan on for a review whose 'clean' means clean.",
        )]
    return []


def _numbers_are_valid(cfg: PdfReviewConfig):
    """12. The size limit and the GLiNER settings are positive whole numbers."""
    bad = [f"{name}={getattr(cfg, name)!r}"
           for name in ("max_file_bytes", "torch_threads", "batch_size", "text_batch_size")
           if not _whole(getattr(cfg, name)) or getattr(cfg, name) < 1]
    if not bad:
        return []
    return [Finding(
        "invalid-setting", ERROR,
        f"{', '.join(bad)}: each must be a whole number of 1 or more",
        remedy="max_file_bytes defaults to 1 GiB, torch_threads to 6, "
               "batch_size to 16, text_batch_size to 4.",
    )]


def _resume_run_exists(cfg: PdfReviewConfig):
    """13. Resume needs the earlier run's audit in this review folder."""
    if not cfg.resume:
        return []
    review = _local_review_dir(cfg)
    run_id = str(cfg.resume)
    match = RUN_ID_RE.match(run_id)
    if (review is not None and match is not None and match.group(1) == run_id
            and (Path(review) / stamped(run_id, _AUDIT_NAME)).is_file()):
        return []
    return [Finding(
        "resume-run-not-found", ERROR,
        "resume names no run with an audit in review_dir, so there is "
        "nothing to resume",
        remedy="Give the run ID exactly as the earlier run printed it, with "
               "the same review_dir, or clear resume to start a new run.",
    )]


def _memory_is_enough(cfg: PdfReviewConfig):
    """14. The run's estimated peak against the memory free now (4b-M; the
    text scans' GLiNER term, 5-11)."""
    if not _whole(cfg.text_batch_size) or cfg.text_batch_size < 1:
        return []                               # check 12 reports it
    needed = cfg.memory_estimate_bytes()
    free = memory.available_memory()
    if free is None:
        return [Finding(
            "memory-unknown", INFO,
            f"free memory cannot be read here; the run may need about "
            f"{needed / 1e9:.1f} GB",
        )]
    if needed > free:
        return [Finding(
            "memory-may-run-out", WARN,
            f"the run may need about {needed / 1e9:.1f} GB and "
            f"{free / 1e9:.1f} GB is free now; detection failing for memory "
            f"turns pages into errors",
            remedy="Close other programs, or run on a machine with more memory.",
        )]
    return []


_CHECKS = (
    _review_dir_outside_any_repository,     # 1
    _review_dir_is_a_local_folder,          # 2
    _review_dir_not_cloud_synced,           # 3
    _local_input_is_a_folder,               # 4
    _pattern_file_loads,                    # 5
    _some_detector_is_on,                   # 6
    _input_does_not_exclude_itself,         # 7
    _io_workers_is_a_thread_count,          # 8
    _page_limit_is_valid,                   # 9
    _dpi_is_valid,                          # 10
    _scans_are_on,                          # 11
    _numbers_are_valid,                     # 12
    _resume_run_exists,                     # 13
    _memory_is_enough,                      # 14
)


# ───────────────────────────────────────────── the census checks, 15 to 19
# Each takes the config and a deid_lab.pdf.census.Census. Counts only: a
# message never names a document.

def _selection_is_not_empty(cfg: PdfReviewConfig, census):
    """15. Nothing to review -- and which step left nothing."""
    if census.units:
        return []
    if not census.listed:
        why = "nothing was listed under the input (after exclude_dir)"
    elif not census.matched:
        why = f"path_filter kept none of the {census.listed:,} name(s) listed"
    elif not census.found:
        why = (f"none of the {census.matched:,} name(s) kept is a PDF or an "
               f"archive")
    else:
        why = (f"start_index, max_files or file_indices kept none of the "
               f"{census.found:,} PDF(s) and archive(s) found")
    return [Finding(
        "empty-selection", ERROR,
        f"the run would review nothing: {why}",
        remedy="Check input_path, exclude_dir, path_filter (with "
               "require_all_filters) and the index settings.",
    )]


def _size_limit(cfg: PdfReviewConfig, census):
    """16. Over the size limit: a ``too_large`` row, never clean."""
    over = census.over_size()
    if not over:
        return []
    inside = sum(1 for d in over if d.in_archive)
    return [Finding(
        "documents-over-size-limit", WARN,
        f"{len(over):,} document(s) are over the size limit of "
        f"{cfg.max_file_bytes:,} bytes ({inside:,} of them in archives): they "
        f"will not be scanned, and will be reported too_large, never clean",
        remedy="Raise max_file_bytes if these must be read, or review them "
               "separately.",
    )]


def _page_limit_cuts(cfg: PdfReviewConfig, census):
    """17. What the page limit will leave unread (Plan Rev. 10)."""
    limit = cfg.max_pages_per_document
    if limit is None or not _whole(limit) or limit < 1:
        return []
    cut = census.cut(limit)
    if not cut:
        return []
    skipped = sum(d.pages_skipped(limit) for d in cut)
    return [Finding(
        "page-limit-cuts-documents", WARN,
        f"max_pages_per_document={limit} cuts {len(cut):,} document(s): "
        f"{skipped:,} page(s) will not be read by the image and text-layer "
        f"scans, and those documents will be partial, never clean",
        remedy="Set max_pages_per_document=None to read every page; a limit "
               "is for a first look, not a review.",
    )]


def _hours(seconds: float) -> str:
    return f"{seconds / 3600:,.1f} h"


def _estimate(pages: int) -> str:
    low, typical, high = (pages * s for s in ESTIMATE_SECONDS_PER_PAGE)
    return f"{pages:,} page(s), {_hours(low)} to {_hours(high)} (typically {_hours(typical)})"


def _run_time_estimate(cfg: PdfReviewConfig, census):
    """18. How long the image scan may take, with and without the limit."""
    if not cfg.image_scan:
        return []
    limit = cfg.max_pages_per_document
    limit = limit if _whole(limit) and limit >= 1 else None
    message = f"image scan estimate: {_estimate(census.pages(limit))}"
    if limit is not None:
        message += f"; without the page limit: {_estimate(census.pages())}"
    return [Finding("run-time-estimate", INFO,
                    message + f", at {'/'.join(map(str, ESTIMATE_SECONDS_PER_PAGE))} "
                              f"s a page for sparse/typewritten/dense pages")]


def _documents_open(cfg: PdfReviewConfig, census):
    """19. Documents that won't open: error rows, never clean."""
    unopened, refused = census.unopened(), census.refusals()
    if not unopened and not refused:
        return []

    def kinds(counter):
        return ", ".join(f"{kind} {n:,}" for kind, n in sorted(counter.items()))

    parts = []
    if unopened:
        parts.append(f"{sum(unopened.values()):,} document(s) won't open "
                     f"({kinds(unopened)})")
    if refused:
        parts.append(f"{sum(refused.values()):,} item(s) were refused before "
                     f"opening ({kinds(refused)})")
    return [Finding(
        "documents-will-not-open", WARN,
        "; ".join(parts) + ": each will be an error row, never clean",
        remedy="Ask for unlocked or re-exported copies, or review these by hand.",
    )]


def _census_skipped(cfg: PdfReviewConfig, census):
    """An S3 run without ``census_s3``: say what is not known."""
    return [Finding(
        "census-skipped", INFO,
        "pages were not counted before this S3 run (census_s3=False), so the "
        "run-time estimate, the page-limit count, the size check and the "
        "documents that won't open are not available until the run",
    )]


_CENSUS_CHECKS = (
    _size_limit,                            # 16
    _page_limit_cuts,                       # 17
    _run_time_estimate,                     # 18
    _documents_open,                        # 19
)


def _census_checks(cfg: PdfReviewConfig, census):
    """15 always; 16-19 only when the census opened the documents."""
    findings = _selection_is_not_empty(cfg, census)
    if not census.counted:
        return findings + _census_skipped(cfg, census)
    for check in _CENSUS_CHECKS:
        findings.extend(check(cfg, census))
    return findings
