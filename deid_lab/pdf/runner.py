"""``PdfReviewRunner`` -- a PDF review run: discover, select, census, run.

PDF pipeline, Phase 5-6. The DICOM runner (:mod:`deid_lab.runner.runner`) is
the model -- separate steps because they fail differently, events instead of
rendering -- and the two stay separate pipelines::

    runner = PdfReviewRunner(cfg, observer=obs)
    plan   = runner.select(runner.discover())
    census = runner.census(plan)                  # pages counted, no model
    report = cfg.validate(census=census)          # the preflight
    result = runner.run(plan, census=census)      # the models load here, once

**The models load in** :meth:`~PdfReviewRunner.run` (decided 2026-10-14),
never in the constructor, :meth:`~PdfReviewRunner.discover`,
:meth:`~PdfReviewRunner.select`, :meth:`~PdfReviewRunner.census` or the
preflight: one :class:`~deid_lab.redaction.ocr_pii.PIIDetector` (with
``torch_threads``), one :class:`~deid_lab.pdf.ocr_engines.OcrEngineCache`,
the default :class:`~deid_lab.pdf.memory.MemoryPolicy`.

What a run does with each document
----------------------------------
Every record :func:`~deid_lab.pdf.source.iter_documents` yields -- a PDF,
an archive's own summary, a refusal -- becomes one documents.csv row. An
archive's own row reads ``container`` (5-14) and is counted apart
(``containers``), never as incomplete: its members have rows of their own.
So is a file attached to a PDF that is not one (``attached_not_pdf``,
``not_pdf_attachments``, 5-15); an attachment named .pdf that is not one
is an error. A PDF
is opened (a fatal open error is an error row); its facts are read; the
metadata and annotation scans read the whole document; then **page by
page**, the first ``max_pages_per_document`` pages, the text layer
(``scan_text_layer(pages=[n])``) and the image scan for page *n*: that
page's scan rows and its pages.csv row are written, flushed and fsynced.
Pages past the limit get ``not_run`` rows, ``skip_reason`` ``page_limit``.

Then its attachments (:func:`~deid_lab.pdf.attachments.iter_attachments`):
an attached PDF, or a PDF in an attached archive, is a **nested document**,
processed the same way -- opened, scanned, its own attachments read -- and
closed before the next item is asked for. **One byte budget per listed
key**, shared by its archive walk and every attachment read under it; a PDF
counts as a nesting layer (``a.zip!/b.pdf!/c.zip`` is three). A damaged
attached PDF is passed through and recorded as an error, as a loose one is
(decided 2026-10-26). The document's own row is written last, after its
attachments'. Status and outcome come only from :mod:`deid_lab.pdf.outcome`.

Page images (``write_page_images``): the image scan's per-page hook hands
over the pixels it rendered; a page flagged by orientation, with a finding,
or ``ink_no_text`` gets one (:func:`~deid_lab.pdf.page_images.write_page_image`).

Nothing identifying leaves the ledgers
--------------------------------------
Observer events (:mod:`deid_lab.pdf.progress`), logs, the result and the
audit carry counts, states, indexes and exception type names only -- never
a path, a file name, an identity or detected text. Every timing lives in
the audit (:mod:`deid_lab.pdf.review_audit`), so two runs of the same input
write byte-identical ledgers. Everything is written into ``review_dir``,
which is refused inside a git checkout before anything is created. So is
a configuration with any other preflight error in
:data:`~deid_lab.pdf.config.STOPS_EVERY_RUN` -- no PII detector, a pattern
file that fails to load -- strict or not (:class:`PreflightRefused`,
decided 2026-11-05), so calling :meth:`~PdfReviewRunner.run` from a
notebook is held to what ``--run`` is.

An unexpected error in one document (5-12)
------------------------------------------
An exception the scans do not turn into a recorded error -- a bug, a
library failing on one file -- makes **that document an error row** and
the run goes on (decided 2026-11-02): ``incomplete_reasons`` is
``unexpected:<type name>`` -- the exception's type name only, never its
message, which can carry a path or text read from the document -- every
scan that was on is ``error`` (``not_run`` if it never opened), and the
audit's document record carries ``unexpected``. What it had written
stays -- the findings found on its pages are kept -- and every page it did
not reach gets a pages.csv row with ``in_scope`` False and ``skip_reason``
``unexpected``, so the document's row passes every ledger check. (Throwing
its rows away, as resume does for a cut-off document, would mean
rewriting the ledgers mid-run and losing findings already made.) Its
attachments already read keep their rows.

⚠️ **What still ends the run**: a ledger refusing a row (its own
consistency check), or a ledger or the audit failing to be written -- past
that the ledgers cannot be trusted. So does anything that is not an
``Exception`` (an interrupt, a crash). The audit records ``failed`` (or
``interrupted``) and the exception's type, the documents not yet written
are not in the ledgers, and resume (5-8) finishes the run.
"""
from __future__ import annotations

import dataclasses
import hashlib
import logging
import time
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Dict, List, Mapping, Optional, Tuple

from deid_lab.pdf.annotations import XFA_FORM, scan_annotations
from deid_lab.pdf.attachments import iter_attachments
from deid_lab.pdf.census import Census, take_census
from deid_lab.pdf.config import SCANS, STOPS_EVERY_RUN, PdfReviewConfig
from deid_lab.pdf.containers import ArchiveBudget
from deid_lab.pdf.coverage import not_scanned
from deid_lab.pdf.discover import PDF, UNREADABLE, UNSUPPORTED, PdfDiscovery, PdfUnit, \
    discover_pdfs
from deid_lab.pdf.document import PdfDocumentHandle, PdfOpenError
from deid_lab.pdf.facts import document_facts
from deid_lab.pdf.image_scan import ERROR as IMAGE_ERROR, INK_NO_TEXT, NOT_SCANNED, scan_image
from deid_lab.pdf.ledgers import (LEDGER_COLUMNS, LedgerWriter, not_scanned_cell, page_row,
                                  scan_errors_cell, skipped_page_row)
from deid_lab.pdf.memory import MemoryPolicy, peak_commit_bytes
from deid_lab.pdf.metadata import scan_metadata
from deid_lab.pdf.ocr_engines import OcrEngineCache
from deid_lab.pdf.outcome import (ATTACHED_NOT_PDF, CONTAINER, ERROR, NOT_RUN, RAN, UNEXPECTED,
                                  document_outcome, is_cut, scan_status)
from deid_lab.pdf.page_images import PAGE_IMAGES_DIR, write_page_image
from deid_lab.pdf.progress import HEARTBEAT_SECONDS, PdfReviewObserver, resolve_pdf_observer
from deid_lab.pdf.records import KIND_PDF, OK, SourceItem, SourceRecord
from deid_lab.pdf.resume import (ResumeRefused, ResumeState, done_subtree,
                                 fingerprint_digests, load_resume)
from deid_lab.pdf.review_audit import (ReviewAudit, document_record, page_record,
                                       run_end_record, run_resumed_record, run_start_record)
from deid_lab.pdf.scan import GLINER_FAILED, ScanError, ScanResult
from deid_lab.pdf.source import iter_documents
from deid_lab.pdf.text_layer import scan_text_layer
from deid_lab.pdf.workdir import WorkDir
from deid_lab.redaction.ocr_pii import PIIDetector
from deid_lab.runner.discovery import (ARCHIVE, NameFilter, apply_filters_and_selection,
                                       make_s3_client, parse_s3_uri)
from deid_lab.audit.logger import AUDIT_NAME
from deid_lab.utils.output_guard import refuse_if_in_git_repo
from deid_lab.utils.run_stamp import RUN_ID_RE, new_run_id, stamped

logger = logging.getLogger(__name__)

__all__ = ["PdfReviewPlan", "PdfReviewResult", "PdfReviewRunner"]

#: The label of a run, for an observer to show. Never a path.
RUN_LABEL = "PDF review"

#: The scans the page limit covers (Plan Rev. 10).
_LIMITED = ("image", "text_layer")

#: A document's verdict, for ``on_document_done`` -- or ERROR, CONTAINER for
#: a walked archive's own row (5-14), ATTACHED_NOT_PDF for an attached
#: non-PDF (5-15).
CLEAN, FINDINGS, INCOMPLETE = "clean", "findings", "incomplete"


class _InputFilter(NameFilter):
    """``path_filter`` at listing (#35), reporting without the input's name:
    :meth:`NameFilter.report` logs the listing's label, which is the input
    path whenever a filter is set."""

    def report(self, where: str) -> None:
        super().report("the input")


# ─────────────────────────────────────────────────────────────── the plan ──
@dataclass(frozen=True)
class PdfReviewPlan:
    """What a run would read: the discovery, narrowed by the selection.
    Inspectable before anything is opened; the keys are PHI (paths), the
    counts are not."""

    discovery: PdfDiscovery

    @property
    def units(self) -> Tuple[PdfUnit, ...]:
        return self.discovery.units

    @property
    def keys(self) -> Tuple[str, ...]:
        """The listed keys, in run order. Identities -- never print them."""
        return tuple(unit.key for unit in self.discovery.units)

    @property
    def is_empty(self) -> bool:
        return not self.discovery.units

    def counts(self) -> Dict[str, int]:
        """Counts only: what a tool may print."""
        kinds = Counter(unit.kind for unit in self.discovery.units)
        return {"listed": self.discovery.listed, "matched": self.discovery.matched,
                "not_pdf_or_archive": len(self.discovery.unrecognised),
                "units": len(self.discovery.units), "pdfs": kinds[PDF],
                "archives": kinds[ARCHIVE], "unsupported": kinds[UNSUPPORTED],
                "unreadable": kinds[UNREADABLE]}


# ───────────────────────────────────────────────────────────── the result ──
@dataclass(frozen=True)
class PdfReviewResult:
    """What a run came to, in counts. ``documents`` counts documents.csv
    rows -- PDFs, archives' own rows and refusals: ``complete`` +
    ``incomplete`` + ``containers`` + ``not_pdf_attachments`` of them.
    ``containers`` are walked archives' own rows (5-14) and
    ``not_pdf_attachments`` files attached to a PDF that are not PDFs (5-15,
    their names scanned, their contents not), each counted apart, so
    ``incomplete`` means documents that were not fully scanned; ``clean`` is
    among ``complete``;
    ``errors`` (among ``incomplete``) the rows that were refused, would not
    open, had a scan in error or an unexpected error; ``findings`` the
    finding rows per scan; ``pages_scanned`` the pages in scope of the
    documents that opened, ``pages_skipped`` those past the page limit.
    ``artifacts`` maps each ledger, the audit and the page-image folder to
    its **file name** in ``review_dir`` (no path)."""

    run_id: str
    documents: int
    complete: int
    incomplete: int
    clean: int
    errors: int
    findings: Mapping[str, int]
    pages_scanned: int
    pages_skipped: int
    page_images: int = 0
    containers: int = 0
    not_pdf_attachments: int = 0
    artifacts: Mapping[str, str] = field(default_factory=dict)
    #: The preflight's memory estimate for this config (check 14), and the
    #: process's peak commit at the end of the run -- measurements, not counts.
    memory_estimate_bytes: Optional[int] = None
    peak_commit_bytes: Optional[int] = None

    def counts(self) -> Dict[str, int]:
        """Every count, flat -- for the audit's ``run_end`` and a tool's output."""
        out = {"documents": self.documents, "complete": self.complete,
               "incomplete": self.incomplete, "clean": self.clean, "errors": self.errors,
               "containers": self.containers, "not_pdf_attachments": self.not_pdf_attachments,
               "pages_scanned": self.pages_scanned, "pages_skipped": self.pages_skipped,
               "page_images": self.page_images}
        out.update({f"findings_{which}": int(n) for which, n in self.findings.items()})
        return out


# ───────────────────────────────────────────────────────────── the runner ──
class PreflightRefused(Exception):
    """:meth:`PdfReviewRunner.run` will not start: the configuration has a
    preflight error in :data:`~deid_lab.pdf.config.STOPS_EVERY_RUN`. Names
    the checks (``checks``), never a path or a value."""

    def __init__(self, checks: Tuple[str, ...]):
        self.checks = tuple(checks)
        super().__init__("the PDF review was not started: stopped by preflight check(s) "
                         + ", ".join(self.checks))


class PdfReviewRunner:
    """Executes a :class:`~deid_lab.pdf.config.PdfReviewConfig`; see the
    module docstring.

    *detector* and *engines* stand in for the models a run would load (a
    patterns-only detector, a fake OCR engine cache) -- given, they are used
    as they are; *image_scanner* is :func:`~deid_lab.pdf.image_scan.scan_image`
    except in tests. *s3_client* is built from the config when an S3 input
    needs one. *run_id* is minted by
    :func:`~deid_lab.utils.run_stamp.new_run_id` when not given.
    """

    def __init__(self, cfg: PdfReviewConfig, observer: Optional[PdfReviewObserver] = None,
                 detector=None, engines: Optional[OcrEngineCache] = None, s3_client=None,
                 run_id: Optional[str] = None,
                 image_scanner: Callable[..., ScanResult] = scan_image):
        if cfg.resume:
            if run_id is not None and run_id != cfg.resume:
                raise ValueError("run_id must be the run resume names")
            run_id = cfg.resume
        run_id = run_id if run_id is not None else new_run_id()
        match = RUN_ID_RE.match(run_id) if isinstance(run_id, str) else None
        if match is None or match.group(1) != run_id:
            raise ValueError("run_id must be one minted by new_run_id()")
        self.cfg = cfg
        self.observer = resolve_pdf_observer(observer)
        self.run_id = run_id
        self.image_scanner = image_scanner
        self._detector = detector
        self._engines = engines
        self._s3_client = s3_client

    # ── the steps before the run: no model ──
    @property
    def s3_client(self):
        """The S3 client an S3 input is read with: the one given, or one built
        from the config's region, credentials and ``io_workers``. None locally."""
        if self.cfg.is_s3_input and self._s3_client is None:
            cfg = self.cfg
            self._s3_client = make_s3_client(
                region=cfg.aws_region, access_key=cfg.aws_access_key_id,
                secret_key=cfg.aws_secret_access_key, max_pool_connections=cfg.io_workers)
        return self._s3_client

    def discover(self) -> PdfReviewPlan:
        """Every PDF, archive and refusal under the input that ``exclude_dir``
        and ``path_filter`` let through. Opens nothing; loads no model."""
        cfg = self.cfg
        selection = cfg.selection()
        names = _InputFilter(selection["terms"], selection["require_all"])
        if cfg.is_s3_input:
            bucket, prefix = parse_s3_uri(cfg.input_path)
            found = discover_pdfs(prefix, bucket=bucket, s3_client=self.s3_client,
                                  exclude_dir=cfg.exclude_dir, name_filter=names,
                                  probe=cfg.probe_magic, io_workers=cfg.io_workers)
        else:
            found = discover_pdfs(cfg.input_path, exclude_dir=cfg.exclude_dir,
                                  name_filter=names, probe=cfg.probe_magic,
                                  io_workers=cfg.io_workers)
        plan = PdfReviewPlan(found)
        counts = plan.counts()
        self.observer.on_discovery_complete(
            pdfs=counts["pdfs"], archives=counts["archives"],
            unsupported=counts["unsupported"], unreadable=counts["unreadable"],
            unrecognised=counts["not_pdf_or_archive"])
        return plan

    def select(self, plan: PdfReviewPlan) -> PdfReviewPlan:
        """*plan* narrowed by the config's selection -- the path filter again,
        then the index settings -- in the listing's order (defect #30: the
        config's ``selection()`` is the only reader of those settings)."""
        selection = self.cfg.selection()
        keys = apply_filters_and_selection(
            list(plan.keys), tuple(selection["terms"]), selection["require_all"],
            selection["start_index"], selection["max_files"], selection["indices"])
        by_key = {unit.key: unit for unit in plan.units}
        return PdfReviewPlan(dataclasses.replace(
            plan.discovery, units=tuple(by_key[key] for key in keys)))

    def census(self, plan: PdfReviewPlan) -> Census:
        """Pages counted before the run (pdfium and pypdf only, no model), for
        the preflight's checks 15-19. On S3 only with ``census_s3``."""
        cfg = self.cfg
        return take_census(plan.discovery, review_dir=cfg.review_dir, s3_client=self.s3_client,
                           limits=cfg.archive_limits, count_pages=cfg.counts_pages,
                           run_id=self.run_id)

    # ── the run ──
    def _models(self):
        """The models, loaded once, here: called from :meth:`run` only."""
        cfg = self.cfg
        detector = self._detector
        if detector is None:
            detector = PIIDetector(custom_patterns_path=cfg.custom_pii_patterns,
                                   use_gliner=cfg.use_gliner,
                                   use_builtin_patterns=cfg.use_builtin_patterns,
                                   torch_threads=cfg.torch_threads)
        engines = self._engines if self._engines is not None else OcrEngineCache()
        return detector, engines, MemoryPolicy()

    def run(self, plan: PdfReviewPlan, *, census: Optional[Census] = None) -> PdfReviewResult:
        """Read every document of *plan*; see the module docstring. *census*
        is :meth:`census`'s result, for the audit and the progress total."""
        cfg = self.cfg
        started = time.perf_counter()
        review = refuse_if_in_git_repo(cfg.review_dir, what="the PDF review")
        stoppers = tuple(sorted({f.check for f in cfg.validate().errors} & STOPS_EVERY_RUN))
        if stoppers:
            raise PreflightRefused(stoppers)
        resumed = None
        if cfg.resume:
            # Refused -- nothing written -- when anything that affects results changed.
            resumed = load_resume(review, self.run_id,
                                  fingerprint_digests(cfg, plan.keys))
        state = _Pass(self, review, started, resumed)
        with ReviewAudit(review, self.run_id) as audit:
            if resumed is None:
                audit.write(run_start_record(cfg, unit_keys=plan.keys, census=census))
            else:
                audit.write(run_resumed_record(self.run_id,
                                               documents_done=len(resumed.done),
                                               documents_redone=resumed.redone))
            state.audit = _Guarded(audit)
            try:
                detector, engines, policy = self._models()
                state.models(detector, engines, policy)
                if resumed is not None:
                    resumed.discard_unfinished()
                with WorkDir(review, self.run_id) as work, \
                        LedgerWriter(review, self.run_id,
                                     done=None if resumed is None else resumed.done) as writer:
                    state.work, state.ledgers = work, _Guarded(writer)
                    pages = None
                    if census is not None and census.counted:
                        pages = census.pages(cfg.max_pages_per_document)
                    self.observer.on_run_start(documents=len(plan.units), pages=pages,
                                               label=RUN_LABEL)
                    for item in iter_documents(plan.discovery, work=work,
                                               s3_client=self.s3_client,
                                               limits=cfg.archive_limits,
                                               budget_for=state.budget_for):
                        state.item(item)
            except BaseException as exc:
                cause = exc.cause if isinstance(exc, _StopsTheRun) else exc
                ended = "interrupted" if isinstance(cause, KeyboardInterrupt) else "failed"
                audit.write(run_end_record(ended, counts=state.counts(),
                                           elapsed_seconds=time.perf_counter() - started,
                                           error_type=type(cause).__name__))
                logger.error("PDF review %s after %d document(s) (%s)", ended,
                             state.totals["documents"], type(cause).__name__)
                if cause is exc:
                    raise
                raise cause from None
            result = dataclasses.replace(state.result(),
                                         memory_estimate_bytes=cfg.memory_estimate_bytes(),
                                         peak_commit_bytes=peak_commit_bytes())
            end = run_end_record("completed", counts=result.counts(),
                                 elapsed_seconds=time.perf_counter() - started)
            end["engine_start_seconds"] = round(engines.start_seconds, 3) \
                if hasattr(engines, "start_seconds") else None
            end["memory_estimate_bytes"] = result.memory_estimate_bytes
            end["peak_commit_bytes"] = result.peak_commit_bytes
            audit.write(end)
        elapsed = time.perf_counter() - started
        self.observer.on_finish(documents=result.documents, complete=result.complete,
                                incomplete=result.incomplete, errors=result.errors,
                                elapsed=elapsed)
        logger.info("PDF review: %d document(s), %d complete, %d clean, %d incomplete, "
                    "%d error(s), %d archive row(s), %d attached non-PDF(s), %d page(s) in "
                    "%.1f s", result.documents, result.complete, result.clean,
                    result.incomplete, result.errors, result.containers,
                    result.not_pdf_attachments, result.pages_scanned, elapsed)
        return result


# ──────────────────────────────────────────────────── one pass of a run ──
@dataclass(frozen=True)
class _Parent:
    """The PDF whose attachments are being read: its row's index, its chain."""

    index: int
    chain: Tuple[str, ...]


class _StopsTheRun(Exception):
    """A ledger or the audit failed -- refused a row, or could not be
    written: the run cannot go on. Carries the exception (``cause``), which
    :meth:`PdfReviewRunner.run` records and raises again."""

    def __init__(self, cause: BaseException):
        super().__init__(type(cause).__name__)
        self.cause = cause


class _Guarded:
    """The ledger writer or the audit, with whatever its methods raise
    turned into :class:`_StopsTheRun` -- so that one document's handler
    never takes a failing ledger for that document's own error."""

    def __init__(self, target):
        self._target = target

    def __getattr__(self, name):
        attribute = getattr(self._target, name)
        if not callable(attribute):
            return attribute

        def guarded(*args, **kwargs):
            try:
                return attribute(*args, **kwargs)
            except Exception as exc:  # noqa: BLE001 -- every failure stops the run
                raise _StopsTheRun(exc) from exc

        return guarded


@dataclass
class _Progress:
    """How far one document got -- what an unexpected error leaves to record."""

    index: int
    started: float
    announced: bool = False                 # on_document_start sent
    sha256: Optional[str] = None
    opened: bool = False
    facts: object = None
    page_count: Optional[int] = None
    pages_written: set = field(default_factory=set)
    nested: int = 0
    budget_before: Optional[int] = None
    threads: set = field(default_factory=set)


def _labelled(rows) -> int:
    return sum(1 for row in rows if row.get("label") not in (None, ""))


def _file_sha256(payload) -> str:
    digest = hashlib.sha256()
    if payload.data is not None:
        digest.update(payload.data)
    else:
        with open(payload.path, "rb") as fh:
            for chunk in iter(lambda: fh.read(1 << 20), b""):
                digest.update(chunk)
    return digest.hexdigest()


class _Pass:
    """The state of one run: the open files, the next index, the totals."""

    def __init__(self, runner: PdfReviewRunner, review: Path, started: float,
                 resumed: Optional[ResumeState] = None):
        self.runner = runner
        self.resumed = resumed
        self.cfg = runner.cfg
        self.observer = runner.observer
        self.review = review
        self.started = started
        self.audit = None
        self.ledgers: Optional[LedgerWriter] = None
        self.work: Optional[WorkDir] = None
        self.detector = self.engines = self.policy = None
        self.on = self.cfg.scans()
        self.off = [name for name, enabled in self.on.items() if not enabled]
        self.limits = self.cfg.archive_limits
        self.next_index = 1
        self.totals: Counter = Counter()
        self.findings: Counter = Counter({which: 0 for which in SCANS})
        self._budget: Tuple[Optional[str], Optional[ArchiveBudget]] = (None, None)
        self._beat = started

    def models(self, detector, engines, policy) -> None:
        self.detector, self.engines, self.policy = detector, engines, policy

    # ── budgets: one per listed key ──
    def budget_for(self, key: str) -> ArchiveBudget:
        """The listed key's byte budget, shared by its archive walk and every
        attachment read under it. Items come in unit order, so one at a time."""
        held_key, budget = self._budget
        if held_key != key or budget is None:
            budget = ArchiveBudget(self.limits)
            self._budget = (key, budget)
        return budget

    # ── counts ──
    def counts(self) -> Dict[str, int]:
        out = {key: int(self.totals[key]) for key in (
            "documents", "complete", "incomplete", "clean", "errors", "containers",
            "not_pdf_attachments", "pages_scanned", "pages_skipped", "page_images")}
        out.update({f"findings_{which}": int(self.findings[which]) for which in SCANS})
        return out

    def result(self) -> PdfReviewResult:
        run_id = self.runner.run_id
        artifacts = {name: stamped(run_id, f"{name}.csv") for name in LEDGER_COLUMNS}
        artifacts["audit"] = stamped(run_id, AUDIT_NAME)
        folder = stamped(run_id, PAGE_IMAGES_DIR)
        if (self.review / folder).is_dir():
            artifacts["page_images"] = folder
        t = self.totals
        return PdfReviewResult(
            run_id=run_id, documents=t["documents"], complete=t["complete"],
            incomplete=t["incomplete"], clean=t["clean"], errors=t["errors"],
            findings=dict(self.findings), pages_scanned=t["pages_scanned"],
            pages_skipped=t["pages_skipped"], page_images=t["page_images"],
            containers=t["containers"], not_pdf_attachments=t["not_pdf_attachments"],
            artifacts=artifacts)

    # ── one record ──
    def item(self, item: SourceItem, parent: Optional[_Parent] = None) -> None:
        """One record's row -- and, for a PDF, its scans and attachments. An
        exception in it that is not the ledgers' or the audit's makes it an
        error row (:meth:`_unexpected`); the run goes on."""
        record = item.record
        if self._skip_done(record):
            return
        progress = _Progress(self._new_index(), time.perf_counter())
        try:
            if record.kind == KIND_PDF and record.status == OK and item.payload is not None:
                self.document(item, parent, progress)
            else:
                self._announce(progress, 0)
                self.refusal(record, parent, index=progress.index, started=progress.started)
        except _StopsTheRun:
            raise
        except Exception as exc:  # noqa: BLE001 -- recorded by type name; the run goes on
            self._unexpected(record, parent, progress, exc)

    def _announce(self, progress: _Progress, pages_to_scan: int) -> None:
        progress.announced = True
        self.observer.on_document_start(index=progress.index, pages_to_scan=pages_to_scan)

    def _skip_done(self, record: SourceRecord) -> bool:
        """Resuming: when the record about to get the next index is a done
        document, skip its whole subtree -- indexes kept, the byte budget its
        attachments spent charged again, its rows counted -- and say so."""
        index = self.next_index
        subtree = done_subtree(self.resumed, index)
        if not subtree:
            return False
        rows = self.resumed.rows
        if rows[index]["identity"] not in (record.identity, "'" + record.identity):
            raise ResumeRefused("the documents of the run to resume are not this listing's: "
                                "resume with the same input")
        budget = self.budget_for(record.chain[0])
        budget.charge(self.resumed.attachment_bytes.get(index, 0))
        if self.resumed.budget_exhausted.get(index):
            budget.exhausted = True
        for done in subtree:
            self._count_done_row(done, rows[done])
        self.next_index = self.resumed.subtree_end[index] + 1
        return True

    def _count_row(self, *, complete: bool, clean: bool, error: bool, reasons) -> str:
        """Count one documents.csv row and return its verdict for the
        observer. A row whose one reason is ``container`` (5-14) or
        ``attached_not_pdf`` (5-15) is counted apart: not complete, not
        incomplete, not clean, not an error."""
        self.totals["documents"] += 1
        if tuple(reasons) == (CONTAINER,):
            self.totals["containers"] += 1
            return CONTAINER
        if tuple(reasons) == (ATTACHED_NOT_PDF,):
            self.totals["not_pdf_attachments"] += 1
            return ATTACHED_NOT_PDF
        self.totals["complete"] += complete
        self.totals["incomplete"] += not complete
        self.totals["clean"] += clean
        self.totals["errors"] += error
        if error:
            return ERROR
        if clean:
            return CLEAN
        return FINDINGS if complete else INCOMPLETE

    def _count_done_row(self, index: int, row: Mapping[str, str]) -> None:
        reasons = row["incomplete_reasons"].split(";") if row["incomplete_reasons"] else []
        statuses = [row[f"{c}_status"] for c in ("image", "text", "metadata", "annotations")]
        error = (row["source_status"] != OK or row["open_status"] not in ("", OK)
                 or "too_large" in reasons or ERROR in statuses
                 or any(r.startswith(f"{UNEXPECTED}:") for r in reasons))
        self._count_row(complete=row["complete"] == "True", clean=row["clean"] == "True",
                        error=error, reasons=reasons)
        self.totals["pages_scanned"] += int(row["pages_in_scope"] or 0) \
            if row["open_status"] == OK else 0
        self.totals["pages_skipped"] += int(row["pages_skipped_by_limit"] or 0)
        for which, column in (("image", "image_findings"), ("text_layer", "text_findings"),
                              ("metadata", "metadata_findings"),
                              ("annotations", "annotation_findings")):
            self.findings[which] += int(row[column] or 0)
        folder = self.review / stamped(self.runner.run_id, PAGE_IMAGES_DIR)
        if folder.is_dir():
            self.totals["page_images"] += len(list(folder.glob(f"{index}_p*.png")))

    def _new_index(self) -> int:
        index = self.next_index
        self.next_index += 1
        return index

    def _base_row(self, index: int, record: SourceRecord,
                  parent: Optional[_Parent]) -> Dict[str, object]:
        if len(record.chain) == 1:
            container = ""
        elif parent is not None and len(record.chain) == len(parent.chain) + 1:
            container = "attachment"
        else:
            container = "archive"
        row: Dict[str, object] = dict.fromkeys(LEDGER_COLUMNS["documents"][:-1])
        row.update(doc_index=index, identity=record.identity, kind=record.kind,
                   container=container, parent_index=parent.index if parent else None,
                   depth=len(record.chain) - 1, source_status=record.status,
                   size=record.size, nested_documents=0)
        return row

    def _finish_row(self, row: Dict[str, object], *, index: int, statuses: Mapping[str, str],
                    findings: Mapping[str, int], outcome, error: bool,
                    seconds: float, error_kinds: Mapping[str, list], details: List[str],
                    record: SourceRecord, threads=None, spent: int = 0,
                    exhausted: bool = False, unexpected: Optional[str] = None) -> None:
        """Statuses, findings, the outcome -- then audit the row, write it,
        count it and tell the observer. The audit record comes first, so a
        row on disk always has the budget its attachments spent in the audit
        (what resume charges again). *unexpected* is the type name of the
        exception that stopped the document (5-12), for the audit."""
        for which in SCANS:
            column = {"image": "image", "text_layer": "text", "metadata": "metadata",
                      "annotations": "annotations"}[which]
            row[f"{column}_status"] = statuses[which]
            found = {"image": "image_findings", "text_layer": "text_findings",
                     "metadata": "metadata_findings",
                     "annotations": "annotation_findings"}[which]
            row[found] = None if statuses[which] == NOT_RUN else int(findings.get(which, 0))
        known = [row[c] for c in ("image_findings", "text_findings", "metadata_findings",
                                  "annotation_findings") if row[c] is not None]
        row["findings_total"] = sum(known) if known else None
        row.update(complete=outcome.complete, incomplete_reasons=outcome.incomplete_reasons,
                   clean=outcome.clean)
        audited = document_record(
            index, statuses=statuses, error_kinds=error_kinds, details=details,
            torch_threads_seen=threads, seconds=round(seconds, 3),
            source_status=record.status, names=record.chain, attachment_bytes=spent)
        audited["budget_exhausted"] = bool(exhausted)
        audited["unexpected"] = unexpected
        self.audit.write(audited)
        self.ledgers.document(row)
        total = int(row["findings_total"] or 0)
        verdict = self._count_row(complete=outcome.complete, clean=outcome.clean, error=error,
                                  reasons=outcome.incomplete_reasons)
        for which in SCANS:
            if statuses[which] != NOT_RUN:
                self.findings[which] += int(findings.get(which, 0))
        self.observer.on_document_done(index=index, status=verdict,
                                       complete=outcome.complete, findings=total)

    def refusal(self, record: SourceRecord, parent: Optional[_Parent], *, index: int,
                started: float, too_large: bool = False, open_error=None,
                sha256: Optional[str] = None) -> None:
        """A row for a record that was never scanned: a source refusal, an
        archive's own summary, a file over the size limit, one that would
        not open."""
        row = self._base_row(index, record, parent)
        row["sha256"] = sha256
        if open_error is not None:
            row["open_status"] = open_error.kind.value
        statuses = {which: scan_status(self.on[which], False, 0, (), False) for which in SCANS}
        outcome = document_outcome(statuses=statuses, findings=0, scans_off=self.off,
                                   open_error=open_error.kind if open_error else None,
                                   too_large=too_large, source_status=record.status,
                                   kind=record.kind)
        error = (record.status != OK or too_large or open_error is not None)
        details = [open_error.detail] if open_error is not None else []
        self._finish_row(row, index=index, statuses=statuses, findings={}, outcome=outcome,
                         error=error, seconds=time.perf_counter() - started,
                         error_kinds={}, details=details, record=record)

    def document(self, item: SourceItem, parent: Optional[_Parent],
                 progress: _Progress) -> None:
        """A PDF: open it, scan it, read its attachments, write its row."""
        record, payload = item.record, item.payload
        index, started = progress.index, progress.started
        if len(record.chain) == 1 and record.size is not None \
                and record.size > self.limits.max_member_bytes:
            self._announce(progress, 0)
            self.refusal(record, parent, index=index, too_large=True, started=started)
            return
        progress.sha256 = sha256 = _file_sha256(payload)
        source = payload.data if payload.data is not None else payload.path
        try:
            handle = PdfDocumentHandle.open(source)
        except PdfOpenError as exc:
            self._announce(progress, 0)
            self.refusal(record, parent, index=index, open_error=exc, sha256=sha256,
                         started=started)
            return
        with handle:
            progress.opened = True
            self._scan(handle, record, parent, progress)

    def _scan(self, handle: PdfDocumentHandle, record: SourceRecord,
              parent: Optional[_Parent], progress: _Progress) -> None:
        cfg, on, writer = self.cfg, self.on, self.ledgers
        index, sha256, started = progress.index, progress.sha256, progress.started
        identity = record.identity
        progress.page_count = count = handle.page_count
        progress.facts = facts = document_facts(handle)
        limit = cfg.max_pages_per_document
        in_scope = count if limit is None else min(count, limit)
        cut = is_cut(count, limit)
        self._announce(progress, in_scope)

        errors: Dict[str, List[ScanError]] = {which: [] for which in SCANS}
        findings: Counter = Counter()
        page_errors: Counter = Counter()
        threads = progress.threads
        annotations_by_page: Counter = Counter()

        if on["metadata"]:
            got = scan_metadata(handle, self.detector, batch_size=cfg.text_batch_size)
            writer.scan_rows("metadata", index, identity, got.rows)
            errors["metadata"].extend(got.errors)
            findings["metadata"] += _labelled(got.rows)
        if on["annotations"]:
            got = scan_annotations(handle, self.detector, batch_size=cfg.text_batch_size)
            writer.scan_rows("annotations", index, identity, got.rows)
            errors["annotations"].extend(got.errors)
            findings["annotations"] += _labelled(got.rows)
            annotations_by_page.update(row["page_number"] for row in got.rows
                                       if row.get("label") not in (None, ""))

        for number in range(1, count + 1):
            page = facts.pages[number - 1]
            width, height = page.size_pt if page.size_pt else (None, None)
            geometry = dict(width_pt=width, height_pt=height, rotate=page.rotate)
            annotation_findings = annotations_by_page[number] if on["annotations"] else None
            if number > in_scope:
                writer.page(skipped_page_row(index, identity, number,
                                             annotation_findings=annotation_findings,
                                             **geometry))
                progress.pages_written.add(number)
                self.totals["pages_skipped"] += 1
                continue
            timings: Dict[str, float] = {}
            page_started = time.perf_counter()

            text, text_status, text_errors, text_rows = None, NOT_RUN, (), ()
            if on["text_layer"]:
                t0 = time.perf_counter()
                got = scan_text_layer(handle, self.detector, pages=[number],
                                      batch_size=cfg.text_batch_size)
                timings["text_seconds"] = round(time.perf_counter() - t0, 3)
                text_rows, text_errors = got.rows, got.errors
                counts = got.read_counts
                if counts.get("page_errors"):
                    text_status = ERROR
                else:
                    text_status = RAN
                    text = {"lines": counts["lines"], "chars": counts["chars"],
                            "findings": _labelled(text_rows),
                            "hidden_layer_lines": counts["hidden_layer_lines"],
                            "hidden_layer_unknown_lines": counts["hidden_layer_unknown_lines"]}

            image, image_status, image_errors, image_rows = None, NOT_RUN, (), ()
            if on["image"]:
                t0 = time.perf_counter()
                got = self.runner.image_scanner(
                    handle, self.detector, self.engines, pages=[number], dpi=cfg.dpi,
                    detect_all_text=cfg.detect_all_text, lean=cfg.lean,
                    memory_policy=self.policy, batch_size=cfg.batch_size,
                    on_page=self._page_image_hook(index))
                timings["image_seconds"] = round(time.perf_counter() - t0, 3)
                image_rows = got.rows
                image_errors = tuple(e for e in got.errors if e.page_number in (number, None))
                image = next((dict(r) for r in got.pages if r["page_number"] == number), None)
                if image is None:
                    raise RuntimeError("the image scan returned no row for the page asked for")
                timings.update({k: v for k, v in image.items()
                                if k.endswith("_seconds") and v not in (None, "")})
                image_status = ERROR if image["image_state"] in (IMAGE_ERROR, NOT_SCANNED) \
                    else RAN
                if image.get("torch_threads") not in (None, ""):
                    threads.add(image["torch_threads"])

            # The page's row is built before anything of the page is written,
            # so its scan rows are never on disk without it (5-12).
            row = page_row(index, identity, number, image_status=image_status,
                           text_status=text_status, image=image, image_errors=image_errors,
                           text=text, text_errors=text_errors,
                           annotation_findings=annotation_findings, **geometry)
            writer.scan_rows("image", index, identity, image_rows)
            writer.scan_rows("text_layer", index, identity, text_rows)
            findings["image"] += _labelled(image_rows)
            findings["text_layer"] += _labelled(text_rows)
            errors["image"].extend(image_errors)
            errors["text_layer"].extend(text_errors)
            page_errors["image"] += image_status == ERROR
            page_errors["text_layer"] += text_status == ERROR

            writer.page(row)
            progress.pages_written.add(number)
            timings["page_seconds"] = round(time.perf_counter() - page_started, 3)
            self.audit.write(page_record(index, number, timings))
            self.totals["pages_scanned"] += 1
            state = image["image_state"] if image is not None else NOT_SCANNED
            self.observer.on_page_done(index=index, page_number=number,
                                       pages_to_scan=in_scope, state=state)
            self._heartbeat()

        places = not_scanned(handle, attachments_scanned=True)
        here = _Parent(index, record.chain)
        budget = self.budget_for(record.chain[0])
        progress.budget_before = before = budget.used
        for child in iter_attachments(handle, chain=record.chain, positions=record.positions,
                                      work=self.work, budget=budget):
            self.item(child, here)
            progress.nested += 1
        nested = progress.nested
        spent = budget.used - before

        statuses = {which: scan_status(on[which], True, page_errors[which], errors[which],
                                       cut and which in _LIMITED) for which in SCANS}
        outcome = document_outcome(
            statuses=statuses, findings=sum(findings[s] for s in SCANS if on[s]),
            scan_errors=errors, page_errors=page_errors, scans_off=self.off,
            problems=handle.problems, source_status=record.status)
        kinds = {getattr(e, "kind", e) for which in SCANS for e in errors[which]}
        row = self._base_row(index, record, parent)
        row.update(sha256=sha256, open_status=OK, pdf_version=facts.pdf_version,
                   encrypted=facts.encrypted, form_type=facts.form_type, page_count=count,
                   page_limit=limit, **writer.page_tallies(index),
                   gliner_failed=GLINER_FAILED in kinds, scan_errors=scan_errors_cell(errors),
                   xfa_form=XFA_FORM in kinds or facts.form_type.startswith("xfa"),
                   not_scanned=not_scanned_cell(places), nested_documents=nested)
        details = [e.detail for which in SCANS for e in errors[which]]
        details += [p.detail for p in handle.problems]
        self._finish_row(row, index=index, statuses=statuses, findings=findings,
                         outcome=outcome, error=ERROR in statuses.values(),
                         seconds=time.perf_counter() - started,
                         error_kinds={which: errors[which] for which in SCANS if errors[which]},
                         details=details, record=record,
                         threads=max(threads) if threads else None, spent=spent,
                         exhausted=budget.exhausted)

    def _unexpected(self, record: SourceRecord, parent: Optional[_Parent],
                    progress: _Progress, exc: Exception) -> None:
        """The error row of a document an unexpected exception stopped (5-12):
        what it wrote stays; each page it did not reach gets a row
        (``skip_reason`` ``unexpected``, or ``page_limit`` past the limit);
        each scan that was on is ``error`` if it opened. The exception's type
        name is recorded -- never its message."""
        name = type(exc).__name__
        index, writer = progress.index, self.ledgers
        logger.error("PDF review: document %d stopped by an unexpected %s; it is recorded "
                     "as an error and the run goes on", index, name)
        if not progress.announced:
            self._announce(progress, 0)
        identity = record.identity
        limit = self.cfg.max_pages_per_document
        pages = getattr(progress.facts, "pages", None)
        for number in range(1, (progress.page_count or 0) + 1):
            if number in progress.pages_written:
                continue
            self._drop_page_image(index, number)
            page = pages[number - 1] if pages is not None and number <= len(pages) else None
            size = page.size_pt if page is not None and page.size_pt else (None, None)
            geometry = dict(width_pt=size[0], height_pt=size[1],
                            rotate=page.rotate if page is not None else None)
            if limit is not None and number > limit:
                writer.page(skipped_page_row(index, identity, number, **geometry))
                self.totals["pages_skipped"] += 1
            else:
                writer.page(page_row(index, identity, number, image_status=NOT_RUN,
                                     text_status=NOT_RUN, in_scope=False,
                                     skip_reason=UNEXPECTED, **geometry))
        statuses = {which: ERROR if progress.opened and self.on[which] else NOT_RUN
                    for which in SCANS}
        findings = writer.scan_findings(index)
        outcome = document_outcome(statuses=statuses, findings=sum(findings.values()),
                                   scans_off=self.off, source_status=record.status,
                                   unexpected=name)
        row = self._base_row(index, record, parent)
        row["sha256"] = progress.sha256
        if progress.opened:
            facts = progress.facts
            row.update(open_status=OK, page_count=progress.page_count,
                       page_limit=limit if progress.page_count is not None else None,
                       nested_documents=progress.nested)
            if progress.page_count is not None:
                row.update(writer.page_tallies(index))
            if facts is not None:
                row.update(pdf_version=facts.pdf_version, encrypted=facts.encrypted,
                           form_type=facts.form_type)
        budget = self.budget_for(record.chain[0])
        spent = 0 if progress.budget_before is None else budget.used - progress.budget_before
        self._finish_row(row, index=index, statuses=statuses, findings=findings,
                         outcome=outcome, error=True,
                         seconds=time.perf_counter() - progress.started, error_kinds={},
                         details=[f"{UNEXPECTED}: {name}"], record=record,
                         threads=max(progress.threads) if progress.threads else None,
                         spent=spent, exhausted=budget.exhausted, unexpected=name)

    def _drop_page_image(self, index: int, number: int) -> None:
        """The page image of a page that has no row of its own -- the image
        scan drew it before the document was stopped -- is removed."""
        image = self.review / stamped(self.runner.run_id, PAGE_IMAGES_DIR) / \
            f"{index}_p{number}.png"
        if image.is_file():
            image.unlink()
            self.totals["page_images"] -= 1

    def _page_image_hook(self, index: int):
        """The image scan's per-page hook: a page image when one is asked for."""
        if not self.cfg.write_page_images:
            return None
        cfg, runner = self.cfg, self.runner

        def hook(page_image, row, rows) -> None:
            rotations = [r for r in str(row.get("scan_rotations") or "").split(";") if r]
            written = write_page_image(
                page_image.pixels, rows, review_dir=self.review, run_id=runner.run_id,
                doc_index=index, page_number=page_image.page_number,
                flagged=row.get("flagged") is True,
                first_rotation=int(rotations[0]) if rotations else 0,
                ink_no_text=row.get("image_state") == INK_NO_TEXT,
                detect_all_text=cfg.detect_all_text)
            self.totals["page_images"] += written is not None

        return hook

    def _heartbeat(self) -> None:
        now = time.perf_counter()
        if now - self._beat >= HEARTBEAT_SECONDS:
            self._beat = now
            self.observer.on_heartbeat(done_pages=self.totals["pages_scanned"],
                                       elapsed=now - self.started)
