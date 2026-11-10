"""What the PDF review's command line does -- a dry run, or the run -- as counts.

PDF pipeline, Phase 6-1. These lived in ``tools/pdf_review.py`` through
Phase 5, where :mod:`deid_lab.cli` could not import them; moved here
unchanged so ``deid-lab pdf-review`` (6-3) and the notebook (6-4) call the
same code. Each takes a :class:`~deid_lab.pdf.config.PdfReviewConfig` and
returns a dict of **counts only** -- never a path, a file name or anything
read from a document -- and :func:`format_counts` turns one into the text a
terminal shows.

:func:`dry_run`
    The preflight, discovery, selection and census -- every selected
    document opened with pdfium and pypdf to count its pages (on S3 only
    with ``census_s3``) -- and :func:`predict`'s "before scanning" counts.
    Loads no model and scans nothing. With *attachments*, every document is
    read a second time for its attached files (:func:`count_attachments`);
    with *ledgers*, the six ledgers are written, headers only, and removed
    (:func:`write_empty_ledgers`). It writes no audit: an audit in the
    review folder is what a resume looks for.

:func:`review`
    The same steps, then :meth:`~deid_lab.pdf.runner.PdfReviewRunner.run`:
    the models load once it starts. Three preflight errors stop it whether
    or not ``strict`` is set (:data:`~deid_lab.pdf.config.STOPS_EVERY_RUN`);
    any other error stops it only under ``strict``. A stopped run says which
    check stopped it (``stopped_by``); a refused resume says which setting
    changed (``refused``), never its value.
"""
from __future__ import annotations

import csv
import os
from collections import Counter

from deid_lab.pdf.attachments import iter_attachments
from deid_lab.pdf.config import PdfReviewConfig
from deid_lab.pdf.containers import ArchiveBudget
from deid_lab.pdf.coverage import not_scanned
from deid_lab.pdf.discover import PdfDiscovery
from deid_lab.pdf.document import PdfDocumentHandle, PdfOpenError
from deid_lab.pdf.ledgers import ENCODING, LEDGER_COLUMNS, LedgerWriter
from deid_lab.pdf.outcome import document_outcome, is_cut, scan_status
from deid_lab.pdf.records import KIND_PDF, OK
from deid_lab.pdf.resume import ResumeRefused
from deid_lab.pdf.review_audit import environment, run_start_record
from deid_lab.pdf.runner import PdfReviewRunner
from deid_lab.pdf.source import iter_documents
from deid_lab.pdf.workdir import WorkDir
from deid_lab.utils.run_stamp import new_run_id

__all__ = ["count_attachments", "dry_run", "format_counts", "predict", "review",
           "write_empty_ledgers"]


def _input_is_listable(cfg: PdfReviewConfig) -> bool:
    return cfg.is_s3_input or bool(cfg.input_path and os.path.isdir(cfg.input_path))


#: Preflight errors that leave no usable review folder for the census's
#: work files.
_NO_WORK_FOLDER = {"review-dir-in-repository", "no-review-dir", "review-dir-is-s3"}


def dry_run(cfg: PdfReviewConfig, *, s3_client=None, attachments: bool = False,
            ledgers: bool = False) -> dict:
    """The preflight report and the counts, as a dict. Nothing scanned.

    The census runs when the input can be listed and the review folder can
    hold its work files; the report then includes checks 15-19. With
    *attachments*, every counted document's attachments too (a second read).
    With *ledgers*, the six ledgers are written -- headers only -- and
    removed again (:func:`write_empty_ledgers`), when the review folder can
    hold them.
    """
    report = cfg.validate()
    counts: dict = {"report": report, "fingerprint": cfg.fingerprint(),
                    "environment": _environment(),
                    "ledgers": {name: len(columns) for name, columns in LEDGER_COLUMNS.items()}}
    no_work_folder = bool(_NO_WORK_FOLDER & {f.check for f in report.errors})
    if ledgers and not no_work_folder:
        counts["ledgers_written"] = write_empty_ledgers(cfg.review_dir)
    if not _input_is_listable(cfg) or no_work_folder:
        return counts
    runner = PdfReviewRunner(cfg, s3_client=s3_client)
    found = runner.discover()
    chosen = runner.select(found)
    counts["discovery"] = _discovery_counts(found)
    counts["selected"] = dict(sorted(Counter(u.kind for u in chosen.units).items()))
    counts["selected"]["units"] = len(chosen.units)
    census = runner.census(chosen)
    counts["report"] = cfg.validate(census=census)
    counts["audit_run_start"] = sorted(
        run_start_record(cfg, unit_keys=chosen.keys, census=census))
    if census.counted:
        limit = cfg.max_pages_per_document
        valid = isinstance(limit, int) and not isinstance(limit, bool) and limit >= 1
        counts["census"] = census.counts(limit if valid else None)
        counts["before_scanning"] = predict(cfg, census, limit if valid else None)
        if attachments:
            counts["attachments"], counts["not_scanned"] = count_attachments(
                cfg, chosen.discovery, s3_client=runner.s3_client)
    return counts


def _discovery_counts(found) -> dict:
    return {"listed": found.discovery.listed, "matched": found.discovery.matched,
            "not_pdf_or_archive": len(found.discovery.unrecognised),
            **{f"units_{kind}": n
               for kind, n in sorted(Counter(u.kind for u in found.units).items())}}


def review(cfg: PdfReviewConfig, *, s3_client=None, observer=None) -> dict:
    """The run (``--run``): discover, select, census, preflight -- then, unless
    ``strict`` and the preflight has an error, the run itself. Counts only:
    the report, the discovery and selection, the census, the run's counts
    and the files it wrote, by name under its run ID."""
    runner = PdfReviewRunner(cfg, observer=observer, s3_client=s3_client)
    out: dict = {"report": cfg.validate(), "fingerprint": cfg.fingerprint(),
                 "environment": _environment()}
    errors = {f.check for f in out["report"].errors}
    stop = set(cfg.run_stoppers(out["report"])) | (_NO_WORK_FOLDER & errors)
    if not _input_is_listable(cfg):
        stop |= errors
    if stop:
        out["stopped_by"] = sorted(stop)
        return out
    found = runner.discover()
    chosen = runner.select(found)
    out["discovery"] = _discovery_counts(found)
    out["selected"] = {"units": len(chosen.units)}
    census = runner.census(chosen)
    out["report"] = cfg.validate(census=census)
    if census.counted:
        limit = cfg.max_pages_per_document
        valid = isinstance(limit, int) and not isinstance(limit, bool) and limit >= 1
        out["census"] = census.counts(limit if valid else None)
    if cfg.run_stoppers(out["report"]):
        out["stopped_by"] = list(cfg.run_stoppers(out["report"]))
        return out
    try:
        result = runner.run(chosen, census=census)
    except ResumeRefused as refused:              # names settings, never values
        out["refused"] = str(refused)
        return out
    out["run"] = result.counts()
    out["memory"] = (result.memory_estimate_bytes, result.peak_commit_bytes)
    out["run_id"] = result.run_id
    out["artifacts"] = dict(result.artifacts)
    return out


def _environment() -> dict:
    """What the run's audit records about the machine (5-7), flattened for
    printing: versions, thread settings, the memory free. No model loaded."""
    env = environment()
    flat = {key: value for key, value in env["versions"].items()
            if key != "opencv_distributions"}
    flat["opencv_distributions"] = ", ".join(
        f"{name} {version}" for name, version in env["versions"]["opencv_distributions"].items())
    flat.update(env["threads"])
    available = env["memory_available_bytes"]
    flat["memory_available_gb"] = None if available is None else round(available / 1e9, 1)
    return flat


#: The work folder of the ledgers dry run, beside the census's.
_LEDGERS_SUFFIX = "_ledgers"


def write_empty_ledgers(review_dir) -> dict:
    """Write the run's six ledgers the way the run will -- each created with
    its header, under a fresh run ID -- in a work folder under *review_dir*,
    read each back, and remove the folder. ``{ledger: columns in its
    header}``. Raises if a file does not hold exactly its header."""
    run_id = new_run_id()
    written = {}
    with WorkDir(review_dir, f"{run_id}{_LEDGERS_SUFFIX}") as work:
        with LedgerWriter(work.root, run_id) as writer:
            paths = dict(writer.paths)
        for name, path in paths.items():
            with open(path, encoding=ENCODING, newline="") as handle:
                rows = list(csv.reader(handle))
            if rows != [list(LEDGER_COLUMNS[name])]:
                raise RuntimeError(f"the {name} ledger was not created as its header alone")
            written[name] = len(rows[0])
    return written


#: The work folder of the attachment count, beside the census's.
_ATTACHMENTS_SUFFIX = "_attachments"


def count_attachments(cfg: PdfReviewConfig, chosen: PdfDiscovery, *, s3_client=None):
    """``(attachments, not_scanned)``: every selected document opened, its
    attached files read as the run will, counted as ``<kind>_<status>``
    (plus ``documents_read``), and the places no scan reads, summed.

    Each listed key has one byte budget, shared by its archive walk and the
    attachments read under it, as in the run.
    """
    limits = cfg.archive_limits
    found: Counter = Counter()
    places: Counter = Counter()
    budgets: dict = {}

    def budget_for(key: str) -> ArchiveBudget:
        return budgets.setdefault(key, ArchiveBudget(limits))

    with WorkDir(cfg.review_dir, f"{new_run_id()}{_ATTACHMENTS_SUFFIX}") as work:
        for item in iter_documents(chosen, work=work, s3_client=s3_client, limits=limits,
                                   budget_for=budget_for):
            record = item.record
            if record.kind != KIND_PDF or record.status != OK or item.payload is None:
                continue
            if len(record.chain) == 1 and (record.size or 0) > limits.max_member_bytes:
                continue                    # too_large: the run will not open it
            _read_attachments(item, work, budget_for(record.chain[0]), found, places)
    result = {"documents_read": found.pop("documents_read", 0)}
    result.update(sorted(found.items()))
    return result, dict(sorted(places.items()))


def _read_attachments(item, work, budget, found: Counter, places: Counter) -> None:
    """Open one PDF, count what no scan reads in it, and read its
    attachments -- each attached PDF in turn, closed before the next."""
    payload = item.payload
    try:
        handle = PdfDocumentHandle.open(payload.data if payload.data is not None
                                        else payload.path)
    except PdfOpenError:
        return                              # the census counted it as won't open
    with handle:
        found["documents_read"] += 1
        places.update({n.place: n.count
                       for n in not_scanned(handle, attachments_scanned=True)})
        for child in iter_attachments(handle, chain=item.record.chain,
                                      positions=item.record.positions, work=work,
                                      budget=budget):
            found[f"{child.record.kind}_{child.record.status}"] += 1
            if child.record.kind == KIND_PDF and child.record.status == OK:
                _read_attachments(child, work, budget, found, places)


#: The scans the page limit covers (Plan Rev. 10).
_LIMITED = ("image", "text_layer")


def predict(cfg: PdfReviewConfig, census, limit) -> dict:
    """What the outcome rules already say before anything is scanned: each
    document's outcome if every scan ran without an error and found nothing.
    A document incomplete here cannot be reported clean whatever the scans
    find. Counts by reason only."""
    enabled = cfg.scans()
    off = [name for name, on in enabled.items() if not on]
    reasons: Counter = Counter()
    complete = 0
    for doc in census.documents:
        cut = is_cut(doc.page_count, limit)
        statuses = {name: scan_status(on, doc.opened, 0, (), cut and name in _LIMITED)
                    for name, on in enabled.items()}
        outcome = document_outcome(
            statuses=statuses, findings=0, scans_off=off, problems=doc.problems,
            open_error=doc.error_kind, too_large=doc.too_large, source_status=doc.status)
        complete += outcome.complete
        reasons.update(outcome.incomplete_reasons)
    result = {"can_be_complete": complete,
              "cannot_be_complete": len(census.documents) - complete}
    result.update((f"reason_{reason}", n) for reason, n in sorted(reasons.items()))
    return result


def format_counts(counts: dict) -> str:
    """*counts* -- :func:`dry_run`'s or :func:`review`'s -- as the text a
    terminal shows: the preflight summary, then each section's counts."""
    lines = [counts["report"].summary()]
    for section in ("discovery", "selected", "census", "before_scanning", "attachments",
                    "not_scanned", "ledgers", "ledgers_written", "run"):
        if section not in counts:
            continue
        lines.append(f"{section}:")
        for key, value in counts[section].items():
            lines.append(f"  {key:<28}{value:>10,}")
    lines.append("environment:")
    for key, value in counts["environment"].items():
        lines.append(f"  {key:<28}{value if value is not None else '-'}")
    if "audit_run_start" in counts:
        lines.append(f"audit run_start keys: {', '.join(counts['audit_run_start'])}")
    if "stopped_by" in counts:
        lines.append("run not started: stopped by preflight check(s) "
                     f"{', '.join(counts['stopped_by'])}")
    if "refused" in counts:
        lines.append(f"resume refused: {counts['refused']}")
    if "memory" in counts:
        estimate, peak = counts["memory"]

        def gb(value):
            return "-" if value is None else f"{value / 1e9:.1f}"

        lines.append(f"memory: estimate {gb(estimate)} GB, peak {gb(peak)} GB")
    if "run_id" in counts:
        lines.append(f"run ID: {counts['run_id']}")
        lines.append("written in the review folder:")
        lines.extend(f"  {name:<28}{file}" for name, file in counts["artifacts"].items())
    lines.append(f"settings fingerprint: {counts['fingerprint']}")
    return "\n".join(lines)
