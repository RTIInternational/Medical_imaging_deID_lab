"""A PDF review: a dry run by default (preflight and counts), or the review itself with --run.

    python tools/pdf_review.py <input> --review-dir <dir> [options]
    python tools/pdf_review.py <input> --review-dir <dir> --run [options]

``--run`` (5-6) does the review itself with :class:`deid_lab.pdf.runner.PdfReviewRunner`:
the same discovery, selection, census and preflight, then the run -- the
models load once it starts -- writing the six ledgers, the audit and (with
``--write-page-images``) the page images into ``--review-dir``, which is
refused inside a git checkout. It prints the preflight report and the run's
counts and the names of the files it wrote under the run ID -- never a path,
a file name of the input or anything read from a document. Three preflight
errors stop the run whether or not ``--strict`` is given -- no PII detector,
a pattern file that fails to load, a review folder inside a git checkout
(:data:`deid_lab.pdf.config.STOPS_EVERY_RUN`: with any of them "clean"
means nothing); any other error stops it only with ``--strict``. Errors are
printed either way, and a stopped run says which check stopped it. Exit
status 1 on a preflight error, else 0.

Without ``--run``:

Builds a :class:`deid_lab.pdf.config.PdfReviewConfig` from the arguments,
runs its preflight checks, lists and selects the PDFs and archives under
``<input>`` (a local folder or an ``s3://`` prefix; credentials come from the
environment, as boto3 finds them), takes the census -- every selected
document opened with pdfium and pypdf to count its pages (on S3 only with
``--census-s3``) -- and prints the preflight report and **counts only** --
never a path, a file name or anything read from a document. Exit status 1
when the preflight has an error, else 0.

``--count-attachments`` also opens every document again and reads its
attached files the way the run will (:mod:`deid_lab.pdf.attachments`):
attached PDFs opened in turn, attached archives walked, within the same
depth and size limits -- and counts them by kind and status, with the places
no scan will read (:func:`deid_lab.pdf.coverage.not_scanned`). Off by
default: it reads every document a second time.

It prints how many columns each of the run's six ledgers has
(:mod:`deid_lab.pdf.ledgers`). ``--ledgers-dry-run`` also writes them --
headers only, under a fresh run ID, the way the run will -- in a work folder
under the review folder, reads each back, and removes the folder: proof the
review folder takes them, with nothing left behind.

It also prints what the run's audit would record about the machine --
library versions read from package metadata, thread settings, the memory
free (:func:`deid_lab.pdf.review_audit.environment`) -- and the keys of the
audit's ``run_start`` record. It writes no audit: an audit in the review
folder is what a resume looks for.

The dry run loads no model and scans nothing.
"""
from __future__ import annotations

import argparse
import csv
import sys
from collections import Counter
from typing import List, Optional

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


def _input_is_listable(cfg: PdfReviewConfig) -> bool:
    import os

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


def _parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("input", help="a local folder or an s3:// prefix")
    p.add_argument("--review-dir", required=True,
                   help="where the review goes: local, outside every checkout")
    p.add_argument("--exclude-dir", default=None)
    p.add_argument("--no-probe", dest="probe_magic", action="store_false",
                   help="on S3, do not read undecided keys' first bytes")
    p.add_argument("--io-workers", type=int, default=32)
    p.add_argument("--path-filter", action="append", default=[],
                   help="keep paths containing this (repeatable)")
    p.add_argument("--any-filter", dest="require_all_filters", action="store_false",
                   help="keep a path matching any --path-filter, not all")
    p.add_argument("--start-index", type=int, default=0)
    p.add_argument("--max-files", type=int, default=None)
    p.add_argument("--file-indices", default=None, help="e.g. 0,3,7")
    p.add_argument("--aws-region", default="us-east-1")
    p.add_argument("--census-s3", action="store_true",
                   help="count pages before an S3 run (reads every object twice)")
    p.add_argument("--resume", default=None, help="the run ID to resume")
    for which in ("image", "text-layer", "metadata", "annotation"):
        p.add_argument(f"--no-{which}-scan", dest=f"{which.replace('-', '_')}_scan",
                       action="store_false")
    p.add_argument("--dpi", type=int, default=200)
    p.add_argument("--detect-all-text", action="store_true")
    p.add_argument("--no-lean", dest="lean", action="store_false")
    p.add_argument("--no-gliner", dest="use_gliner", action="store_false")
    p.add_argument("--no-builtin-patterns", dest="use_builtin_patterns",
                   action="store_false")
    p.add_argument("--custom-pii-patterns", default=None, help="a JSON file of {name: regex}")
    p.add_argument("--torch-threads", type=int, default=6)
    p.add_argument("--batch-size", type=int, default=16,
                   help="GLiNER's batch for the image scan's OCR lines")
    p.add_argument("--text-batch-size", type=int, default=4,
                   help="GLiNER's batch for the text-layer, metadata and annotation scans")
    p.add_argument("--max-pages-per-document", type=int, default=None)
    p.add_argument("--max-file-bytes", type=int, default=None)
    p.add_argument("--write-page-images", action="store_true")
    p.add_argument("--strict", action="store_true")
    # the tool's own options -- not settings of a run
    p.add_argument("--count-attachments", action="store_true",
                   help="also read every document's attachments and count them "
                        "(reads every document a second time)")
    p.add_argument("--ledgers-dry-run", action="store_true",
                   help="also write the six ledgers, headers only, in a work folder under "
                        "the review folder, read them back and remove them")
    p.add_argument("--run", action="store_true",
                   help="do the review: load the models and write the ledgers, the audit "
                        "and the page images into --review-dir (default: a dry run)")
    return p


#: Arguments that are the tool's, not the config's.
_TOOL_OPTIONS = ("count_attachments", "ledgers_dry_run", "run")


def _parse(argv: Optional[List[str]]):
    args = vars(_parser().parse_args(argv))
    options = {name: args.pop(name) for name in _TOOL_OPTIONS}
    args["input_path"] = args.pop("input")
    if args["max_file_bytes"] is None:
        del args["max_file_bytes"]
    return PdfReviewConfig(**args), options


def config_from_args(argv: Optional[List[str]] = None) -> PdfReviewConfig:
    return _parse(argv)[0]


def main(argv: Optional[List[str]] = None) -> int:
    cfg, options = _parse(argv)
    if options["run"]:
        counts = review(cfg)
    else:
        counts = dry_run(cfg, attachments=options["count_attachments"],
                         ledgers=options["ledgers_dry_run"])
    print(format_counts(counts))
    return 1 if counts["report"].errors or "refused" in counts else 0


if __name__ == "__main__":
    sys.exit(main())
