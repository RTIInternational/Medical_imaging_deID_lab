"""The run's ledgers: documents.csv, pages.csv and one CSV per scan.

PDF pipeline, Phase 5-4. What a reviewer reads. The failure they exist to
prevent is a row that makes an unread document look clean, so the writer
checks every row against the rules it must keep and **refuses** -- raises,
writing nothing -- a row that breaks one.

The six files
-------------
All in the review folder, all stamped with the run ID
(:func:`~deid_lab.utils.run_stamp.stamped`)::

    <run_id>_documents.csv     one row per document, refusal or attachment
    <run_id>_pages.csv         one row per page of every opened document
    <run_id>_image_scan.csv    scan 1's rows   (IMAGE_SCAN_COLUMNS)
    <run_id>_text_layer.csv    scan 2's rows   (TEXT_LAYER_COLUMNS)
    <run_id>_metadata.csv      scan 3's rows   (METADATA_COLUMNS)
    <run_id>_annotations.csv   scan 4's rows   (ANNOTATION_COLUMNS)

**All six are created, each with its header row, when the writer opens** --
so an empty scan CSV means "nothing found", never "not run". The review
folder is checked with ``refuse_if_in_git_repo`` before anything is
created, and an existing file is never overwritten (resuming a run is 5-8's).
Each scan CSV is ``doc_index, identity`` and then that scan's own columns:
every file can be read on its own (decided 2026-10-14; it is PHI anyway).

**Timings never go in a ledger.** Every ``*_seconds`` column of the image
scan's page rows is left out of pages.csv; timings live only in the audit
(:mod:`deid_lab.pdf.review_audit`). So two runs of the same input write
byte-identical ledgers.

Values
------
UTF-8 **with a byte-order mark** (:data:`ENCODING`, ``utf-8-sig``: Excel
reads a CSV without one in the machine's code page; decided 2026-10-27 --
read it back with ``utf-8-sig`` too), rows ended by ``\\n`` alone (the file is
opened with ``newline=""``; read it back the same way), columns in a fixed
order. One spelling per value (:func:`_cell`): None is blank; booleans
``True`` / ``False``; whole numbers as digits; other numbers to six decimal
places, trailing zeros dropped (``612.0`` is ``612``, ``-0.0`` is ``0``); a
tuple or list ``;``-joined; an enum its value. Anything else is refused.

**The formula guard** (decided 2026-10-27). A spreadsheet reads a cell that
starts with ``=``, ``+``, ``-``, ``@``, a tab or a carriage return
(:data:`FORMULA_STARTS`) as a formula, and text read from a document must
never run. So a **text** cell that starts with one gets a leading ``'``:
``=HYPERLINK(...)`` is written ``'=HYPERLINK(...)``. Numbers (``-3.5`` is a
coordinate), booleans and the run's own codes are never prefixed. The
``row_check`` is over the cells as written, guard included.

**Blank means "not read"** -- never ``0`` or ``False``. A scan that did not
run on a page leaves every one of its facts blank there; a scan that did not
run on a document leaves its findings blank in documents.csv.

pages.csv
---------
One row for **every page** of every opened document, pages past the page
limit included (``in_scope`` False, ``skip_reason`` ``page_limit``, both
statuses ``not_run``) -- and so are the pages an unexpected error kept a
document from reaching (5-12: ``skip_reason`` ``unexpected``; no other
skip_reason is taken, :data:`SKIP_REASONS`). The keys and the page's geometry; then the image
scan: ``image_status`` and its page row (``IMAGE_PAGE_COLUMNS`` without
``page_number`` and the timings; orientation's ``state`` already
``orientation_state``; its ``clean`` and ``findings`` named ``image_clean``
and ``image_findings``, because beside the text layer's findings a bare
``clean`` would read as the page's), then ``image_error_kind``; then the
text layer's status, error kind and counts; then ``annotation_findings``
and ``findings_total`` (the known counts summed, blank when none is known).
Where the image scan did not run, ``image_state`` is ``not_scanned`` and
``image_clean`` False -- a verdict, so that filtering for pages not clean
never loses a page nobody read.

documents.csv
-------------
:data:`DOCUMENT_COLUMNS`. Statuses are :mod:`~deid_lab.pdf.outcome`'s
(ran, partial, not_run, error); ``open_status`` is ``ok`` for a document
that opened, its error kind for one that did not, blank when it never
reached the opener; ``container`` is blank for a listed file, ``archive``
or ``attachment`` for one inside another, whose ``doc_index`` is
``parent_index`` (attachments); ``depth`` counts the layers around it.
``scan_errors`` is ``scan:kind`` per distinct kind (:func:`scan_errors_cell`),
``not_scanned`` ``place:count`` (:func:`not_scanned_cell`),
``incomplete_reasons`` ``;``-joined in the outcome's order. ``row_check``
is the first 8 hex digits of the SHA-256 of the row's other cells, as
written, in column order (a JSON list) -- :func:`verify_row` tells a row a
crash cut short.

The writer refuses a document row when:

* ``clean`` is not exactly ``complete`` and ``findings_total == 0``;
* ``complete`` is True with a reason against it, or with a scan not
  ``ran``, GLiNER failed, a page error, a page past the limit, a source or
  open status other than ``ok`` -- or False with no reason;
* a walked archive's own row (``archive``, ``ok``) does not have exactly
  the one reason ``container`` with every scan ``not_run``, or another row
  has that reason (5-14); likewise an attached file that is not a PDF
  (``entry``, ``not_pdf``, container ``attachment``) and
  ``attached_not_pdf`` (5-15);
* a scan's findings are not the finding rows written to its CSV for the
  document (blank when it did not run), or ``findings_total`` not their sum;
* pages.csv does not hold exactly pages 1..``page_count`` for it, or its
  page counts (``pages_in_scope`` ... ``pages_ink_no_text``) are not the
  ones those page rows add up to.

Rows are flushed **and fsynced** after every page and every document row
(decided 2026-10-27); a document's scan rows and page rows come before its
document row. The runner (:mod:`deid_lab.pdf.runner`) builds the page rows
with :func:`page_row` / :func:`skipped_page_row`, the cells with
:func:`scan_errors_cell` / :func:`not_scanned_cell`, and fills a document's
page counts from :meth:`LedgerWriter.page_tallies`.
"""
from __future__ import annotations

import csv
import hashlib
import io
import json
import math
import numbers
import os
from collections import Counter
from enum import Enum
from pathlib import Path
from typing import Dict, Iterable, List, Mapping, Optional, Sequence, Set, Tuple

from deid_lab.pdf.annotations import ANNOTATION_COLUMNS
from deid_lab.pdf.config import SCANS
from deid_lab.pdf.image_scan import (IMAGE_PAGE_COLUMNS, IMAGE_SCAN_COLUMNS, INK_NO_TEXT,
                                     NOT_SCANNED)
from deid_lab.pdf.metadata import METADATA_COLUMNS
from deid_lab.pdf.outcome import (ATTACHED_NOT_PDF, CONTAINER, ERROR, NOT_RUN, PARTIAL, RAN,
                                  UNEXPECTED)
from deid_lab.pdf.records import KIND_ARCHIVE, KIND_ENTRY, NOT_PDF, OK
from deid_lab.pdf.text_layer import TEXT_LAYER_COLUMNS
from deid_lab.utils.output_guard import refuse_if_in_git_repo
from deid_lab.utils.run_stamp import RUN_ID_RE, stamped

__all__ = ["DOCUMENT_COLUMNS", "ENCODING", "FORMULA_STARTS", "LEDGER_COLUMNS", "LedgerWriter",
           "PAGE_COLUMNS", "SCAN_FILES", "not_scanned_cell", "page_row", "scan_errors_cell",
           "skipped_page_row", "verify_row"]

#: The ledgers' encoding: UTF-8 with a byte-order mark, for Excel. Read them
#: back with it too.
ENCODING = "utf-8-sig"

# ───────────────────────────────────────────────────────────── columns ──
#: One row per document: identity and source; opening and facts; scan
#: statuses; findings; gaps and outcome; the row's own check last.
DOCUMENT_COLUMNS = (
    "doc_index", "identity", "kind", "container", "parent_index", "depth", "source_status",
    "size", "sha256",
    "open_status", "pdf_version", "encrypted", "form_type", "page_count", "page_limit",
    "pages_in_scope", "pages_image_scanned", "pages_text_scanned", "pages_skipped_by_limit",
    "page_errors",
    "image_status", "text_status", "metadata_status", "annotations_status",
    "image_findings", "text_findings", "metadata_findings", "annotation_findings",
    "findings_total", "pages_with_findings", "pages_flagged", "pages_ink_no_text",
    "gliner_failed", "scan_errors", "xfa_form", "not_scanned", "nested_documents",
    "complete", "incomplete_reasons", "clean", "row_check",
)

#: Each scan's CSV, by scan name: ``<run_id>_<file>.csv``.
SCAN_FILES: Dict[str, str] = {"image": "image_scan", "text_layer": "text_layer",
                              "metadata": "metadata", "annotations": "annotations"}

_SCAN_COLUMNS = {"image": IMAGE_SCAN_COLUMNS, "text_layer": TEXT_LAYER_COLUMNS,
                 "metadata": METADATA_COLUMNS, "annotations": ANNOTATION_COLUMNS}
_ROW_KEYS = ("doc_index", "identity")

#: documents.csv's status and findings column for each scan.
_STATUS_COLUMNS = {"image": "image_status", "text_layer": "text_status",
                   "metadata": "metadata_status", "annotations": "annotations_status"}
_FINDINGS_COLUMNS = {"image": "image_findings", "text_layer": "text_findings",
                     "metadata": "metadata_findings", "annotations": "annotation_findings"}
#: documents.csv's counts of its pages.csv rows.
_PAGE_TALLIES = ("pages_in_scope", "pages_image_scanned", "pages_text_scanned",
                 "pages_skipped_by_limit", "page_errors", "pages_with_findings",
                 "pages_flagged", "pages_ink_no_text")

#: pages.csv's skip_reason for a page past the page limit.
PAGE_LIMIT = "page_limit"
#: Every skip_reason: past the page limit, or not reached because an
#: unexpected error stopped the document (5-12).
SKIP_REASONS = (PAGE_LIMIT, UNEXPECTED)


def _is_timing(column: str) -> bool:
    return column.endswith("_seconds")


#: The image scan's page columns named for pages.csv, where the text layer's
#: findings sit beside them.
_IMAGE_RENAMED = {"clean": "image_clean", "findings": "image_findings"}
_IMAGE_FIELDS = tuple(_IMAGE_RENAMED.get(c, c) for c in IMAGE_PAGE_COLUMNS
                      if c != "page_number" and not _is_timing(c))
#: pages.csv's text-layer counts and the read_counts keys they come from.
_TEXT_COUNTS = (("text_lines", "lines"), ("text_chars", "chars"), ("text_findings", "findings"),
                ("hidden_layer_lines", "hidden_layer_lines"),
                ("hidden_layer_unknown_lines", "hidden_layer_unknown_lines"))

#: One row per page.
PAGE_COLUMNS = (
    ("doc_index", "identity", "page_number", "in_scope", "skip_reason", "width_pt",
     "height_pt", "rotate", "image_status")
    + _IMAGE_FIELDS
    + ("image_error_kind", "text_status", "text_error_kind")
    + tuple(column for column, _key in _TEXT_COUNTS)
    + ("annotation_findings", "findings_total"))

#: The image scan's verdict on a page; every other image column is a fact.
_IMAGE_VERDICT = ("image_state", "image_clean")
_IMAGE_FACTS = tuple(c for c in _IMAGE_FIELDS if c not in _IMAGE_VERDICT) + (
    "image_error_kind",)
_TEXT_FACTS = ("text_error_kind",) + tuple(column for column, _key in _TEXT_COUNTS)
_PAGE_FINDINGS = ("image_findings", "text_findings", "annotation_findings")

#: Every ledger and its header, in the order the files are created.
LEDGER_COLUMNS: Dict[str, Tuple[str, ...]] = {
    "documents": DOCUMENT_COLUMNS,
    "pages": PAGE_COLUMNS,
    **{SCAN_FILES[which]: _ROW_KEYS + tuple(_SCAN_COLUMNS[which]) for which in SCANS},
}

_DOCUMENT_STATUSES = (RAN, PARTIAL, NOT_RUN, ERROR)
_PAGE_STATUSES = (RAN, NOT_RUN, ERROR)


def _check_layout() -> None:
    """At import: a scan whose columns now collide with a ledger's, or lost
    one the ledgers count on, stops the package loading, not a run."""
    if tuple(SCAN_FILES) != SCANS:
        raise RuntimeError("SCAN_FILES must name every scan, in SCANS order")
    for name, columns in LEDGER_COLUMNS.items():
        if len(set(columns)) != len(columns):
            raise RuntimeError(f"the {name} ledger repeats a column")
    needed = {"image_state", "image_clean", "image_findings", "flagged"}
    if needed - set(PAGE_COLUMNS):
        raise RuntimeError(f"pages.csv lacks {sorted(needed - set(PAGE_COLUMNS))}")
    # A scan row with a label is a finding: every scan's rows must carry one.
    if not all("label" in columns for columns in _SCAN_COLUMNS.values()):
        raise RuntimeError("every scan's rows must carry a label")


_check_layout()


# ─────────────────────────────────────────────────────────────── values ──
_FLOAT_PLACES = 6


#: A text cell starting with one of these is a formula to a spreadsheet.
FORMULA_STARTS = ("=", "+", "-", "@", "\t", "\r")


def _cell(value) -> str:
    """*value* as written in a ledger; see the module docstring."""
    if value is None:
        return ""
    if isinstance(value, Enum):
        value = value.value
        if isinstance(value, str):
            return value                  # one of the run's own codes: never a formula
    if isinstance(value, bool):
        return "True" if value else "False"
    if isinstance(value, str):
        return "'" + value if value.startswith(FORMULA_STARTS) else value
    if isinstance(value, numbers.Integral):
        return str(int(value))
    if isinstance(value, numbers.Real):
        number = float(value)
        if not math.isfinite(number):
            return repr(number)
        text = f"{number:.{_FLOAT_PLACES}f}".rstrip("0").rstrip(".")
        return "0" if text == "-0" else text
    if isinstance(value, (tuple, list)):
        return ";".join(_cell(v) for v in value)
    raise TypeError(f"a ledger cell cannot hold a {type(value).__name__}")


def _blank(value) -> bool:
    return value is None or value == ""


def _count(value) -> bool:
    """A whole number of things: an int, not a bool, not negative."""
    return isinstance(value, numbers.Integral) and not isinstance(value, bool) and value >= 0


def _total(values: Iterable) -> Optional[int]:
    """The known counts summed; None when none is known."""
    known = [v for v in values if not _blank(v)]
    if not known:
        return None
    if not all(_count(v) for v in known):
        raise ValueError(f"findings are whole numbers, not {known!r}")
    return sum(int(v) for v in known)


def _same(value, expected: Optional[int]) -> bool:
    if expected is None:
        return _blank(value)
    return _count(value) and int(value) == expected


def _kind(error) -> str:
    kind = getattr(error, "kind", error)
    return str(kind.value if isinstance(kind, Enum) else kind)


def _kinds_cell(errors: Iterable) -> str:
    """The distinct kinds of *errors* (ScanErrors, enums or strings), sorted, ``;``-joined."""
    return ";".join(sorted({_kind(e) for e in errors} - {""}))


def scan_errors_cell(errors: Mapping[str, Iterable]) -> str:
    """``{scan: errors}`` as documents.csv's ``scan_errors``: ``scan:kind``
    for each distinct kind, scans in :data:`~deid_lab.pdf.config.SCANS`
    order, kinds sorted."""
    unknown = set(errors) - set(SCANS)
    if unknown:
        raise ValueError(f"not scans: {sorted(unknown)}")
    return ";".join(f"{which}:{kind}" for which in SCANS
                    for kind in sorted({_kind(e) for e in errors.get(which, ())} - {""}))


def not_scanned_cell(places: Iterable) -> str:
    """:func:`~deid_lab.pdf.coverage.not_scanned`'s places as ``place:count``."""
    return ";".join(f"{p.place}:{p.count}" for p in places)


# ──────────────────────────────────────────────────────────── row check ──
def _check_of(cells: Sequence[str]) -> str:
    text = json.dumps(list(cells), ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:8]


def verify_row(row: Mapping[str, object]) -> bool:
    """Is *row* -- a documents.csv row as read back by :class:`csv.DictReader`
    (every value a string) -- whole? False for a row a crash cut short, one
    with a field changed, missing or extra, or a value not a string."""
    if set(row) != set(DOCUMENT_COLUMNS):
        return False
    cells = [row[column] for column in DOCUMENT_COLUMNS]
    if not all(isinstance(cell, str) for cell in cells):
        return False
    return cells[-1] == _check_of(cells[:-1])


def _read_back(cells: Sequence[str]) -> Dict[str, object]:
    """*cells* through the CSV writer and reader the ledgers use."""
    buffer = io.StringIO(newline="")
    csv.writer(buffer, lineterminator="\n").writerow(cells)
    buffer.seek(0)
    return next(csv.DictReader(buffer, fieldnames=DOCUMENT_COLUMNS))


# ──────────────────────────────────────────────────────────── page rows ──
def page_row(doc_index: int, identity: str, page_number: int, *, width_pt, height_pt,
             rotate, image_status: str, text_status: str,
             image: Optional[Mapping[str, object]] = None, image_errors: Iterable = (),
             text: Optional[Mapping[str, int]] = None, text_errors: Iterable = (),
             annotation_findings: Optional[int] = None, in_scope: bool = True,
             skip_reason: Optional[str] = None) -> Dict[str, object]:
    """One pages.csv row (5-6 calls this).

    *image* is the image scan's page row (``IMAGE_PAGE_COLUMNS``), or None
    when it did not run on the page; its timings are dropped, and a column
    pages.csv has no place for is refused rather than lost. *text* is the
    text layer's ``read_counts`` for this page plus ``findings``, or None
    when it did not read the page. *image_errors* / *text_errors* are the
    page's ScanErrors. ``findings_total`` is the known counts summed.
    """
    row: Dict[str, object] = dict.fromkeys(PAGE_COLUMNS)
    row.update(doc_index=doc_index, identity=identity, page_number=page_number,
               in_scope=in_scope, skip_reason=skip_reason, width_pt=width_pt,
               height_pt=height_pt, rotate=rotate, image_status=image_status,
               text_status=text_status, image_state=NOT_SCANNED, image_clean=False,
               annotation_findings=annotation_findings)
    if image is not None:
        for column, value in image.items():
            if column == "page_number":
                if value != page_number:
                    raise ValueError(f"the image row is page {value}, not page {page_number}")
                continue
            if _is_timing(column):
                continue                      # timings live in the audit, never a ledger
            name = _IMAGE_RENAMED.get(column, column)
            if name not in _IMAGE_FIELDS:
                raise ValueError(f"the image scan's page column {column!r} has no place in "
                                 "pages.csv")
            row[name] = value
    row["image_error_kind"] = _kinds_cell(image_errors) or None
    row["text_error_kind"] = _kinds_cell(text_errors) or None
    if text is not None:
        for column, key in _TEXT_COUNTS:
            row[column] = text[key]
    row["findings_total"] = _total(row[c] for c in _PAGE_FINDINGS)
    return row


def skipped_page_row(doc_index: int, identity: str, page_number: int, *, width_pt,
                     height_pt, rotate,
                     annotation_findings: Optional[int] = None) -> Dict[str, object]:
    """The pages.csv row of a page past the page limit: neither page scan
    ran, so their facts are blank. The annotation scan covers every page,
    so its count is a fact (blank when it did not run)."""
    return page_row(doc_index, identity, page_number, width_pt=width_pt,
                    height_pt=height_pt, rotate=rotate, image_status=NOT_RUN,
                    text_status=NOT_RUN, annotation_findings=annotation_findings,
                    in_scope=False, skip_reason=PAGE_LIMIT)


# ─────────────────────────────────────────────────────────── the checks ──
def _exact(row: Mapping[str, object], columns: Sequence[str], what: str) -> None:
    keys, wanted = set(row), set(columns)
    if keys != wanted:
        raise ValueError(f"{what}: columns not in the ledger {sorted(keys - wanted)}, "
                         f"missing {sorted(wanted - keys)}")


def _require_blank(row: Mapping[str, object], columns: Sequence[str], why: str) -> None:
    filled = [c for c in columns if not _blank(row[c])]
    if filled:
        raise ValueError(f"{why}: {', '.join(filled)} must be blank, not a value")


def _check_page(row: Mapping[str, object]) -> None:
    for column in ("image_status", "text_status"):
        if row[column] not in _PAGE_STATUSES:
            raise ValueError(f"{column} is {row[column]!r}, not one of {_PAGE_STATUSES}")
    in_scope = row["in_scope"]
    if not isinstance(in_scope, bool):
        raise ValueError(f"in_scope is True or False, not {in_scope!r}")
    if in_scope and not _blank(row["skip_reason"]):
        raise ValueError("a page in scope has no skip_reason")
    if not in_scope:
        if row["skip_reason"] not in SKIP_REASONS:
            raise ValueError(f"a page out of scope needs its skip_reason, one of {SKIP_REASONS}")
        if (row["image_status"], row["text_status"]) != (NOT_RUN, NOT_RUN):
            raise ValueError("a page out of scope was not scanned: both statuses not_run")
    if row["image_status"] == NOT_RUN:
        _require_blank(row, _IMAGE_FACTS, "the image scan did not run on the page")
        if row["image_state"] != NOT_SCANNED or row["image_clean"] is not False:
            raise ValueError("a page the image scan did not run on is image_state "
                             "not_scanned, image_clean False")
    if row["text_status"] == NOT_RUN:
        _require_blank(row, _TEXT_FACTS, "the text layer was not read on the page")
    expected = _total(row[c] for c in _PAGE_FINDINGS)
    if not _same(row["findings_total"], expected):
        raise ValueError(f"findings_total is {row['findings_total']!r}, but the page's "
                         f"findings add up to {expected!r}")


def _reasons(value) -> List[str]:
    if _blank(value):
        return []
    if isinstance(value, str):
        return [r for r in value.split(";") if r]
    return [str(r) for r in value]


def _check_document(row: Mapping[str, object], *, findings: Mapping[str, int],
                    pages: Set[int], tallies: Mapping[str, int]) -> None:
    statuses = {which: row[_STATUS_COLUMNS[which]] for which in SCANS}
    for which, status in statuses.items():
        if status not in _DOCUMENT_STATUSES:
            raise ValueError(f"{_STATUS_COLUMNS[which]} is {status!r}, not one of "
                             f"{_DOCUMENT_STATUSES}")
        column, found, written = _FINDINGS_COLUMNS[which], row[_FINDINGS_COLUMNS[which]], \
            findings.get(which, 0)
        if status == NOT_RUN:
            if not _blank(found) or written:
                raise ValueError(f"the {which} scan did not run: {column} must be blank and "
                                 f"its CSV hold no row of the document")
        elif not _same(found, written):
            raise ValueError(f"{column} is {found!r}, but {written} {which} finding row(s) "
                             "were written for the document")
    total = _total(row[_FINDINGS_COLUMNS[which]] for which in SCANS)
    if not _same(row["findings_total"], total):
        raise ValueError(f"findings_total is {row['findings_total']!r}, not the scans' "
                         f"{total!r}")

    complete, clean = row["complete"], row["clean"]
    for column, value in (("complete", complete), ("clean", clean)):
        if not isinstance(value, bool):
            raise ValueError(f"{column} is True or False, not {value!r}")
    reasons = _reasons(row["incomplete_reasons"])
    walked = row["kind"] == KIND_ARCHIVE and row["source_status"] == OK
    attached = row["kind"] == KIND_ENTRY and row["source_status"] == NOT_PDF
    for own, reason, what in ((walked, CONTAINER, "a walked archive's own row"),
                              (attached, ATTACHED_NOT_PDF, "an attached file not a PDF")):
        if not own and reason not in reasons:
            continue
        if not own:
            raise ValueError(f"{reason!r} is the reason of {what} only")
        if reasons != [reason]:
            raise ValueError(f"{what} has one reason, {reason!r}, not {reasons}")
        scanned = [which for which, status in statuses.items() if status != NOT_RUN]
        if scanned:
            raise ValueError(f"nothing in {what} is scanned: {scanned} must be not_run")
    if attached and row["container"] != "attachment":
        raise ValueError("an entry refused not_pdf is a file attached to a PDF")
    if complete:
        against = list(reasons)
        against += [f"{which} {status}" for which, status in statuses.items() if status != RAN]
        if row["gliner_failed"] is not False:
            against.append("gliner_failed")
        for column in ("page_errors", "pages_skipped_by_limit"):
            if not _blank(row[column]) and row[column] != 0:
                against.append(column)
        for column in ("source_status", "open_status"):
            if row[column] != OK:
                against.append(f"{column} {row[column]!r}")
        if against:
            raise ValueError(f"complete is True, but: {', '.join(against)}")
    elif not reasons:
        raise ValueError("complete is False with no incomplete_reasons")
    if clean is not (complete and total == 0):
        raise ValueError("clean is complete with zero findings, and nothing else: "
                         f"complete {complete}, findings_total {total!r}, clean {clean}")

    page_count = row["page_count"]
    if _blank(page_count):
        if pages:
            raise ValueError(f"{len(pages)} pages.csv row(s), but no page_count")
        _require_blank(row, _PAGE_TALLIES, "the document has no page count")
        return
    if not _count(page_count):
        raise ValueError(f"page_count is a whole number, not {page_count!r}")
    every = set(range(1, int(page_count) + 1))
    if pages != every:
        raise ValueError(f"pages.csv must hold every page of the document: {len(every - pages)} "
                         f"of {page_count} pages missing, {len(pages - every)} beyond the last")
    wrong = [f"{c} {row[c]!r} (pages.csv: {tallies.get(c, 0)})" for c in _PAGE_TALLIES
             if not _same(row[c], tallies.get(c, 0))]
    if wrong:
        raise ValueError(f"page counts that are not pages.csv's: {', '.join(wrong)}")


# ──────────────────────────────────────────────────────────── the writer ──
class LedgerWriter:
    """The six ledgers of one run; see the module docstring.

    *run_id* is one minted by :func:`~deid_lab.utils.run_stamp.new_run_id`.
    Opening checks the review folder, then creates all six files with their
    headers (never over an existing one). ``paths`` maps each ledger's name
    (``documents``, ``pages``, then :data:`SCAN_FILES`' values) to its file.
    A context manager; :meth:`close` is idempotent and final.

    *done* (5-8) reopens a stopped run's ledgers instead: every file must
    exist and start with its header, and is appended to; *done* holds the
    ``doc_index`` of the documents already written, which take nothing more.
    Whatever was written for a document not done must have been thrown away
    first (:meth:`deid_lab.pdf.resume.ResumeState.discard_unfinished`).
    """

    def __init__(self, review_dir, run_id: str, *, done: Optional[Iterable[int]] = None):
        match = RUN_ID_RE.match(run_id) if isinstance(run_id, str) else None
        if match is None or match.group(1) != run_id:
            raise ValueError("run_id must be one minted by new_run_id()")
        review = refuse_if_in_git_repo(review_dir, what="the PDF review ledgers")
        self.run_id = run_id
        self.paths: Dict[str, Path] = {name: review / stamped(run_id, f"{name}.csv")
                                       for name in LEDGER_COLUMNS}
        self._files: Dict[str, io.TextIOBase] = {}
        self._writers: Dict[str, object] = {}
        self._identity: Dict[int, str] = {}
        self._pages: Dict[int, Set[int]] = {}
        self._tallies: Dict[int, Counter] = {}
        self._findings: Dict[int, Counter] = {}
        self._documents: Set[int] = set()
        if done is not None:
            self._reopen(done)
            return
        review.mkdir(parents=True, exist_ok=True)
        try:
            for name, columns in LEDGER_COLUMNS.items():
                handle = open(self.paths[name], "x", encoding=ENCODING, newline="")
                self._files[name] = handle
                self._writers[name] = csv.writer(handle, lineterminator="\n")
                self._writers[name].writerow(columns)
            self._flush()
        except BaseException:
            created = list(self._files)
            self.close()
            for name in created:              # only the files this writer made
                self.paths[name].unlink(missing_ok=True)
            raise

    def _reopen(self, done: Iterable[int]) -> None:
        for name, columns in LEDGER_COLUMNS.items():
            path = self.paths[name]
            if not path.is_file():
                raise FileNotFoundError(f"the {name} ledger of the run to resume is missing")
            with open(path, encoding=ENCODING, newline="") as fh:
                header = next(csv.reader(fh), None)
            if header is None or tuple(header) != columns:
                raise ValueError(f"the {name} ledger does not start with its header")
        try:
            for name in LEDGER_COLUMNS:
                handle = open(self.paths[name], "a", encoding=ENCODING, newline="")
                self._files[name] = handle
                self._writers[name] = csv.writer(handle, lineterminator="\n")
        except BaseException:
            self.close()
            raise
        self._documents = {int(index) for index in done}

    def __enter__(self) -> "LedgerWriter":
        return self

    def __exit__(self, *_exc) -> None:
        self.close()

    # ── writing ──
    def scan_rows(self, which: str, doc_index: int, identity: str,
                  rows: Iterable[Mapping[str, object]]) -> int:
        """Write one scan's *rows* for a document -- each with exactly that
        scan's columns -- and return how many. All are checked before any is
        written. Not flushed until the next page or document row."""
        self._check_open()
        if which not in SCAN_FILES:
            raise ValueError(f"not a scan: {which!r}")
        self._own(doc_index, identity)
        columns = _SCAN_COLUMNS[which]
        prefix = [_cell(doc_index), _cell(identity)]
        lines, found = [], 0
        for row in rows:
            _exact(row, columns, f"a {which} row")
            lines.append(prefix + [_cell(row[c]) for c in columns])
            found += not _blank(row["label"])
        self._writers[SCAN_FILES[which]].writerows(lines)
        self._written(doc_index, identity)
        self._findings.setdefault(doc_index, Counter())[which] += found
        return len(lines)

    def page(self, row: Mapping[str, object]) -> None:
        """Write one pages.csv row (exactly :data:`PAGE_COLUMNS`), checked,
        and flush every ledger."""
        self._check_open()
        _exact(row, PAGE_COLUMNS, "a pages.csv row")
        doc = row["doc_index"]
        self._own(doc, row["identity"])
        number = row["page_number"]
        if not _count(number) or number < 1:
            raise ValueError(f"page_number counts from 1, not {number!r}")
        pages = self._pages.setdefault(doc, set())
        if number in pages:
            raise ValueError(f"page {number} of document {doc} is already in pages.csv")
        _check_page(row)
        self._writers["pages"].writerow([_cell(row[c]) for c in PAGE_COLUMNS])
        self._flush(sync=True)
        self._written(doc, row["identity"])
        pages.add(number)
        tally = self._tallies.setdefault(doc, Counter())
        tally["pages_in_scope"] += row["in_scope"]
        tally["pages_skipped_by_limit"] += row["skip_reason"] == PAGE_LIMIT
        tally["pages_image_scanned"] += row["image_status"] == RAN
        tally["pages_text_scanned"] += row["text_status"] == RAN
        tally["page_errors"] += ERROR in (row["image_status"], row["text_status"])
        tally["pages_with_findings"] += (row["findings_total"] or 0) > 0
        tally["pages_flagged"] += row["flagged"] is True
        tally["pages_ink_no_text"] += row["image_state"] == INK_NO_TEXT

    def document(self, row: Mapping[str, object]) -> None:
        """Write one documents.csv row -- every column but ``row_check``,
        which the writer adds -- checked against the rules and against the
        page and scan rows written for it, and flush every ledger."""
        self._check_open()
        _exact(row, DOCUMENT_COLUMNS[:-1], "a documents.csv row")
        doc = row["doc_index"]
        self._own(doc, row["identity"])
        _check_document(row, findings=self._findings.get(doc, Counter()),
                        pages=self._pages.get(doc, set()), tallies=self.page_tallies(doc))
        cells = [_cell(row[c]) for c in DOCUMENT_COLUMNS[:-1]]
        cells.append(_check_of(cells))
        if not verify_row(_read_back(cells)):
            raise ValueError("the row does not read back as written")
        self._writers["documents"].writerow(cells)
        self._flush(sync=True)
        self._written(doc, row["identity"])
        self._documents.add(doc)

    def page_tallies(self, doc_index: int) -> Dict[str, int]:
        """documents.csv's page counts, from the pages.csv rows written for
        *doc_index* (5-6 fills the document row with these)."""
        tally = self._tallies.get(doc_index, Counter())
        return {column: int(tally[column]) for column in _PAGE_TALLIES}

    def scan_findings(self, doc_index: int) -> Dict[str, int]:
        """``{scan: finding rows}`` written to each scan's CSV for
        *doc_index* -- what a document an unexpected error stopped (5-12)
        reports as its findings."""
        found = self._findings.get(doc_index, Counter())
        return {which: int(found[which]) for which in SCANS}

    def close(self) -> None:
        """Flush and close every file. Idempotent; nothing is written after."""
        files, self._files = self._files, {}
        self._writers = {}
        for handle in files.values():
            handle.close()

    # ── internals ──
    def _check_open(self) -> None:
        if len(self._files) != len(LEDGER_COLUMNS):
            raise RuntimeError("the ledgers are closed")

    def _own(self, doc_index, identity) -> None:
        """*doc_index* is a document still being written, and *identity* its."""
        if not _count(doc_index):
            raise ValueError(f"doc_index is a whole number, not {doc_index!r}")
        if doc_index in self._documents:
            raise ValueError(f"document {doc_index}'s row is written: nothing more for it")
        if not isinstance(identity, str) or not identity:
            raise ValueError("every row carries the document's identity")
        if self._identity.get(doc_index, identity) != identity:
            raise ValueError(f"document {doc_index} has another identity in this run")

    def _written(self, doc_index: int, identity: str) -> None:
        self._identity[doc_index] = identity

    def _flush(self, sync: bool = False) -> None:
        """Flush every ledger; with *sync*, also ``os.fsync`` each -- after
        every page's rows and every document row (decided 2026-10-27), so a
        crash or a power cut keeps every row written before it."""
        for handle in self._files.values():
            handle.flush()
            if sync:
                os.fsync(handle.fileno())
