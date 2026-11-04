"""What a document's scans came to: each scan's status, and the document's outcome.

PDF pipeline, Phase 5-3. Pure rules, no I/O, kept apart from the runner so
each can be tested as a table. They decide whether a document is reported
**clean**, and the worst failure this pipeline can have is a document
reported clean that was not fully read -- so every way of not reading it is a
reason, and ``clean`` means exactly "complete, with zero findings".

A scan's status (:func:`scan_status`)
-------------------------------------
=============  ===============================================================
``not_run``    the scan was turned off, or the document never opened
``error``      something it should have read was not: a page error, GLiNER
               failing (patterns alone were applied), pypdf unable to read the
               document (``metadata_unreadable``), or any other error a scan
               records -- **except** the kinds in :data:`NON_BLOCKING_KINDS`.
               Outranks ``partial``.
``partial``    the page limit stopped it before the last page
``ran``        everything it covers was read
=============  ===============================================================

``xfa_form`` is the one non-blocking kind (operator decision 2026-10-12):
the document's XFA datasets are listed as not scanned, as the other
not-scanned places are (coverage), and neither makes a document incomplete.

A document's outcome (:func:`document_outcome`)
-----------------------------------------------
``complete`` is True only when there is no reason against it. The reasons,
in this order: a source refusal (``not_pdf``, ``encrypted_member``,
``member_too_large``...); ``too_large``; an open error (``encrypted``,
``corrupt``, ``page_count_mismatch``...); ``unexpected:<type name>`` when
an exception no scan recorded stopped the document being read (5-12: the
document is an error row and the run goes on); ``scan_off:<scan>`` for each scan
turned off (2026-10-14: a scan off makes every document incomplete);
``page_limit``; ``page_errors``; ``gliner_failed``; ``metadata_unreadable``;
any other blocking error kind; and, so that no status can slip through
unexplained, ``scan_error:<scan>`` / ``not_run:<scan>`` /
``unknown_status:<scan>`` for a status the inputs do not otherwise account
for. ``clean`` is ``complete`` and zero findings -- nothing else.

A walked archive's own row is not a document to scan: its outcome is the
one reason ``container`` (5-14), never complete, never clean, and a run
counts it apart from complete and incomplete. So is a file attached to a
PDF that is not a PDF: the one reason ``attached_not_pdf`` (5-15).
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from enum import Enum
from typing import Iterable, List, Mapping, Optional, Sequence, Tuple

from deid_lab.pdf.annotations import XFA_FORM
from deid_lab.pdf.config import SCANS
from deid_lab.pdf.document import PdfErrorKind
from deid_lab.pdf.records import KIND_ARCHIVE, KIND_ENTRY, KIND_PDF, NOT_PDF, OK
from deid_lab.pdf.scan import GLINER_FAILED

__all__ = ["ATTACHED_NOT_PDF", "CONTAINER", "ERROR", "NON_BLOCKING_KINDS", "NOT_RUN", "Outcome", "PARTIAL", "RAN",
           "UNEXPECTED", "document_outcome", "is_cut", "scan_status"]

RAN = "ran"
PARTIAL = "partial"
NOT_RUN = "not_run"
ERROR = "error"

#: Error kinds a scan records that do not make it an error.
NON_BLOCKING_KINDS = frozenset({XFA_FORM})

#: Error kinds that belong to one page; all are reported as ``page_errors``.
PAGE_ERROR_KINDS = frozenset(kind.value for kind in (
    PdfErrorKind.PAGE_LOAD_FAILED, PdfErrorKind.RENDER_FAILED,
    PdfErrorKind.PAGE_TOO_LARGE, PdfErrorKind.BAD_GEOMETRY))

#: Reasons named for the error kinds behind them, after ``page_errors``.
_NAMED_KINDS = (GLINER_FAILED, PdfErrorKind.METADATA_UNREADABLE.value)

#: The reason, and pages.csv's ``skip_reason``, when an exception no scan
#: turned into a recorded error stopped a document being read (5-12):
#: ``unexpected:<type name>`` in ``incomplete_reasons``.
UNEXPECTED = "unexpected"
_TYPE_NAME = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")

#: The one reason of a walked archive's own row (5-14): it lists what the
#: archive held -- each member has a row of its own -- and is not a document
#: to scan, so it is counted apart (``containers``), never as incomplete.
#: Never complete, never clean.
CONTAINER = "container"

#: The one reason of a file attached to a PDF that is not a PDF (an entry
#: refused ``not_pdf``, 5-15): attached, not a PDF, its contents not
#: scanned -- its name is, by the annotation scan, and its parent lists it
#: under ``attachment_contents`` in ``not_scanned``. Counted apart
#: (``not_pdf_attachments``), never clean. A file that *claims* to be a PDF
#: (named .pdf, or nominated by the probe) and is not one stays an error.
ATTACHED_NOT_PDF = "attached_not_pdf"


def _kind(error) -> str:
    """The kind of a :class:`~deid_lab.pdf.scan.ScanError`, a
    :class:`PdfErrorKind`, a problem, or a plain string.

    ⚠️ Never compare a ``str`` enum by hashing it: ``PdfErrorKind`` hashes by
    its *name*, so ``PdfErrorKind.METADATA_UNREADABLE in {"metadata_unreadable"}``
    is False. Everything is turned into its value first.
    """
    kind = getattr(error, "kind", error)
    if isinstance(kind, Enum):
        kind = kind.value
    return str(kind)


def _blocking(errors: Iterable) -> List[str]:
    return [k for k in (_kind(e) for e in errors) if k not in NON_BLOCKING_KINDS]


def is_cut(page_count: Optional[int], limit: Optional[int]) -> bool:
    """Does a page limit stop a document of *page_count* pages early? A
    document of exactly *limit* pages is read whole."""
    return limit is not None and page_count is not None and page_count > limit


def scan_status(enabled: bool, opened: bool, page_errors: int,
                scan_errors: Sequence, cut_by_limit: bool) -> str:
    """One scan's status for one document; see the module docstring.

    *page_errors* counts pages the scan could not read; *scan_errors* are its
    :class:`~deid_lab.pdf.scan.ScanError` (or kinds); *cut_by_limit* is
    :func:`is_cut` for the image and text-layer scans and False for the
    others, which the limit does not cover.
    """
    if not enabled or not opened:
        return NOT_RUN
    if page_errors or _blocking(scan_errors):
        return ERROR
    if cut_by_limit:
        return PARTIAL
    return RAN


@dataclass(frozen=True)
class Outcome:
    """``complete`` -- nothing against it; ``incomplete_reasons`` -- what
    is, in a stable order; ``clean`` -- complete with zero findings."""

    complete: bool
    incomplete_reasons: Tuple[str, ...]
    clean: bool


def document_outcome(*, statuses: Mapping[str, str], findings: int,
                     scan_errors: Optional[Mapping[str, Sequence]] = None,
                     page_errors: Optional[Mapping[str, int]] = None,
                     scans_off: Iterable[str] = (), problems: Sequence = (),
                     open_error=None, too_large: bool = False,
                     source_status: str = OK, unexpected: Optional[str] = None,
                     kind: str = KIND_PDF) -> Outcome:
    """A document's outcome from its scans' *statuses* (``{scan: status}``,
    one per :data:`~deid_lab.pdf.config.SCANS`; a missing scan is not run)
    and what lay behind them.

    *scan_errors* / *page_errors* are per scan; *scans_off* the scans turned
    off; *problems* the open document's non-fatal problems
    (``metadata_unreadable`` when pypdf could not read it, whatever scans
    ran); *open_error* the fatal kind when it would not open; *too_large* a
    file over the size limit; *source_status* the source record's status.
    *findings* counts every scan's finding rows. *unexpected* (5-12) is the
    type name of an exception no scan turned into a recorded error, which
    stopped the document being read: the reason ``unexpected:<type name>``,
    which explains every status (the type name only -- never the message).
    *kind* is the source record's (5-14): a walked archive's own row
    (``archive``, ``ok``) is :data:`CONTAINER` and nothing else; an attached
    file that is not a PDF (``entry``, ``not_pdf``) is :data:`ATTACHED_NOT_PDF`
    and nothing else (5-15).
    """
    if kind == KIND_ARCHIVE and source_status == OK:
        return Outcome(complete=False, incomplete_reasons=(CONTAINER,), clean=False)
    if kind == KIND_ENTRY and source_status == NOT_PDF:
        return Outcome(complete=False, incomplete_reasons=(ATTACHED_NOT_PDF,), clean=False)
    scan_errors = scan_errors or {}
    page_errors = page_errors or {}
    off = set(scans_off)
    opened = source_status == OK and not too_large and open_error is None
    reasons: List[str] = []
    if source_status != OK:
        reasons.append(str(source_status))
    if too_large:
        reasons.append("too_large")
    if open_error is not None:
        reasons.append(_kind(open_error))
    if unexpected is not None:
        if not isinstance(unexpected, str) or not _TYPE_NAME.fullmatch(unexpected):
            raise ValueError("unexpected is an exception's type name, nothing else")
        reasons.append(f"{UNEXPECTED}:{unexpected}")
    reasons.extend(f"scan_off:{name}" for name in SCANS if name in off)

    status = {name: statuses.get(name, NOT_RUN) for name in SCANS}
    blocking = {name: _blocking(scan_errors.get(name, ())) for name in SCANS}
    kinds = [k for name in SCANS for k in blocking[name]] + [_kind(p) for p in problems]
    if PARTIAL in status.values():
        reasons.append("page_limit")
    if any(page_errors.get(name, 0) for name in SCANS) or PAGE_ERROR_KINDS & set(kinds):
        reasons.append("page_errors")
    reasons.extend(k for k in _NAMED_KINDS if k in kinds)
    named = PAGE_ERROR_KINDS | set(_NAMED_KINDS)
    reasons.extend(sorted({k for k in kinds if k not in named}))

    # No status may go unexplained -- an unexpected error explains them all.
    for name in SCANS if unexpected is None else ():
        if status[name] == ERROR and not blocking[name] and not page_errors.get(name, 0):
            reasons.append(f"scan_error:{name}")
        elif status[name] == NOT_RUN and name not in off and opened:
            reasons.append(f"not_run:{name}")
        elif status[name] not in (RAN, PARTIAL, NOT_RUN, ERROR):
            reasons.append(f"unknown_status:{name}")

    reasons = list(dict.fromkeys(reasons))
    complete = not reasons
    return Outcome(complete=complete, incomplete_reasons=tuple(reasons),
                   clean=complete and findings == 0)
