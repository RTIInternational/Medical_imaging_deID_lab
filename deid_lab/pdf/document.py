"""Opening a PDF: one handle over both libraries, and exactly why one won't open.

PDF pipeline, Phase 2b. Two libraries read every document (Phase 0, M4):
``pypdfium2`` renders pages and reads the text layer, annotations and form
fields; ``pypdf`` reads XMP and the full document information dictionary,
which pdfium cannot. :class:`PdfDocumentHandle` opens both, checks they agree,
and closes both.

A file that will not open is an error row, never a clean one
---------------------------------------------------------------
An encrypted PDF holds pages nobody looked at. Every failure therefore gets a
:class:`PdfErrorKind`, and the kinds that stop a document are
:attr:`~PdfErrorKind.fatal`:

=====================  =========================================================
ENCRYPTED              pdfium error 4: a user password is set. **No password is
                       ever taken** -- an owner-password-only file opens
                       without one, and a locked one is reported, not unlocked.
UNSUPPORTED_SECURITY   pdfium error 5: a security handler pdfium cannot use.
CORRUPT                pdfium error 3 (format), 1 (unknown), or a document with
                       no pages; and any code pdfium may add later.
UNREADABLE             pdfium error 2 (file), or the operating system refused.
PAGE_COUNT_MISMATCH    pdfium and pypdf disagree on the page count. Probed: a
                       ``/Count 3`` -> ``/Count 5`` tamper gives pdfium 5 pages,
                       the last two unloadable, and pypdf 3. Neither is
                       trustworthy, so neither is used.
=====================  =========================================================

The kind is decided from pdfium's error **code**, never its message: the text
belongs to pypdfium2 and changes between versions.

Non-fatal: METADATA_UNREADABLE
------------------------------
pdfium repairs more than pypdf does -- probed: with the cross-reference table
and trailer cut off, pdfium rebuilds the file and pypdf fails in both its
modes. Operator decision (2026-10-06): **scan the pages anyway**. The handle
opens with :attr:`~PdfDocumentHandle.pypdf` set to ``None``, a
METADATA_UNREADABLE entry in :attr:`~PdfDocumentHandle.problems`, and
:attr:`~PdfDocumentHandle.complete` false, so the metadata and annotation
scans record an error rather than "nothing found".

pypdf runs with ``strict=False`` and repairs what it can (a ``startxref`` a
few bytes off, for instance). What it says while repairing is captured from
the ``pypdf`` logger and kept as :attr:`~PdfDocumentHandle.pypdf_notes`.

File names are PHI
------------------
No message, detail, note or ``repr`` here contains the path, and a
:class:`PdfOpenError` is raised ``from None``, so a traceback cannot print the
``FileNotFoundError`` that named it.

Windows holds the file
----------------------
pdfium keeps the operating-system handle of a file it opened by path until the
document is closed, and Windows will not delete an open file -- so a temp file
holding PHI would stay behind. Every way out closes it: :meth:`close`, the end
of a ``with`` block, and a failed open (the pdfium document is closed before
the error propagates). pypdf reads a path into memory and keeps no handle.
"""
from __future__ import annotations

import io
import logging
import os
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import List, Optional, Tuple, Union

import pypdfium2 as pdfium
import pypdfium2.raw as pdfium_c
from pypdf import PdfReader

__all__ = [
    "PdfDocumentHandle",
    "PdfErrorKind",
    "PdfOpenError",
    "PdfProblem",
]

Source = Union[str, "os.PathLike[str]", bytes]


class PdfErrorKind(str, Enum):
    """Why a document, or one page of it, could not be read.

    A ``str`` so a ledger can write it as is.
    """

    # Document level: the document is an error row.
    ENCRYPTED = "encrypted"
    UNSUPPORTED_SECURITY = "unsupported_security"
    CORRUPT = "corrupt"
    PAGE_COUNT_MISMATCH = "page_count_mismatch"
    UNREADABLE = "unreadable"
    # Document level, not fatal: pages are scanned, the document is incomplete.
    METADATA_UNREADABLE = "metadata_unreadable"
    # Page level: the page is an error row; the other pages carry on.
    PAGE_LOAD_FAILED = "page_load_failed"
    RENDER_FAILED = "render_failed"
    PAGE_TOO_LARGE = "page_too_large"
    BAD_GEOMETRY = "bad_geometry"

    @property
    def fatal(self) -> bool:
        """True when nothing in the document can be scanned."""
        return self in _FATAL


_FATAL = frozenset({
    PdfErrorKind.ENCRYPTED,
    PdfErrorKind.UNSUPPORTED_SECURITY,
    PdfErrorKind.CORRUPT,
    PdfErrorKind.PAGE_COUNT_MISMATCH,
    PdfErrorKind.UNREADABLE,
})

#: pdfium's document-loading error codes (``FPDF_ERR_*``). Anything not listed,
#: including 0 -- "success", which pypdfium2 reports for a zero-page document --
#: is CORRUPT.
_PDFIUM_KINDS = {
    2: PdfErrorKind.UNREADABLE,             # FPDF_ERR_FILE
    4: PdfErrorKind.ENCRYPTED,              # FPDF_ERR_PASSWORD
    5: PdfErrorKind.UNSUPPORTED_SECURITY,   # FPDF_ERR_SECURITY
}
_PDFIUM_NAMES = {0: "no pages", 1: "unknown", 2: "file", 3: "format", 4: "password",
                 5: "security handler", 6: "page"}


class PdfOpenError(Exception):
    """A document that cannot be scanned at all.

    ``kind`` is always :attr:`~PdfErrorKind.fatal`; ``detail`` says what
    happened and never names the file.
    """

    def __init__(self, kind: PdfErrorKind, detail: str):
        if not PdfErrorKind(kind).fatal:
            raise ValueError(f"{kind!r} does not stop a document; record it, don't raise it")
        super().__init__(f"{kind.value}: {detail}")
        self.kind = PdfErrorKind(kind)
        self.detail = detail


@dataclass(frozen=True)
class PdfProblem:
    """A non-fatal, document-level problem: the pages are still scanned."""

    kind: PdfErrorKind
    detail: str


class _Notes(logging.Handler):
    """Collects what pypdf logs while it opens (and repairs) a document."""

    def __init__(self) -> None:
        super().__init__(logging.WARNING)
        self.messages: List[str] = []

    def emit(self, record: logging.LogRecord) -> None:
        try:
            self.messages.append(record.getMessage())
        except Exception:  # noqa: BLE001 -- a bad log record must not fail the open
            self.messages.append(f"(unformattable {record.levelname} from {record.name})")


def _scrubber(source: Source):
    """A function removing every spelling of the file's name from a message."""
    if isinstance(source, bytes):
        return lambda text: text
    path = Path(source)
    names = {str(source), str(path), path.name}
    try:
        names.add(str(path.resolve()))
    except (OSError, ValueError):
        pass
    names = sorted((n for n in names if n), key=len, reverse=True)

    def scrub(text: str) -> str:
        for name in names:
            text = text.replace(name, "<document>")
        return text

    return scrub


def _open_pdfium(source: Source) -> "pdfium.PdfDocument":
    try:
        return pdfium.PdfDocument(source if isinstance(source, bytes) else Path(source))
    except pdfium.PdfiumError as exc:
        code = exc.err_code
        raise PdfOpenError(
            _PDFIUM_KINDS.get(code, PdfErrorKind.CORRUPT),
            f"pdfium could not open the document "
            f"(error code {code}: {_PDFIUM_NAMES.get(code, 'unrecognised')})",
        ) from None
    except OSError as exc:
        raise PdfOpenError(
            PdfErrorKind.UNREADABLE,
            f"the file could not be read ({type(exc).__name__}, errno {exc.errno})",
        ) from None


def _open_pypdf(source: Source, scrub) -> Tuple[Optional[PdfReader], Tuple[str, ...],
                                                  Optional[PdfProblem]]:
    """``(reader or None, notes, problem or None)``. Never raises an ``Exception``."""
    notes = _Notes()
    logger = logging.getLogger("pypdf")
    level = logger.level
    logger.addHandler(notes)
    if logger.getEffectiveLevel() > logging.WARNING:
        logger.setLevel(logging.WARNING)
    try:
        stream = io.BytesIO(source) if isinstance(source, bytes) else os.fspath(source)
        reader = PdfReader(stream, strict=False)
        len(reader.pages)          # walks the page tree: most repairs happen here
        problem = None
    except Exception as exc:  # noqa: BLE001 -- every pypdf failure is METADATA_UNREADABLE
        reader = None
        problem = PdfProblem(
            PdfErrorKind.METADATA_UNREADABLE,
            scrub(f"pypdf could not read the document ({type(exc).__name__}: {exc})"),
        )
    finally:
        logger.removeHandler(notes)
        logger.setLevel(level)
    return reader, tuple(scrub(m) for m in notes.messages), problem


class PdfDocumentHandle:
    """One open document, in both libraries. Use :meth:`open`.

    ::

        with PdfDocumentHandle.open(path_or_bytes) as handle:
            handle.pdfium      # pypdfium2.PdfDocument
            handle.pypdf       # pypdf.PdfReader, or None when it could not read it

    :meth:`open` raises :class:`PdfOpenError` for a fatal problem. pdfium is
    not thread-safe: use a handle from one thread.
    """

    def __init__(self, pdf: "pdfium.PdfDocument", reader: Optional[PdfReader], *,
                 form_type: int, forms_initialised: bool,
                 pypdf_notes: Tuple[str, ...], problems: Tuple[PdfProblem, ...]):
        self._pdf: Optional[pdfium.PdfDocument] = pdf
        self._reader = reader
        self._closed = False
        self.page_count = len(pdf)
        self.encrypted = pdfium_c.FPDF_GetSecurityHandlerRevision(pdf) != -1
        self.form_type = form_type
        self.forms_initialised = forms_initialised
        self.pypdf_notes = pypdf_notes
        self.problems = problems

    @classmethod
    def open(cls, path_or_bytes: Source) -> "PdfDocumentHandle":
        """Open *path_or_bytes* in pdfium, then pypdf, and check they agree.

        Raises :class:`PdfOpenError` when the document cannot be scanned; the
        pdfium document is closed before it propagates.
        """
        if not isinstance(path_or_bytes, (bytes, str, os.PathLike)):
            raise TypeError(f"expected a path or bytes, got {type(path_or_bytes).__name__}")
        pdf = _open_pdfium(path_or_bytes)
        try:
            # Before any page is loaded: pdfium only draws form fields (filled
            # values a reader sees) on pages loaded after the form environment.
            form_type = pdf.get_formtype()
            forms_initialised = False
            if form_type != pdfium_c.FORMTYPE_NONE:
                pdf.init_forms()
                forms_initialised = pdf.formenv is not None
            reader, notes, problem = _open_pypdf(path_or_bytes, _scrubber(path_or_bytes))
            if reader is not None and len(reader.pages) != len(pdf):
                raise PdfOpenError(
                    PdfErrorKind.PAGE_COUNT_MISMATCH,
                    f"pdfium counts {len(pdf)} pages and pypdf {len(reader.pages)}",
                )
            return cls(pdf, reader, form_type=form_type, forms_initialised=forms_initialised,
                       pypdf_notes=notes, problems=(problem,) if problem else ())
        except BaseException:
            pdf.close()
            raise

    # ── state ──
    @property
    def closed(self) -> bool:
        return self._closed

    @property
    def complete(self) -> bool:
        """False when part of the document cannot be read (see :attr:`problems`)."""
        return not self.problems

    @property
    def pdfium(self) -> "pdfium.PdfDocument":
        if self._closed:
            raise ValueError("the document is closed")
        return self._pdf

    @property
    def pypdf(self) -> Optional[PdfReader]:
        if self._closed:
            raise ValueError("the document is closed")
        return self._reader

    # ── lifecycle ──
    def close(self) -> None:
        """Release both libraries' hold on the document. Safe to call twice."""
        if self._closed:
            return
        self._closed = True
        pdf, self._pdf, self._reader = self._pdf, None, None
        pdf.close()

    def __enter__(self) -> "PdfDocumentHandle":
        return self

    def __exit__(self, *_exc) -> None:
        self.close()

    def __repr__(self) -> str:
        state = "closed" if self.closed else f"{self.page_count} pages"
        return f"<PdfDocumentHandle {state}{'' if self.complete else ', incomplete'}>"
