"""Progress events of a PDF review run -- counts and states, never a name.

PDF pipeline, Phase 5-6. The DICOM side's :mod:`deid_lab.observer` is the
model: the runner emits events and returns data, and how any of it looks is
the caller's business (a notebook cell, a terminal, nothing). Two
differences, both decided 2026-10-14:

* **No event carries a file name, an identity or a path.** DICOM's
  ``on_file_start`` passes the path; a PDF review folder is PHI territory
  and progress output ends up in notebooks and tickets. A document is its
  index in the run (``doc_index``), a page its number.
* **Silence is the default.** :func:`resolve_pdf_observer` turns ``None``
  into :class:`NullPdfObserver`; the command line prints counts at the end.

Every event is keyword-only, and an observer cannot fail a run: whatever it
raises is swallowed and logged once per event, by exception type only.

=========================  ===================================================
event                      when, and with what
=========================  ===================================================
``on_discovery_complete``  units found: ``pdfs``, ``archives``,
                           ``unsupported`` (7z, RAR), ``unreadable``, and
                           ``unrecognised`` names (neither PDF nor archive)
``on_run_start``           ``documents`` (units selected), ``pages`` (the
                           census's count within the page limit, or None),
                           ``label``
``on_document_start``      ``index``, ``pages_to_scan`` (0 for a refusal or
                           a document that will not open)
``on_page_done``           ``index``, ``page_number``, ``pages_to_scan``,
                           ``state`` (the image scan's ``image_state``)
``on_document_done``       ``index``, ``status`` (``clean``, ``findings``,
                           ``incomplete``, ``error``, ``container`` for
                           an archive's own row, ``attached_not_pdf`` for
                           an attached non-PDF), ``complete``, ``findings``
``on_heartbeat``           ``done_pages``, ``elapsed`` -- at most every
                           :data:`HEARTBEAT_SECONDS` while pages are read
``on_finish``              ``documents``, ``complete``, ``incomplete``,
                           ``errors``, ``elapsed``
=========================  ===================================================
"""
from __future__ import annotations

import logging
from typing import Optional, Protocol, runtime_checkable

from deid_lab.observer import HEARTBEAT_SECONDS

logger = logging.getLogger(__name__)

__all__ = ["HEARTBEAT_SECONDS", "NullPdfObserver", "PdfReviewObserver",
           "resolve_pdf_observer"]


@runtime_checkable
class PdfReviewObserver(Protocol):
    """What a PDF review run reports while it goes. Structural: a class with
    any of these methods will do; :class:`NullPdfObserver` supplies the rest."""

    def on_discovery_complete(self, *, pdfs: int, archives: int, unsupported: int,
                              unreadable: int, unrecognised: int) -> None: ...

    def on_run_start(self, *, documents: int, pages: Optional[int], label: str) -> None: ...

    def on_document_start(self, *, index: int, pages_to_scan: int) -> None: ...

    def on_page_done(self, *, index: int, page_number: int, pages_to_scan: int,
                     state: str) -> None: ...

    def on_document_done(self, *, index: int, status: str, complete: bool,
                         findings: int) -> None: ...

    def on_heartbeat(self, *, done_pages: int, elapsed: float) -> None: ...

    def on_finish(self, *, documents: int, complete: int, incomplete: int, errors: int,
                  elapsed: float) -> None: ...


class NullPdfObserver:
    """Does nothing; the base worth inheriting -- override the events you want."""

    def on_discovery_complete(self, *, pdfs: int, archives: int, unsupported: int,
                              unreadable: int, unrecognised: int) -> None:
        pass

    def on_run_start(self, *, documents: int, pages: Optional[int], label: str) -> None:
        pass

    def on_document_start(self, *, index: int, pages_to_scan: int) -> None:
        pass

    def on_page_done(self, *, index: int, page_number: int, pages_to_scan: int,
                     state: str) -> None:
        pass

    def on_document_done(self, *, index: int, status: str, complete: bool,
                         findings: int) -> None:
        pass

    def on_heartbeat(self, *, done_pages: int, elapsed: float) -> None:
        pass

    def on_finish(self, *, documents: int, complete: int, incomplete: int, errors: int,
                  elapsed: float) -> None:
        pass


class _SafePdfObserver(NullPdfObserver):
    """Forwards to *delegate*; anything it raises is swallowed and logged
    once per event -- by exception type only, never its message."""

    def __init__(self, delegate):
        self._delegate = delegate
        self._complained: set = set()

    def _call(self, name: str, **kwargs) -> None:
        method = getattr(self._delegate, name, None)
        if method is None:
            return
        try:
            method(**kwargs)
        except Exception as exc:  # noqa: BLE001 -- progress never fails a run
            if name not in self._complained:
                self._complained.add(name)
                logger.debug("The PDF review observer raised %s in %s; that event is "
                             "ignored for the rest of the run", type(exc).__name__, name)

    def on_discovery_complete(self, *, pdfs, archives, unsupported, unreadable,
                              unrecognised):
        self._call("on_discovery_complete", pdfs=pdfs, archives=archives,
                   unsupported=unsupported, unreadable=unreadable, unrecognised=unrecognised)

    def on_run_start(self, *, documents, pages, label):
        self._call("on_run_start", documents=documents, pages=pages, label=label)

    def on_document_start(self, *, index, pages_to_scan):
        self._call("on_document_start", index=index, pages_to_scan=pages_to_scan)

    def on_page_done(self, *, index, page_number, pages_to_scan, state):
        self._call("on_page_done", index=index, page_number=page_number,
                   pages_to_scan=pages_to_scan, state=state)

    def on_document_done(self, *, index, status, complete, findings):
        self._call("on_document_done", index=index, status=status, complete=complete,
                   findings=findings)

    def on_heartbeat(self, *, done_pages, elapsed):
        self._call("on_heartbeat", done_pages=done_pages, elapsed=elapsed)

    def on_finish(self, *, documents, complete, incomplete, errors, elapsed):
        self._call("on_finish", documents=documents, complete=complete,
                   incomplete=incomplete, errors=errors, elapsed=elapsed)


def resolve_pdf_observer(observer: Optional[PdfReviewObserver]) -> NullPdfObserver:
    """*observer*, made safe to call: ``None`` is :class:`NullPdfObserver`;
    anything else is wrapped so that it cannot fail the run. Idempotent."""
    if isinstance(observer, _SafePdfObserver):
        return observer
    return _SafePdfObserver(NullPdfObserver() if observer is None else observer)
