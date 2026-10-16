"""The census: what a PDF review run will read, counted before it starts.

PDF pipeline, Phase 5-2. :func:`take_census` opens every selected unit the way
the run will -- :func:`~deid_lab.pdf.source.iter_documents`, archives
included, then :class:`~deid_lab.pdf.document.PdfDocumentHandle` (pdfium and
pypdf only, **no model**) -- and records for each document its page count,
whether it opened and why not, its size and whether it sits in an archive.
That feeds preflight checks 15-19 (:meth:`PdfReviewConfig.validate
<deid_lab.pdf.config.PdfReviewConfig.validate>`): an empty selection, files
over the size limit, what the page limit will cut, a run-time estimate with
and without the limit, and the documents that won't open.

* **Identities stay in memory.** A :class:`DocumentCensus` holds the chain
  of names so the run can match its rows, but no ``repr``, log line or count
  carries one -- file names are PHI.
* **Its own work folder.** Anything spilled (an S3 object, a large archive
  member) goes to a :class:`~deid_lab.pdf.workdir.WorkDir` named
  ``<run_id>_census`` under the review folder, removed when the census ends.
* **One size limit.** ``limits.max_member_bytes`` is the limit for an archive
  member (the archive walker refuses those, ``member_too_large``) and here
  for a loose file too: a loose file larger is recorded ``too_large`` and not
  opened. :attr:`PdfReviewConfig.archive_limits
  <deid_lab.pdf.config.PdfReviewConfig.archive_limits>` sets it from
  ``max_file_bytes``.
* **S3 is opt-in** (``census_s3``, operator decision 2026-10-14): counting
  means reading every object twice. Without it the census holds the listing
  counts only, and the preflight says what it cannot tell.
"""
from __future__ import annotations

import logging
from collections import Counter
from dataclasses import dataclass, field
from typing import Dict, Optional, Tuple

from deid_lab.pdf.containers import ArchiveLimits
from deid_lab.pdf.discover import PdfDiscovery
from deid_lab.pdf.document import PdfDocumentHandle, PdfOpenError
from deid_lab.pdf.outcome import is_cut
from deid_lab.pdf.records import KIND_ARCHIVE, MEMBER_TOO_LARGE, OK
from deid_lab.pdf.source import iter_documents
from deid_lab.pdf.workdir import WorkDir
from deid_lab.utils.run_stamp import new_run_id

logger = logging.getLogger(__name__)

__all__ = ["Census", "DocumentCensus", "take_census"]

#: The census's work folder, beside the run's: ``<run_id>_census``.
CENSUS_SUFFIX = "_census"


@dataclass(frozen=True)
class DocumentCensus:
    """One document, or one thing refused before it could be opened.

    *status* is the source record's: ``ok`` for a PDF that reached the
    opener, else the refusal (``not_pdf``, ``encrypted_member``,
    ``member_too_large``, ``unsupported_format``...). *opened* is True when
    :class:`PdfDocumentHandle` opened it; *error_kind* says why not
    (a fatal :class:`~deid_lab.pdf.document.PdfErrorKind` value). *problems*
    are the non-fatal kinds an open document carries (``metadata_unreadable``).
    *too_large* is a loose file over the size limit, never opened.

    *chain* and *positions* are the identity
    (:func:`~deid_lab.pdf.records.identity_of`) -- kept out of ``repr``.
    """

    chain: Tuple[str, ...] = field(repr=False)
    positions: Tuple[int, ...] = field(repr=False)
    status: str = OK
    size: Optional[int] = None
    in_archive: bool = False
    too_large: bool = False
    opened: bool = False
    error_kind: Optional[str] = None
    page_count: Optional[int] = None
    problems: Tuple[str, ...] = ()

    @property
    def refused(self) -> bool:
        """Refused before any opener saw it (a source refusal)."""
        return self.status != OK

    def pages_scanned(self, limit: Optional[int]) -> int:
        """Pages the image and text-layer scans will read: the first *limit*
        (``None``: all). 0 for a document that won't open."""
        pages = self.page_count or 0
        return pages if limit is None else min(pages, limit)

    def pages_skipped(self, limit: Optional[int]) -> int:
        """Pages past the limit, which those two scans will not read."""
        return (self.page_count or 0) - self.pages_scanned(limit)


@dataclass(frozen=True)
class Census:
    """What a run will read. *counted* is False when no document was opened
    (an S3 run without ``census_s3``): then only the listing counts are known.

    *listed*, *matched* and *not_pdf_or_archive* are the listing's counts
    (``exclude_dir`` survivors, ``path_filter`` survivors, and of those the
    names that are neither PDF nor archive); *units* how many were selected.
    """

    counted: bool
    listed: int
    matched: int
    not_pdf_or_archive: int
    units: int
    documents: Tuple[DocumentCensus, ...] = ()

    @property
    def found(self) -> int:
        """PDFs, archives and unreadable keys among the matched names."""
        return self.matched - self.not_pdf_or_archive

    def pages(self, limit: Optional[int] = None) -> int:
        """Pages the image and text-layer scans will read, every document its
        own *limit*."""
        return sum(d.pages_scanned(limit) for d in self.documents)

    def cut(self, limit: Optional[int]) -> Tuple[DocumentCensus, ...]:
        """The documents the page limit cuts short."""
        return tuple(d for d in self.documents if is_cut(d.page_count, limit))

    def over_size(self) -> Tuple[DocumentCensus, ...]:
        """Loose files over the limit, and archive members the walker refused."""
        return tuple(d for d in self.documents
                     if d.too_large or d.status == MEMBER_TOO_LARGE)

    def unopened(self) -> Counter:
        """Documents that reached the opener and failed, by error kind."""
        return Counter(d.error_kind for d in self.documents
                       if not d.refused and not d.too_large and not d.opened)

    def refusals(self) -> Counter:
        """Source refusals other than size, by status."""
        return Counter(d.status for d in self.documents
                       if d.refused and d.status != MEMBER_TOO_LARGE)

    def counts(self, limit: Optional[int] = None) -> Dict[str, int]:
        """Counts only -- what a tool may print."""
        opened = [d for d in self.documents if d.opened]
        return {
            "units": self.units,
            "documents_opened": len(opened),
            "in_archives": sum(1 for d in opened if d.in_archive),
            "pages": self.pages(),
            "pages_within_limit": self.pages(limit),
            "documents_cut_by_limit": len(self.cut(limit)),
            "over_size_limit": len(self.over_size()),
            "will_not_open": sum(self.unopened().values()),
            "refused": sum(self.refusals().values()),
            "metadata_unreadable": sum(1 for d in opened if d.problems),
        }


def _open(item, record, limits: ArchiveLimits) -> DocumentCensus:
    common = dict(chain=record.chain, positions=record.positions, status=record.status,
                  size=record.size, in_archive=len(record.chain) > 1)
    if record.status != OK or item.payload is None:
        return DocumentCensus(**common)
    if len(record.chain) == 1 and record.size is not None \
            and record.size > limits.max_member_bytes:
        return DocumentCensus(too_large=True, **common)
    payload = item.payload
    source = payload.data if payload.data is not None else payload.path
    try:
        with PdfDocumentHandle.open(source) as handle:
            return DocumentCensus(opened=True, page_count=handle.page_count,
                                  problems=tuple(p.kind.value for p in handle.problems),
                                  **common)
    except PdfOpenError as exc:
        return DocumentCensus(error_kind=exc.kind.value, **common)


def take_census(discovery: PdfDiscovery, *, review_dir, s3_client=None,
                limits: ArchiveLimits = ArchiveLimits(), count_pages: bool = True,
                run_id: Optional[str] = None) -> Census:
    """Open every unit of *discovery* (already selected) and count it.

    *count_pages* False opens nothing -- the listing counts only. *review_dir*
    holds the census's own work folder, ``<run_id>_census``, removed before
    this returns. Logs carry counts only.
    """
    listing = dict(counted=count_pages, listed=discovery.listed, matched=discovery.matched,
                   not_pdf_or_archive=len(discovery.unrecognised),
                   units=len(discovery.units))
    if not count_pages:
        return Census(**listing)
    documents = []
    with WorkDir(review_dir, f"{run_id or new_run_id()}{CENSUS_SUFFIX}") as work:
        for item in iter_documents(discovery, work=work, s3_client=s3_client,
                                   limits=limits):
            record = item.record
            if record.kind == KIND_ARCHIVE and record.status == OK:
                continue        # an archive's summary: its members are the documents
            documents.append(_open(item, record, limits))
    census = Census(documents=tuple(documents), **listing)
    logger.info("PDF census: %d unit(s), %d document(s) opened, %d page(s), "
                "%d won't open, %d refused", census.units,
                sum(1 for d in documents if d.opened), census.pages(),
                sum(census.unopened().values()), sum(census.refusals().values()))
    return census
