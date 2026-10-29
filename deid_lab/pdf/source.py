"""Opening what discovery found: one stream of records, one per unit or refusal.

:func:`iter_documents` turns a :class:`~deid_lab.pdf.discover.PdfDiscovery`
into :class:`~deid_lab.pdf.records.SourceItem` -- a record for **every**
listed unit and every refusal, and the bytes of each PDF. The documents
ledger is written from this one stream, which is what makes "nothing is
silently dropped" checkable: a unit with no record is a bug, not a quiet
skip.

* **Identity.** ``chain[0]`` is the key exactly as listed; archive members
  follow verbatim, so ``a.zip!/b.zip!/c.pdf`` reads the same on Windows,
  Linux and S3. Chain plus positions is the unique key.
* **Content decides.** Discovery's kind only nominated the unit: a ``.pdf``
  that is really a ZIP is walked as one, a ``.zip`` that is really a PDF is
  yielded as one, and the disagreement goes in the record's ``detail``.
* **S3.** An object is **fully downloaded before anything from it is
  yielded** -- to memory up to :attr:`ArchiveLimits.spill_bytes` (64 MiB),
  else to a counter-named file in the run's WorkDir -- so a stream cannot
  time out while OCR runs on its first member. The client is the one passed
  in; this module never builds one.
* **Payload lifetime.** Each payload is closed when the next item is
  requested, and whatever is open is closed if the iteration is abandoned.
  A caller that keeps a PDF document open across ``next()`` breaks the
  Windows delete -- close the document first.
* **Logs** carry counts and exception class names only. ``str(OSError)``
  contains the file name, so the full error goes in the record's
  ``detail``, which is ledger data (PHI) and never logged.

``path_filter`` and ``exclude_dir`` were applied by discovery to the listed
key; they are **never** applied to archive members (operator decision,
2026-10-06). Member identities are in the ledger for filtering afterwards.
"""
from __future__ import annotations

import logging
from collections import Counter
from dataclasses import replace
from typing import Callable, Iterator, Optional

from deid_lab.pdf.containers import ArchiveBudget, ArchiveLimits, read_head, walk
from deid_lab.pdf.discover import (
    PDF,
    UNREADABLE as NOMINATED_UNREADABLE,
    UNSUPPORTED,
    PdfDiscovery,
    PdfUnit,
    kind_from_name,
    sniff,
)
from deid_lab.pdf.records import (
    CORRUPT_ARCHIVE,
    KIND_ARCHIVE,
    KIND_ENTRY,
    KIND_PDF,
    NOT_PDF,
    OK,
    UNREADABLE,
    UNSUPPORTED_FORMAT,
    SourceItem,
    SourceRecord,
)
from deid_lab.pdf.workdir import Payload, SpillIncomplete, WorkDir

logger = logging.getLogger(__name__)

__all__ = ["SourceItem", "SourceRecord", "iter_documents"]


def iter_documents(
    discovery: PdfDiscovery,
    *,
    work: WorkDir,
    s3_client=None,
    limits: ArchiveLimits = ArchiveLimits(),
    budget_for: Optional[Callable[[str], ArchiveBudget]] = None,
) -> Iterator[SourceItem]:
    """Yield a :class:`SourceItem` for every unit of *discovery* and every
    member and refusal inside it, in unit order, an archive's summary after
    its members.

    *work* holds anything spilled to disk; *s3_client* is required for an S3
    discovery (``ValueError`` otherwise, like the Phase 1 listing). *limits*
    are the archive limits, and ``spill_bytes`` also decides when an S3
    object goes to disk.

    *budget_for* (5-6) gives the byte budget of a listed key, by its key,
    for the archive walk to charge: the runner holds one per key and charges
    the same one for the attachments it reads afterwards (one budget across
    the walk and the attachments). By default each walk gets a fresh
    ``ArchiveBudget(limits)``.
    """
    if discovery.bucket is not None and s3_client is None:
        raise ValueError("reading S3 objects needs s3_client")
    if budget_for is None:
        def budget_for(_key: str) -> ArchiveBudget:
            return ArchiveBudget(limits)
    counts: Counter = Counter()
    items = _all_items(discovery, work, s3_client, limits, budget_for)
    current: Optional[Payload] = None
    try:
        for item in items:
            counts[item.record.status] += 1
            current = item.payload
            yield item
            if current is not None:
                current.close()
                current = None
    finally:
        if current is not None:
            current.close()
        items.close()
        logger.info("PDF sources: %d record(s) from %d unit(s) -- %s",
                    sum(counts.values()), len(discovery.units),
                    ", ".join(f"{counts[s]} {s}" for s in sorted(counts)) or "none")


def _all_items(discovery: PdfDiscovery, work: WorkDir, s3_client,
               limits: ArchiveLimits, budget_for) -> Iterator[SourceItem]:
    for unit in discovery.units:
        yield from _unit_items(unit, discovery.bucket, work, s3_client, limits, budget_for)


def _record(key: str, kind: str, status: str, **fields) -> SourceItem:
    return SourceItem(SourceRecord(chain=(key,), positions=(0,), kind=kind,
                                   status=status, **fields))


def _fetch(key: str, bucket: Optional[str], work: WorkDir, s3_client,
           limits: ArchiveLimits) -> Payload:
    """The unit's bytes. A local file is read where it is (never deleted);
    an S3 object is downloaded in full before this returns."""
    if bucket is None:
        return Payload(path=key)
    response = s3_client.get_object(Bucket=bucket, Key=key)
    body = response["Body"]
    length = response.get("ContentLength")
    try:
        if length is not None and length <= limits.spill_bytes:
            data = body.read()
            if len(data) != length:
                raise SpillIncomplete(f"stream ended at {len(data)} of {length} bytes")
            return Payload(data=data)
        return Payload(path=work.spill(body, length), work=work)
    finally:
        close = getattr(body, "close", None)
        if close is not None:
            close()


def _unit_items(unit: PdfUnit, bucket: Optional[str], work: WorkDir,
                s3_client, limits: ArchiveLimits, budget_for) -> Iterator[SourceItem]:
    key, nominated = unit
    if nominated == NOMINATED_UNREADABLE:
        yield _record(key, KIND_ENTRY, UNREADABLE,
                      detail="its first 1 KB could not be read at discovery")
        return
    if nominated == UNSUPPORTED:
        yield _record(key, KIND_ARCHIVE, UNSUPPORTED_FORMAT, complete=False,
                      detail="7z or RAR: deferred, not opened")
        return
    try:
        source: Optional[Payload] = _fetch(key, bucket, work, s3_client, limits)
        head = read_head(source)
    except Exception as exc:  # noqa: BLE001 -- recorded, never dropped
        logger.warning("A listed key could not be read (%s)", type(exc).__name__)
        yield _record(key, KIND_ENTRY, UNREADABLE,
                      detail=f"{type(exc).__name__}: {exc}")
        return
    named = kind_from_name(key)
    try:
        content = sniff(head)
        if content == "pdf":
            detail = "" if named == PDF else "content is a PDF; the name is not"
            item = _record(key, KIND_PDF, OK, detail=detail, size=source.size)
            item = SourceItem(item.record, source)
            source = None               # the item owns it now
            yield item
        elif content in ("zip", "tar", "compressed"):
            for item in walk(source, [key], [0], budget_for(key), work):
                if named == PDF and item.record.chain == (key,):
                    note = "named .pdf; content is an archive"
                    detail = f"{note}; {item.record.detail}" if item.record.detail else note
                    item = SourceItem(replace(item.record, detail=detail), item.payload)
                yield item
        elif content in ("7z", "rar"):
            yield _record(key, KIND_ARCHIVE, UNSUPPORTED_FORMAT, complete=False,
                          detail=f"content is {content}: deferred, not opened",
                          size=source.size)
        elif named == PDF:
            yield _record(key, KIND_PDF, NOT_PDF,
                          detail="named .pdf; content is not a PDF",
                          size=source.size)
        else:
            yield _record(key, KIND_ARCHIVE, CORRUPT_ARCHIVE, complete=False,
                          detail="content is neither a PDF nor an archive",
                          size=source.size)
    finally:
        if source is not None:
            source.close()
