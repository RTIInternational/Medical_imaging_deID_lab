"""Files attached inside a PDF, as documents of their own.

PDF pipeline, Phase 5-5. Scan 4 reads every attached file's *name*
(:mod:`~deid_lab.pdf.annotations`); this reads their *contents*. The failure
it exists to prevent is an attachment that goes unread while its parent
reads as clean -- so every attached file comes back as a
:class:`~deid_lab.pdf.records.SourceItem`, exactly as an archive member does,
and the runner writes a documents-ledger row for each:

======================  =======================================================
what is attached        what comes back
======================  =======================================================
a PDF                   ``ok`` with its bytes: a nested document, scanned like
                        any other (and its own attachments read in turn)
a ZIP or tar            walked by :func:`~deid_lab.pdf.containers.walk`, its
                        members and summary yielded as for a listed archive
an encrypted PDF        ``encrypted_member``, no bytes -- an error row, never
                        clean (a user password is set; none is ever taken)
7z, RAR                 ``unsupported_format``
named .pdf, not one     ``not_pdf`` as a PDF (kind ``pdf``): it claimed to be a
                        PDF, so it is an error row, as a listed file or an
                        archive member named .pdf is (5-15)
anything else           ``not_pdf`` as an entry: its name was scanned, its
                        contents are not -- listed in its own category
                        (``attached_not_pdf``, 5-15), never clean
nothing embedded        ``unreadable`` (a file specification naming an
                        outside file)
======================  =======================================================

Where they are found: the document's ``/EmbeddedFiles`` name tree first, in
tree order, then each page's ``FileAttachment`` annotations, page by page in
``/Annots`` order. Each gets the next position, so chain plus positions stays
the unique key. The bytes are read with pdfium, which decrypts an
owner-password-only parent's streams.

⚠️ **The name is read with pypdf.** pdfium "decodes" a file name for the
platform: on Windows every ``/`` becomes ``\\`` (``dir/a.pdf`` reads
``dir\\a.pdf``), and a one-character name reads as empty, everywhere. The
identity must read the same on every platform, so it is the file
specification's own ``/UF`` (else ``/F``, ``/Unix``, ``/Mac``, ``/DOS`` --
pdfium's order) found through pypdf by the same position; pdfium's name is
used only when pypdf cannot read the document or the two disagree on where
the attachments are. (Scan 4 writes pdfium's name in its rows.)

Identity, never a path
----------------------
An attachment's identity is its parent's chain plus its name::

    batch/visit.pdf!/labs.zip!/scan.pdf

The name is identity only. Its bytes go to memory, or past
:attr:`~deid_lab.pdf.containers.ArchiveLimits.spill_bytes` to a
counter-named file in the run's :class:`~deid_lab.pdf.workdir.WorkDir` --
never a file named after it, never the system temp folder. An absolute,
``..``, drive-letter or NUL name is still read, and flagged ``unsafe_name``,
as :mod:`~deid_lab.pdf.containers` does.

The archive limits, shared
--------------------------
A PDF is a layer, as an archive is: one whose chain is longer than
``max_depth`` does not have its attachments opened -- each is recorded
``depth_limit``. An attached archive is walked at the next layer, so the
walk applies the same rule, and a listed ``a.zip!/b.pdf!/c.zip`` is three
layers deep. ``max_member_bytes`` bounds an attachment as it bounds a member
(``member_too_large``): one size limit (operator decision, 2026-10-16). Every
byte read out is charged to the listed key's
:class:`~deid_lab.pdf.containers.ArchiveBudget` -- the same one its archive
walk charged -- and once it is spent the attachment that crossed it is
recorded ``archive_total_limit`` and the rest ``not_examined``.

⚠️ pdfium decompresses an attachment whole to report its size, so the
compression-ratio guard an archive member gets does not apply here before
the size limit does; pdfium caps a single decoded stream itself.

Lifetime and logs
-----------------
As with :func:`~deid_lab.pdf.source.iter_documents`, each payload is closed
when the next item is requested, and whatever is open is closed if the
iteration is abandoned -- so a caller that opens an attached PDF must close
it before asking for the next item (Windows will not delete an open file).
The parent document must stay open while the iteration runs. Logs carry
counts by status only: never a name, an identity or a path.
"""
from __future__ import annotations

import ctypes
import logging
from collections import Counter
from typing import Iterator, NamedTuple, Optional, Sequence, Tuple

import pypdfium2.raw as pdfium_c

from deid_lab.pdf.containers import ArchiveBudget, ArchiveLimits, unsafe_name, walk
from deid_lab.pdf.discover import HEAD_BYTES, PDF, kind_from_name, sniff
from deid_lab.pdf.document import PdfDocumentHandle, PdfErrorKind, PdfOpenError
from deid_lab.pdf.records import (
    ARCHIVE_TOTAL_LIMIT,
    DEPTH_LIMIT,
    ENCRYPTED_MEMBER,
    ENTRY_LIMIT,
    KIND_ARCHIVE,
    KIND_ENTRY,
    KIND_PDF,
    MEMBER_TOO_LARGE,
    NOT_EXAMINED,
    NOT_PDF,
    OK,
    UNREADABLE,
    UNSUPPORTED_FORMAT,
    SourceItem,
    SourceRecord,
)
from deid_lab.pdf.workdir import Payload, WorkDir

logger = logging.getLogger(__name__)

__all__ = ["iter_attachments"]

#: pdfium's annotation subtype for a file attachment.
_FILE_ATTACHMENT = 17

#: Open errors that mean "locked": the bytes are there, the pages are not.
_LOCKED = (PdfErrorKind.ENCRYPTED, PdfErrorKind.UNSUPPORTED_SECURITY)


class _Attachment(NamedTuple):
    """One attached file, while the page that holds it is loaded."""

    position: int
    name: str
    where: str
    handle: object            # FPDF_ATTACHMENT, or None when it could not be had
    problem: str = ""         # why there is no handle


# ──────────────────────────────────────────────────────────── pdfium ──
def _name(attachment) -> str:
    size = pdfium_c.FPDFAttachment_GetName(attachment, None, 0)
    if size <= 2:
        return ""
    buffer = ctypes.create_string_buffer(size)
    pdfium_c.FPDFAttachment_GetName(
        attachment, ctypes.cast(buffer, ctypes.POINTER(pdfium_c.FPDF_WCHAR)), size)
    return buffer.raw[:size - 2].decode("utf-16-le", "replace")


def _size(attachment) -> Optional[int]:
    """The decoded size, or ``None`` when nothing is embedded."""
    size = ctypes.c_ulong(0)
    if not pdfium_c.FPDFAttachment_GetFile(attachment, None, 0, ctypes.byref(size)):
        return None
    return int(size.value)


def _read(attachment, size: int) -> Optional[bytes]:
    if size == 0:
        return b""
    buffer = ctypes.create_string_buffer(size)
    out = ctypes.c_ulong(0)
    if not pdfium_c.FPDFAttachment_GetFile(attachment, buffer, size, ctypes.byref(out)) \
            or out.value != size:
        return None
    return buffer.raw[:size]


# ───────────────────────────────────────────────────── pypdf: the names ──
#: Where a file specification keeps its name, in the order pdfium reads them.
_NAME_KEYS = ("/UF", "/F", "/Unix", "/Mac", "/DOS")


def _resolved(value):
    return value.get_object() if hasattr(value, "get_object") else value


def _spec_name(spec) -> Optional[str]:
    """A file specification's own name, as written; ``None`` if it has none."""
    spec = _resolved(spec)
    if isinstance(spec, str):
        return str(spec)
    if not hasattr(spec, "get"):
        return None
    for key in _NAME_KEYS:
        value = _resolved(spec.get(key))
        if isinstance(value, str):
            return str(value)
        if isinstance(value, bytes):
            return value.decode("latin-1")
    return None


def _tree_names(reader, count: int) -> Optional[list]:
    """The names of the ``/EmbeddedFiles`` entries in tree order, or
    ``None`` when pypdf cannot say, or counts a different number than pdfium."""
    if reader is None or count <= 0:
        return None
    try:
        root = reader.trailer["/Root"].get_object()
        tree = root["/Names"].get_object()["/EmbeddedFiles"].get_object()
        specs: list = []

        def visit(node, depth=0):
            if depth > 32:
                return
            names = _resolved(node.get("/Names"))
            if names is not None:
                specs.extend(names[i + 1] for i in range(0, len(names) - 1, 2))
            for kid in (_resolved(node.get("/Kids")) or []):
                visit(_resolved(kid), depth + 1)

        visit(tree)
        if len(specs) != count:
            return None
        return [_spec_name(spec) for spec in specs]
    except Exception:  # noqa: BLE001 -- pdfium's names are used instead
        return None


def _page_names(reader, page_index: int) -> dict:
    """``{annotation index: name}`` for a page's file attachments, by pypdf."""
    if reader is None:
        return {}
    try:
        annots = _resolved(reader.pages[page_index].get("/Annots")) or []
        names = {}
        for index, ref in enumerate(annots):
            annot = _resolved(ref)
            if hasattr(annot, "get") and str(annot.get("/Subtype", "")) == "/FileAttachment":
                names[index] = _spec_name(annot.get("/FS"))
        return names
    except Exception:  # noqa: BLE001 -- pdfium's names are used instead
        return {}


def _found(pdf, reader) -> Iterator[_Attachment]:
    """Every attached file: the name tree, then each page's annotations.

    A page's annotations are only valid while it is loaded, so the caller
    reads each attachment before asking for the next.
    """
    position = 0
    count = max(pdfium_c.FPDFDoc_GetAttachmentCount(pdf), 0)
    raw = _tree_names(reader, count) or [None] * count
    for index in range(count):
        attachment = pdfium_c.FPDFDoc_GetAttachment(pdf, index)
        where = "attached to the document"
        if attachment:
            name = raw[index] if raw[index] is not None else _name(attachment)
            yield _Attachment(position, name, where, attachment)
        else:
            yield _Attachment(position, f"<attachment {index + 1}>", where, None,
                              "pdfium could not read this entry of the name tree")
        position += 1
    for page_index in range(len(pdf)):
        number = page_index + 1
        try:
            page = pdf.get_page(page_index)
        except Exception as exc:  # noqa: BLE001 -- recorded: its attachments are unknown
            yield _Attachment(position, f"<page {number}>", f"page {number}", None,
                              f"the page could not be loaded ({type(exc).__name__}); "
                              f"its attachments, if any, were not read")
            position += 1
            continue
        try:
            raw = None
            for annot_index in range(pdfium_c.FPDFPage_GetAnnotCount(page)):
                annot = pdfium_c.FPDFPage_GetAnnot(page, annot_index)
                if not annot:
                    continue
                try:
                    if pdfium_c.FPDFAnnot_GetSubtype(annot) != _FILE_ATTACHMENT:
                        continue
                    if raw is None:
                        raw = _page_names(reader, page_index)
                    attachment = pdfium_c.FPDFAnnot_GetFileAttachment(annot)
                    where = f"attached on page {number}"
                    if attachment:
                        name = raw.get(annot_index)
                        if name is None:
                            name = _name(attachment)
                        yield _Attachment(position, name, where, attachment)
                    else:
                        yield _Attachment(position, f"<page {number} annotation "
                                                    f"{annot_index}>", where, None,
                                          "the annotation holds no file specification")
                    position += 1
                finally:
                    pdfium_c.FPDFPage_CloseAnnot(annot)
        finally:
            page.close()


def _locked(payload: Payload) -> Optional[str]:
    """The error kind when an attached PDF needs a password, else ``None``.

    Any other open error is the opener's to record when the document is
    scanned, exactly as for a loose file.
    """
    source = payload.data if payload.data is not None else payload.path
    try:
        with PdfDocumentHandle.open(source):
            return None
    except PdfOpenError as exc:
        return exc.kind.value if exc.kind in _LOCKED else None


def _payload(data: bytes, limits: ArchiveLimits, work: WorkDir) -> Payload:
    if len(data) <= limits.spill_bytes:
        return Payload(data=data)
    return Payload(path=work.spill(data), work=work)


# ──────────────────────────────────────────────────────────── walking ──
def iter_attachments(handle: PdfDocumentHandle, *, chain: Sequence[str],
                     positions: Sequence[int], work: WorkDir,
                     limits: Optional[ArchiveLimits] = None,
                     budget: Optional[ArchiveBudget] = None) -> Iterator[SourceItem]:
    """Yield a :class:`SourceItem` for every file attached to *handle*'s
    document; see the module docstring.

    *chain* and *positions* are the parent's, from its own record: the depth
    is ``len(chain)``. *budget* is the listed key's -- pass the one its
    archive walk used; a fresh one is made from *limits* when it is not
    given (and *limits*, when both are, must be the budget's). *work* holds
    anything spilled. Never raises for what is attached: each problem is a
    record.
    """
    if budget is None:
        budget = ArchiveBudget(limits if limits is not None else ArchiveLimits())
    elif limits is not None and limits != budget.limits:
        raise ValueError("limits and budget disagree: pass the budget's own limits")
    pdf, reader = handle.pdfium, handle.pypdf           # raise if closed
    counts: Counter = Counter()
    items = _items(pdf, reader, tuple(chain), tuple(positions), work, budget)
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
        if counts:
            logger.info("PDF attachments: %d record(s) -- %s", sum(counts.values()),
                        ", ".join(f"{counts[s]} {s}" for s in sorted(counts)))


def _items(pdf, reader, chain: Tuple[str, ...], positions: Tuple[int, ...], work: WorkDir,
           budget: ArchiveBudget) -> Iterator[SourceItem]:
    limits = budget.limits
    too_deep = len(chain) > limits.max_depth
    stopped = ""
    for found in _found(pdf, reader):
        member_chain = chain + (found.name,)
        member_positions = positions + (found.position,)
        unsafe = any(unsafe_name(c) for c in member_chain[1:])

        def record(kind: str, status: str, why: str = "", payload=None, **fields):
            detail = f"{found.where}; {why}" if why else found.where
            return SourceItem(SourceRecord(chain=member_chain, positions=member_positions,
                                           kind=kind, status=status, detail=detail,
                                           unsafe_name=unsafe, **fields), payload)

        if found.position >= limits.max_entries:
            yield record(KIND_ENTRY, ENTRY_LIMIT,
                         f"more than {limits.max_entries} attachments; the rest were not "
                         f"read", complete=False)
            return
        if found.handle is None:
            yield record(KIND_ENTRY, UNREADABLE, found.problem, complete=False)
            continue
        if too_deep:
            yield record(KIND_ENTRY, DEPTH_LIMIT,
                         f"its document is {len(chain)} layers deep; the limit is "
                         f"{limits.max_depth}", complete=False)
            continue
        if stopped:
            yield record(KIND_ENTRY, NOT_EXAMINED, stopped, complete=False)
            continue
        size = _size(found.handle)
        if size is None:
            yield record(KIND_ENTRY, UNREADABLE, "no embedded file: nothing to read",
                         complete=False)
            continue
        if size > limits.max_member_bytes:
            yield record(KIND_ENTRY, MEMBER_TOO_LARGE, size=size)
            continue
        if not budget.charge(size):
            stopped = (f"{limits.max_total_bytes} bytes written out for this listed key; "
                       f"the attachments stopped at the limit")
            yield record(KIND_ENTRY, ARCHIVE_TOTAL_LIMIT, stopped, size=size, complete=False)
            continue
        data = _read(found.handle, size)
        if data is None:
            yield record(KIND_ENTRY, UNREADABLE, "pdfium could not read the embedded file",
                         size=size, complete=False)
            continue
        kind = sniff(data[:HEAD_BYTES])
        if kind == "pdf":
            payload = _payload(data, limits, work)
            del data
            locked = _locked(payload)
            if locked is not None:
                payload.close()
                yield record(KIND_PDF, ENCRYPTED_MEMBER,
                             f"{locked}: the attached PDF needs a password; not opened",
                             size=size)
                continue
            yield record(KIND_PDF, OK, payload=payload, size=size)
        elif kind in ("zip", "tar", "compressed"):
            payload = _payload(data, limits, work)
            del data
            try:
                yield from walk(payload, member_chain, member_positions, budget, work)
            finally:
                payload.close()
            if budget.exhausted:
                stopped = (f"{limits.max_total_bytes} bytes written out for this listed "
                           f"key; the attachments stopped at the limit")
        elif kind in ("7z", "rar"):
            yield record(KIND_ARCHIVE, UNSUPPORTED_FORMAT, f"{kind}: deferred, not opened",
                         size=size, complete=False)
        elif kind_from_name(found.name) == PDF:
            # It claims to be a PDF and is not one: a PDF that failed, an
            # error, as a listed file or an archive member named .pdf is (5-15).
            yield record(KIND_PDF, NOT_PDF, "named .pdf; content is not a PDF", size=size)
        else:
            yield record(KIND_ENTRY, NOT_PDF,
                         "neither a PDF nor an archive: its name is scanned, its contents "
                         "are not", size=size)
