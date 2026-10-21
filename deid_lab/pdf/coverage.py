"""What no scan of the PDF review reads yet, counted per document.

PDF pipeline, Phase 4a-5. The plan review (high) listed places PHI can sit
that none of the four scans reads. Each is scanned or listed -- never silent.
:func:`not_scanned` counts what is left after Phase 4a, and lists only the
places that are present:

==========================  ===================================================
place                       what is counted
==========================  ===================================================
``attachment_contents``     attached files, document-level and on pages, that
                            are not PDFs: their names are scanned (4a-4),
                            their bytes are not
``attachment_pdfs``         attached files that are PDFs (``%PDF-`` in their
                            first 1024 bytes) -- PDFs inside PDFs, Phase 5
``earlier_revisions``       incremental saves: each keeps the objects it
                            replaced. ``FPDF_GetTrailerEnds`` - 1, less the
                            first-page section of a linearized file, which is
                            not a revision (corpus: 02, 05, 08 none; the
                            1040, linearized and saved once more, 1)
``xfa_datasets``            an XFA form's ``datasets`` packets (one when the
                            XFA is a single stream): pdfium here has no XFA
``javascript``              document-level scripts (``FPDFDoc_GetJavaScript-
                            ActionCount``), plus JavaScript actions on open,
                            on pages, annotations and fields (``/A``, ``/AA``)
``structure_tree_text``     ``/Alt``, ``/ActualText`` and ``/E`` in the
                            structure tree
``piece_info``              ``/PieceInfo`` on the catalogue or a page
``hidden_layers``           optional-content groups -- and membership
                            dictionaries -- that hide content by default,
                            each object once: by the rules of
                            :mod:`~deid_lab.pdf.optional_content` (4b-H;
                            before, only ``/D /OFF`` was read, so
                            ``/BaseState /OFF`` documents were missed). S11
                            settled (2026-10-08) that pdfium's text page
                            *does* include text drawn in them -- scan 2 reads
                            it, and marks its lines ``hidden_layer`` -- but
                            nothing in them is rendered, so the image scan
                            cannot see an image or scan there
==========================  ===================================================

``attachments_scanned=True`` is for a run that reads attachments as
documents of their own (:mod:`~deid_lab.pdf.attachments`, Phase 5-5): an
attached PDF, ZIP or tar (by :func:`~deid_lab.pdf.discover.sniff`) is then
scanned or recorded, so ``attachment_pdfs`` is never listed and
``attachment_contents`` counts only the attachments whose bytes nothing
reads (text, images, 7z, RAR...). The default keeps the Phase 4a answer.

pdfium gives the attachment count, the trailer ends, the XFA packets and the
document scripts; pypdf the rest. When pypdf could not read the document
(METADATA_UNREADABLE), the pypdf places cannot be counted and a linearized
file's revisions are over-counted by one -- the safe direction. No page is
loaded.
"""
from __future__ import annotations

import ctypes
import re
from collections import Counter
from dataclasses import dataclass
from typing import Iterable, Optional, Tuple

import pypdfium2.raw as pdfium_c

from .discover import sniff
from .document import PdfDocumentHandle
from .optional_content import OptionalContent

__all__ = ["NotScanned", "PLACES", "linearized", "not_scanned"]

#: Every place :func:`not_scanned` can list, in the order it lists them.
PLACES = ("attachment_contents", "attachment_pdfs", "earlier_revisions", "xfa_datasets",
          "javascript", "structure_tree_text", "piece_info", "hidden_layers")

_HEAD = 1024
_LINEARIZED = re.compile(rb"\d+\s+\d+\s+obj\s*<<(?:(?!>>).){0,400}?/Linearized", re.DOTALL)
_STRUCT_TEXT = ("/Alt", "/ActualText", "/E")
_MAX_NODES = 1_000_000


@dataclass(frozen=True)
class NotScanned:
    """A place in the document that no scan reads, and how many there are."""

    place: str
    count: int


def linearized(head: bytes) -> bool:
    """True when *head* (a file's first 1024 bytes) opens with a
    linearization dictionary -- an object, not a comment, that says so."""
    return bool(_LINEARIZED.search(head[:_HEAD]))


def _is_pdf(data: bytes) -> bool:
    return b"%PDF-" in data[:_HEAD]


#: What :func:`~deid_lab.pdf.discover.sniff` calls the attachments that are
#: read when attachments are scanned: PDFs, and the archives walked for theirs.
_READ_KINDS = frozenset({"pdf", "zip", "tar", "compressed"})


def _attachment_place(head: bytes, scanned: bool) -> Optional[str]:
    """Where an attachment with this *head* is counted, or ``None`` when a
    run that scans attachments reads it."""
    if scanned:
        return None if sniff(head) in _READ_KINDS else "attachment_contents"
    return "attachment_pdfs" if _is_pdf(head) else "attachment_contents"


# ──────────────────────────────────────────────────────────────── pdfium ──
def _document_attachments(pdf, scanned: bool) -> Counter:
    counts = Counter()
    for index in range(pdfium_c.FPDFDoc_GetAttachmentCount(pdf)):
        attachment = pdfium_c.FPDFDoc_GetAttachment(pdf, index)
        size = ctypes.c_ulong(0)
        head = b""
        if attachment and pdfium_c.FPDFAttachment_GetFile(attachment, None, 0,
                                                         ctypes.byref(size)):
            buffer = ctypes.create_string_buffer(size.value)
            pdfium_c.FPDFAttachment_GetFile(attachment, buffer, size.value, ctypes.byref(size))
            head = buffer.raw[:_HEAD]
        place = _attachment_place(head, scanned)
        if place is not None:
            counts[place] += 1
    return counts


def _xfa_datasets(pdf) -> int:
    packets = pdfium_c.FPDF_GetXFAPacketCount(pdf)
    if packets <= 0:
        return 0
    names = []
    for index in range(packets):
        size = pdfium_c.FPDF_GetXFAPacketName(pdf, index, None, 0)
        buffer = ctypes.create_string_buffer(max(size, 1))
        pdfium_c.FPDF_GetXFAPacketName(pdf, index, buffer, size)
        names.append(buffer.value.decode("latin-1"))
    datasets = sum(name == "datasets" for name in names)
    return datasets if datasets else 1          # one unnamed stream holds the lot


# ───────────────────────────────────────────────────────────────── pypdf ──
def _resolved(value):
    return value.get_object() if hasattr(value, "get_object") else value


def _is_js(action) -> bool:
    action = _resolved(action)
    return hasattr(action, "get") and str(action.get("/S", "")) == "/JavaScript"


def _js_actions(holder) -> int:
    """JavaScript actions in a dictionary's ``/A`` and ``/AA``."""
    holder = _resolved(holder)
    if not hasattr(holder, "get"):
        return 0
    count = int(_is_js(holder.get("/A"))) if holder.get("/A") is not None else 0
    triggers = _resolved(holder.get("/AA"))
    if hasattr(triggers, "values"):
        count += sum(_is_js(action) for action in triggers.values())
    return count


def _struct_text(root) -> int:
    """``/Alt``, ``/ActualText`` and ``/E`` entries below the structure root."""
    count, stack, seen = 0, [root.get("/K")], set()
    while stack and len(seen) < _MAX_NODES:
        node = stack.pop()
        ref = getattr(node, "idnum", None)
        node = _resolved(node)
        if ref is not None:
            if ref in seen:
                continue
            seen.add(ref)
        if isinstance(node, list):
            stack.extend(node)
        elif hasattr(node, "get"):
            count += sum(1 for key in _STRUCT_TEXT if key in node)
            if node.get("/K") is not None:
                stack.append(node.get("/K"))
    return count


def _fields(form) -> Iterable:
    stack = list(_resolved(form.get("/Fields")) or [])
    seen = set()
    while stack:
        ref = stack.pop()
        if getattr(ref, "idnum", None) in seen:
            continue
        seen.add(getattr(ref, "idnum", None))
        field = _resolved(ref)
        if hasattr(field, "get"):
            yield field
            stack.extend(_resolved(field.get("/Kids")) or [])


def _from_pypdf(reader, scanned: bool) -> Counter:
    counts = Counter()
    root = reader.trailer["/Root"].get_object()
    open_action = root.get("/OpenAction")
    counts["javascript"] += int(open_action is not None and _is_js(open_action))
    counts["javascript"] += _js_actions({"/AA": root.get("/AA")})
    counts["piece_info"] += int("/PieceInfo" in root)
    for page in reader.pages:
        counts["piece_info"] += int("/PieceInfo" in page)
        counts["javascript"] += _js_actions({"/AA": page.get("/AA")})
        for ref in _resolved(page.get("/Annots")) or []:
            annot = _resolved(ref)
            if not hasattr(annot, "get"):
                continue
            counts["javascript"] += _js_actions(annot)
            if str(annot.get("/Subtype", "")) == "/FileAttachment":
                spec = _resolved(annot.get("/FS"))
                embedded = _resolved(_resolved(spec.get("/EF")).get("/F")) \
                    if hasattr(spec, "get") and spec.get("/EF") is not None else None
                head = embedded.get_data()[:_HEAD] if embedded is not None else b""
                place = _attachment_place(head, scanned)
                if place is not None:
                    counts[place] += 1
    form = _resolved(root.get("/AcroForm"))
    if hasattr(form, "get"):
        on_pages = {ref.idnum for page in reader.pages
                    for ref in (_resolved(page.get("/Annots")) or [])
                    if getattr(ref, "idnum", None) is not None}
        for field in _fields(form):
            if getattr(field, "indirect_reference", None) is not None and \
                    field.indirect_reference.idnum in on_pages:
                continue                          # counted with the page's annotations
            counts["javascript"] += _js_actions(field)
    structure = _resolved(root.get("/StructTreeRoot"))
    if hasattr(structure, "get"):
        counts["structure_tree_text"] += _struct_text(structure)
    counts["hidden_layers"] += OptionalContent(reader).hidden_count()
    return counts


def _head(reader) -> bytes:
    stream = getattr(reader, "stream", None)
    try:
        position = stream.tell()
        stream.seek(0)
        head = stream.read(_HEAD)
        stream.seek(position)
        return head
    except Exception:  # noqa: BLE001 -- unknown: count as not linearized (over-count)
        return b""


def not_scanned(handle: PdfDocumentHandle, *,
                attachments_scanned: bool = False) -> Tuple[NotScanned, ...]:
    """The places in *handle*'s document no scan reads, each with a count
    above zero, in :data:`PLACES` order. See the module docstring;
    *attachments_scanned* for a run that reads attachments (5-5)."""
    pdf, reader = handle.pdfium, handle.pypdf          # raise if closed
    counts = Counter()
    counts.update(_document_attachments(pdf, attachments_scanned))
    revisions = pdfium_c.FPDF_GetTrailerEnds(pdf, None, 0) - 1
    if reader is not None and linearized(_head(reader)):
        revisions -= 1
    counts["earlier_revisions"] = max(revisions, 0)
    counts["xfa_datasets"] = _xfa_datasets(pdf)
    counts["javascript"] = max(pdfium_c.FPDFDoc_GetJavaScriptActionCount(pdf), 0)
    if reader is not None:
        counts.update(_from_pypdf(reader, attachments_scanned))
    return tuple(NotScanned(place, counts[place]) for place in PLACES if counts[place] > 0)
