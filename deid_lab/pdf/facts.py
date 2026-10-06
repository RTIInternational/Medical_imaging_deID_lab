"""A plain record of what a document is: its pages, boxes, security and forms.

PDF pipeline, Phase 2b. :func:`document_facts` reads an open
:class:`~deid_lab.pdf.document.PdfDocumentHandle` into a
:class:`DocumentFacts` of frozen dataclasses holding only plain values -- no
library objects -- so the record outlives the document and can be copied,
pickled and written to the documents ledger.

Which library is believed, and why
----------------------------------
=================  ==========  ================================================
``visible_box``    pdfium      ``get_bbox()``: the crop box clipped to the
                               media box, inheritance followed. What the
                               renderer draws and :class:`PageGeometry` uses.
``mediabox``,      pypdf       pdfium's ``get_mediabox()`` / ``get_cropbox()``
``cropbox``                    ignore page-tree inheritance and, by default,
                               answer US letter instead -- silently wrong.
``rotate``         pdfium      Normalised (-90 -> 270, 450 -> 90, 45 -> 0), and
                               what the renderer applies.
``rotate_raw``     pypdf       The ``/Rotate`` value as written.
``user_unit``      pypdf       pdfium ignores ``/UserUnit`` entirely.
``size_pt``        pdfium      The page as displayed, in (user-space) points.
=================  ==========  ================================================

When pypdf could not read the document (METADATA_UNREADABLE) its columns are
``None`` and the pdfium ones are still filled.

Warnings, not silent choices
----------------------------
:attr:`DocumentFacts.warnings` lists, by page number and never by name: a
``/Rotate`` that is not a multiple of 90 (pdfium draws it as 0); a
``/UserUnit`` other than 1 (the page is physically larger than its points say,
and "200 DPI" is really less); the two libraries disagreeing on the visible
box, the rotation, the encryption or the format version; a page pdfium could
not load; and an XFA form (this pdfium build has no XFA support, so values
held only in the XFA datasets are not drawn).

:func:`library_versions` -- pypdfium2, pdfium, pypdf, cryptography -- is read
once per process and copied into every record, because the two libraries'
known disagreements are version-specific.
"""
from __future__ import annotations

import functools
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple, Union

import pypdfium2.raw as pdfium_c

from .document import PdfDocumentHandle, PdfProblem

__all__ = ["DocumentFacts", "PageFacts", "document_facts", "library_versions"]

Box = Tuple[float, float, float, float]

#: pdfium's FORMTYPE_* codes, as words for a ledger.
FORM_TYPES = {
    pdfium_c.FORMTYPE_NONE: "none",
    pdfium_c.FORMTYPE_ACRO_FORM: "acroform",
    pdfium_c.FORMTYPE_XFA_FULL: "xfa_full",
    pdfium_c.FORMTYPE_XFA_FOREGROUND: "xfa_foreground",
}

_BOX_TOLERANCE_PT = 0.01


@dataclass(frozen=True)
class PageFacts:
    """One page. ``None`` where the library that knows could not read it."""

    page_number: int
    visible_box: Optional[Box]
    mediabox: Optional[Box]
    cropbox: Optional[Box]
    rotate: Optional[int]
    rotate_raw: Optional[Union[int, float]]
    user_unit: Optional[float]
    size_pt: Optional[Tuple[float, float]]


@dataclass(frozen=True)
class DocumentFacts:
    """One document. Plain values only; see the module docstring."""

    page_count: int
    pdf_version: Optional[str]
    encrypted: bool
    encryption: Optional[str]
    form_type: str
    forms_initialised: bool
    complete: bool
    problems: Tuple[PdfProblem, ...]
    pages: Tuple[PageFacts, ...]
    pypdf_notes: Tuple[str, ...]
    warnings: Tuple[str, ...]
    versions: Dict[str, Optional[str]]


@functools.lru_cache(maxsize=1)
def _versions() -> Tuple[Tuple[str, Optional[str]], ...]:
    import pypdf
    from pypdfium2.version import PDFIUM_INFO, PYPDFIUM_INFO

    try:
        import cryptography
        crypto: Optional[str] = cryptography.__version__
    except ImportError:  # pragma: no cover -- declared, but AES is what needs it
        crypto = None
    return (("pypdfium2", str(PYPDFIUM_INFO.version)), ("pdfium", str(PDFIUM_INFO.version)),
            ("pypdf", str(pypdf.__version__)), ("cryptography", crypto))


def library_versions() -> Dict[str, Optional[str]]:
    """The PDF libraries' versions, read once per process. A fresh dict each call."""
    return dict(_versions())


def _box(values) -> Box:
    x0, y0, x1, y1 = (float(v) for v in values)
    return (min(x0, x1), min(y0, y1), max(x0, x1), max(y0, y1))


def _number(value) -> Union[int, float]:
    number = float(value)
    return int(number) if number.is_integer() else number


def _encryption(handle: PdfDocumentHandle) -> Optional[str]:
    """``"AESV2 R4"``-style: the stream cipher and the security revision."""
    if not handle.encrypted:
        return None
    revision = pdfium_c.FPDF_GetSecurityHandlerRevision(handle.pdfium)
    reader = handle.pypdf
    if reader is None or "/Encrypt" not in reader.trailer:
        return f"unknown R{revision}"
    enc = reader.trailer["/Encrypt"].get_object()
    method = "RC4"
    if int(enc.get("/V", 0)) >= 4:
        filters = enc.get("/CF")
        stream_filter = str(enc.get("/StmF", "/Identity"))
        crypt = filters.get_object().get(stream_filter) if filters is not None else None
        cfm = str(crypt.get_object().get("/CFM", "/None")) if crypt is not None else "/Identity"
        method = {"/V2": "RC4"}.get(cfm, cfm.lstrip("/"))
    handler = str(enc.get("/Filter", "/Standard"))
    prefix = "" if handler == "/Standard" else f"{handler.lstrip('/')} "
    return f"{prefix}{method} R{int(enc.get('/R', revision))}"


def _pdfium_page(pdf, index: int):
    """``(visible_box, rotate, size_pt)`` of one page, or ``None`` if it won't load."""
    try:
        page = pdf.get_page(index)
    except Exception:  # noqa: BLE001 -- recorded as a warning by the caller
        return None
    try:
        return _box(page.get_bbox()), int(page.get_rotation()), tuple(
            float(v) for v in page.get_size())
    finally:
        page.close()


def _pypdf_page(reader, index: int):
    """``(mediabox, cropbox, rotate_raw, user_unit)``, inheritance followed."""
    page = reader.pages[index]
    return (_box(page.mediabox), _box(page.cropbox), _number(page.rotation),
            float(page.user_unit))


def _intersection(a: Box, b: Box) -> Box:
    return (max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3]))


def _page_warnings(p: PageFacts) -> List[str]:
    where = f"page {p.page_number}"
    out: List[str] = []
    if p.visible_box is None:
        out.append(f"{where}: pdfium could not load it; its visible box and rotation "
                   f"are unknown")
    if p.rotate_raw is not None:
        if p.rotate_raw % 90:
            out.append(f"{where}: /Rotate {p.rotate_raw} is not a multiple of 90; "
                       f"pdfium draws it at {p.rotate}")
        elif p.rotate is not None and int(p.rotate_raw) % 360 != p.rotate:
            out.append(f"{where}: rotation disagrees: /Rotate {p.rotate_raw}, "
                       f"pdfium {p.rotate}")
    if p.user_unit is not None and p.user_unit != 1.0:
        out.append(f"{where}: /UserUnit {p.user_unit:g} -- one unit is {p.user_unit:g}/72 in, "
                   f"and the renderer ignores it")
    if p.visible_box is not None and p.mediabox is not None and p.cropbox is not None:
        expected = _intersection(p.cropbox, p.mediabox)
        if max(abs(a - b) for a, b in zip(expected, p.visible_box)) > _BOX_TOLERANCE_PT:
            out.append(f"{where}: visible box disagrees: pdfium {p.visible_box}, "
                       f"pypdf crop within media {expected}")
    return out


def document_facts(handle: PdfDocumentHandle) -> DocumentFacts:
    """Read *handle* into a :class:`DocumentFacts`. Loads one page at a time."""
    pdf, reader = handle.pdfium, handle.pypdf          # raise if closed
    pages: List[PageFacts] = []
    warnings: List[str] = []
    for index in range(handle.page_count):
        pdfium_side = _pdfium_page(pdf, index)
        visible, rotate, size = pdfium_side if pdfium_side else (None, None, None)
        media = crop = rotate_raw = unit = None
        if reader is not None:
            media, crop, rotate_raw, unit = _pypdf_page(reader, index)
        page = PageFacts(index + 1, visible, media, crop, rotate, rotate_raw, unit, size)
        pages.append(page)
        warnings.extend(_page_warnings(page))

    version = pdf.get_version()
    pdf_version = f"{version // 10}.{version % 10}" if version else None
    if reader is not None:
        header = reader.pdf_header.lstrip("%").replace("PDF-", "")
        if pdf_version is None:
            pdf_version = header or None
        elif header and header != pdf_version:
            warnings.append(f"format version disagrees: pdfium {pdf_version}, "
                            f"pypdf header {header}")
        if bool(reader.is_encrypted) != handle.encrypted:
            warnings.append(f"encryption disagrees: pdfium {handle.encrypted}, "
                            f"pypdf {bool(reader.is_encrypted)}")
    form_type = FORM_TYPES.get(handle.form_type, f"unknown_{handle.form_type}")
    if form_type.startswith("xfa"):
        from pypdfium2.version import PDFIUM_INFO

        support = ("" if "XFA" in PDFIUM_INFO.flags
                   else "this pdfium has no XFA support, so ")
        warnings.append(f"XFA form: {support}values held only in the XFA datasets "
                        f"may not be drawn or read")

    return DocumentFacts(
        page_count=handle.page_count,
        pdf_version=pdf_version,
        encrypted=handle.encrypted,
        encryption=_encryption(handle),
        form_type=form_type,
        forms_initialised=handle.forms_initialised,
        complete=handle.complete,
        problems=tuple(handle.problems),
        pages=tuple(pages),
        pypdf_notes=tuple(handle.pypdf_notes),
        warnings=tuple(warnings),
        versions=library_versions(),
    )
