"""Scan 3: a document's metadata, checked for PII one value at a time.

PDF pipeline, Phase 4a-3. Text about a document that is not on its pages:

==============  =========  ===================================================
place           read by    what
==============  =========  ===================================================
``info``        pypdf      Every key of the document information dictionary,
                           standard or not (a producer may write
                           ``/PatientName``). Arrays and dictionaries are
                           flattened to their strings.
``xmp``         pypdf      The catalogue's XMP packet: every leaf element's
                           text, keyed by the property it belongs to
                           (``dc:creator`` for each ``rdf:li`` under it), and
                           every attribute of an ``rdf:Description`` (the
                           short form, ``pdf:Keywords="..."``).
``page_xmp``    pypdf      The same, for each page that has its own packet.
``outline``     pdfium     Every bookmark title, at any depth (pypdfium2's own
                           walk stops at 15 levels).
``page_label``  pdfium     Page labels that are not plain numbers
                           (``Lopez-1``; ``iv`` too).
==============  =========  ===================================================

pdfium has no XMP reader at all (Phase 0, M4), hence two libraries. When
pypdf could not read the file (METADATA_UNREADABLE, decided 2026-10-06) the
scan says so as an error and still reads the outline, the page labels and --
through pdfium -- the standard information keys.

Every field is scanned; each value carries a ``field_class`` (approved
2026-10-07): ``technical`` for dates, producer and tool names, identifiers
written by software (:data:`TECHNICAL_KEYS`, :data:`TECHNICAL_PREFIXES`),
``descriptive`` for everything else -- so false alarms are counted where they
matter. Note ``/Creator`` in the information dictionary is the *application*
(technical) while XMP's ``dc:creator`` is the *author* (descriptive).

An XMP packet that declares a DOCTYPE or an ENTITY is refused before parsing
-- entity expansion is how XML parsers are made to read files or exhaust
memory -- and recorded as :data:`XMP_UNPARSEABLE`, as is one that is not
well-formed. Neither is ever "no metadata".

No page is loaded: page-level XMP is read through pypdf's page dictionaries,
labels through ``FPDF_GetPageLabel``.
"""
from __future__ import annotations

import ctypes
import re
import xml.etree.ElementTree as ET
from collections import Counter
from dataclasses import dataclass
from typing import Dict, Iterator, List, Optional, Tuple

import pypdfium2.raw as pdfium_c

from .document import PdfDocumentHandle, PdfErrorKind
from .scan import FINDING_COLUMNS, GLINER_FAILED, ScanError, ScanResult, finding_fields, \
    gliner_failures

__all__ = ["METADATA_COLUMNS", "MetadataValue", "XMP_UNPARSEABLE", "read_metadata",
           "scan_metadata"]

#: One row per finding.
METADATA_COLUMNS = ("place", "key", "page_number", "field_class", "text") + FINDING_COLUMNS + (
    "chunked",)

#: ScanError kinds of this scan.
XMP_UNPARSEABLE = "xmp_unparseable"
INFO_UNREADABLE = "info_unreadable"
OUTLINE_UNREADABLE = "outline_unreadable"

DESCRIPTIVE, TECHNICAL = "descriptive", "technical"

#: Written by software, not by a person: dates, producers, tools, IDs.
TECHNICAL_KEYS = frozenset({
    "/Creator", "/Producer", "/CreationDate", "/ModDate", "/Trapped",
    "xmp:CreatorTool", "xmp:CreateDate", "xmp:ModifyDate", "xmp:MetadataDate",
    "pdf:Producer", "pdf:PDFVersion", "pdf:Trapped", "dc:format",
})
TECHNICAL_PREFIXES = ("xmpMM:", "stEvt:", "stRef:", "pdfaid:", "pdfuaid:", "pdfaExtension:",
                      "pdfaSchema:", "pdfaProperty:", "xmpTPg:", "stDim:", "xmpG:")

_STANDARD_INFO = ("Title", "Author", "Subject", "Keywords", "Creator", "Producer",
                  "CreationDate", "ModDate")

_RDF = "http://www.w3.org/1999/02/22-rdf-syntax-ns#"
_XML = "http://www.w3.org/XML/1998/namespace"
#: Canonical prefixes for the namespaces XMP uses, whatever a file calls them.
_PREFIXES = {
    "http://purl.org/dc/elements/1.1/": "dc",
    "http://ns.adobe.com/xap/1.0/": "xmp",
    "http://ns.adobe.com/pdf/1.3/": "pdf",
    "http://ns.adobe.com/xap/1.0/mm/": "xmpMM",
    "http://ns.adobe.com/xap/1.0/sType/ResourceEvent#": "stEvt",
    "http://ns.adobe.com/xap/1.0/sType/ResourceRef#": "stRef",
    "http://ns.adobe.com/xap/1.0/sType/Dimensions#": "stDim",
    "http://ns.adobe.com/xap/1.0/g/": "xmpG",
    "http://ns.adobe.com/xap/1.0/t/pg/": "xmpTPg",
    "http://ns.adobe.com/xap/1.0/rights/": "xmpRights",
    "http://www.aiim.org/pdfa/ns/id/": "pdfaid",
    "http://www.aiim.org/pdfua/ns/id/": "pdfuaid",
    "http://www.aiim.org/pdfa/ns/extension/": "pdfaExtension",
    "http://www.aiim.org/pdfa/ns/schema#": "pdfaSchema",
    "http://www.aiim.org/pdfa/ns/property#": "pdfaProperty",
    "http://ns.adobe.com/pdfx/1.3/": "pdfx",
    "http://ns.adobe.com/photoshop/1.0/": "photoshop",
    "adobe:ns:meta/": "x",
    _RDF: "rdf",
    _XML: "xml",
}
_REFUSED = re.compile(rb"<!\s*(DOCTYPE|ENTITY)", re.IGNORECASE)
_DECLARED = re.compile(rb"xmlns:([A-Za-z_][\w.-]*)\s*=\s*[\"']([^\"']+)[\"']")


@dataclass(frozen=True)
class MetadataValue:
    """One value: where it is (``place``, ``key``, ``page_number`` for page
    XMP and labels), its ``field_class`` and its ``text``."""

    place: str
    key: str
    page_number: Optional[int]
    field_class: str
    text: str


def _field_class(key: str) -> str:
    if key in TECHNICAL_KEYS or key.startswith(TECHNICAL_PREFIXES):
        return TECHNICAL
    return DESCRIPTIVE


# ────────────────────────────────────────────── the information dictionary ──
def _strings(value, depth: int = 0) -> Iterator[str]:
    """The text in a PDF object: itself if a string, its members if an array
    or dictionary (to a depth of 8)."""
    if depth > 8:
        return
    if hasattr(value, "get_object"):
        value = value.get_object()
    if isinstance(value, str):                     # TextStringObject, NameObject
        yield str(value)
    elif isinstance(value, bytes):                 # ByteStringObject
        yield value.decode("latin-1")
    elif isinstance(value, dict):
        for member in value.values():
            yield from _strings(member, depth + 1)
    elif isinstance(value, (list, tuple)):
        for member in value:
            yield from _strings(member, depth + 1)
    elif value is not None:
        yield str(value)


def _info_from_pypdf(reader) -> List[MetadataValue]:
    trailer = reader.trailer
    if "/Info" not in trailer:
        return []
    info = trailer["/Info"].get_object()
    values = []
    for key in info:
        text = "; ".join(s for s in _strings(info[key]) if s.strip())
        if text.strip():
            values.append(MetadataValue("info", str(key), None, _field_class(str(key)), text))
    return values


def _info_from_pdfium(pdf) -> List[MetadataValue]:
    values = []
    for name in _STANDARD_INFO:
        text = pdf.get_metadata_value(name)
        if text and text.strip():
            key = f"/{name}"
            values.append(MetadataValue("info", key, None, _field_class(key), text))
    return values


# ───────────────────────────────────────────────────────────────── XMP ──
class _Refused(Exception):
    pass


def _qualified(name: str, declared: Dict[str, str]) -> str:
    if not name.startswith("{"):
        return name
    uri, local = name[1:].split("}", 1)
    prefix = _PREFIXES.get(uri) or declared.get(uri)
    return f"{prefix}:{local}" if prefix else name


def _xmp_values(packet: bytes, place: str, page_number: Optional[int] = None
               ) -> List[MetadataValue]:
    """Every leaf and ``rdf:Description`` attribute of one XMP packet.

    Raises ``_Refused`` (DOCTYPE / ENTITY) or ``ET.ParseError``.
    """
    # Nulls removed first, so a UTF-16 packet's declaration is seen too.
    found = _REFUSED.search(packet.replace(b"\x00", b""))
    if found:
        raise _Refused(f"the packet declares a {found.group(1).decode().upper()}; "
                       f"refused unparsed")
    data = packet.rstrip(b"\x00 \t\r\n")
    declared = {}
    for prefix, uri in _DECLARED.findall(data):
        declared.setdefault(uri.decode("utf-8", "replace"), prefix.decode("ascii", "replace"))
    root = ET.fromstring(data)
    values: List[MetadataValue] = []

    def add(key: str, text: Optional[str]) -> None:
        if text is not None and text.strip():
            values.append(MetadataValue(place, key, page_number, _field_class(key), text.strip()))

    def walk(element, owner: Optional[str]) -> None:
        tag = _qualified(element.tag, declared)
        if not tag.startswith(("rdf:", "x:")):
            owner = tag
        # rdf:Description's attributes are XMP's short form for properties
        # (pdf:Keywords="..."); any other element's are read too.
        for attr, text in element.attrib.items():
            name = _qualified(attr, declared)
            if not name.startswith(("rdf:", "xml:", "x:")):
                add(name, text)
        children = list(element)
        if not children:
            add(owner or tag, element.text)
        for child in children:
            walk(child, owner)

    walk(root, None)
    return values


def _xmp_from_pypdf(reader, errors: List[ScanError]) -> List[MetadataValue]:
    values: List[MetadataValue] = []
    sources = []
    root = reader.trailer["/Root"].get_object()
    if "/Metadata" in root:
        sources.append(("xmp", None, root["/Metadata"]))
    for index, page in enumerate(reader.pages):
        if "/Metadata" in page:
            sources.append(("page_xmp", index + 1, page["/Metadata"]))
    for place, page_number, ref in sources:
        try:
            packet = ref.get_object().get_data()
            values.extend(_xmp_values(packet, place, page_number))
        except _Refused as exc:
            errors.append(ScanError(page_number, XMP_UNPARSEABLE, str(exc)))
        except Exception as exc:  # noqa: BLE001 -- recorded; the packet is not "empty"
            errors.append(ScanError(page_number, XMP_UNPARSEABLE,
                                    f"the XMP packet could not be read ({type(exc).__name__})"))
    return values


# ──────────────────────────────────────────────────── pdfium's places ──
def _bookmark_title(bookmark) -> str:
    size = pdfium_c.FPDFBookmark_GetTitle(bookmark, None, 0)
    if size <= 2:
        return ""
    buffer = ctypes.create_string_buffer(size)
    pdfium_c.FPDFBookmark_GetTitle(bookmark, buffer, size)
    return buffer.raw[:size - 2].decode("utf-16-le", "replace")


def _outline(pdf) -> List[MetadataValue]:
    """Every bookmark title, depth first, at any depth; a cycle ends a branch."""
    values, seen = [], set()
    stack = [pdfium_c.FPDFBookmark_GetFirstChild(pdf, None)]
    while stack:
        bookmark = stack.pop()
        if not bookmark:
            continue
        address = ctypes.addressof(bookmark.contents)
        if address in seen:
            continue
        seen.add(address)
        title = _bookmark_title(bookmark)
        if title.strip():
            values.append(MetadataValue("outline", "title", None, DESCRIPTIVE, title))
        stack.append(pdfium_c.FPDFBookmark_GetNextSibling(pdf, bookmark))
        stack.append(pdfium_c.FPDFBookmark_GetFirstChild(pdf, bookmark))
    return values


def _page_labels(pdf, page_count: int) -> List[MetadataValue]:
    values = []
    for index in range(page_count):
        label = pdf.get_page_label(index)
        if label.strip() and not label.strip().isdigit():
            values.append(MetadataValue("page_label", "label", index + 1, DESCRIPTIVE, label))
    return values


# ─────────────────────────────────────────────────────────── reading ──
def read_metadata(handle: PdfDocumentHandle) -> Tuple[List[MetadataValue], List[ScanError]]:
    """Every metadata value of the document, and what could not be read."""
    pdf, reader = handle.pdfium, handle.pypdf          # raise if closed
    values: List[MetadataValue] = []
    errors: List[ScanError] = []
    if reader is None:
        errors.append(ScanError(
            None, PdfErrorKind.METADATA_UNREADABLE.value,
            "pypdf could not read the document: XMP and non-standard information keys were "
            "not read; pdfium's standard keys, the outline and page labels were"))
        values.extend(_info_from_pdfium(pdf))
    else:
        try:
            values.extend(_info_from_pypdf(reader))
        except Exception as exc:  # noqa: BLE001 -- recorded
            errors.append(ScanError(None, INFO_UNREADABLE,
                                    f"the information dictionary could not be read "
                                    f"({type(exc).__name__})"))
            values.extend(_info_from_pdfium(pdf))
        try:
            values.extend(_xmp_from_pypdf(reader, errors))
        except Exception as exc:  # noqa: BLE001 -- recorded
            errors.append(ScanError(None, XMP_UNPARSEABLE,
                                    f"the XMP packets could not be found ({type(exc).__name__})"))
    try:
        values.extend(_outline(pdf))
    except Exception as exc:  # noqa: BLE001 -- recorded
        errors.append(ScanError(None, OUTLINE_UNREADABLE,
                                f"the outline could not be read ({type(exc).__name__})"))
    values.extend(_page_labels(pdf, handle.page_count))
    # Place order, as the table above.
    order = {"info": 0, "xmp": 1, "outline": 2, "page_label": 3, "page_xmp": 4}
    values.sort(key=lambda v: order[v.place])
    return values, errors


def scan_metadata(handle: PdfDocumentHandle, detector, *, batch_size: int = 16) -> ScanResult:
    """Scan 3: every metadata value, checked for PII; see the module docstring.

    One row per finding (:data:`METADATA_COLUMNS`). Errors: what could not be
    read, and a :data:`~deid_lab.pdf.scan.GLINER_FAILED` error when GLiNER
    failed on any value. ``read_counts``: values, per place, descriptive,
    technical, gliner_failed, chunked. Loads no page.
    """
    values, errors = read_metadata(handle)
    findings = detector.find_pii_many([v.text for v in values], batch_size=batch_size)
    rows: List[dict] = []
    counts = Counter({"values": len(values), "info": 0, "xmp": 0, "page_xmp": 0,
                      "outline": 0, "page_label": 0, DESCRIPTIVE: 0, TECHNICAL: 0,
                      "gliner_failed": 0, "chunked": 0})
    for value, found in zip(values, findings):
        counts[value.place] += 1
        counts[value.field_class] += 1
        counts["chunked"] += found.chunks > 1
        base = {"place": value.place, "key": value.key, "page_number": value.page_number,
                "field_class": value.field_class, "text": value.text}
        for fields in finding_fields(value.text, found):
            rows.append({**base, **fields, "chunked": found.chunks > 1})
    failed = gliner_failures(findings)
    if failed:
        counts["gliner_failed"] = sum(failed.values())
        errors.append(ScanError(
            None, GLINER_FAILED,
            f"GLiNER failed on {sum(failed.values())} of {len(values)} value(s) "
            f"({', '.join(sorted(failed))}); the regex patterns alone were applied"))
    return ScanResult(rows=tuple(rows), errors=tuple(errors), read_counts=dict(counts))
