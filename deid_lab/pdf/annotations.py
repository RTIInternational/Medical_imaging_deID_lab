"""Scan 4: annotations, form fields and attachment names, checked for PII.

PDF pipeline, Phase 4a-4. What a viewer shows beside a page rather than on
it. Each piece of text is a *part*:

==========================  ===================================================
part                        where
==========================  ===================================================
``contents``                any annotation's ``/Contents`` (a comment, free
                            text, a highlight's note)
``author``                  ``/T`` of an annotation that is not a widget (on a
                            widget ``/T`` is the field's name)
``subject``                 ``/Subj``
``field_name``              a widget's full field name
``value``                   its value
``default``                 ``/DV``, the field's default, inherited from its
                            parents (read with pypdf)
``tooltip``                 ``/TU``
``options``                 a choice field's option labels, joined by ``"; "``
``attachment_name``         an attached file's name -- on a page
                            (``FileAttachment``) or the document's own
                            embedded files (``page_number`` None)
``attachment_description``  its ``/Desc`` (read with pypdf)
``link_uri``                a link's URI
==========================  ===================================================

**File names are checked twice** (``variant``): raw, and split on ``_ - .``.
Phase 0 found ``<Surname>_labs.txt`` missed raw; the plan review found that
splitting alone breaks ``123-45-6789`` and ``(919)-555-...``. **Every
attachment name is a row** (decided 2026-10-07): when neither variant finds
anything it is one row with empty finding columns, so the list of attached
files is always in the output.

Popups are skipped: a popup shows its parent's text, which is read once, on
the parent.

The form environment
--------------------
pdfium reads a widget's field name, value, type, tooltip and options only
through a form environment. The handle has one when the document has a form
dictionary. Corpus 09's 96 widgets have **no** ``/AcroForm``, so pdfium's own
``init_forms()`` declines and they read as nothing; here an environment is
created with ``FPDFDOC_InitFormFillEnvironment`` **for this scan only**: it is
never attached to the handle (rendering, which draws form fields when the
handle has an environment, is byte-identical before and after), each page is
told about it and told before it closes, and it is exited in a ``finally``.

XFA
---
pdfium here has no XFA support, so values held only in an XFA form's
datasets are not read. That is logged once per scan, with no name or path,
and recorded as an :data:`XFA_FORM` error. (The 1040's 199 fields all exist
as ordinary widgets too.)

Pages
-----
``pages`` limits the page-level annotations only; the document's embedded
file names are always read. Each page is loaded once and closed before the
next. Nothing is printed, and no value or path is logged.
"""
from __future__ import annotations

import ctypes
import logging
import re
from collections import Counter
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import pypdfium2.raw as pdfium_c

from .document import PdfDocumentHandle, PdfErrorKind
from .pages import check_page_numbers
from .scan import FINDING_COLUMNS, GLINER_FAILED, ScanError, ScanResult, finding_fields, \
    gliner_failures, object_text

__all__ = ["ANNOTATION_COLUMNS", "AnnotationValue", "XFA_FORM", "read_annotations",
           "scan_annotations"]

logger = logging.getLogger(__name__)

#: One row per finding, and one for every attachment name with none.
ANNOTATION_COLUMNS = ("page_number", "annot_index", "subtype", "part", "variant", "field_type",
                      "orphan", "x0", "y0", "x1", "y1", "text") + FINDING_COLUMNS + ("chunked",)

#: ScanError kinds of this scan.
XFA_FORM = "xfa_form"
FORM_FIELDS_UNREAD = "form_fields_unread"
ANNOTATION_UNREADABLE = "annotation_unreadable"

#: File names are also checked with these characters turned into spaces.
FILE_NAME_SEPARATORS = re.compile(r"[_\-.]+")

_SUBTYPES = {
    1: "Text", 2: "Link", 3: "FreeText", 4: "Line", 5: "Square", 6: "Circle", 7: "Polygon",
    8: "PolyLine", 9: "Highlight", 10: "Underline", 11: "Squiggly", 12: "StrikeOut",
    13: "Stamp", 14: "Caret", 15: "Ink", 16: "Popup", 17: "FileAttachment", 18: "Sound",
    19: "Movie", 20: "Widget", 21: "Screen", 22: "PrinterMark", 23: "TrapNet",
    24: "Watermark", 25: "3D", 26: "RichMedia", 27: "XFAWidget", 28: "Redact",
}
_FIELD_TYPES = {1: "pushbutton", 2: "checkbox", 3: "radiobutton", 4: "combobox",
                5: "listbox", 6: "text", 7: "signature"}
_XFA_TYPES = (pdfium_c.FORMTYPE_XFA_FULL, pdfium_c.FORMTYPE_XFA_FOREGROUND)
_DOCUMENT = "EmbeddedFile"


@dataclass(frozen=True)
class AnnotationValue:
    """One piece of text. ``page_number`` and ``annot_index`` (into the
    page's ``/Annots``) are None for the document's embedded files; ``rect``
    is in user space, None for those too."""

    page_number: Optional[int]
    annot_index: Optional[int]
    subtype: str
    part: str
    field_type: Optional[str]
    orphan: bool
    rect: Optional[Tuple[float, float, float, float]]
    text: str


# ──────────────────────────────────────────────────────────── pdfium ──
def _utf16(fn, *args) -> str:
    """A UTF-16 string from one of pdfium's two-call getters."""
    size = fn(*args, None, 0)
    if size <= 2:
        return ""
    buffer = ctypes.create_string_buffer(size)
    fn(*args, ctypes.cast(buffer, ctypes.POINTER(ctypes.c_ushort)), size)
    return buffer.raw[:size - 2].decode("utf-16-le", "replace")


def _string_value(annot, key: bytes) -> str:
    if not pdfium_c.FPDFAnnot_HasKey(annot, key):
        return ""
    return _utf16(pdfium_c.FPDFAnnot_GetStringValue, annot, key)


def _rect(annot) -> Optional[Tuple[float, float, float, float]]:
    rect = pdfium_c.FS_RECTF()
    if not pdfium_c.FPDFAnnot_GetRect(annot, ctypes.byref(rect)):
        return None
    return (min(rect.left, rect.right), min(rect.bottom, rect.top),
            max(rect.left, rect.right), max(rect.bottom, rect.top))


def _uri(pdf, annot) -> str:
    link = pdfium_c.FPDFAnnot_GetLink(annot)
    action = pdfium_c.FPDFLink_GetAction(link) if link else None
    if not action or pdfium_c.FPDFAction_GetType(action) != pdfium_c.PDFACTION_URI:
        return ""
    size = pdfium_c.FPDFAction_GetURIPath(pdf, action, None, 0)
    if size <= 1:
        return ""
    buffer = ctypes.create_string_buffer(size)
    pdfium_c.FPDFAction_GetURIPath(pdf, action, buffer, size)
    return buffer.raw[:size - 1].decode("utf-8", "replace")


def _options(env, annot) -> str:
    count = pdfium_c.FPDFAnnot_GetOptionCount(env, annot)
    labels = [_utf16(pdfium_c.FPDFAnnot_GetOptionLabel, env, annot, i) for i in range(max(count, 0))]
    return "; ".join(label for label in labels if label.strip())


# ───────────────────────────────────────────────────────────── pypdf ──
def _pypdf_annots(reader, index: int) -> list:
    if reader is None:
        return []
    try:
        annots = reader.pages[index].get("/Annots")
        annots = annots.get_object() if annots is not None else []
        return [a.get_object() for a in annots]
    except Exception:  # noqa: BLE001 -- the pypdf parts are skipped for this page
        return []


def _inherited(node, key: str, depth: int = 32):
    while node is not None and depth > 0:
        if key in node:
            return node[key]
        parent = node.get("/Parent")
        node = parent.get_object() if parent is not None else None
        depth -= 1
    return None


def _document_attachment_descriptions(reader, count: int) -> List[str]:
    """The ``/Desc`` of each embedded file in name-tree order, or ``[]``."""
    if reader is None:
        return []
    try:
        root = reader.trailer["/Root"].get_object()
        tree = root["/Names"].get_object()["/EmbeddedFiles"].get_object()
    except Exception:  # noqa: BLE001 -- no tree, no descriptions
        return []
    specs: list = []

    def walk(node, depth=0):
        if depth > 32:
            return
        names = node.get("/Names")
        if names is not None:
            names = names.get_object()
            specs.extend(names[i + 1].get_object() for i in range(0, len(names) - 1, 2))
        for kid in (node.get("/Kids") or []):
            walk(kid.get_object(), depth + 1)

    walk(tree)
    if len(specs) != count:
        return []
    return [object_text(spec.get("/Desc")) if hasattr(spec, "get") else "" for spec in specs]


# ─────────────────────────────────────────────────────────── reading ──
def _annotation(pdf, env, annot, index: int, number: int, mirror, orphan_form: bool,
                counts: Counter) -> List[AnnotationValue]:
    code = pdfium_c.FPDFAnnot_GetSubtype(annot)
    subtype = _SUBTYPES.get(code, f"subtype_{code}")
    if subtype == "Popup":
        counts["popups"] += 1
        return []
    counts["annotations"] += 1
    rect = _rect(annot)
    widget = subtype == "Widget"
    field_type = None
    if widget:
        counts["widgets"] += 1
        counts["orphan_widgets"] += orphan_form
        if env:
            field_type = _FIELD_TYPES.get(pdfium_c.FPDFAnnot_GetFormFieldType(env, annot),
                                          "unknown")
    if mirror is not None and str(mirror.get("/Subtype", "")) != f"/{subtype}":
        counts["pypdf_misaligned"] += 1
        mirror = None

    parts: List[Tuple[str, str]] = [("contents", _string_value(annot, b"Contents"))]
    if not widget:
        parts.append(("author", _string_value(annot, b"T")))
    parts.append(("subject", _string_value(annot, b"Subj")))
    if widget and env:
        parts += [("field_name", _utf16(pdfium_c.FPDFAnnot_GetFormFieldName, env, annot)),
                  ("value", _utf16(pdfium_c.FPDFAnnot_GetFormFieldValue, env, annot))]
    if widget and mirror is not None:
        parts.append(("default", object_text(_inherited(mirror, "/DV"))))
    if widget and env:
        parts += [("tooltip", _utf16(pdfium_c.FPDFAnnot_GetFormFieldAlternateName, env, annot)),
                  ("options", _options(env, annot))]
    if subtype == "FileAttachment":
        attachment = pdfium_c.FPDFAnnot_GetFileAttachment(annot)
        if attachment:
            counts["attachments"] += 1
            parts.append(("attachment_name", _utf16(pdfium_c.FPDFAttachment_GetName, attachment)))
        if mirror is not None:
            spec = mirror.get("/FS")
            spec = spec.get_object() if spec is not None else None
            if hasattr(spec, "get"):
                parts.append(("attachment_description", object_text(spec.get("/Desc"))))
    if subtype == "Link":
        parts.append(("link_uri", _uri(pdf, annot)))
    return [AnnotationValue(number, index, subtype, part, field_type, widget and orphan_form,
                            rect, text)
            for part, text in parts if text.strip()]


def _page(pdf, env, own_env: bool, reader, number: int, orphan_form: bool, counts: Counter,
          errors: List[ScanError]) -> List[AnnotationValue]:
    try:
        page = pdf.get_page(number - 1)
    except Exception as exc:  # noqa: BLE001 -- recorded; the next page is tried
        counts["page_errors"] += 1
        errors.append(ScanError(number, PdfErrorKind.PAGE_LOAD_FAILED.value,
                                f"pdfium could not load the page ({type(exc).__name__})"))
        return []
    values: List[AnnotationValue] = []
    try:
        if own_env:
            pdfium_c.FORM_OnAfterLoadPage(page, env)
        counts["pages_read"] += 1
        mirrors = _pypdf_annots(reader, number - 1)
        for index in range(pdfium_c.FPDFPage_GetAnnotCount(page)):
            annot = pdfium_c.FPDFPage_GetAnnot(page, index)
            if not annot:
                continue
            try:
                mirror = mirrors[index] if index < len(mirrors) else None
                values.extend(_annotation(pdf, env, annot, index, number, mirror, orphan_form,
                                          counts))
            except Exception as exc:  # noqa: BLE001 -- recorded; the next annotation is read
                errors.append(ScanError(number, ANNOTATION_UNREADABLE,
                                        f"annotation {index} could not be read "
                                        f"({type(exc).__name__})"))
            finally:
                pdfium_c.FPDFPage_CloseAnnot(annot)
        if own_env:
            pdfium_c.FORM_OnBeforeClosePage(page, env)
    finally:
        page.close()
    return values


def read_annotations(handle: PdfDocumentHandle, *, pages: Optional[Sequence[int]] = None
                     ) -> Tuple[List[AnnotationValue], List[ScanError], Counter]:
    """Every piece of annotation text: the document's embedded file names
    first, then each listed page's annotations in ``/Annots`` order.

    Returns ``(values, errors, counts)``; see :func:`scan_annotations`.
    """
    pdf, reader = handle.pdfium, handle.pypdf          # raise if closed
    numbers = check_page_numbers(pages, handle.page_count)
    values: List[AnnotationValue] = []
    errors: List[ScanError] = []
    counts = Counter({key: 0 for key in ("pages_read", "page_errors", "annotations", "popups",
                                         "widgets", "orphan_widgets", "attachments",
                                         "pypdf_misaligned", "xfa_form")})
    if reader is None:
        errors.append(ScanError(
            None, PdfErrorKind.METADATA_UNREADABLE.value,
            "pypdf could not read the document: field defaults and attachment descriptions "
            "were not read"))
    if handle.form_type in _XFA_TYPES:
        counts["xfa_form"] = 1
        logger.warning("The document has an XFA form; values held only in its XFA "
                       "datasets are not read")
        errors.append(ScanError(None, XFA_FORM, "values held only in the XFA datasets are "
                                                "not read (this pdfium has no XFA support)"))

    orphan_form = handle.form_type == pdfium_c.FORMTYPE_NONE
    env, own_env, config = None, False, None
    if handle.forms_initialised and pdf.formenv is not None:
        env = pdf.formenv.raw
    elif orphan_form:
        # Widgets with no form dictionary (corpus 09): an environment for this
        # scan alone. Never attached to the handle; exited below.
        config = pdfium_c.FPDF_FORMFILLINFO(version=2)
        env = pdfium_c.FPDFDOC_InitFormFillEnvironment(pdf, config)
        own_env = bool(env)
    else:
        errors.append(ScanError(None, FORM_FIELDS_UNREAD,
                                "the form environment could not be started: field names, "
                                "values, tooltips and options were not read"))
    try:
        count = pdfium_c.FPDFDoc_GetAttachmentCount(pdf)
        descriptions = _document_attachment_descriptions(reader, count)
        for i in range(count):
            attachment = pdfium_c.FPDFDoc_GetAttachment(pdf, i)
            counts["attachments"] += 1
            name = _utf16(pdfium_c.FPDFAttachment_GetName, attachment) if attachment else ""
            if name.strip():
                values.append(AnnotationValue(None, None, _DOCUMENT, "attachment_name", None,
                                              False, None, name))
            if i < len(descriptions) and descriptions[i].strip():
                values.append(AnnotationValue(None, None, _DOCUMENT, "attachment_description",
                                              None, False, None, descriptions[i]))
        for number in numbers:
            values.extend(_page(pdf, env, own_env, reader, number, orphan_form, counts, errors))
    finally:
        if own_env:
            pdfium_c.FPDFDOC_ExitFormFillEnvironment(env)
    return values, errors, counts


def _variants(value: AnnotationValue) -> List[Tuple[str, str]]:
    if value.part != "attachment_name":
        return [("raw", value.text)]
    split = FILE_NAME_SEPARATORS.sub(" ", value.text).strip()
    return [("raw", value.text)] + ([("split", split)] if split and split != value.text else [])


def scan_annotations(handle: PdfDocumentHandle, detector, *,
                     pages: Optional[Sequence[int]] = None,
                     batch_size: int = 16) -> ScanResult:
    """Scan 4: see the module docstring.

    One row per finding (:data:`ANNOTATION_COLUMNS`), plus one for each
    attachment name neither variant flagged. All strings of the document go
    to the detector in one call, identical ones once. ``read_counts``:
    pages_read, page_errors, annotations, popups (skipped), widgets,
    orphan_widgets, attachments, values, xfa_form, gliner_failed, chunked.
    """
    values, errors, counts = read_annotations(handle, pages=pages)
    checks = [(value, variant, text) for value in values for variant, text in _variants(value)]
    findings = detector.find_pii_many([text for _v, _variant, text in checks],
                                      batch_size=batch_size)
    counts["values"] = len(values)
    counts["chunked"] = sum(f.chunks > 1 for f in findings)
    rows: List[dict] = []
    flagged: Dict[int, int] = Counter()
    pending: List[Tuple[int, dict]] = []
    for (value, variant, text), found in zip(checks, findings):
        rect = value.rect or (None,) * 4
        base = {"page_number": value.page_number, "annot_index": value.annot_index,
                "subtype": value.subtype, "part": value.part, "variant": variant,
                "field_type": value.field_type, "orphan": value.orphan,
                "x0": _round(rect[0]), "y0": _round(rect[1]), "x1": _round(rect[2]),
                "y1": _round(rect[3]), "text": text}
        found_rows = [{**base, **fields, "chunked": found.chunks > 1}
                      for fields in finding_fields(text, found)]
        flagged[id(value)] += len(found_rows)
        if not found_rows and value.part == "attachment_name" and variant == "raw":
            pending.append((id(value), {**base, **{c: None for c in FINDING_COLUMNS},
                                        "chunked": False}))
        rows.extend((id(value), r) for r in found_rows)
    # Every attachment name is a row: an unflagged one keeps its raw row, in place.
    rows.extend(item for item in pending if not flagged[item[0]])
    order = {id(v): i for i, v in enumerate(values)}
    rows.sort(key=lambda item: order[item[0]])
    failed = gliner_failures(findings)
    counts["gliner_failed"] = sum(failed.values())
    if failed:
        errors.append(ScanError(
            None, GLINER_FAILED,
            f"GLiNER failed on {sum(failed.values())} of {len(checks)} string(s) "
            f"({', '.join(sorted(failed))}); the regex patterns alone were applied"))
    return ScanResult(rows=tuple(r for _i, r in rows), errors=tuple(errors),
                      read_counts=dict(counts))


def _round(value: Optional[float]) -> Optional[float]:
    return None if value is None else round(value, 2)
