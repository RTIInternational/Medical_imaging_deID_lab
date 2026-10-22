"""What every scan of the PDF review returns: rows, errors, and what was read.

PDF pipeline, Phase 4a-2. Each scan (text layer, metadata, annotations)
returns a :class:`ScanResult` and never prints:

``rows``
    One dict per finding -- every GLiNER entity and every pattern match, each
    its own row -- with the scan's own columns ahead of
    :data:`FINDING_COLUMNS`. (The annotation scan also writes a row for every
    attachment name, found or not: decided 2026-10-07.)
``errors``
    :class:`ScanError` for anything that could not be read, and
    :data:`GLINER_FAILED` wherever GLiNER failed: those values were checked
    by the regex patterns alone, so the document must not be reported as
    fully scanned.
``read_counts``
    How much was read -- pages, lines, values -- so "no rows" can be told
    apart from "nothing read".
``pages``
    One row per page, where the scan keeps a page ledger (scan 1, 4b-3).
"""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Dict, Iterable, List, Optional, Tuple

if TYPE_CHECKING:                     # the detector module loads OpenCV; a type needs none
    from ..redaction.ocr_pii import PiiFindings

__all__ = ["FINDING_COLUMNS", "GLINER_FAILED", "ScanError", "ScanResult", "finding_fields",
           "gliner_failures", "object_text"]

#: ScanError.kind when GLiNER failed and only the patterns were applied.
GLINER_FAILED = "gliner_failed"

#: The columns every scan's rows end with (before any scan-specific extras).
FINDING_COLUMNS = ("label", "source", "start", "end", "matched", "score")


@dataclass(frozen=True)
class ScanError:
    """Something a scan could not read. ``page_number`` is None for the
    document as a whole; ``kind`` is a :class:`~deid_lab.pdf.document.PdfErrorKind`
    value, :data:`GLINER_FAILED`, or a scan's own kind. ``detail`` never
    holds a value read from the document or a file name."""

    page_number: Optional[int]
    kind: str
    detail: str


@dataclass(frozen=True)
class ScanResult:
    """``pages`` (4b-3, additive): one row per page of the document, for the
    scans that keep a page ledger -- the image scan's
    ``IMAGE_PAGE_COLUMNS``; empty for the others."""

    rows: Tuple[Dict[str, object], ...]
    errors: Tuple[ScanError, ...]
    read_counts: Dict[str, int] = field(default_factory=dict)
    pages: Tuple[Dict[str, object], ...] = ()


def finding_fields(text: str, findings: PiiFindings) -> List[Dict[str, object]]:
    """The :data:`FINDING_COLUMNS` of each span in *findings*, in order."""
    return [{"label": span.label, "source": span.source, "start": span.start,
             "end": span.end, "matched": text[span.start:span.end], "score": span.score}
            for span in findings.spans]


def gliner_failures(findings: Iterable[PiiFindings]) -> Counter:
    """Exception type name -> how many of *findings* GLiNER failed on."""
    return Counter(f.gliner_error for f in findings if f.gliner_error)


def _object_strings(value, depth: int = 0) -> Iterable[str]:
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
            yield from _object_strings(member, depth + 1)
    elif isinstance(value, (list, tuple)):
        for member in value:
            yield from _object_strings(member, depth + 1)
    elif value is not None:
        yield str(value)


def object_text(value) -> str:
    """The text in a pypdf object: itself if a string or name, its members'
    joined by ``"; "`` if an array or dictionary (to a depth of 8), a number
    as written."""
    return "; ".join(s for s in _object_strings(value) if s.strip())
