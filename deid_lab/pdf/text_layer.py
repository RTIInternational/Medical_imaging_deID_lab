"""Reading a PDF's text layer as lines, each with its position.

PDF pipeline, Phase 4a-1. Scan 2 checks text already embedded in a PDF -- an
OCR layer a scanner or Acrobat added, or a born-digital document's own text --
and Phase 0 (M3) chose the **line** as the unit it checks: one word at a time
split a phone number, a whole page buries a name among thousands of words.

pdfium has no notion of a line. Its text runs (``count_rects``) are fragments
-- 1,049 runs on the 1040's first page -- and the order of its characters is
the content stream's. So lines are built here from pdfium's **per-character**
data: the origin, the loose box, the angle, and whether pdfium generated the
character itself.

How a line is built (:func:`build_lines`)
-----------------------------------------
1. **Generated characters are dropped.** pdfium inserts spaces and line
   breaks of its own; they have no real position.
2. **Rows.** Each character is placed in coordinates along its own text
   direction (``u``) and across it (``v``, through the origin, i.e. the
   baseline). Characters at the same angle (within
   :data:`ANGLE_TOLERANCE_DEG`) whose baselines are within
   :data:`ROW_TOLERANCE_EM` x em of a row's join it. Rotated and skewed text
   is therefore handled the same as level text; S10's content is upside down
   and reads right to left in user space. Text in a hidden layer, shown text
   and text that cannot be told apart never share a row (4b-H), so a line is
   wholly one of them.
3. **Within a row, characters are sorted along the direction**, not by
   pdfium's index: a content stream may draw a line's second half first.
4. **Spaces.** A real space is kept (runs of spaces become one). Where two
   characters are more than :data:`SPACE_GAP_EM` apart and nothing separates
   them, a space is inserted -- OCR layers often place each word and draw no
   space at all.
5. **Columns.** Where two characters are more than ``column_gap_em``
   (:data:`COLUMN_GAP_EM`, 2.0) apart, a new line starts. Without this, two
   columns on one baseline become one "line" and a name in one is reported
   beside a date in the other. Planner's measurement on the corpus and S4:
   thresholds of 1.5/2/3/5 em cut 9/4/4/4 real entities; S4-hidden's second
   column sits 10.6 em away.

Every distance is in **em**, and the em is the loose box's extent across the
text direction -- never ``FPDFText_GetFontSize``. The 1040 sets size 1 and
scales by the text matrix, so its font size is 1 for 9-point text; measured
in that, every word gap would look like a column.

What a line carries
-------------------
:class:`TextLine`: its 1-based page and line numbers, its text, its box and
one box per character of the text (``None`` for an inserted space) in **PDF
user space** -- points, y up, unrotated, the canonical frame of
:mod:`deid_lab.pdf.geometry` -- its angle (degrees counter-clockwise: 0
level, 90 reading up the page, 180 upside down), its em, and whether it lies
**inside**, **partly** inside or **outside** the page's visible box. Text
outside the visible area (corpus 09 has 160 characters there) is read and
marked, never dropped: it is still in the file.

``hidden_layer`` (4b-H): True when the line is inside an optional-content
layer pdfium does not draw -- a viewer and the image scan see none of it --
False when not, None when it cannot be told from the file. The rules, and
why "unknown" exists, are in :mod:`deid_lab.pdf.optional_content`. Only
layers: text drawn invisibly (render mode 3, an OCR layer) is not marked.

Reading (:func:`read_text_lines`)
---------------------------------
One page at a time, only the pages asked for, each closed before the next is
loaded. A page or text page that will not load is a
:class:`~deid_lab.pdf.render.PageError` and the next page is tried. Nothing
is printed or logged with a value in it.

Scanning (:func:`scan_text_layer`, 4a-2)
----------------------------------------
Scan 2 checks every line with
:meth:`~deid_lab.redaction.ocr_pii.PIIDetector.find_pii_many` -- the whole
document's lines in one call, identical lines once -- and writes one row per
finding (:data:`TEXT_LAYER_COLUMNS`): every GLiNER entity and every pattern
match, never one label per line, each with the box of exactly the matched
characters (:func:`span_box`).
"""
from __future__ import annotations

import ctypes
import math
import numbers
import statistics
from collections import Counter
from dataclasses import dataclass
from typing import Iterator, List, Optional, Sequence, Tuple, Union

import pypdfium2.raw as pdfium_c

from .document import PdfDocumentHandle, PdfErrorKind
from .optional_content import OptionalContent, PageLayers
from .pages import check_page_numbers
from .render import PageError
from .scan import FINDING_COLUMNS, GLINER_FAILED, ScanError, ScanResult, finding_fields, \
    gliner_failures

__all__ = [
    "ANGLE_TOLERANCE_DEG",
    "COLUMN_GAP_EM",
    "ROW_TOLERANCE_EM",
    "SPACE_GAP_EM",
    "TEXT_LAYER_COLUMNS",
    "PageText",
    "TextChar",
    "TextLine",
    "build_lines",
    "read_text_lines",
    "scan_text_layer",
    "span_box",
]

Box = Tuple[float, float, float, float]

#: A gap wider than this, in em, along a row starts a new line (approved
#: 2026-10-07, from the planner's measurement).
COLUMN_GAP_EM = 2.0
#: Baselines within this many em of each other are one row.
ROW_TOLERANCE_EM = 0.35
#: A gap wider than this, in em, with no space character in it, is a space.
SPACE_GAP_EM = 0.15
#: Characters whose angles differ by more than this never share a row.
ANGLE_TOLERANCE_DEG = 1.0

#: Visibility of a line against the page's visible box.
INSIDE, PARTLY, OUTSIDE = "inside", "partly", "outside"

_EM_FLOOR = 1e-6
_BOX_SLACK_PT = 0.01


@dataclass(frozen=True)
class TextChar:
    """One character as pdfium reports it.

    ``x``/``y`` is the origin and ``box`` the loose box ``(x0, y0, x1, y1)``,
    both in user space. ``angle`` is in degrees counter-clockwise, ``em`` in
    points (the loose box across the text direction). ``index`` is pdfium's
    character index: content order, used only to order lines.
    ``hidden_layer``: True inside an optional-content layer pdfium does not
    draw, False not, None when that cannot be told
    (:mod:`deid_lab.pdf.optional_content`).
    """

    text: str
    x: float
    y: float
    box: Box
    angle: float
    em: float
    generated: bool = False
    index: int = 0
    hidden_layer: Optional[bool] = False


@dataclass(frozen=True)
class TextLine:
    """One line of the text layer. See the module docstring."""

    page_number: int
    line_number: int
    text: str
    box: Box
    char_boxes: Tuple[Optional[Box], ...]
    visible: Optional[str]
    angle: float
    em: float
    hidden_layer: Optional[bool] = False


@dataclass(frozen=True)
class PageText:
    """The text layer of one page: its lines in order, possibly none."""

    page_number: int
    visible_box: Box
    lines: Tuple[TextLine, ...]
    chars: int


# ────────────────────────────────────────────────────────── building ──
def _positive(value, name: str) -> float:
    if (isinstance(value, bool) or not isinstance(value, numbers.Real)
            or not math.isfinite(value) or value <= 0):
        raise ValueError(f"{name} must be a positive number of em, not {value!r}")
    return float(value)


def _same_angle(a: float, b: float) -> bool:
    diff = abs((a - b + 180.0) % 360.0 - 180.0)
    return diff <= ANGLE_TOLERANCE_DEG


def _visibility(box: Box, visible_box: Optional[Box]) -> Optional[str]:
    if visible_box is None:
        return None
    x0, y0, x1, y1 = box
    vx0, vy0, vx1, vy1 = visible_box
    s = _BOX_SLACK_PT
    if x0 >= vx0 - s and y0 >= vy0 - s and x1 <= vx1 + s and y1 <= vy1 + s:
        return INSIDE
    if x1 <= vx0 or x0 >= vx1 or y1 <= vy0 or y0 >= vy1:
        return OUTSIDE
    return PARTLY


class _Placed:
    """A character in its own direction's frame: ``u`` along, ``v`` across."""

    __slots__ = ("char", "u0", "u1", "v", "em")

    def __init__(self, char: TextChar):
        a = math.radians(char.angle)
        ca, sa = math.cos(a), math.sin(a)
        x0, y0, x1, y1 = char.box
        along = [x * ca + y * sa for x in (x0, x1) for y in (y0, y1)]
        self.char = char
        self.u0, self.u1 = min(along), max(along)
        self.v = -char.x * sa + char.y * ca
        self.em = max(float(char.em), _EM_FLOOR)


def _rows(chars: Sequence[TextChar]) -> List[List[_Placed]]:
    # angle, v, em, hidden_layer, members. Hidden, shown and unknown text
    # never share a row, so a line is all one or all the other (4b-H).
    rows: List[Tuple[float, float, float, Optional[bool], List[_Placed]]] = []
    for char in chars:
        if char.generated or not char.text:
            continue
        placed = _Placed(char)
        best, best_dv = None, None
        for i, (angle, v, em, hidden, _members) in enumerate(rows):
            if hidden is not char.hidden_layer or not _same_angle(angle, char.angle):
                continue
            dv = abs(v - placed.v)
            if dv <= ROW_TOLERANCE_EM * max(em, placed.em) and (best_dv is None or dv < best_dv):
                best, best_dv = i, dv
        if best is None:
            rows.append((char.angle, placed.v, placed.em, char.hidden_layer, [placed]))
        else:
            rows[best][4].append(placed)
    return [members for _a, _v, _em, _hidden, members in rows]


def _segments(row: List[_Placed], column_gap_em: float):
    """Split one row, sorted along its direction, into lines."""
    row = sorted(row, key=lambda p: (p.u0, p.char.index))
    segments, current, prev, pending = [], [], None, None
    for placed in row:
        if placed.char.text.isspace():
            if current and pending is None:
                pending = placed
            continue
        if prev is not None:
            gap = (placed.u0 - prev.u1) / max(prev.em, placed.em)
            if gap > column_gap_em:
                segments.append(current)
                current, pending = [], None
            elif pending is None and gap > SPACE_GAP_EM:
                pending = "inserted"
        if current and pending is not None:
            current.append(pending)
        pending = None
        current.append(placed)
        prev = placed
    if current:
        segments.append(current)
    return segments


def build_lines(chars: Sequence[TextChar], *, column_gap_em: float, page_number: int = 0,
                visible_box: Optional[Box] = None) -> List[TextLine]:
    """Lines from one page's characters; see the module docstring.

    Lines come in content order (by the first pdfium index each holds) and
    are numbered from 1. ``visible`` is ``None`` when no *visible_box* is
    given.
    """
    gap = _positive(column_gap_em, "column_gap_em")
    drafts = []
    for row in _rows(chars):
        for segment in _segments(row, gap):
            text, boxes, ems, first = [], [], [], None
            for item in segment:
                if item == "inserted":
                    text.append(" ")
                    boxes.append(None)
                    continue
                char = item.char
                text.append(" " if char.text.isspace() else char.text)
                boxes.append(tuple(char.box))
                if not char.text.isspace():
                    ems.append(item.em)
                    first = char.index if first is None else min(first, char.index)
            inked = [b for b, t in zip(boxes, text) if b is not None and not t.isspace()]
            if not inked:
                continue
            box = (min(b[0] for b in inked), min(b[1] for b in inked),
                   max(b[2] for b in inked), max(b[3] for b in inked))
            angle = round(segment[0].char.angle % 360.0, 2) % 360.0
            drafts.append((first, "".join(text), box, tuple(boxes), angle,
                           float(statistics.median(ems)), segment[0].char.hidden_layer))
    drafts.sort(key=lambda d: d[0])
    return [TextLine(page_number=page_number, line_number=number, text=text, box=box,
                     char_boxes=boxes, visible=_visibility(box, visible_box), angle=angle,
                     em=round(em, 3), hidden_layer=hidden)
            for number, (_first, text, box, boxes, angle, em, hidden)
            in enumerate(drafts, start=1)]


# ─────────────────────────────────────────────────────────── reading ──
def _char_text(textpage, index: int, count: int) -> Tuple[str, int]:
    """``(text, consumed)``: one character, a surrogate pair joined."""
    code = pdfium_c.FPDFText_GetUnicode(textpage, index)
    if 0xD800 <= code <= 0xDBFF and index + 1 < count:
        low = pdfium_c.FPDFText_GetUnicode(textpage, index + 1)
        if 0xDC00 <= low <= 0xDFFF:
            return chr(0x10000 + ((code - 0xD800) << 10) + (low - 0xDC00)), 2
    if 0xD800 <= code <= 0xDFFF:
        return "�", 1
    return (chr(code) if code else ""), 1


def _read_chars(textpage, layers: Optional[PageLayers] = None) -> List[TextChar]:
    count = pdfium_c.FPDFText_CountChars(textpage)
    x, y = ctypes.c_double(), ctypes.c_double()
    rect = pdfium_c.FS_RECTF()
    chars: List[TextChar] = []
    index = 0
    while index < count:
        text, consumed = _char_text(textpage, index, count)
        generated = pdfium_c.FPDFText_IsGenerated(textpage, index) == 1
        if text and not generated:
            pdfium_c.FPDFText_GetCharOrigin(textpage, index, ctypes.byref(x), ctypes.byref(y))
            if not pdfium_c.FPDFText_GetLooseCharBox(textpage, index, ctypes.byref(rect)):
                rect = pdfium_c.FS_RECTF(x.value, y.value, x.value, y.value)
            radians = pdfium_c.FPDFText_GetCharAngle(textpage, index)
            # pdfium measures clockwise (text reading up the page is 3pi/2);
            # -1 means it could not say.
            angle = 0.0 if radians < 0 else (360.0 - math.degrees(radians)) % 360.0
            box = (min(rect.left, rect.right), min(rect.bottom, rect.top),
                   max(rect.left, rect.right), max(rect.bottom, rect.top))
            across = abs(math.sin(math.radians(angle))) >= 0.5
            em = (box[2] - box[0]) if across else (box[3] - box[1])
            hidden = False if layers is None else layers.hidden(
                pdfium_c.FPDFText_GetTextObject(textpage, index))
            chars.append(TextChar(text, x.value, y.value, box, angle, em, False, index, hidden))
        index += consumed
    return chars


def _read_page(pdf, number: int, column_gap_em: float,
               layers: Optional[OptionalContent] = None) -> Union[PageText, PageError]:
    try:
        page = pdf.get_page(number - 1)
    except Exception as exc:  # noqa: BLE001 -- recorded; the next page is tried
        return PageError(number, PdfErrorKind.PAGE_LOAD_FAILED,
                         f"pdfium could not load the page ({type(exc).__name__})")
    try:
        visible_box = tuple(float(v) for v in page.get_bbox())
        try:
            textpage = page.get_textpage()
        except Exception as exc:  # noqa: BLE001 -- recorded; the next page is tried
            return PageError(number, PdfErrorKind.PAGE_LOAD_FAILED,
                             f"pdfium could not load the page's text ({type(exc).__name__})")
        try:
            chars = _read_chars(textpage, None if layers is None else layers.page(page, number))
        finally:
            textpage.close()
        lines = build_lines(chars, column_gap_em=column_gap_em, page_number=number,
                            visible_box=visible_box)
        return PageText(page_number=number, visible_box=visible_box, lines=tuple(lines),
                        chars=len(chars))
    finally:
        page.close()


def read_text_lines(handle: PdfDocumentHandle, *, pages: Optional[Sequence[int]] = None,
                    column_gap_em: float = COLUMN_GAP_EM
                    ) -> Iterator[Union[PageText, PageError]]:
    """The text layer of each listed page, as :class:`PageText` or :class:`PageError`.

    *pages* counts from 1, in the order given; ``None`` is every page. It and
    *column_gap_em* are checked now, before the first ``next()``, and a page
    outside the list is never loaded.
    """
    handle.pdfium                          # raises ValueError if the handle is closed
    gap = _positive(column_gap_em, "column_gap_em")
    numbers_ = check_page_numbers(pages, handle.page_count)

    def generate() -> Iterator[Union[PageText, PageError]]:
        layers = OptionalContent.read(handle)
        for number in numbers_:
            yield _read_page(handle.pdfium, number, gap, layers)

    return generate()


# ──────────────────────────────────────────────────────────── scanning ──
#: One row per finding: the line, then the finding, then the matched text's
#: own box (user space) and whether GLiNER read the line in chunks.
#: ``hidden_layer`` is True/False, or None (a blank cell) when unknown.
TEXT_LAYER_COLUMNS = ("page_number", "line_number", "text", "x0", "y0", "x1", "y1",
                      "visible", "hidden_layer", "angle", "em_pt") + FINDING_COLUMNS + (
                      "mx0", "my0", "mx1", "my1", "chunked")


def span_box(line: TextLine, start: int, end: int) -> Optional[Box]:
    """The box of ``line.text[start:end]``: its characters' boxes, spaces
    and inserted spaces left out. None if it holds no inked character."""
    boxes = [box for ch, box in zip(line.text[start:end], line.char_boxes[start:end])
             if box is not None and not ch.isspace()]
    if not boxes:
        return None
    return (min(b[0] for b in boxes), min(b[1] for b in boxes),
            max(b[2] for b in boxes), max(b[3] for b in boxes))


def _rounded(value: Optional[float]) -> Optional[float]:
    return None if value is None else round(value, 2)


def scan_text_layer(handle: PdfDocumentHandle, detector, *,
                    pages: Optional[Sequence[int]] = None,
                    column_gap_em: float = COLUMN_GAP_EM,
                    batch_size: int = 16) -> ScanResult:
    """Scan 2: every line of the listed pages' text layer, checked for PII.

    *detector* is a :class:`~deid_lab.redaction.ocr_pii.PIIDetector`. Every
    line of the document is checked in one
    :meth:`~deid_lab.redaction.ocr_pii.PIIDetector.find_pii_many` call --
    identical lines once -- and each finding becomes a row of
    :data:`TEXT_LAYER_COLUMNS`. A page that will not load is a
    :class:`~deid_lab.pdf.scan.ScanError` of its kind; a page where GLiNER
    failed on any line is a :data:`~deid_lab.pdf.scan.GLINER_FAILED` error
    naming the exception type and the count. ``read_counts``: pages_read,
    pages_with_text, page_errors, lines, chars, gliner_ran (lines),
    gliner_failed (lines), chunked (lines), hidden_layer_lines (lines in a
    hidden layer) and hidden_layer_unknown_lines (lines it cannot be told
    for).
    """
    results = list(read_text_lines(handle, pages=pages, column_gap_em=column_gap_em))
    lines = [line for r in results if isinstance(r, PageText) for line in r.lines]
    findings = detector.find_pii_many([line.text for line in lines], batch_size=batch_size)
    by_line = dict(zip((id(line) for line in lines), findings))

    rows: List[dict] = []
    errors: List[ScanError] = []
    counts = Counter()
    for result in results:
        if isinstance(result, PageError):
            counts["page_errors"] += 1
            errors.append(ScanError(result.page_number, result.kind.value, result.detail))
            continue
        counts["pages_read"] += 1
        counts["chars"] += result.chars
        if result.lines:
            counts["pages_with_text"] += 1
        page_findings = [by_line[id(line)] for line in result.lines]
        for line, found in zip(result.lines, page_findings):
            counts["lines"] += 1
            counts["gliner_ran"] += found.gliner_ran
            counts["chunked"] += found.chunks > 1
            counts["hidden_layer_lines"] += line.hidden_layer is True
            counts["hidden_layer_unknown_lines"] += line.hidden_layer is None
            x0, y0, x1, y1 = line.box
            base = {"page_number": line.page_number, "line_number": line.line_number,
                    "text": line.text, "x0": round(x0, 2), "y0": round(y0, 2),
                    "x1": round(x1, 2), "y1": round(y1, 2), "visible": line.visible,
                    "hidden_layer": line.hidden_layer, "angle": line.angle,
                    "em_pt": line.em}
            for fields in finding_fields(line.text, found):
                box = span_box(line, fields["start"], fields["end"]) or (None,) * 4
                rows.append({**base, **fields,
                             "mx0": _rounded(box[0]), "my0": _rounded(box[1]),
                             "mx1": _rounded(box[2]), "my1": _rounded(box[3]),
                             "chunked": found.chunks > 1})
        failed = gliner_failures(page_findings)
        if failed:
            counts["gliner_failed"] += sum(failed.values())
            errors.append(ScanError(
                result.page_number, GLINER_FAILED,
                f"GLiNER failed on {sum(failed.values())} of {len(result.lines)} line(s) "
                f"({', '.join(sorted(failed))}); the regex patterns alone were applied"))
    for key in ("pages_read", "pages_with_text", "page_errors", "lines", "chars", "gliner_ran",
                "gliner_failed", "chunked", "hidden_layer_lines", "hidden_layer_unknown_lines"):
        counts.setdefault(key, 0)
    return ScanResult(rows=tuple(rows), errors=tuple(errors), read_counts=dict(counts))
