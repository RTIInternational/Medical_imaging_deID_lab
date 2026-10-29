"""Scan 1, the page image: what OCR reads on each page, and where.

PDF pipeline, Phase 4b. A scanned page has no text but its pixels, so the
image scan reads them with PaddleOCR, upright, at the rotations orientation
asks for, and maps every box to PDF points.

Reading a page (:func:`read_page`, 4b-2)
----------------------------------------
For each rotation in ``orientation.scan_rotations``:

1. **Detect** on the upright copy (:func:`~deid_lab.pdf.orient.upright_pixels`)
   through the memory policy
   (:meth:`~deid_lab.pdf.memory.MemoryPolicy.detect_quads`): one fixed canvas
   per pass, whole or tiles plus an overview, each region's quadrilateral
   kept.
2. **Cut** each line out along its quadrilateral (a perspective warp, as
   PaddleOCR's full path does, 4b-2b) and **recognise** the crops with
   :meth:`~deid_lab.redaction.ocr_pii.OCREngine.recognize_crops`, handed over
   sorted by width over height and the readings put back in order -- in
   calls of at most six crops, the recogniser's memory cleared after every
   call. The page is already upright, so the angle classifier is not used.
   All on the one shared engine, ``engines.for_limit(policy.engine_limit)``.
3. **Map** each quadrilateral's bounding box through
   ``page.geometry.upright(rotation)`` to PDF user space (points), and from
   there to pixels of the page **as rendered**.

Why this path (measured on 75 corpus pages in 4b-2, decided 2026-10-16):
against PaddleOCR's full path on the page as it is, the same share of the
text layer's words on the 28 pages that have one (0.820 both), about as
many findings (541 to 539, each finding ~100 the other missed), and a peak
commit of 5.7 GB against 13.6. Box-for-box agreement is 85.6%, mostly OCR
jitter on noisy typewriting -- not the 99% first asked for; the operator
dropped that rule. Axis-aligned crops read a skewed line with its
neighbours (corpus 02, 2.6 degrees: 50 of 82 boxes agreed); quadrilateral
crops, 75 of 82.

A reading with no letter or digit (``"-- :"``, ``"~"``) is counted as an
empty reading -- ink OCR could not read -- and kept as no box. A reading
below :data:`LOW_CONFIDENCE` **is** kept: PaddleOCR's own floor of 0.5 would
have discarded one real finding on corpus 01 (Plan Rev. 12).

Merging two rotations (approved 2026-10-13)
-------------------------------------------
A page flagged by orientation is read at two or four rotations, and much of
its text is read at each (142 of 250 readings on CMS-1500 page 4). Readings
from **different** rotations are one box when they overlap by at least
:data:`MERGE_OVERLAP` of the smaller box, in PDF points, **and** their text
is at least :data:`MERGE_SIMILARITY` alike (``difflib`` ratio, case and runs
of spaces ignored). The box keeps the **most confident** reading's text,
confidence and rotation -- not the rotation orientation chose: the better
reading came from the other one in 11 of 14 groups on S2 -- covers every
merged reading, and keeps them all, so the scan checks every reading for PII.
Two readings of one rotation never merge.

Page states
-----------
``text``          at least one box.
``ink_no_text``   no box, but ink: an empty reading, or an ink fraction above
                  :data:`INK_MIN_FRACTION` (a photo, a signature, a stamp).
                  Needs a person's look.
``no_text``       no box, no empty reading, no ink: a blank page.
``error``         OCR failed on the page (4b-3), or it could not be rendered.
``not_scanned``   the page was not asked for (4b-3).

Ink (approved 2026-10-13)
-------------------------
:func:`ink_fraction`: after a 3 x 3 median blur, the share of pixels at least
:data:`INK_DELTA` grey levels darker than the page's median. Measured by the
planner: blank page 0, photo page 0.39, text pages at least 0.0098. Against
the page's own median, so a dark or yellowed scan is judged by its paper.
"""
from __future__ import annotations

import difflib
import logging
import re
import time
from collections import Counter
from dataclasses import dataclass
from typing import Callable, Dict, Iterable, List, Optional, Sequence, Tuple

import cv2
import numpy as np

from ..redaction.ocr_pii import OCRFailed, PiiFindings, needs_gliner
from .document import PdfDocumentHandle
from .geometry import PageGeometry
from .memory import MemoryPolicy, Quad
from .ocr_engines import OcrEngineCache
from .orient import PageOrientation, orient_page, upright_pixels
from .pages import check_page_numbers
from .render import PageError, PageImage, iter_page_images
from .scan import (FINDING_COLUMNS, GLINER_FAILED, ScanError, ScanResult, finding_fields,
                   gliner_failures)

__all__ = [
    "IMAGE_PAGE_COLUMNS", "IMAGE_SCAN_COLUMNS", "INK_DELTA", "INK_MIN_FRACTION",
    "LOW_CONFIDENCE", "MERGE_OVERLAP", "MERGE_SIMILARITY", "OCR_FAILED", "OcrBox",
    "OcrReading", "PageReading", "ReadingFailed", "ink_fraction", "merge_readings",
    "read_page", "scan_image",
]

logger = logging.getLogger(__name__)

#: A pixel this many grey levels darker than the page's median is ink.
INK_DELTA = 16
#: A page with more than this share of ink pixels has ink.
INK_MIN_FRACTION = 1e-4
#: Readings from two rotations overlapping by this much of the smaller box...
MERGE_OVERLAP = 0.5
#: ... whose text is at least this alike, are one box.
MERGE_SIMILARITY = 0.8
#: A box read with less confidence than this is counted as low-confidence (and kept).
LOW_CONFIDENCE = 0.5

#: Page states (``image_state``).
TEXT = "text"
INK_NO_TEXT = "ink_no_text"
NO_TEXT = "no_text"
ERROR = "error"
NOT_SCANNED = "not_scanned"
STATES = (TEXT, INK_NO_TEXT, NO_TEXT, ERROR, NOT_SCANNED)

Box = Tuple[float, float, float, float]

_SPACES = re.compile(r"\s+")


# ─────────────────────────────────────────────────────────────────── ink ──
def ink_fraction(pixels: np.ndarray) -> float:
    """The share of *pixels* at least :data:`INK_DELTA` grey levels darker
    than their median, after a 3 x 3 median blur (which removes dust specks).
    *pixels* is HxW grey or HxWx3 BGR ``uint8``."""
    gray = pixels if pixels.ndim == 2 else cv2.cvtColor(np.ascontiguousarray(pixels),
                                                        cv2.COLOR_BGR2GRAY)
    blurred = cv2.medianBlur(np.ascontiguousarray(gray, dtype=np.uint8), 3)
    if blurred.size == 0:
        return 0.0
    median = float(np.median(blurred))
    return float(np.count_nonzero(blurred <= median - INK_DELTA)) / blurred.size


# ───────────────────────────────────────────────────────────── readings ──
@dataclass(frozen=True)
class OcrReading:
    """One region read at one rotation. ``points`` is ``(x_min, y_min, x_max,
    y_max)`` in PDF user space; ``pixels`` ``(x0, y0, x1, y1)`` on the page as
    rendered. ``confidence`` is PaddleOCR's, or None if unreadable."""

    rotation: int
    text: str
    confidence: Optional[float]
    points: Box
    pixels: Box


@dataclass(frozen=True)
class OcrBox:
    """One box of text on the page: one reading, or several from different
    rotations merged. ``text``, ``confidence`` and ``rotation`` are the most
    confident reading's; ``points`` and ``pixels`` cover every reading;
    ``readings`` holds them all, the kept one first, then by confidence;
    ``rotations_read`` is their rotations, ascending; ``readings_merged`` how
    many there are (1 when nothing merged)."""

    text: str
    confidence: Optional[float]
    rotation: int
    rotations_read: Tuple[int, ...]
    readings_merged: int
    points: Box
    pixels: Box
    readings: Tuple[OcrReading, ...]


def _rank(confidence: Optional[float]) -> float:
    return -1.0 if confidence is None else float(confidence)


def _overlap_of_smaller(a: Box, b: Box) -> float:
    w = min(a[2], b[2]) - max(a[0], b[0])
    h = min(a[3], b[3]) - max(a[1], b[1])
    if w <= 0 or h <= 0:
        return 0.0
    smaller = min((a[2] - a[0]) * (a[3] - a[1]), (b[2] - b[0]) * (b[3] - b[1]))
    return w * h / smaller if smaller > 0 else 0.0


def _plain(text: str) -> str:
    return _SPACES.sub(" ", text).strip().casefold()


def _similarity(a: str, b: str) -> float:
    return difflib.SequenceMatcher(None, _plain(a), _plain(b)).ratio()


def _union(boxes: Iterable[Box]) -> Box:
    boxes = list(boxes)
    return (min(b[0] for b in boxes), min(b[1] for b in boxes),
            max(b[2] for b in boxes), max(b[3] for b in boxes))


def merge_readings(readings: Sequence[OcrReading]) -> List[OcrBox]:
    """One :class:`OcrBox` per line of text; see the module docstring.

    Readings are taken most confident first (None counts least; ties in
    input order). Each joins the group whose kept reading it matches best
    (similarity, then overlap) -- a group holding no reading of its rotation
    -- or starts its own. Boxes come in the order of each group's earliest
    reading in *readings*.
    """
    readings = list(readings)
    order = sorted(range(len(readings)), key=lambda i: (-_rank(readings[i].confidence), i))
    groups: List[List[int]] = []
    for i in order:
        candidate = readings[i]
        best, best_key = None, None
        for group in groups:
            if any(readings[k].rotation == candidate.rotation for k in group):
                continue
            kept = readings[group[0]]
            overlap = _overlap_of_smaller(candidate.points, kept.points)
            if overlap < MERGE_OVERLAP:
                continue
            similarity = _similarity(candidate.text, kept.text)
            if similarity < MERGE_SIMILARITY:
                continue
            if best_key is None or (similarity, overlap) > best_key:
                best, best_key = group, (similarity, overlap)
        if best is None:
            groups.append([i])
        else:
            best.append(i)
    boxes = []
    for group in sorted(groups, key=min):
        members = tuple(readings[k] for k in group)
        kept = members[0]
        boxes.append(OcrBox(
            text=kept.text, confidence=kept.confidence, rotation=kept.rotation,
            rotations_read=tuple(sorted({r.rotation for r in members})),
            readings_merged=len(members),
            points=_union(r.points for r in members),
            pixels=_union(r.pixels for r in members),
            readings=members))
    return boxes


# ───────────────────────────────────────────────────────────── a page ──
@dataclass(frozen=True)
class PageReading:
    """What :func:`read_page` read on one page.

    ``boxes`` in reading order of the first rotation scanned (top to bottom,
    then left to right, as that rotation stands the page up).
    ``rotations_scanned`` are the rotations read in full; ``readings`` the
    readings with a letter or digit; ``empty_readings`` those without;
    ``merged`` how many readings were merged into another's box
    (``readings - len(boxes)``); ``low_confidence`` boxes below
    :data:`LOW_CONFIDENCE` or with no confidence; ``ink_fraction`` the page's
    (:func:`ink_fraction`); ``ocr_seconds`` detection and recognition.
    """

    page_number: int
    state: str
    boxes: Tuple[OcrBox, ...]
    rotations_scanned: Tuple[int, ...]
    readings: int
    empty_readings: int
    merged: int
    low_confidence: int
    ink_fraction: float
    ocr_seconds: float


class ReadingFailed(OCRFailed):
    """OCR failed part-way through a page. ``rotation`` is where; ``partial``
    is the :class:`PageReading` of the rotations read before it (state
    ``error``). The engine's exception is ``__cause__``."""

    def __init__(self, message: str, *, rotation: int, partial: PageReading):
        super().__init__(message)
        self.rotation = rotation
        self.partial = partial


def _has_text(text: str) -> bool:
    return any(ch.isalnum() for ch in text or "")


def _clockwise(quad: Quad) -> np.ndarray:
    """The corners as top-left, top-right, bottom-right, bottom-left
    (PaddleOCR's ``order_points_clockwise``): the two leftmost by y, the
    two rightmost by y."""
    points = np.array(quad, dtype=np.float32).reshape(4, 2)
    by_x = points[np.argsort(points[:, 0], kind="stable")]
    left = by_x[:2][np.argsort(by_x[:2, 1], kind="stable")]
    right = by_x[2:][np.argsort(by_x[2:, 1], kind="stable")]
    return np.array([left[0], right[0], right[1], left[1]], dtype=np.float32)


def _warp_crop(image: np.ndarray, quad: Quad) -> np.ndarray:
    """The line inside *quad*, cut out along its slant and laid flat -- what
    PaddleOCR's full path reads (``get_rotate_crop_image``): a perspective
    warp to a rectangle as wide as the quad's longer top/bottom edge and as
    tall as its longer side, edges replicated; a result at least 1.5 times
    taller than wide is turned a quarter counter-clockwise, as PaddleOCR
    does, so vertical text is read along its length."""
    corners = _clockwise(quad)
    width = int(max(np.linalg.norm(corners[0] - corners[1]),
                    np.linalg.norm(corners[2] - corners[3])))
    height = int(max(np.linalg.norm(corners[0] - corners[3]),
                     np.linalg.norm(corners[1] - corners[2])))
    if width < 1 or height < 1:
        return np.zeros((0, 0, 3), dtype=np.uint8)
    target = np.array([[0, 0], [width, 0], [width, height], [0, height]], dtype=np.float32)
    matrix = cv2.getPerspectiveTransform(corners, target)
    crop = cv2.warpPerspective(np.ascontiguousarray(image), matrix, (width, height),
                               borderMode=cv2.BORDER_REPLICATE, flags=cv2.INTER_CUBIC)
    if crop.shape[0] / crop.shape[1] >= 1.5:
        crop = np.rot90(crop)
    return crop


def _read_in_width_order(engine, crops: List[np.ndarray]):
    """``engine.recognize_crops`` with the crops sorted by width over height,
    as PaddleOCR's own recogniser batches them -- each call of six then pads
    to a similar width (the 1040 took 51 s a page in detection order, 25 s
    in PaddleOCR's) -- and the readings put back in the crops' order."""
    order = sorted(range(len(crops)),
                   key=lambda i: crops[i].shape[1] / max(1, crops[i].shape[0]))
    got = engine.recognize_crops([crops[i] for i in order])
    if len(got) != len(crops):
        return got
    readings: List = [None] * len(crops)
    for position, index in enumerate(order):
        readings[index] = got[position]
    return readings


def _quad_box(quad: Quad) -> Box:
    xs, ys = [p[0] for p in quad], [p[1] for p in quad]
    return (min(xs), min(ys), max(xs), max(ys))


def _to_pixels(geometry: PageGeometry, points: Box) -> Box:
    x0, y0, x1, y1 = points
    corners = [geometry.to_pixels(x, y) for x in (x0, x1) for y in (y0, y1)]
    return (min(c[0] for c in corners), min(c[1] for c in corners),
            max(c[0] for c in corners), max(c[1] for c in corners))


def _reading_order(boxes: List[OcrBox], geometry: PageGeometry) -> Tuple[OcrBox, ...]:
    def key(box: OcrBox):
        x0, y0, _x1, _y1 = _to_pixels(geometry, box.points)
        return (round(y0), round(x0), box.text)

    return tuple(sorted(boxes, key=key))


def _summary(page: PageImage, orientation: PageOrientation, readings: List[OcrReading],
             empty: int, done: List[int], ink: float, seconds: float,
             failed: bool) -> PageReading:
    boxes = _reading_order(merge_readings(readings),
                           page.geometry.upright(orientation.scan_rotations[0]))
    if failed:
        state = ERROR
    elif boxes:
        state = TEXT
    elif empty or ink > INK_MIN_FRACTION:
        state = INK_NO_TEXT
    else:
        state = NO_TEXT
    return PageReading(
        page_number=page.page_number, state=state, boxes=boxes, rotations_scanned=tuple(done),
        readings=len(readings), empty_readings=empty, merged=len(readings) - len(boxes),
        low_confidence=sum(b.confidence is None or b.confidence < LOW_CONFIDENCE
                           for b in boxes),
        ink_fraction=ink, ocr_seconds=seconds)


def read_page(page: PageImage, engines: OcrEngineCache, orientation: PageOrientation, *,
              policy: MemoryPolicy) -> PageReading:
    """Read *page* at each rotation *orientation* asks for; see the module docstring.

    The one engine is ``engines.for_limit(policy.engine_limit)``; every
    engine's temporary memory is released after the page
    (:meth:`~deid_lab.pdf.memory.MemoryPolicy.after_page`), whether or not it
    was read. An OCR failure -- the engine's
    :class:`~deid_lab.redaction.ocr_pii.OCRFailed`, or a reply with the wrong
    number of readings -- raises :class:`ReadingFailed` (an ``OCRFailed``)
    carrying what the rotations before it read: never a clean page.
    """
    if orientation.page_number != page.page_number:
        raise ValueError(f"the orientation is for page {orientation.page_number}, "
                         f"not page {page.page_number}")
    started = time.perf_counter()
    ink = ink_fraction(page.pixels)
    readings: List[OcrReading] = []
    empty, done = 0, []
    engine = engines.for_limit(policy.engine_limit)
    try:
        for rotation in orientation.scan_rotations:
            try:
                upright = upright_pixels(page.pixels, rotation)
                plan = policy.plan(*upright.shape[:2])
                quads = policy.detect_quads(engines, upright, plan)
                crops = [_warp_crop(upright, quad) for quad in quads]
                got = _read_in_width_order(engine, crops) if crops else []
                if len(got) != len(crops):
                    raise OCRFailed(f"{len(got)} readings for {len(crops)} regions")
            except OCRFailed as exc:
                partial = _summary(page, orientation, readings, empty, done, ink,
                                   time.perf_counter() - started, failed=True)
                raise ReadingFailed(
                    f"OCR failed at rotation {rotation} after {len(done)} of "
                    f"{len(orientation.scan_rotations)} rotation(s)",
                    rotation=rotation, partial=partial) from exc
            geometry = page.geometry.upright(rotation)
            for quad, (text, confidence) in zip(quads, got):
                x0, y0, x1, y1 = _quad_box(quad)
                if not _has_text(text):
                    empty += 1
                    continue
                points = geometry.box_to_points(x0, y0, x1 - x0, y1 - y0)
                readings.append(OcrReading(rotation=rotation, text=text,
                                           confidence=confidence, points=points,
                                           pixels=_to_pixels(page.geometry, points)))
            done.append(rotation)
    finally:
        policy.after_page(engines)
    return _summary(page, orientation, readings, empty, done, ink,
                    time.perf_counter() - started, failed=False)


# ──────────────────────────────────────────────────────── the scan (4b-3) ──
#: One row per finding (and, with ``detect_all_text``, per box without one).
#: ``px_*`` are pixels of the page as rendered at ``dpi`` (the DPI used);
#: ``x0..y1`` PDF points. ``rotations_read`` is ``;``-joined. ``gliner`` is
#: ``ran``, ``skipped`` (the lean rule kept every reading of the box from
#: GLiNER), ``failed`` or ``off`` (no model). Of
#: :data:`~deid_lab.pdf.scan.FINDING_COLUMNS`, ``start``/``end`` index
#: ``text`` -- or are blank when the finding came from another rotation's
#: reading merged into the box; ``matched`` is then that reading's text.
IMAGE_SCAN_COLUMNS = ("page_number", "box_number", "text", "confidence", "rotation",
                      "rotations_read", "readings_merged", "dpi", "px_x0", "px_y0", "px_x1",
                      "px_y1", "x0", "y0", "x1", "y1", "gliner") + FINDING_COLUMNS

#: One row per page of the document, these keys in this order on every row
#: -- blank where unknown, as on an error or a page not scanned: the image
#: scan's ``pages.csv`` columns. ``clean`` is True only for a page read in
#: full (``text`` or ``no_text``) with no finding and no GLiNER failure.
#: The memory plan's ``ledger_fields()``, the reading, orientation's
#: ``PageOrientation.as_row()`` (``state`` as ``orientation_state``), and
#: every timing last, each named ``*_seconds``, so a ledger that must be
#: identical between runs can leave them out (Phase 5).
IMAGE_PAGE_COLUMNS = (
    "page_number", "image_state", "clean", "dpi_requested", "dpi_used",
    "det_mode", "det_side_used", "det_reduced", "tiles", "det_est_mb",
    "rotations_scanned", "readings", "boxes", "empty_readings", "low_confidence_boxes",
    "merged", "ink_fraction", "findings", "gliner_skipped", "gliner_failed", "torch_threads",
    "rotation", "orientation_state", "margin", "flagged", "reason", "vertical_fraction",
    "text_regions", "boxes_recognised", "candidates_scored", "orientation_scores",
    "early_exit", "first_candidate_confidence", "scan_rotations",
    "orientation_seconds", "ocr_seconds", "pii_seconds")

#: ScanError.kind when OCR failed on a page.
OCR_FAILED = "ocr_failed"

_TALLIES = ("boxes", "readings", "merged", "empty_readings", "low_confidence_boxes",
            "findings", "gliner_skipped", "gliner_failed")


def _blank_page_row(number: int, state: str) -> Dict[str, object]:
    row: Dict[str, object] = {column: "" for column in IMAGE_PAGE_COLUMNS}
    row.update(page_number=number, image_state=state, clean=False)
    return row


def _orientation_fields(orientation: PageOrientation) -> Dict[str, object]:
    fields = orientation.as_row()
    fields.pop("page_number")
    fields["orientation_state"] = fields.pop("state")
    return fields


def _normal(matched: str) -> str:
    plain = re.sub(r"\W+", "", matched).casefold()
    return plain or matched.casefold()


def _gliner_state(found: Sequence[PiiFindings], gliner_on: bool) -> str:
    if not gliner_on:
        return "off"
    if any(f.gliner_error for f in found):
        return "failed"
    if any(f.gliner_ran for f in found):
        return "ran"
    return "skipped"


def _rounded(value: Optional[float], places: int = 2) -> Optional[float]:
    return None if value is None else round(float(value), places)


def _root(exc: BaseException) -> str:
    """The type name of the innermost cause: the engine's own error."""
    while exc.__cause__ is not None:
        exc = exc.__cause__
    return type(exc).__name__


def _box_rows(page_number: int, number: int, box: OcrBox, dpi: int,
              by_text: Dict[str, PiiFindings], gliner_on: bool,
              detect_all_text: bool) -> Tuple[List[Dict[str, object]], int]:
    """The rows for one box, and how many of them are findings."""
    found = [by_text[r.text] for r in box.readings]
    px, pt = box.pixels, box.points
    base = {"page_number": page_number, "box_number": number, "text": box.text,
            "confidence": _rounded(box.confidence, 4), "rotation": box.rotation,
            "rotations_read": ";".join(str(r) for r in box.rotations_read),
            "readings_merged": box.readings_merged, "dpi": dpi,
            "px_x0": _rounded(px[0], 1), "px_y0": _rounded(px[1], 1),
            "px_x1": _rounded(px[2], 1), "px_y1": _rounded(px[3], 1),
            "x0": _rounded(pt[0]), "y0": _rounded(pt[1]),
            "x1": _rounded(pt[2]), "y1": _rounded(pt[3]),
            "gliner": _gliner_state(found, gliner_on)}
    # One row per distinct label + normalised match, over every reading
    # merged into the box: the kept reading's first, each in its own order.
    findings: Dict[Tuple[str, str], Dict[str, object]] = {}
    for index, (reading, result) in enumerate(zip(box.readings, found)):
        for fields in finding_fields(reading.text, result):
            key = (fields["label"], _normal(fields["matched"]))
            if key in findings:
                continue
            if index:                       # offsets into another reading's text
                fields.update(start=None, end=None)
            findings[key] = fields
    if findings:
        return [{**base, **fields} for fields in findings.values()], len(findings)
    if detect_all_text:
        return [{**base, **{column: None for column in FINDING_COLUMNS}}], 0
    return [], 0


def scan_image(handle: PdfDocumentHandle, detector, engines: OcrEngineCache, *,
               pages: Optional[Sequence[int]] = None, dpi: int = 200,
               detect_all_text: bool = False, lean: bool = True,
               memory_policy: Optional[MemoryPolicy] = None,
               batch_size: int = 16,
               on_page: Optional[Callable[[PageImage, Dict[str, object],
                                           Sequence[Dict[str, object]]], None]] = None
               ) -> ScanResult:
    """Scan 1: every listed page's image, read by OCR and checked for PII.

    Page by page, in the order of *pages* (``None``: every page; checked by
    ``check_page_numbers`` through ``iter_page_images``): render at *dpi*;
    plan detection under *memory_policy* (``MemoryPolicy()`` when None);
    orient (:func:`~deid_lab.pdf.orient.orient_page`, on the policy's one
    engine); read (:func:`read_page`); then one batched
    :meth:`~deid_lab.redaction.ocr_pii.PIIDetector.find_pii_many` call for
    every distinct reading on the page -- ``gliner_for=needs_gliner`` when
    *lean* -- and one row per finding (:data:`IMAGE_SCAN_COLUMNS`), plus one
    per box without a finding when *detect_all_text* (off by default, as in
    the DICOM pipeline).

    ``ScanResult.pages`` holds one :data:`IMAGE_PAGE_COLUMNS` row per page
    of the document: the listed pages in order, then the others, ascending,
    as ``not_scanned``. Nothing reads as clean that was not read: a page that
    will not render is a :class:`~deid_lab.pdf.scan.ScanError` of its kind,
    state ``error``; an OCR failure is :data:`OCR_FAILED` (the exception's
    type only), state ``error``, keeping the rows of the rotations read
    before it; GLiNER failing is :data:`~deid_lab.pdf.scan.GLINER_FAILED`, as
    in scan 2. ``read_counts``: pages by state (``pages_<state>``),
    ``pages_clean``, ``boxes_flagged`` and the page rows' tallies. Logs carry
    counts only.

    Nothing of pdfium's is open while OCR runs: ``iter_page_images`` closes
    each page before yielding it.

    *on_page* (5-6, additive), when given, is called after each rendered
    page is read -- ``on_page(page_image, page_row, rows)``: the
    :class:`~deid_lab.pdf.render.PageImage`, the page's row (the very dict
    in ``ScanResult.pages``) and that page's rows -- so the runner can draw
    a page image from these pixels rather than render the page again. Not
    called for a page that did not render. Without it nothing changes.
    """
    policy = memory_policy if memory_policy is not None else MemoryPolicy()
    rendered = iter_page_images(handle, dpi=dpi, pages=pages)      # checks *pages* now
    listed = set(check_page_numbers(pages, handle.page_count))
    gliner_on = bool(getattr(detector, "use_gliner", False)
                     and getattr(detector, "model", None) is not None)
    rows: List[Dict[str, object]] = []
    errors: List[ScanError] = []
    page_rows: List[Dict[str, object]] = []
    for item in rendered:
        if isinstance(item, PageError):
            errors.append(ScanError(item.page_number, item.kind.value, item.detail))
            row = _blank_page_row(item.page_number, ERROR)
            row["dpi_requested"] = dpi
            page_rows.append(row)
            continue
        row = _blank_page_row(item.page_number, ERROR)
        row.update(dpi_requested=item.dpi_requested, dpi_used=item.dpi_used,
                   **policy.plan(*item.pixels.shape[:2]).ledger_fields())
        try:
            orientation = orient_page(item, engines, limit=policy.engine_limit)
        except OCRFailed as exc:
            policy.after_page(engines)
            errors.append(ScanError(item.page_number, OCR_FAILED,
                                    f"OCR failed during orientation ({_root(exc)})"))
            page_rows.append(row)
            if on_page is not None:
                on_page(item, row, ())
            continue
        row.update(_orientation_fields(orientation))
        failure: Optional[ReadingFailed] = None
        try:
            reading = read_page(item, engines, orientation, policy=policy)
        except ReadingFailed as exc:
            failure, reading = exc, exc.partial
            errors.append(ScanError(item.page_number, OCR_FAILED,
                                    f"OCR failed at rotation {exc.rotation} ({_root(exc)})"))

        texts = list(dict.fromkeys(r.text for box in reading.boxes for r in box.readings))
        started = time.perf_counter()
        results = (detector.find_pii_many(texts, batch_size=batch_size,
                                          gliner_for=needs_gliner if lean else None)
                   if texts else [])
        pii_seconds = time.perf_counter() - started
        by_text = dict(zip(texts, results))
        page_findings = 0
        first_row = len(rows)
        for number, box in enumerate(reading.boxes, start=1):
            box_rows, found = _box_rows(item.page_number, number, box, item.dpi_used,
                                        by_text, gliner_on, detect_all_text)
            rows.extend(box_rows)
            page_findings += found
        failed = gliner_failures(results)
        if failed:
            errors.append(ScanError(
                item.page_number, GLINER_FAILED,
                f"GLiNER failed on {sum(failed.values())} of {len(texts)} text(s) "
                f"({', '.join(sorted(failed))}); the regex patterns alone were applied"))
        state = ERROR if failure is not None else reading.state
        row.update(
            image_state=state,
            clean=state in (TEXT, NO_TEXT) and page_findings == 0 and not failed,
            rotations_scanned=";".join(str(r) for r in reading.rotations_scanned),
            readings=reading.readings, boxes=len(reading.boxes),
            empty_readings=reading.empty_readings, low_confidence_boxes=reading.low_confidence,
            merged=reading.merged, ink_fraction=round(reading.ink_fraction, 6),
            findings=page_findings,
            gliner_skipped=sum(gliner_on and f.chunks == 0 and not f.gliner_error
                               for f in results),
            gliner_failed=sum(failed.values()),
            torch_threads=next((f.torch_threads for f in results
                                if f.torch_threads is not None), ""),
            ocr_seconds=round(reading.ocr_seconds, 3), pii_seconds=round(pii_seconds, 3))
        page_rows.append(row)
        logger.info("Image scan: page %d %s, %d box(es), %d finding(s)", item.page_number,
                    state, len(reading.boxes), page_findings)
        if on_page is not None:
            on_page(item, row, tuple(rows[first_row:]))
    page_rows.extend(_blank_page_row(number, NOT_SCANNED)
                     for number in range(1, handle.page_count + 1) if number not in listed)

    counts: Counter = Counter({f"pages_{state}": 0 for state in STATES})
    counts.update({key: 0 for key in _TALLIES + ("pages_clean", "boxes_flagged")})
    for row in page_rows:
        counts[f"pages_{row['image_state']}"] += 1
        counts["pages_clean"] += row["clean"] is True
        for key in _TALLIES:
            counts[key] += row[key] or 0
    counts["boxes_flagged"] = len({(r["page_number"], r["box_number"]) for r in rows
                                   if r["label"] is not None})
    return ScanResult(rows=tuple(rows), errors=tuple(errors), read_counts=dict(counts),
                      pages=tuple(page_rows))
