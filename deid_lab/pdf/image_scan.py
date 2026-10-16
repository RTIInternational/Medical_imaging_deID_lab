"""Scan 1, the page image: what OCR reads on each page, and where.

PDF pipeline, Phase 4b. A scanned page has no text but its pixels, so the
image scan reads them with PaddleOCR, upright, at the rotations orientation
asks for, and maps every box to PDF points.

Reading a page (:func:`read_page`, 4b-2)
----------------------------------------
For each rotation in ``orientation.scan_rotations``:

1. **Detect** on the upright copy (:func:`~deid_lab.pdf.orient.upright_pixels`)
   through the memory policy (:meth:`~deid_lab.pdf.memory.MemoryPolicy.detect`):
   one fixed canvas per pass, whole or tiles plus an overview.
2. **Recognise** each region, cropped from the upright copy, with
   :meth:`~deid_lab.redaction.ocr_pii.OCREngine.recognize_crops` -- in calls of
   at most six crops, the recogniser's memory cleared after every call. The
   page is already upright, so the angle classifier is not used. All on the
   one shared engine, ``engines.for_limit(policy.engine_limit)``.
3. **Map** each box through ``page.geometry.upright(rotation)`` to PDF user
   space (points), and from there to pixels of the page **as rendered**.

⚠️ Measured against PaddleOCR's full path (detect, angle classifier,
recognise, on the uncanvassed page) on 75 corpus pages, 4b-2: the same text
on 85.6% of its 4,582 boxes (overlap >= half, text >= 80% alike), not the
99% asked for; the same share of the text layer's words on the 28 pages that
have one (0.820 both); 102 of the full path's 539 distinct findings not
matched exactly and 104 found that it missed; peak commit 5.7 GB against
13.6. The boxes are **axis-aligned**, so a skewed line's crop takes in its
neighbours: on corpus 02 (skewed about 2.6 degrees) 50 of 82 boxes agree.
Cutting each line along its own quadrilateral instead brings that to 75 of
82 (86.6% overall). Awaiting the operator's decision before 4b-3.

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
import re
import time
from dataclasses import dataclass
from typing import Iterable, List, Optional, Sequence, Tuple

import cv2
import numpy as np

from ..redaction.ocr_pii import OCRFailed
from .geometry import PageGeometry
from .memory import MemoryPolicy
from .ocr_engines import OcrEngineCache
from .orient import PageOrientation, upright_pixels
from .render import PageImage

__all__ = [
    "INK_DELTA", "INK_MIN_FRACTION", "LOW_CONFIDENCE", "MERGE_OVERLAP", "MERGE_SIMILARITY",
    "OcrBox", "OcrReading", "PageReading", "ReadingFailed", "ink_fraction", "merge_readings",
    "read_page",
]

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


def _crop(image: np.ndarray, region: Box) -> np.ndarray:
    x0, y0, x1, y1 = region
    return image[max(0, int(y0)):max(0, int(y1) + 1), max(0, int(x0)):max(0, int(x1) + 1)]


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
                regions = policy.detect(engines, upright, plan)
                crops = [_crop(upright, region) for region in regions]
                got = engine.recognize_crops(crops) if crops else []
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
            for (x0, y0, x1, y1), (text, confidence) in zip(regions, got):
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
