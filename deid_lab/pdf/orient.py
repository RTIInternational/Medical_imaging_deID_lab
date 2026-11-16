"""Which way up is each page? Decided cheaply, and flagged when unsure.

PDF pipeline, Phase 3. A scanned page can be stored sideways or upside down,
and OCR reads a turned page badly (Phase 0, M2b: 86-95% of words on a real
rotated scan). So each page's orientation is found first, and the image scan
(Phase 4b) reads the page turned upright.

``rotation`` throughout is the **clockwise** turn of the content *as
displayed* (``/Rotate`` already applied by the renderer): 90 means the text
runs top to bottom. :func:`upright_pixels` undoes it.

The method (Phase 0 M2, re-measured in Phase 3 planning on 100 pages: 95 of
96 text pages right, the one miss flagged)
----------------------------------------------------------------------------
1. **Thumbnail.** The page is scaled to a longest side of
   :data:`THUMB_SIDE` (``cv2.INTER_AREA``) and PaddleOCR detects text
   regions on it -- detection only -- placed on a :data:`THUMB_SIDE` square
   canvas (4b-M: one input shape for every page, see ``pdf/memory.py``).
2. **How many regions.** None: ``no_text`` (blank pages, photos), scanned at
   0 degrees only and not flagged. One or two: ``too_little_text`` -- too
   little to judge, so flagged and all four rotations go to the scan.
3. **Shape.** Text lines are wider than tall, so a sideways page's regions
   are tall. ``vertical_fraction`` is the area of tall regions (taller than
   :data:`ELONGATION` x wide) over the area of tall plus wide ones. Below
   :data:`SHAPE_BAND` the page is upright or upside down (candidates 0 and
   180); above it, sideways (90 and 270); inside it -- or with no elongated
   region at all -- the shape says nothing (``weak_shape``) and all four are
   tried. Measured: upright pages <= 0.16, sideways >= 0.96, none in the band.
4. **Read a few boxes.** The :data:`BOXES_RECOGNISED` largest regions are
   cropped from the thumbnail, turned by each candidate, and read in one
   batch by recognition only -- which does **not** turn tall crops, unlike
   PaddleOCR's full path (that turn made a sideways page score like an
   upright one in Phase 0). A candidate scores the sum of confidence x
   alphanumeric characters over its readings.
   **Early exit:** with two candidates, if the first one's readings have a
   character-weighted confidence of at least :data:`EARLY_EXIT_CONFIDENCE`
   over at least :data:`EARLY_EXIT_MIN_CHARS` characters, it is taken
   without scoring the second (``early_exit``; ``margin`` None; not
   flagged; the scan reads that one rotation). Never with a weak shape.
   Planning measured 81 exits on 96 text pages, none wrong.
5. **Decide.** The best score wins; ties go to the lower angle. ``margin``
   is ``(best - second) / best``. A margin below :data:`FLAG_MARGIN` is
   flagged ``low_margin`` and the scan reads the best two; a weak shape is
   flagged ``weak_shape`` and the scan reads all four; nothing readable at
   any candidate is ``no_score``, flagged, all four.

Measured: the lowest margin of a right call was 0.477; the one wrong call
(corpus 08 page 4, a dense form read 180 degrees out) had 0.30 and was
flagged. Reading three boxes let a wrong call through unflagged; four to six
were safe, and eight is the approved setting.

:func:`orient_page` takes a rendered :class:`~deid_lab.pdf.render.PageImage`
and never renders: whoever drives it chooses the pages and passes them to
``iter_page_images``, which checks the list. OCR failures are not caught: the
cache's engines are strict, so :class:`~deid_lab.redaction.ocr_pii.OCRFailed`
reaches the caller rather than reading as a blank page.
"""
from __future__ import annotations

import re
import time
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

from .geometry import DET_LIMIT_MARGIN
from .memory import on_canvas
from .ocr_engines import OcrEngineCache
from .render import PageImage

__all__ = ["PageOrientation", "orient_page", "upright_pixels"]

#: The thumbnail's longest side, in pixels.
THUMB_SIDE = 1024
#: Fewer text regions than this is too little text to judge.
MIN_REGIONS = 3
#: How many of the largest regions are read under each candidate rotation.
BOXES_RECOGNISED = 8
#: A margin below this is flagged, and the scan reads the best two rotations.
FLAG_MARGIN = 0.6
#: Vertical fractions inside this band (inclusive) say nothing about the page.
SHAPE_BAND = (0.35, 0.65)
#: A region counts as tall (or wide) when one side is this many times the other.
ELONGATION = 1.3
#: Stop after the first candidate when its readings' character-weighted
#: confidence is at least this, over at least EARLY_EXIT_MIN_CHARS characters
#: -- in two-candidate mode only.
EARLY_EXIT_CONFIDENCE = 0.9
EARLY_EXIT_MIN_CHARS = 20
#: An engine's limit is never below the thumbnail's side + 32, so the
#: thumbnail is never shrunk before detection.
MIN_ENGINE_LIMIT = THUMB_SIDE + DET_LIMIT_MARGIN

ROTATIONS = (0, 90, 180, 270)

#: ``state``
TEXT = "text"
TOO_LITTLE_TEXT = "too_little_text"
NO_TEXT = "no_text"
#: ``reason`` for a flagged page (``""`` when not flagged).
LOW_MARGIN = "low_margin"
WEAK_SHAPE = "weak_shape"
NO_SCORE = "no_score"

_NOT_ALNUM = re.compile(r"[^A-Za-z0-9]")

Box = Tuple[float, float, float, float]


@dataclass(frozen=True)
class PageOrientation:
    """What :func:`orient_page` decided for one page, and how sure it was.

    ``rotation`` is the clockwise turn of the content as displayed (None when
    there is no text, too little, or nothing scored). ``scan_rotations`` is
    what the image scan must read: one rotation when confident, the best two
    after a low margin, all four when the shape or the text says nothing, and
    0 alone for a page with no text. ``margin`` is None when no decision was
    scored. ``as_row()`` is the page's columns for ``pages.csv``.
    """

    page_number: int
    rotation: Optional[int]
    state: str
    margin: Optional[float]
    flagged: bool
    reason: str
    vertical_fraction: Optional[float]
    text_regions: int
    boxes_recognised: int
    candidates_scored: Tuple[int, ...]
    orientation_scores: Dict[int, float]
    early_exit: bool
    first_candidate_confidence: Optional[float]
    scan_rotations: Tuple[int, ...]
    orientation_seconds: float

    def as_row(self) -> Dict[str, object]:
        """Plain values for a CSV row: lists joined with ``;``, None as ``""``."""
        def num(value: Optional[float], places: int) -> object:
            return "" if value is None else round(value, places)

        return {
            "page_number": self.page_number,
            "rotation": "" if self.rotation is None else self.rotation,
            "state": self.state,
            "margin": num(self.margin, 3),
            "flagged": self.flagged,
            "reason": self.reason,
            "vertical_fraction": num(self.vertical_fraction, 3),
            "text_regions": self.text_regions,
            "boxes_recognised": self.boxes_recognised,
            "candidates_scored": ";".join(str(c) for c in self.candidates_scored),
            "orientation_scores": ";".join(f"{c}:{s:.1f}"
                                           for c, s in self.orientation_scores.items()),
            "early_exit": self.early_exit,
            "first_candidate_confidence": num(self.first_candidate_confidence, 3),
            "scan_rotations": ";".join(str(r) for r in self.scan_rotations),
            "orientation_seconds": round(self.orientation_seconds, 3),
        }


def upright_pixels(pixels: np.ndarray, rotation: int) -> np.ndarray:
    """*pixels* turned back by *rotation* degrees: a contiguous, read-only copy.

    *rotation* is the clockwise turn of the content, so the copy is turned
    counter-clockwise by it -- ``np.rot90(pixels, k=rotation // 90)``.
    """
    if rotation not in ROTATIONS:
        raise ValueError(f"rotation must be 0, 90, 180 or 270, not {rotation!r}")
    turned = np.array(np.rot90(pixels, k=rotation // 90), copy=True, order="C")
    turned.setflags(write=False)
    return turned


def _thumbnail(pixels: np.ndarray) -> np.ndarray:
    height, width = pixels.shape[:2]
    scale = THUMB_SIDE / max(height, width)
    size = (max(1, int(width * scale)), max(1, int(height * scale)))
    return cv2.resize(pixels, size, interpolation=cv2.INTER_AREA)


def _vertical_fraction(regions: Sequence[Box]) -> Optional[float]:
    tall = wide = 0.0
    for x0, y0, x1, y1 in regions:
        w, h = x1 - x0, y1 - y0
        if h > ELONGATION * w:
            tall += w * h
        elif w > ELONGATION * h:
            wide += w * h
    return tall / (tall + wide) if tall + wide > 0 else None


def _candidates(vertical_fraction: Optional[float]) -> Tuple[int, ...]:
    low, high = SHAPE_BAND
    if vertical_fraction is None or low <= vertical_fraction <= high:
        return ROTATIONS
    return (0, 180) if vertical_fraction < low else (90, 270)


def _largest(regions: Sequence[Box], k: int) -> List[Box]:
    # Ties by position, so the choice does not depend on detection order.
    return sorted(regions, key=lambda b: (-(b[2] - b[0]) * (b[3] - b[1]), b[1], b[0]))[:k]


def _crop(image: np.ndarray, box: Box) -> np.ndarray:
    x0, y0, x1, y1 = box
    return image[max(0, int(y0)):max(0, int(y1) + 1), max(0, int(x0)):max(0, int(x1) + 1)]


def _score(readings) -> Tuple[float, int]:
    """(sum of confidence x alphanumeric characters, alphanumeric characters)."""
    score, chars = 0.0, 0
    for text, confidence in readings:
        n = len(_NOT_ALNUM.sub("", text or ""))
        chars += n
        if confidence is not None:
            score += confidence * n
    return score, chars


def orient_page(page: PageImage, engines: OcrEngineCache, *,
                limit: Optional[int] = None) -> PageOrientation:
    """Decide which way up *page* is; see the module docstring.

    The engine comes from ``engines.for_limit(max(limit, 1056))``; *limit*
    is the memory policy's one engine limit (4b-M:
    ``MemoryPolicy.engine_limit``, 4128), so orientation shares the engine
    the image scan uses rather than building one sized to the full page.
    Without *limit* it is ``page.det_limit_side_len``, as in Phase 3. Only a
    1024 px thumbnail is detected either way, and an engine whose limit
    covers the image gives identical boxes. Building the engine is not
    counted in ``orientation_seconds``.
    """
    wanted = page.det_limit_side_len if limit is None else limit
    engine = engines.for_limit(max(wanted, MIN_ENGINE_LIMIT))
    started = time.perf_counter()
    thumb = _thumbnail(page.pixels)
    # One detection shape for every page's thumbnail: PaddleOCR keeps a
    # reservation per input shape (4b-M, pdf/memory.py), ~0.65 GB at 1024 px.
    regions = engine.detect_text_regions(on_canvas(thumb, THUMB_SIDE))
    fraction = _vertical_fraction(regions)

    def result(**decided) -> PageOrientation:
        fields = dict(page_number=page.page_number, rotation=None, margin=None,
                      flagged=False, reason="", vertical_fraction=fraction,
                      text_regions=len(regions), boxes_recognised=0,
                      candidates_scored=(), orientation_scores={}, early_exit=False,
                      first_candidate_confidence=None)
        fields.update(decided)
        return PageOrientation(**fields,
                               orientation_seconds=time.perf_counter() - started)

    if not regions:
        return result(state=NO_TEXT, scan_rotations=(0,))
    if len(regions) < MIN_REGIONS:
        return result(state=TOO_LITTLE_TEXT, flagged=True, reason=TOO_LITTLE_TEXT,
                      scan_rotations=ROTATIONS)

    candidates = _candidates(fraction)
    crops = [_crop(thumb, box) for box in _largest(regions, BOXES_RECOGNISED)]
    scores: Dict[int, float] = {}
    first_confidence = None
    for index, candidate in enumerate(candidates):
        readings = engine.recognize_crops([upright_pixels(c, candidate) for c in crops])
        scores[candidate], chars = _score(readings)
        if index == 0 and chars:
            first_confidence = scores[candidate] / chars
            if (len(candidates) == 2 and chars >= EARLY_EXIT_MIN_CHARS
                    and first_confidence >= EARLY_EXIT_CONFIDENCE):
                return result(state=TEXT, rotation=candidate, early_exit=True,
                              boxes_recognised=len(crops), candidates_scored=(candidate,),
                              orientation_scores=dict(scores),
                              first_candidate_confidence=first_confidence,
                              scan_rotations=(candidate,))

    ranked = sorted(scores.items(), key=lambda item: (-item[1], item[0]))
    (best, best_score), (second, second_score) = ranked[0], ranked[1]
    common = dict(state=TEXT, boxes_recognised=len(crops), candidates_scored=candidates,
                  orientation_scores=scores, first_candidate_confidence=first_confidence)
    if best_score <= 0:
        return result(flagged=True, reason=NO_SCORE, scan_rotations=ROTATIONS, **common)
    margin = (best_score - second_score) / best_score
    if len(candidates) == len(ROTATIONS):
        return result(rotation=best, margin=margin, flagged=True, reason=WEAK_SHAPE,
                      scan_rotations=ROTATIONS, **common)
    if margin < FLAG_MARGIN:
        return result(rotation=best, margin=margin, flagged=True, reason=LOW_MARGIN,
                      scan_rotations=(best, second), **common)
    return result(rotation=best, margin=margin, scan_rotations=(best,), **common)
