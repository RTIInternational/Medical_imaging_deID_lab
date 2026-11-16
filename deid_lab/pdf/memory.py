"""How much memory text detection may take on one page, and staying within it.

PDF pipeline, Phase 4b (4b-M). Measured as Windows commit charge -- what an
allocation reserves, and what runs out; the working set (RSS) shows far
less, which is why Phase 3 under-measured it.

By the Phase 4b planner:

* **Detection reserves about 0.62 GB per megapixel** of the image handed to
  it: 1024 x 1024 +671 MB, 1600 x 1600 +1.6 GB, 2240 x 2240 +3.1 GB,
  3200 x 3200 +6.2 GB. A 6000 x 6000 page (corpus 04 page 2 at 200 DPI)
  would want about 22 GB; in Phase 3 it left the process at 4.4 GB and later
  pages failed with oneDNN "could not create a primitive".
* Deleting the engine returns it all. Paddle's ``clear_intermediate_tensor()``
  returns about 20%, ``try_shrink_memory()`` nothing measurable.
* **Shrinking a page costs recall** (CMS-1500 at 107 DPI: 0.89 of the words);
  overlapping full-resolution tiles keep it (0.98-0.99 of the words).

And by this commit -- the reason for the canvas below:

* **The reservation is kept per input shape, not just per engine.** On one engine,
  2208 x 2208 tiles then a 2449 x 2449 overview then whole pages of 2200 x
  1700, 2800 x 1700 and 3000 x 2000 reached 14.5 GB of commit -- each new
  shape added its full reservation, smaller shapes included, and
  ``release_workspace`` handed back under 1 GB each time. The same passes
  with every image padded to one 2432 x 2432 canvas stayed flat (+2.8 GB).

So, the policy (operator-approved 2026-10-13, canvas added in 4b-M):

* **One engine for every page**, orientation included, built with
  :attr:`MemoryPolicy.engine_limit` (4128): ``cache.for_limit(policy.engine_limit)``.
* **Every detection pass is one shape**: the image is placed at the top-left
  of a square canvas of :attr:`~MemoryPolicy.tile_side` (2432) pixels and the
  rest filled with the image's median colour (:func:`on_canvas`). Boxes keep
  the image's coordinates. 2432 is the largest multiple of 32 whose square is
  within :attr:`~MemoryPolicy.max_detection_pixels` (6,000,000, about 3.7 GB).
* A page that fits the canvas is detected **whole** -- letter and A4 at
  200 DPI, either way up. (Padding is not neutral, but not worse either:
  over six corpus pages, padded and unpadded detection read 2,072 and 2,070
  words, agreeing on 92-99% of them per page -- the same OCR jitter a
  one-pixel shift of the boxes gives.)
* A bigger page is detected in **tiles** of the canvas side overlapping by
  :attr:`~MemoryPolicy.tile_overlap` (128) -- the last tile in each direction
  moved back to end at the far edge -- **plus one overview pass**: the whole
  page scaled down to fit the canvas. The boxes are merged (:func:`_merge`,
  rules below) into one list in pixels of the page.
* :meth:`MemoryPolicy.detect_quads` (4b-2b) is the same passes with each
  region's quadrilateral kept, for the image scan to cut slanted lines
  along their slant; the merge rules decide on the quads' bounding boxes.
* After each page, :meth:`MemoryPolicy.after_page` releases every engine's
  temporary memory (:meth:`OCREngine.release_workspace`).
* Recognition runs in calls of at most six crops, and the recogniser's
  temporary memory is cleared after each (``OCREngine.recognize_crops``):
  54 crops in one call reserved +4.46 GB, in calls of 6 +0.74 GB (planner);
  every call is a new input width, so a whole page's calls still added up --
  258 crops of the 1040 at 370 DPI took commit from 3.9 to 8.0 GB -- until
  cleared after each call, when it stayed at 1.8 GB (same readings, about a
  fifth slower). Calls of six do not read exactly as one call does: 50 of
  54 crops gave the same text, since PaddleOCR pads each batch to its
  widest crop.

What happened to each page goes in ``pages.csv``: :meth:`DetectionPlan.ledger_fields`.

Merging tiled boxes
-------------------
A box within :data:`EDGE_PX` of a tile edge that is not a page edge is
**cut**; the others are **whole**.

1. Two whole boxes from different tiles that overlap by at least half of the
   smaller one are one box seen twice: the larger is kept.
2. A cut box at least 80% inside a whole box is dropped -- the neighbouring
   tile saw it whole.
3. The remaining cut boxes are joined when they overlap side to side (within
   :data:`EDGE_PX`) and share at least half the height of the shorter one:
   pieces of one line cut by a tile edge.
4. The overview fills in what the tiles did not see. An overview box at
   least half covered by tile boxes is dropped: the tiles read that text at
   full resolution. Any other overview box is kept, and the tile boxes at
   least 80% inside it are dropped as fragments of it. (Measured on corpus
   04 page 2, whose huge type is what the overview is for: the tiles found
   every word, joined across tile edges, as word boxes, and read 4 of its 5
   words exactly; the overview found two line boxes, which read
   "9OOOx9OOO pixeIs at 3OO DPI". Dropping the tile boxes inside every
   overview box -- the planned rule -- read 3 of 5.)

Not thread-safe, like :class:`~deid_lab.pdf.ocr_engines.OcrEngineCache`.
"""
from __future__ import annotations

import ctypes
import numbers
import sys
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

from .ocr_engines import OcrEngineCache
from .geometry import DET_LIMIT_MARGIN     # not from .render: it loads pdfium (7-1a)

__all__ = ["DetectionPlan", "MemoryPolicy", "available_memory", "on_canvas",
           "run_estimate_bytes", "text_scan_bytes"]

#: ``DetectionPlan.mode``
WHOLE = "whole"
TILED = "tiled"

#: Commit charge detection reserves per pixel of the image it is handed:
#: 0.62 GB per megapixel.
DETECTION_BYTES_PER_PIXEL = 620
#: The rest of the preflight estimate (:meth:`MemoryPolicy.estimate_peak_bytes`):
#: imports (torch, paddle, the package) ...
IMPORT_BYTES = 850_000_000
#: ... one built OCR engine ...
ENGINE_BYTES = 250_000_000
#: ... orientation's thumbnail pass, a 1024 x 1024 canvas of its own ...
THUMBNAIL_BYTES = 1024 * 1024 * DETECTION_BYTES_PER_PIXEL
#: ... recognition in calls of six crops ...
RECOGNITION_BYTES = 700_000_000
#: ... and GLiNER, loaded and reading the image scan's batches of 16 (measured
#: for 4b-M: +3.29 GB over torch and the package; loading alone peaks at
#: +4.26 GB, briefly).
GLINER_BYTES = 3_300_000_000

#: GLiNER's working memory while the text-layer, metadata and annotation
#: scans run (5-11), on top of the model loaded: ``(batch + 1)`` times this,
#: for their GLiNER batch (``text_batch_size``; :func:`text_scan_bytes`).
#: Their texts are long -- whole text-layer lines, metadata values -- so a
#: batch of them takes far more than the image scan's short OCR lines do.
#: Measured on the public corpus, image scan off, second runs: the highest
#: commit charge sampled every 10 ms, less the commit once the models had
#: loaded (2.89 GB), was +1.32 GB at a batch of 4 and +4.49 GB at 16
#: (process peaks 5.20 and 7.52 GB; at 4 the peak is GLiNER loading).
#: Linear between those two is 0.264 GB a text plus 0.263 GB; with a 15%
#: margin, 0.30 GB each. At 16 it is what the full run showed: its 13.4 GB
#: peak was the image scan's own 8.9 GB (4b) plus 4.5 GB.
GLINER_TEXT_BYTES_PER_TEXT = 300_000_000

#: A box this close to an inner tile edge, in pixels, was cut by it.
EDGE_PX = 3
#: Whole boxes from two tiles overlapping by this much of the smaller are one.
DUPLICATE_OVERLAP = 0.5
#: A box this much inside another is covered by it.
INSIDE = 0.8
#: Cut boxes sharing this much of the shorter one's height are one line.
SHARED_HEIGHT = 0.5
#: An overview box this much covered by tile boxes was read by the tiles.
OVERVIEW_COVERED = 0.5

Box = Tuple[float, float, float, float]
#: Four ``(x, y)`` corners: top-left, top-right, bottom-right, bottom-left.
Quad = Tuple[Tuple[float, float], ...]
#: ``(x0, y0, x1, y1)`` in whole pixels of the page, end-exclusive.
Window = Tuple[int, int, int, int]


def on_canvas(image: np.ndarray, side: int) -> np.ndarray:
    """*image* at the top-left of a *side* x *side* canvas, the rest filled
    with its median colour: every detection pass the same shape (see the
    module docstring). Returned as is when it already is that shape.
    """
    height, width = image.shape[:2]
    if height > side or width > side:
        raise ValueError(f"a {height} x {width} image does not fit a {side} px canvas")
    if (height, width) == (side, side):
        return image
    sample = image[::8, ::8].reshape(-1, *image.shape[2:])
    fill = np.median(sample, axis=0).astype(image.dtype)
    canvas = np.empty((side, side) + image.shape[2:], dtype=image.dtype)
    canvas[...] = fill
    canvas[:height, :width] = image
    return canvas


@dataclass(frozen=True)
class DetectionPlan:
    """How one page of ``height`` x ``width`` pixels is detected.

    ``mode`` is ``whole`` or ``tiled``; every pass is a ``canvas`` x
    ``canvas`` image. ``det_limit_side_len`` is the engine's limit.
    ``windows`` are the tiles, ``(x0, y0, x1, y1)`` end-exclusive (the whole
    page, once, in ``whole`` mode). ``overview_scale`` is the overview's
    scale (None when there is none). ``det_side_used`` is the longest side
    of the page or tile placed on the canvas; ``det_reduced`` is True when
    some part of the page was detected only below full resolution -- never,
    with an engine at least the canvas + 32. ``tiles`` is 0 for a whole page.
    ``estimated_bytes`` is the detection reservation, the canvas's.
    """

    height: int
    width: int
    mode: str
    det_limit_side_len: int
    canvas: int
    windows: Tuple[Window, ...]
    overview_scale: Optional[float]
    det_side_used: int
    det_reduced: bool
    tiles: int
    estimated_bytes: int

    @property
    def overview_size(self) -> Optional[Tuple[int, int]]:
        """``(width, height)`` of the overview image, as ``cv2.resize`` takes it."""
        if self.overview_scale is None:
            return None
        return (min(self.canvas, max(1, round(self.width * self.overview_scale))),
                min(self.canvas, max(1, round(self.height * self.overview_scale))))

    def ledger_fields(self) -> Dict[str, object]:
        """The page's ``pages.csv`` columns."""
        return {"det_mode": self.mode, "det_side_used": self.det_side_used,
                "det_reduced": self.det_reduced, "tiles": self.tiles,
                "det_est_mb": round(self.estimated_bytes / 1_000_000)}


def _positive(name: str, value) -> int:
    if isinstance(value, bool) or not isinstance(value, numbers.Integral) or value <= 0:
        raise ValueError(f"{name} must be a positive whole number, not {value!r}")
    return int(value)


def _starts(length: int, tile: int, overlap: int) -> List[int]:
    """Tile starts along one side: every ``tile - overlap``, the last moved
    back to end at the far edge."""
    if length <= tile:
        return [0]
    starts = list(range(0, length - tile, tile - overlap))
    starts.append(length - tile)
    return starts


@dataclass(frozen=True)
class MemoryPolicy:
    """The memory budget for text detection; see the module docstring.

    ``tile_side`` is the canvas every detection pass uses; its square must
    be within ``max_detection_pixels``.
    """

    max_detection_pixels: int = 6_000_000
    engine_limit: int = 4128
    tile_side: int = 2432
    tile_overlap: int = 128

    def __post_init__(self) -> None:
        for name in ("max_detection_pixels", "engine_limit", "tile_side"):
            _positive(name, getattr(self, name))
        if (isinstance(self.tile_overlap, bool)
                or not isinstance(self.tile_overlap, numbers.Integral)
                or not 0 <= self.tile_overlap < self.tile_side // 2):
            raise ValueError(f"tile_overlap must be a whole number from 0 to under half "
                             f"of tile_side, not {self.tile_overlap!r}")
        if self.tile_side * self.tile_side > self.max_detection_pixels:
            raise ValueError(f"a {self.tile_side} px canvas is over the budget of "
                             f"{self.max_detection_pixels:,} pixels")
        if self.engine_limit <= DET_LIMIT_MARGIN:
            raise ValueError(f"engine_limit must be over {DET_LIMIT_MARGIN}")

    # ── planning ──
    def plan(self, height: int, width: int) -> DetectionPlan:
        """How a page of *height* x *width* pixels will be detected. Pure."""
        height, width = _positive("height", height), _positive("width", width)
        side = self.tile_side
        common = dict(height=height, width=width, det_limit_side_len=self.engine_limit,
                      canvas=side, det_reduced=side + DET_LIMIT_MARGIN > self.engine_limit,
                      estimated_bytes=side * side * DETECTION_BYTES_PER_PIXEL)
        if height <= side and width <= side:
            return DetectionPlan(mode=WHOLE, windows=((0, 0, width, height),),
                                 overview_scale=None, det_side_used=max(height, width),
                                 tiles=0, **common)
        windows = tuple((x, y, min(x + side, width), min(y + side, height))
                        for y in _starts(height, side, self.tile_overlap)
                        for x in _starts(width, side, self.tile_overlap))
        return DetectionPlan(
            mode=TILED, windows=windows, overview_scale=min(side / height, side / width),
            det_side_used=max(max(x1 - x0, y1 - y0) for x0, y0, x1, y1 in windows),
            tiles=len(windows), **common)

    # ── detecting ──
    def detect(self, cache: OcrEngineCache, pixels: np.ndarray,
               plan: DetectionPlan) -> Tuple[Box, ...]:
        """Text regions on *pixels*, ``(x0, y0, x1, y1)`` in its pixels, as
        *plan* says. Detection failures are the engine's (``OCRFailed`` from
        a strict engine reaches the caller)."""
        if tuple(pixels.shape[:2]) != (plan.height, plan.width):
            raise ValueError(f"the plan is for {plan.height} x {plan.width} pixels, "
                             f"not {pixels.shape[0]} x {pixels.shape[1]}")
        engine = cache.for_limit(plan.det_limit_side_len)
        if plan.mode == WHOLE:
            return tuple(engine.detect_text_regions(on_canvas(pixels, plan.canvas)))
        per_window = [engine.detect_text_regions(on_canvas(pixels[y0:y1, x0:x1], plan.canvas))
                      for x0, y0, x1, y1 in plan.windows]
        small = cv2.resize(pixels, plan.overview_size, interpolation=cv2.INTER_AREA)
        overview = engine.detect_text_regions(on_canvas(small, plan.canvas))
        return _merge(plan, per_window, overview)

    def detect_quads(self, cache: OcrEngineCache, pixels: np.ndarray,
                     plan: DetectionPlan) -> Tuple[Quad, ...]:
        """:meth:`detect` with each region's quadrilateral kept (4b-2b):
        ``OCREngine.detect_text_quads`` on the same passes, the same merge
        rules decided on the quads' bounding boxes. Corners are in pixels of
        *pixels*; a line joined across a tile edge is the rectangle of its
        pieces. Same order as :meth:`detect`, whose boxes are these quads'
        bounding boxes."""
        if tuple(pixels.shape[:2]) != (plan.height, plan.width):
            raise ValueError(f"the plan is for {plan.height} x {plan.width} pixels, "
                             f"not {pixels.shape[0]} x {pixels.shape[1]}")
        engine = cache.for_limit(plan.det_limit_side_len)

        def found(image: np.ndarray):
            return [(_quad_box(q), q) for q in engine.detect_text_quads(image)]

        if plan.mode == WHOLE:
            return tuple(engine.detect_text_quads(on_canvas(pixels, plan.canvas)))
        per_window = [found(on_canvas(pixels[y0:y1, x0:x1], plan.canvas))
                      for x0, y0, x1, y1 in plan.windows]
        small = cv2.resize(pixels, plan.overview_size, interpolation=cv2.INTER_AREA)
        overview = found(on_canvas(small, plan.canvas))
        return tuple(quad for _box, quad in _merge_items(plan, per_window, overview))

    def after_page(self, cache: OcrEngineCache) -> None:
        """Release the temporary memory of every engine *cache* holds."""
        for engine in cache.engines:
            engine.release_workspace()

    # ── the preflight ──
    def estimate_peak_bytes(self, *, gliner: bool = True) -> int:
        """Commit charge an image scan under this policy may reach: imports,
        one engine, the thumbnail canvas, the detection canvas, recognition,
        and GLiNER when *gliner*. For Phase 5's preflight warning."""
        return (IMPORT_BYTES + ENGINE_BYTES + THUMBNAIL_BYTES
                + self.tile_side * self.tile_side * DETECTION_BYTES_PER_PIXEL
                + RECOGNITION_BYTES + (GLINER_BYTES if gliner else 0))


# ── merging ──
def _area(box: Box) -> float:
    return max(0.0, box[2] - box[0]) * max(0.0, box[3] - box[1])


def _overlap_area(a: Box, b: Box) -> float:
    return (max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
            * max(0.0, min(a[3], b[3]) - max(a[1], b[1])))


def _inside(a: Box, b: Box) -> bool:
    """At least INSIDE of *a* lies within *b*."""
    area = _area(a)
    return area > 0 and _overlap_area(a, b) >= INSIDE * area


def _covered(box: Box, others: Sequence[Box]) -> float:
    """The share of *box* that the union of *others* covers."""
    x0, y0 = int(np.floor(box[0])), int(np.floor(box[1]))
    x1, y1 = int(np.ceil(box[2])), int(np.ceil(box[3]))
    if x1 <= x0 or y1 <= y0:
        return 0.0
    mask = np.zeros((y1 - y0, x1 - x0), dtype=bool)
    for ox0, oy0, ox1, oy1 in others:
        a, b = max(int(round(ox0)) - x0, 0), max(int(round(oy0)) - y0, 0)
        c, d = min(int(round(ox1)) - x0, x1 - x0), min(int(round(oy1)) - y0, y1 - y0)
        if c > a and d > b:
            mask[b:d, a:c] = True
    return float(mask.mean())


def _one_line(a: Box, b: Box) -> bool:
    side_by_side = min(a[2], b[2]) - max(a[0], b[0]) >= -EDGE_PX
    shared = min(a[3], b[3]) - max(a[1], b[1])
    return side_by_side and shared >= SHARED_HEIGHT * min(a[3] - a[1], b[3] - b[1])


def _cut(box: Box, window: Window, width: int, height: int) -> bool:
    x0, y0, x1, y1 = window
    return ((x0 > 0 and box[0] - x0 <= EDGE_PX) or (y0 > 0 and box[1] - y0 <= EDGE_PX)
            or (x1 < width and x1 - box[2] <= EDGE_PX)
            or (y1 < height and y1 - box[3] <= EDGE_PX))


def _merge(plan: DetectionPlan, per_window: Sequence[Sequence[Box]],
           overview: Sequence[Box]) -> Tuple[Box, ...]:
    """One list of boxes from the tiles and the overview; see the module docstring."""
    items = _merge_items(plan, [[(box, None) for box in regions] for regions in per_window],
                         [(box, None) for box in overview])
    return tuple(box for box, _quad in items)


def _quad_box(quad: Quad) -> Box:
    xs, ys = [p[0] for p in quad], [p[1] for p in quad]
    return (min(xs), min(ys), max(xs), max(ys))


def _rectangle(box: Box) -> Quad:
    x0, y0, x1, y1 = box
    return ((x0, y0), (x1, y0), (x1, y1), (x0, y1))


def _merge_items(plan: DetectionPlan, per_window, overview) -> List[Tuple[Box, Optional[Quad]]]:
    """:func:`_merge` on ``(box, quad)`` pairs (4b-2b): the rules decide on
    the boxes, in pixels of the page; each kept box keeps its quad (None
    when there is none). Pieces joined across a tile edge become one box,
    and their quad the rectangle of it. *per_window* is in each tile's
    pixels, *overview* in the overview's; both are moved to the page here."""
    def moved(quad: Optional[Quad], dx: float, dy: float, sx: float = 1.0,
              sy: float = 1.0) -> Optional[Quad]:
        if quad is None:
            return None
        return tuple((float(x) / sx + dx, float(y) / sy + dy) for x, y in quad)

    whole: List[Tuple[Box, int, Optional[Quad]]] = []
    cut: List[Tuple[Box, Optional[Quad]]] = []
    for index, (window, regions) in enumerate(zip(plan.windows, per_window)):
        for (x0, y0, x1, y1), quad in regions:
            box = (float(x0) + window[0], float(y0) + window[1],
                   float(x1) + window[0], float(y1) + window[1])
            quad = moved(quad, window[0], window[1])
            if _cut(box, window, plan.width, plan.height):
                cut.append((box, quad))
            else:
                whole.append((box, index, quad))

    # 1. one box seen whole by two tiles: keep the larger
    kept: List[Tuple[Box, int, Optional[Quad]]] = []
    for box, index, quad in sorted(whole, key=lambda item: (-_area(item[0]), item[0][1],
                                                            item[0][0])):
        if not any(other != index and _overlap_area(box, k) >= DUPLICATE_OVERLAP * _area(box)
                   for k, other, _q in kept):
            kept.append((box, index, quad))
    items: List[Tuple[Box, Optional[Quad]]] = [(box, quad) for box, _index, quad in kept]

    # 2. a piece of a box another tile saw whole
    pieces = [(c, q) for c, q in cut if not any(_inside(c, w) for w, _q in items)]

    # 3. pieces of one line, joined
    joined = True
    while joined:
        joined = False
        for i in range(len(pieces)):
            for j in range(i + 1, len(pieces)):
                if _one_line(pieces[i][0], pieces[j][0]):
                    (a, qa), (b, _qb) = pieces[i], pieces[j]
                    union = (min(a[0], b[0]), min(a[1], b[1]), max(a[2], b[2]), max(a[3], b[3]))
                    pieces[i] = (union, None if qa is None else _rectangle(union))
                    del pieces[j]
                    joined = True
                    break
            if joined:
                break
    items.extend(pieces)

    # 4. the overview fills in what the tiles did not see
    sx = plan.overview_size[0] / plan.width
    sy = plan.overview_size[1] / plan.height
    wide = [((float(x0) / sx, float(y0) / sy, float(x1) / sx, float(y1) / sy),
             moved(quad, 0.0, 0.0, sx, sy))
            for (x0, y0, x1, y1), quad in overview]
    boxes = [box for box, _q in items]
    wide = [(o, q) for o, q in wide if _covered(o, boxes) < OVERVIEW_COVERED]
    items = [(b, q) for b, q in items if not any(_inside(b, o) for o, _q in wide)]
    items.extend(wide)
    return sorted(items, key=lambda item: (item[0][1], item[0][0], item[0][3], item[0][2]))


def text_scan_bytes(batch_size: int) -> int:
    """The preflight's term for the text scans' GLiNER at *batch_size* texts
    a call: ``(batch_size + 1) x`` :data:`GLINER_TEXT_BYTES_PER_TEXT`."""
    return (_positive("batch_size", batch_size) + 1) * GLINER_TEXT_BYTES_PER_TEXT


def run_estimate_bytes(*, image_scan: bool, gliner: bool, text_scans: bool,
                       text_batch_size: int) -> int:
    """Commit charge a PDF review run may reach -- the preflight's estimate
    (check 14) and the audit's. With the image scan, its peak
    (:meth:`MemoryPolicy.estimate_peak_bytes`, GLiNER included when on);
    without, the imports and GLiNER loaded. Plus the text scans' GLiNER
    (:func:`text_scan_bytes`) when GLiNER is on and any text scan --
    text layer, metadata, annotations -- is."""
    if image_scan:
        total = MemoryPolicy().estimate_peak_bytes(gliner=gliner)
    else:
        total = IMPORT_BYTES + (GLINER_BYTES if gliner else 0)
    if gliner and text_scans:
        total += text_scan_bytes(text_batch_size)
    return total


def available_memory() -> Optional[int]:
    """Bytes of physical memory available now, or None where it cannot be read.

    Windows: ``GlobalMemoryStatusEx``'s ``ullAvailPhys``; Linux:
    ``MemAvailable`` from ``/proc/meminfo``. No psutil: it is not a dependency.
    """
    try:
        if sys.platform == "win32":
            class _Status(ctypes.Structure):
                _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong),
                            ("ullTotalPhys", ctypes.c_ulonglong),
                            ("ullAvailPhys", ctypes.c_ulonglong),
                            ("ullTotalPageFile", ctypes.c_ulonglong),
                            ("ullAvailPageFile", ctypes.c_ulonglong),
                            ("ullTotalVirtual", ctypes.c_ulonglong),
                            ("ullAvailVirtual", ctypes.c_ulonglong),
                            ("ullAvailExtendedVirtual", ctypes.c_ulonglong)]

            status = _Status()
            status.dwLength = ctypes.sizeof(_Status)
            if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
                return None
            return int(status.ullAvailPhys)
        with open("/proc/meminfo", encoding="ascii") as fh:
            for line in fh:
                if line.startswith("MemAvailable:"):
                    return int(line.split()[1]) * 1024
    except (OSError, ValueError, AttributeError):
        return None
    return None


def peak_commit_bytes() -> Optional[int]:
    """This process's peak memory so far, or None where it cannot be read.

    Windows: the peak **commit charge** (``PeakPagefileUsage`` of
    ``GetProcessMemoryInfo``) -- what the estimate is measured against
    (4b-M: RSS under-counts detection memory). Linux: the peak resident set
    (``VmHWM``), the nearest it offers. The run's audit records it at the
    end, beside the preflight's estimate (5-10).
    """
    try:
        if sys.platform == "win32":
            from ctypes import wintypes

            class _Counters(ctypes.Structure):
                _fields_ = [("cb", wintypes.DWORD), ("PageFaultCount", wintypes.DWORD),
                            ("PeakWorkingSetSize", ctypes.c_size_t),
                            ("WorkingSetSize", ctypes.c_size_t),
                            ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                            ("QuotaPagedPoolUsage", ctypes.c_size_t),
                            ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                            ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                            ("PagefileUsage", ctypes.c_size_t),
                            ("PeakPagefileUsage", ctypes.c_size_t)]

            counters = _Counters()
            counters.cb = ctypes.sizeof(_Counters)
            process = ctypes.windll.kernel32.GetCurrentProcess()
            psapi = ctypes.WinDLL("psapi")
            psapi.GetProcessMemoryInfo.argtypes = [wintypes.HANDLE, ctypes.c_void_p,
                                                   wintypes.DWORD]
            if not psapi.GetProcessMemoryInfo(process, ctypes.byref(counters), counters.cb):
                return None
            return int(counters.PeakPagefileUsage)
        with open("/proc/self/status", encoding="ascii") as fh:
            for line in fh:
                if line.startswith("VmHWM:"):
                    return int(line.split()[1]) * 1024
    except (OSError, ValueError, AttributeError):
        return None
    return None
