"""Converting between a rendered page's pixels and PDF user space.

PDF pipeline, Phase 2b. Three frames meet on a page:

* **PDF user space** -- points, y up, unrotated, absolute. pdfium's text and
  character boxes, annotation rectangles and form widgets are all here, and
  so is text lying *outside* the visible area (corpus 09 page 1 has text from
  x=30 to x=601 under a crop box from 132 to 516). This is the **canonical
  frame**: every position the pipeline records is converted into it, so a
  later redaction step has one frame to work in.
* **The render** -- pixels of the page as displayed: cropped to the visible
  box, turned by ``/Rotate``, y down, origin at the top-left corner of the
  top-left pixel.
* **A turned copy** -- Phase 3 OCRs pages turned by a further 0/90/180/270
  degrees; :attr:`PageGeometry.extra_rotation` covers it. pdfium's
  ``render(rotation=...)`` is the same turn. :meth:`PageGeometry.upright`
  gives the geometry of the copy that undoes a page's orientation, and
  :meth:`PageGeometry.box_to_points` takes a box found on it to user space.

:class:`PageGeometry` converts in closed form. With the visible box
``(x0, y0, x1, y1)``, ``w = x1 - x0``, ``h = y1 - y0``, ``R = (rotate +
extra_rotation) % 360``, ``u = x - x0`` and ``v = y1 - y`` (distance from the
box's left and top edges, unrotated), a point is displayed at

=====  ==============
R      displayed
=====  ==============
0      ``(u, v)``
90     ``(h - v, u)``
180    ``(w - u, h - v)``
270    ``(v, w - u)``
=====  ==============

in points, then scaled by ``(sx, sy)`` = bitmap size / displayed size. **The
two axes scale separately**, as pdfium draws: it stretches the visible box
over a bitmap whose sides are rounded up to whole pixels.

Facts this rests on (probed, pypdfium2 5.7.0 / pdfium 148.0.7776.0):
``page.get_bbox()`` is the visible box and follows page-tree inheritance,
while ``get_cropbox()`` / ``get_mediabox()`` do not (with their default
``fallback_ok=True`` they return US letter instead, silently);
``get_rotation()`` is normalised (-90 -> 270, 450 -> 90, 45 -> 0) and is what
the renderer applies; pdfium ignores ``/UserUnit``.

Every rendered page is checked against pdfium's own converter
(``FPDF_PageToDevice`` / ``FPDF_DeviceToPage``, which work in whole device
pixels) by :func:`pdfium_disagreement`; :mod:`deid_lab.pdf.render` turns more
than :data:`SELF_CHECK_TOLERANCE_PX` into a BAD_GEOMETRY page error.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple

__all__ = ["PageGeometry", "SELF_CHECK_TOLERANCE_PX", "pdfium_disagreement"]

#: A rendered page whose mapping is further than this from pdfium's own, in
#: pixels, is a BAD_GEOMETRY page error. pdfium rounds to whole pixels, so
#: agreement is within half a pixel when the closed form is right.
SELF_CHECK_TOLERANCE_PX = 1.0

#: Added to the rendered longest side to give PaddleOCR's det_limit_side_len,
#: as the enhanced OCR path already does: the limit is then never the reason
#: an image is resized. Used by :mod:`~deid_lab.pdf.render` and
#: :mod:`~deid_lab.pdf.memory`. ⚠️ Here, not in ``render``, because this module
#: imports nothing: ``memory`` read it from ``render``, which loads pdfium and
#: pypdf, and ``pdf.config`` -- imported by every ``deid-lab`` command for the
#: ``pdf-review`` options' defaults -- imports ``memory`` (7-1a).
DET_LIMIT_MARGIN = 32

_RIGHT_ANGLES = (0, 90, 180, 270)


@dataclass(frozen=True)
class PageGeometry:
    """How one render (or a turned copy of it) sits on its page.

    ``visible_box`` is pdfium's ``get_bbox()`` in user space; ``rotate`` the
    page's normalised ``/Rotate``; ``width_px`` x ``height_px`` the bitmap;
    ``extra_rotation`` a further clockwise turn of the bitmap.
    """

    visible_box: Tuple[float, float, float, float]
    rotate: int
    width_px: int
    height_px: int
    extra_rotation: int = 0

    def __post_init__(self) -> None:
        box = tuple(float(v) for v in self.visible_box)
        if len(box) != 4 or not (box[2] > box[0] and box[3] > box[1]):
            raise ValueError(f"the visible box {self.visible_box!r} has no area")
        for name in ("rotate", "extra_rotation"):
            if getattr(self, name) not in _RIGHT_ANGLES:
                raise ValueError(f"{name} must be 0, 90, 180 or 270, not {getattr(self, name)!r}")
        if not (self.width_px > 0 and self.height_px > 0):
            raise ValueError(f"the bitmap must have pixels, not {self.width_px}x{self.height_px}")
        object.__setattr__(self, "visible_box", box)

    # ── the frame ──
    def _frame(self):
        x0, y0, x1, y1 = self.visible_box
        w, h = x1 - x0, y1 - y0
        turn = (self.rotate + self.extra_rotation) % 360
        shown_w, shown_h = (w, h) if turn in (0, 180) else (h, w)
        return x0, y1, w, h, turn, self.width_px / shown_w, self.height_px / shown_h

    def to_pixels(self, x_pt: float, y_pt: float) -> Tuple[float, float]:
        """User-space point -> bitmap position (float pixels, not clipped)."""
        x0, y1, w, h, turn, sx, sy = self._frame()
        u, v = x_pt - x0, y1 - y_pt
        if turn == 0:
            a, b = u, v
        elif turn == 90:
            a, b = h - v, u
        elif turn == 180:
            a, b = w - u, h - v
        else:
            a, b = v, w - u
        return a * sx, b * sy

    def to_points(self, x_px: float, y_px: float) -> Tuple[float, float]:
        """Bitmap position -> user-space point. The inverse of :meth:`to_pixels`."""
        x0, y1, w, h, turn, sx, sy = self._frame()
        a, b = x_px / sx, y_px / sy
        if turn == 0:
            u, v = a, b
        elif turn == 90:
            u, v = b, h - a
        elif turn == 180:
            u, v = w - a, h - b
        else:
            u, v = w - b, a
        return x0 + u, y1 - v

    # ── turned copies and boxes (Phase 3) ──
    def upright(self, rotation: int) -> "PageGeometry":
        """The geometry of this bitmap turned back by *rotation* degrees.

        *rotation* is the clockwise turn of the content as displayed -- what
        :func:`deid_lab.pdf.orient.orient_page` finds -- and the upright copy
        is ``deid_lab.pdf.orient.upright_pixels(pixels, rotation)``: turned
        counter-clockwise by it, which is a further clockwise turn of
        ``(360 - rotation) % 360``. Width and height swap for 90 and 270.
        """
        if rotation not in _RIGHT_ANGLES:
            raise ValueError(f"rotation must be 0, 90, 180 or 270, not {rotation!r}")
        width, height = ((self.height_px, self.width_px) if rotation in (90, 270)
                         else (self.width_px, self.height_px))
        return PageGeometry(self.visible_box, self.rotate, width, height,
                            (self.extra_rotation - rotation) % 360)

    def box_to_points(self, x: float, y: float, width: float,
                      height: float) -> Tuple[float, float, float, float]:
        """A box in this bitmap's pixels -> ``(x_min, y_min, x_max, y_max)`` in
        user space. All four corners are converted, so the box comes out
        right whichever way the bitmap is turned."""
        corners = [self.to_points(px, py)
                   for px in (x, x + width) for py in (y, y + height)]
        xs = [c[0] for c in corners]
        ys = [c[1] for c in corners]
        return min(xs), min(ys), max(xs), max(ys)


def pdfium_disagreement(geometry: PageGeometry, posconv) -> float:
    """The largest distance, in pixels, between *geometry* and pdfium's converter.

    *posconv* is ``bitmap.get_posconv(page)`` for the render *geometry*
    describes. Checked at the visible box's corners and centre (user space to
    pixels) and at the bitmap's corners and centre (pixels to user space).
    """
    x0, y0, x1, y1 = geometry.visible_box
    worst = 0.0
    for x, y in ((x0, y0), (x0, y1), (x1, y0), (x1, y1), ((x0 + x1) / 2, (y0 + y1) / 2)):
        ours = geometry.to_pixels(x, y)
        theirs = posconv.to_bitmap(x, y)
        worst = max(worst, abs(ours[0] - theirs[0]), abs(ours[1] - theirs[1]))
    w_px, h_px = geometry.width_px, geometry.height_px
    for px, py in ((0, 0), (w_px, 0), (0, h_px), (w_px, h_px), (w_px // 2, h_px // 2)):
        ours = geometry.to_points(px, py)
        theirs = posconv.to_page(px, py)
        # A distance in points, as pixels: map both through our own transform.
        a, b = geometry.to_pixels(*ours), geometry.to_pixels(*theirs)
        worst = max(worst, abs(a[0] - b[0]), abs(a[1] - b[1]))
    return worst
