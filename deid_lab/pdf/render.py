"""Rendering a document's pages, one at a time, at a known resolution.

PDF pipeline, Phase 2b. :func:`iter_page_images` yields one
:class:`PageImage` (or :class:`PageError`) per page, in order.

Resolution (Phase 0, M1, and the plan review)
---------------------------------------------
* **200 DPI by default.** Real dense pages lost small print at PaddleOCR's
  default 960 px detection limit; at 200 DPI with the limit raised they did
  not. 150 DPI remains a faster option for the caller.
* **The detection limit is per page:** ``det_limit_side_len`` = the rendered
  longest side + 32, so PaddleOCR never shrinks the page before detecting
  text. A fixed limit (4096 was proposed) would shrink larger pages silently.
* **A pixel cap, 36,000,000 by default.** A page that would exceed it at the
  requested DPI is rendered at the largest whole DPI that fits, and the drop
  is recorded (:attr:`PageImage.stepped_down`). Below ``min_dpi`` (72) the
  page is not rendered at all: it becomes a PAGE_TOO_LARGE :class:`PageError`,
  because text that small is no longer worth OCR's time and a "clean" result
  would be a lie.

The bitmap pdfium draws is ``ceil(width * dpi/72)`` by ``ceil(height *
dpi/72)`` pixels for the page *as displayed* (``/Rotate`` applied), and the
cap is checked with exactly that arithmetic.

Pixels
------
``PageImage.pixels`` is ``height x width x 3``, ``uint8``, in **BGR** order:
pdfium's native layout and what PaddleOCR (through OpenCV) expects, which is
also how ``OCREngine`` treats any three-channel image. It is an owned,
read-only copy -- ``PdfBitmap.to_numpy()`` is a *view* of pdfium's buffer,
which is freed when the bitmap is closed.

Memory
------
One page at a time: load, render, copy, close the bitmap, close the page,
then yield. Nothing of pdfium's is open while the caller holds a page, so
abandoning the iterator leaves nothing behind.

A page error never ends the document
------------------------------------
A page that will not load, render or fit is yielded as a :class:`PageError`
and the next page is tried. So is a page whose :class:`PageGeometry` -- the
mapping between its pixels and PDF user space -- disagrees with pdfium's own
converter by more than a pixel (BAD_GEOMETRY): positions recorded from it
would be wrong, so it is not scanned as though they were right. pdfium is not thread-safe: iterate on the thread
that opened the handle.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Iterable, Iterator, List, Optional, Tuple, Union

import numpy as np

from .document import PdfDocumentHandle, PdfErrorKind
from .geometry import SELF_CHECK_TOLERANCE_PX, PageGeometry, pdfium_disagreement

__all__ = ["PageError", "PageImage", "iter_page_images"]

#: Added to the rendered longest side to give PaddleOCR's det_limit_side_len,
#: as the enhanced OCR path already does: the limit is then never the reason
#: an image is resized.
DET_LIMIT_MARGIN = 32


@dataclass(frozen=True)
class PageImage:
    """One rendered page.

    ``page_number`` counts from 1. ``pixels`` is HxWx3 ``uint8`` BGR, owned
    and read-only. ``det_limit_side_len`` is what to pass to ``OCREngine``
    for this page. ``geometry`` converts between its pixels and PDF user
    space, and has been checked against pdfium's own converter.
    """

    page_number: int
    pixels: np.ndarray
    dpi_requested: int
    dpi_used: int
    det_limit_side_len: int
    geometry: PageGeometry

    @property
    def stepped_down(self) -> bool:
        """True when the pixel cap forced a lower DPI than was asked for."""
        return self.dpi_used < self.dpi_requested


@dataclass(frozen=True)
class PageError:
    """A page that could not be rendered. The document carries on."""

    page_number: int
    kind: PdfErrorKind
    detail: str


def _pixel_count(width_pt: float, height_pt: float, dpi: int) -> int:
    # The same expression pypdfium2's render() uses to size its bitmap.
    scale = dpi / 72
    return math.ceil(width_pt * scale) * math.ceil(height_pt * scale)


def _fitting_dpi(width_pt: float, height_pt: float, dpi: int, max_pixels: int,
                 min_dpi: int) -> Optional[int]:
    """The largest whole DPI from *dpi* down to *min_dpi* within the cap, or None."""
    for candidate in range(dpi, min_dpi - 1, -1):
        if _pixel_count(width_pt, height_pt, candidate) <= max_pixels:
            return candidate
    return None


def _render_one(pdf, number: int, dpi: int, max_pixels: int,
                min_dpi: int) -> Union[PageImage, PageError]:
    try:
        page = pdf.get_page(number - 1)
    except Exception as exc:  # noqa: BLE001 -- recorded; the next page is tried
        return PageError(number, PdfErrorKind.PAGE_LOAD_FAILED,
                         f"pdfium could not load the page ({type(exc).__name__})")
    try:
        width_pt, height_pt = page.get_size()
        used = _fitting_dpi(width_pt, height_pt, dpi, max_pixels, min_dpi)
        if used is None:
            return PageError(
                number, PdfErrorKind.PAGE_TOO_LARGE,
                f"{width_pt:.0f} x {height_pt:.0f} pt is more than {max_pixels:,} pixels "
                f"even at {min_dpi} DPI")
        try:
            bitmap = page.render(scale=used / 72)
        except Exception as exc:  # noqa: BLE001 -- recorded; the next page is tried
            return PageError(number, PdfErrorKind.RENDER_FAILED,
                             f"pdfium could not render the page ({type(exc).__name__})")
        try:
            pixels = np.array(bitmap.to_numpy(), dtype=np.uint8, copy=True)
            geometry, wrong = _checked_geometry(page, bitmap)
        finally:
            bitmap.close()
        if pixels.ndim != 3 or pixels.shape[2] != 3:
            return PageError(number, PdfErrorKind.RENDER_FAILED,
                             f"unexpected bitmap layout {pixels.shape}")
        if wrong:
            return PageError(number, PdfErrorKind.BAD_GEOMETRY, wrong)
        pixels.setflags(write=False)
        return PageImage(
            page_number=number,
            pixels=pixels,
            dpi_requested=dpi,
            dpi_used=used,
            det_limit_side_len=max(pixels.shape[:2]) + DET_LIMIT_MARGIN,
            geometry=geometry,
        )
    finally:
        page.close()


def _checked_geometry(page, bitmap) -> Tuple[Optional[PageGeometry], Optional[str]]:
    """``(geometry, None)``, or ``(None, why)`` when it can't be trusted."""
    try:
        geometry = PageGeometry(tuple(page.get_bbox()), page.get_rotation(),
                                bitmap.width, bitmap.height)
    except ValueError as exc:
        return None, f"unusable page box: {exc}"
    off = pdfium_disagreement(geometry, bitmap.get_posconv(page))
    if off > SELF_CHECK_TOLERANCE_PX:
        return None, (f"coordinates disagree with pdfium's by {off:.1f} px "
                      f"(tolerance {SELF_CHECK_TOLERANCE_PX:g} px)")
    return geometry, None


def iter_page_images(handle: PdfDocumentHandle, *, dpi: int = 200,
                     max_pixels: int = 36_000_000, min_dpi: int = 72,
                     pages: Optional[Iterable[int]] = None
                     ) -> Iterator[Union[PageImage, PageError]]:
    """Render each page of *handle* in turn; see the module docstring.

    *pages* chooses pages by number, counting from 1, in the order given;
    ``None`` is every page. Arguments are checked now, not on the first
    ``next()``, so a mistake is reported before anything renders.
    """
    handle.pdfium                    # raises ValueError if the handle is closed
    if not (isinstance(min_dpi, int) and min_dpi >= 1):
        raise ValueError(f"min_dpi must be a whole number of at least 1, not {min_dpi!r}")
    if not (isinstance(dpi, int) and dpi >= min_dpi):
        raise ValueError(f"dpi must be a whole number of at least min_dpi={min_dpi}, not {dpi!r}")
    if not (isinstance(max_pixels, int) and max_pixels > 0):
        raise ValueError(f"max_pixels must be a positive whole number, not {max_pixels!r}")
    numbers: List[int] = (list(range(1, handle.page_count + 1)) if pages is None
                          else [int(n) for n in pages])
    bad = [n for n in numbers if not 1 <= n <= handle.page_count]
    if bad:
        raise ValueError(f"page numbers {bad} are outside 1..{handle.page_count}")

    def generate() -> Iterator[Union[PageImage, PageError]]:
        for number in numbers:
            # handle.pdfium each time: closing the handle mid-way stops here
            # with an error, rather than turning every later page into one.
            yield _render_one(handle.pdfium, number, dpi, max_pixels, min_dpi)

    return generate()
