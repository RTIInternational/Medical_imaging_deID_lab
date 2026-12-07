"""Resolving a fill colour into an image's own pixel space.

A redaction box has to be filled with a *number*, and the number that renders
as "black" or "white" depends on four things: the photometric interpretation,
the dtype, how many bits are actually stored, and how many samples per pixel
there are. Getting any of them wrong produces a box that is the wrong colour
while the run still reports success.

Two failures this replaces
--------------------------
**An 8-bit luminance model on 16-bit data.** ``tag_based_boxes._fill_rect``
computed ``0.299r + 0.587g + 0.114b`` from an 8-bit RGB triple and wrote the
result straight into the array. On a 16-bit image, white (255, 255, 255)
became 255 out of 65535 -- 0.4% of full scale, which renders as black. A
box meant to be conspicuous was invisible.

**Photometric interpretation ignored.** MONOCHROME1 inverts the scale: 0 is
white and maximum is black. Filling a MONOCHROME1 image with "max for white"
draws a black box. And on YBR, white is not all-channels-max but
``(max, mid, mid)`` -- setting all three channels high produces a saturated
green-yellow, not white.

The table this produces
-----------------------
=================  ====================  ====================
Photometric        White                 Black
=================  ====================  ====================
MONOCHROME2        maximum               minimum
MONOCHROME1        **minimum**           **maximum**
RGB                (max, max, max)       (min, min, min)
YBR_FULL / _422    (max, mid, mid)       (min, mid, mid)
=================  ====================  ====================

It is not special-cased into the code: the YBR row falls out of a real
BT.601 conversion, whose chroma coefficients sum to zero, so any neutral
colour lands on ``mid``. That means arbitrary colours convert correctly too,
which is what ``tag_based_boxes`` needs for its JSON-supplied RGB values.

⚠️ The YBR row is for an array that is *in* YBR. pydicom 3's ``pixel_array``
returns RGB for ``YBR_FULL`` / ``YBR_FULL_422`` (and ``YBR_ICT`` / ``_RCT``),
so :func:`image_fill_context` reports the **decoded** photometric. Reading the
header instead painted every "white" box on the test set's ultrasound as
salmon ``(255, 128, 128)`` (fixed 2026-12-07).

BitsStored
----------
A 16-bit container often stores 12 bits, so full scale is 4095 rather than
65535. Passing *bits_stored* keeps the written value inside the range the
file declares; omitting it falls back to the dtype's own width.

PALETTE COLOR is not handled meaningfully -- its pixel values are indices
into a lookup table, so no arithmetic on them predicts a colour. Such an
image is treated as MONOCHROME2, which still obscures the region (any
constant fill does) but whose rendered colour depends on the palette.
"""
from __future__ import annotations

from typing import Optional, Sequence, Tuple, Union

import numpy as np

from deid_lab.processors.pixels import decoded_photometric
from deid_lab.types import FillColor

__all__ = ["resolve_fill", "resolve_rgb", "image_fill_context", "resolve_for"]

FillValue = Union[int, float, Tuple[Union[int, float], ...]]

# ITU-R BT.601 full-range luma weights, also used for RGB -> grayscale.
_LUMA = (0.299, 0.587, 0.114)


def _value_range(dtype: np.dtype, bits_stored: Optional[int]):
    """Return ``(minimum, maximum, midpoint)`` in the image's pixel space."""
    if np.issubdtype(dtype, np.floating):
        return 0.0, 1.0, 0.5

    info = np.iinfo(dtype)
    if bits_stored and 0 < bits_stored <= info.bits:
        if info.min < 0:  # signed
            maximum = (1 << (bits_stored - 1)) - 1
            minimum = -(1 << (bits_stored - 1))
        else:
            maximum = (1 << bits_stored) - 1
            minimum = 0
    else:
        minimum, maximum = info.min, info.max

    return minimum, maximum, (minimum + maximum + 1) // 2


def _clamp(value, minimum, maximum, is_float: bool):
    value = min(max(value, minimum), maximum)
    return float(value) if is_float else int(round(value))


def image_fill_context(dcm, array: np.ndarray) -> dict:
    """Extract the fill-relevant properties of a dataset and its pixels.

    Returns a kwargs dict for :func:`resolve_fill` / :func:`resolve_rgb`.
    Falls back to the array alone when *dcm* is ``None`` or silent, so a
    caller without a dataset still gets sane MONOCHROME2 behaviour.

    *array* is taken to be what ``pixel_array`` returned, so the photometric
    is the **decoded** one (:func:`~deid_lab.processors.pixels.decoded_photometric`):
    a ``YBR_FULL_422`` file decodes to RGB, and a fill resolved in YBR space
    painted "white" as salmon ``(255, 128, 128)`` on that RGB array.
    """
    samples = array.shape[2] if array.ndim >= 3 and array.shape[-1] in (3, 4) else 1
    photometric = "RGB" if samples >= 3 else "MONOCHROME2"
    bits_stored = None

    if dcm is not None:
        photometric = decoded_photometric(dcm) or photometric
        samples = int(getattr(dcm, "SamplesPerPixel", samples) or samples)
        raw_bits = getattr(dcm, "BitsStored", None)
        if raw_bits is not None:
            try:
                bits_stored = int(raw_bits)
            except (TypeError, ValueError):
                bits_stored = None

    return {
        "photometric": photometric,
        "dtype": array.dtype,
        "samples": samples,
        "bits_stored": bits_stored,
    }


def resolve_rgb(
    color: Sequence[int],
    *,
    photometric: str = "MONOCHROME2",
    dtype: np.dtype = np.uint8,
    samples: int = 1,
    bits_stored: Optional[int] = None,
) -> FillValue:
    """Map an 8-bit RGB triple into the pixel space *this* image uses.

    Args:
        color: ``(r, g, b)`` in the range 0-255, as JSON rules supply it.
            A bare scalar is taken as a grey level.
        photometric: The dataset's PhotometricInterpretation.
        dtype: The pixel array's dtype.
        samples: Samples per pixel -- 1 for grayscale, 3 for colour.
        bits_stored: BitsStored, when it is narrower than the dtype.

    Returns:
        A scalar for single-sample images, a 3-tuple for colour ones.
    """
    dtype = np.dtype(dtype)
    is_float = bool(np.issubdtype(dtype, np.floating))
    minimum, maximum, mid = _value_range(dtype, bits_stored)
    span = maximum - minimum

    # A bare scalar means a grey level; the old _fill_rect accepted one.
    if not isinstance(color, (list, tuple, np.ndarray)):
        color = (color, color, color)
    channels = (tuple(color) + (0, 0, 0))[:3]
    red, green, blue = (minimum + span * (float(c) / 255.0) for c in channels)
    # The luma weights sum to 1.0 only in decimal, not in binary, so a
    # neutral colour would otherwise land a hair below full scale -- white
    # on a float image came out 0.9999999999999999. Grey is exact by
    # definition, so take it directly.
    neutral = red if channels[0] == channels[1] == channels[2] else None

    name = (photometric or "MONOCHROME2").upper().replace(" ", "_")

    if samples >= 3:
        if name.startswith("YBR"):
            if neutral is not None:
                triple = (neutral, mid, mid)
            else:
                luma = _LUMA[0] * red + _LUMA[1] * green + _LUMA[2] * blue
                # Chroma weights sum to zero, so a neutral colour lands on mid.
                blue_diff = -0.168736 * red - 0.331264 * green + 0.5 * blue + mid
                red_diff = 0.5 * red - 0.418688 * green - 0.081312 * blue + mid
                triple = (luma, blue_diff, red_diff)
        else:
            triple = (red, green, blue)
        return tuple(_clamp(v, minimum, maximum, is_float) for v in triple)

    if neutral is not None:
        luma = neutral
    else:
        luma = _LUMA[0] * red + _LUMA[1] * green + _LUMA[2] * blue
    if name == "MONOCHROME1":
        # 0 is white on MONOCHROME1, so the scale runs the other way.
        luma = minimum + maximum - luma
    return _clamp(luma, minimum, maximum, is_float)


def resolve_fill(fill_color: FillColor, **context) -> FillValue:
    """Resolve :class:`FillColor` BLACK or WHITE for a specific image.

    Accepts the same keyword arguments as :func:`resolve_rgb`, so
    ``resolve_fill(FillColor.WHITE, **image_fill_context(dcm, array))``
    is the usual call.
    """
    white = FillColor(fill_color) is FillColor.WHITE
    return resolve_rgb((255, 255, 255) if white else (0, 0, 0), **context)


def resolve_for(
    color: Union[FillColor, Sequence[int], int],
    array: np.ndarray,
    context: Optional[dict] = None,
) -> FillValue:
    """Resolve *color* into the pixel space of *array*. The one entry point.

    Phase 5g's consolidation. Two callers had written these same two steps
    themselves -- ``tag_based_boxes._resolve`` and
    ``PixelRedactor.draw_boxes_on_pii`` -- and both steps are easy to get
    subtly wrong:

    1. **Default the context from the array** when the caller has no dataset.
       That assumes MONOCHROME2, which is right for a bare array and wrong
       for a MONOCHROME1 one; a caller *with* a dataset must pass its context.
    2. **Override ``dtype`` from the array.** The context may have been built
       from a different array -- the whole cine rather than the frame being
       drawn on -- and the dtype that matters is the one being written to.

    Accepts either a :class:`FillColor` or an 8-bit RGB triple (or a bare
    scalar grey level), because the two callers need different ones and the
    difference is not worth two functions.

    Args:
        color: ``FillColor.WHITE`` / ``BLACK``, an ``(r, g, b)`` triple in
            0-255, or a scalar grey level.
        array: the array the value will be written into.
        context: :func:`image_fill_context` output, when the caller has a
            dataset. Omitted means "infer from the array alone".
    """
    resolved = image_fill_context(None, array) if context is None else dict(context)
    resolved["dtype"] = array.dtype
    if isinstance(color, FillColor):
        return resolve_fill(color, **resolved)
    return resolve_rgb(color, **resolved)
