"""A review image of each page worth a person's look.

PDF pipeline, Phase 5-9. :func:`write_page_image` draws the image scan's
findings on the page as rendered and writes it as a PNG -- **only** for a
page orientation flagged (it was unsure which way up the page is), with at
least one finding, or ``ink_no_text`` (ink and no text read -- a photo, a
signature, a stamp; decided 2026-10-28). Any other page gets no file.

These images show detected PHI, so where they go and what they are called
matter as much as what they show:

* **The folder is the run's**: ``<review_dir>/<run_id>_page_images/``, the
  review folder checked with
  :func:`~deid_lab.utils.output_guard.refuse_if_in_git_repo` first, the run ID
  one minted by :func:`~deid_lab.utils.run_stamp.new_run_id` and nothing else.
* **The name is the document's number in the run and the page's**:
  ``<doc_index>_p<page_number>.png`` -- never the file name, the identity or
  any detected text. Both numbers must be whole and positive.
* **Each box is labelled with its PII label only** (``NAME``, ``DATE``):
  never the text read. Two pages whose rows differ only in the text read are
  the same image, byte for byte.
* Overwrite-safe and deterministic: written to a temporary file and moved
  into place; the same input gives the same bytes.

What is drawn
-------------
The page, below a header band. Boxes come from the image-scan rows'
``px_x0..px_y1`` -- pixels of the page **as rendered** -- one box per
``box_number``: a reading merged from several rotations
(``readings_merged > 1``) is one box, and a box with several findings is one
box labelled with each distinct label.

A page orientation was unsure of is read at two or four rotations, and a
confidently wrong call is still read at both (decided 2026-10-26). So a box
found **only at another rotation than the first** (the first rotation the
scan read, ``scan_rotations[0]``, absent from the box's ``rotations_read``)
is drawn **dashed, in blue**; one found at the first rotation, solid red.
With ``detect_all_text`` (decided 2026-10-28), a box read with **no**
finding is drawn solid in **amber**, unlabelled; without it, nothing of such
a row is drawn. The legend says how many of each.

The solid red boxes and the header line are drawn by the DICOM triage's
:func:`~deid_lab.triage.render.annotate_frame`, given the review's own
header -- titled ``review`` -- through its ``header`` argument (decided
2026-10-28; DICOM, which never passes it, draws exactly as before). The
header sits in a band above the page, so it never covers the page; the
legend lines below it are drawn here.

A page larger than :data:`MAX_SIDE` on its longest side is downscaled to it
(boxes with it), and the scale is returned.

Logs carry counts only. The runner (:mod:`deid_lab.pdf.runner`) calls this
from the image scan's per-page hook, with the page's pixels, its rows, the
page row's ``flagged`` and the first of its ``scan_rotations``.
"""
from __future__ import annotations

import logging
import math
import numbers
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, List, Mapping, Optional, Sequence, Tuple

import cv2
import numpy as np

from deid_lab.triage.render import (COLOR_HEADER_BG, COLOR_PII, COLOR_TEXT, BoxAnnotation,
                                    annotate_frame)
from deid_lab.utils.output_guard import refuse_if_in_git_repo
from deid_lab.utils.run_stamp import RUN_ID_RE, stamped

__all__ = ["MAX_SIDE", "PAGE_IMAGES_DIR", "PageImageFile", "write_page_image"]

logger = logging.getLogger(__name__)

#: The longest side of a page as drawn, in pixels; a larger page is downscaled.
MAX_SIDE = 4000
#: The run's folder of page images: ``<run_id>_page_images``.
PAGE_IMAGES_DIR = "page_images"

#: BGR. A box found only at another rotation than the first: dashed, blue.
_OTHER_ROTATION_COLOR = (230, 120, 20)
_ROTATIONS = (0, 90, 180, 270)
_FONT = cv2.FONT_HERSHEY_SIMPLEX


@dataclass(frozen=True)
class PageImageFile:
    """A page image written: where, how many boxes with a finding
    (``other_rotation_boxes`` of them found only at another rotation than
    the first), the scale the page was drawn at (1.0 unless it was larger
    than the cap), and -- with ``detect_all_text`` -- how many boxes read
    with no finding were drawn in amber (``text_boxes``)."""

    path: Path
    boxes: int
    other_rotation_boxes: int
    scale: float
    text_boxes: int = 0

    @property
    def downscaled(self) -> bool:
        return self.scale < 1.0


@dataclass(frozen=True)
class _Box:
    number: int
    x0: float
    y0: float
    x1: float
    y1: float
    labels: Tuple[str, ...]
    other_rotation: bool


# ──────────────────────────────────────────────────────────── the rows ──
def _whole(value, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, numbers.Integral) or value < 1:
        raise ValueError(f"{name} must be a whole number of at least 1")
    return int(value)


def _rotations(row: Mapping) -> Tuple[int, ...]:
    """``rotations_read`` as numbers: ``"0;180"``, ``90`` or ``(90,)``; the
    kept reading's ``rotation`` when it is blank."""
    value = row.get("rotations_read")
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        parts: Iterable = [value]
    elif isinstance(value, str):
        parts = [p for p in value.split(";") if p.strip()]
    elif value is None:
        parts = []
    else:
        parts = list(value)
    found = tuple(sorted({int(float(p)) for p in parts}))
    if found:
        return found
    rotation = row.get("rotation")
    return (int(float(rotation)),) if rotation not in (None, "") else ()


def _label_text(label: str) -> str:
    """The label as drawn: printable ASCII only (OpenCV draws nothing else)."""
    return "".join(ch if 32 <= ord(ch) < 127 else "?" for ch in str(label)).strip() or "?"


def _boxes(rows: Sequence[Mapping], page_number: int, first_rotation: int,
           detect_all_text: bool = False) -> Tuple[List[_Box], List[_Box]]:
    """``(finding boxes, boxes read with no finding)``: one box per
    ``box_number``, by number. A box with any labelled row is a finding; the
    second list -- boxes all of whose rows are unlabelled -- is filled only
    with *detect_all_text*."""
    grouped = {}
    for found in rows:
        if int(float(found["page_number"])) != page_number:
            raise ValueError(f"a row of page {int(float(found['page_number']))} was given "
                             f"for page {page_number}")
        key = int(float(found["box_number"]))
        entry = grouped.setdefault(key, {"row": found, "labels": set(), "rotations": set()})
        label = found.get("label")
        if label in (None, ""):
            continue                                   # detect_all_text: no finding
        if not entry["labels"]:
            entry["row"] = found
        entry["labels"].add(_label_text(label))
        entry["rotations"].update(_rotations(found))
    boxes, text = [], []
    for number in sorted(grouped):
        entry = grouped[number]
        first = entry["row"]
        if not entry["labels"] and not detect_all_text:
            continue
        box = _Box(number=number,
                   x0=float(first["px_x0"]), y0=float(first["px_y0"]),
                   x1=float(first["px_x1"]), y1=float(first["px_y1"]),
                   labels=tuple(sorted(entry["labels"])),
                   other_rotation=bool(entry["labels"])
                   and first_rotation not in entry["rotations"])
        (boxes if entry["labels"] else text).append(box)
    return boxes, text


# ────────────────────────────────────────────────────────────── drawing ──
def _text_scale(width: int, height: int) -> float:
    """annotate_frame's own label scale for an image this size."""
    return max(0.34, 0.38 * max(width, height) / 1000.0)


def _line_height(scale: float) -> int:
    (_w, th), baseline = cv2.getTextSize("Ag", _FONT, scale, 1)
    return th + baseline + 8


def _header_bottom(width: int, height: int, header: str) -> int:
    """The lowest row annotate_frame's header plate reaches on a *width* x
    *height* canvas -- its own arithmetic (``_scaled`` and ``_put_label``)."""
    scale = _text_scale(width, height)
    (_tw, th), baseline = cv2.getTextSize(header, _FONT, scale, 1)
    anchor = int(max(16.0, 22.0 * max(width, height) / 1000.0))
    return max(th + baseline + 2, min(anchor, height - 2)) + 2


def _band_height(page_width: int, page_height: int, legend: int = 2,
                 header: str = "review") -> int:
    """The band above a page this size: annotate_frame's header line, then
    *legend* lines of the legend. Its scale grows with the canvas, which the
    band is part of, so this settles in a few steps."""
    band = 0
    for _ in range(16):
        height = page_height + band
        need = (_header_bottom(page_width, height, header) + 4
                + legend * _line_height(_text_scale(page_width, height)) + 4)
        if need <= band:
            break
        band = need
    return band


def _header_lines(*, doc_index: int, page_number: int, flagged: bool, first: int,
                  other: int, amber: int, scale: float, ink_no_text: bool,
                  detect_all_text: bool) -> List[str]:
    """The header (first) and the legend: counts only -- no text read, no name."""
    title = f"review  |  document {doc_index}, page {page_number}"
    if flagged:
        title += "  |  orientation flagged"
    if ink_no_text:
        title += "  |  ink, no text read"
    if scale < 1.0:
        title += f"  |  shown at {math.floor(scale * 100)}%"
    lines = [title,
             f"{first} found at the first rotation read (red, solid)",
             f"{other} found only at another rotation (blue, dashed)"]
    if detect_all_text:
        lines.append(f"{amber} read with no finding (amber)")
    return lines


#: The legend's colours, line by line after the header.
_LEGEND_COLOURS = (COLOR_PII, _OTHER_ROTATION_COLOR, COLOR_TEXT)


def _draw_header(canvas: np.ndarray, solid: Sequence[BoxAnnotation], lines: Sequence[str],
                 top: int) -> np.ndarray:
    """annotate_frame's red boxes and its header line -- the review's own --
    then the legend below it, in the band of height *top*."""
    canvas = annotate_frame(canvas, solid, label_text=False, header=lines[0])
    height, width = canvas.shape[:2]
    text_scale = _text_scale(width, height)
    line = _line_height(text_scale)
    start = _header_bottom(width, height, lines[0]) + 4
    for index, (text, colour) in enumerate(zip(lines[1:], _LEGEND_COLOURS)):
        (tw, _th), baseline = cv2.getTextSize(text, _FONT, text_scale, 1)
        fit = text_scale if tw <= width - 12 else max(0.2, text_scale * (width - 12) / tw)
        y = min(start + (index + 1) * line - baseline - 4, top - 2)
        cv2.putText(canvas, text, (6, y), _FONT, fit, colour, 1, cv2.LINE_AA)
    return canvas


def _blank_band(top: int, width: int) -> np.ndarray:
    band = np.empty((top, width, 3), dtype=np.uint8)
    band[:] = COLOR_HEADER_BG
    return band


def _header_band(width: int, page_height: int, *, doc_index: int, page_number: int,
                 flagged: bool, first: int, other: int, amber: int, scale: float,
                 ink_no_text: bool, detect_all_text: bool) -> np.ndarray:
    """The band above a page *width* x *page_height* as drawn, alone: the
    header and the legend, exactly as :func:`_draw` draws them."""
    lines = _header_lines(doc_index=doc_index, page_number=page_number, flagged=flagged,
                          first=first, other=other, amber=amber, scale=scale,
                          ink_no_text=ink_no_text, detect_all_text=detect_all_text)
    top = _band_height(width, page_height, len(lines) - 1, lines[0])
    canvas = np.vstack([_blank_band(top, width),
                        np.zeros((page_height, width, 3), dtype=np.uint8)])
    return _draw_header(canvas, [], lines, top)[:top]


def _dashed_rectangle(canvas: np.ndarray, p0: Tuple[int, int], p1: Tuple[int, int],
                      colour, thickness: int) -> None:
    dash = max(4, 3 * thickness)
    (x0, y0), (x1, y1) = p0, p1
    for (ax, ay), (bx, by) in (((x0, y0), (x1, y0)), ((x1, y0), (x1, y1)),
                               ((x1, y1), (x0, y1)), ((x0, y1), (x0, y0))):
        length = max(abs(bx - ax), abs(by - ay))
        for start in range(0, length + 1, 2 * dash):
            end = min(start + dash, length)
            t0, t1 = start / max(length, 1), end / max(length, 1)
            cv2.line(canvas, (round(ax + (bx - ax) * t0), round(ay + (by - ay) * t0)),
                     (round(ax + (bx - ax) * t1), round(ay + (by - ay) * t1)),
                     colour, thickness)


def _put_label(canvas: np.ndarray, text: str, anchor: Tuple[int, int], colour,
               scale: float, top: int) -> None:
    """*text* on a filled plate above *anchor*, kept inside the page (below *top*)."""
    (tw, th), baseline = cv2.getTextSize(text, _FONT, scale, 1)
    x, y = anchor
    x = max(0, min(x, canvas.shape[1] - tw - 4))
    y = max(top + th + baseline + 2, min(y, canvas.shape[0] - 2))
    cv2.rectangle(canvas, (x - 2, y - th - baseline - 2), (x + tw + 2, y + 2),
                  COLOR_HEADER_BG, -1)
    cv2.putText(canvas, text, (x, y - baseline + 1), _FONT, scale, colour, 1, cv2.LINE_AA)


def _as_bgr(pixels: np.ndarray) -> np.ndarray:
    pixels = np.asarray(pixels)
    if pixels.dtype != np.uint8 or pixels.ndim not in (2, 3) or pixels.size == 0:
        raise ValueError("page_pixels must be a non-empty HxW or HxWx3 uint8 image")
    if pixels.ndim == 2:
        return cv2.cvtColor(np.ascontiguousarray(pixels), cv2.COLOR_GRAY2BGR)
    if pixels.shape[2] != 3:
        raise ValueError("page_pixels must be a non-empty HxW or HxWx3 uint8 image")
    return np.ascontiguousarray(pixels)


def _draw(pixels: np.ndarray, boxes: Sequence[_Box], text_boxes: Sequence[_Box], *,
          doc_index: int, page_number: int, flagged: bool, max_side: int,
          ink_no_text: bool = False, detect_all_text: bool = False
          ) -> Tuple[np.ndarray, float]:
    page = _as_bgr(pixels)
    height, width = page.shape[:2]
    scale = 1.0
    longest = max(height, width)
    if longest > max_side:
        scale = max_side / longest
        size = (max(1, round(width * scale)), max(1, round(height * scale)))
        page = cv2.resize(page, size, interpolation=cv2.INTER_AREA)
        height, width = page.shape[:2]

    other = sum(box.other_rotation for box in boxes)
    lines = _header_lines(doc_index=doc_index, page_number=page_number, flagged=flagged,
                          first=len(boxes) - other, other=other, amber=len(text_boxes),
                          scale=scale, ink_no_text=ink_no_text,
                          detect_all_text=detect_all_text)
    top = _band_height(width, height, len(lines) - 1, lines[0])
    canvas = np.vstack([_blank_band(top, width), page])

    def corners(box: _Box) -> Tuple[Tuple[int, int], Tuple[int, int]]:
        x0 = min(max(math.floor(box.x0 * scale), 0), width - 1)
        y0 = min(max(math.floor(box.y0 * scale), 0), height - 1)
        x1 = min(max(math.ceil(box.x1 * scale), x0), width - 1)
        y1 = min(max(math.ceil(box.y1 * scale), y0), height - 1)
        return (x0, y0 + top), (x1, y1 + top)

    thickness = int(max(1.0, 1.6 * max(canvas.shape[:2]) / 1000.0))
    if detect_all_text:
        for box in text_boxes:              # under the findings: drawn first
            p0, p1 = corners(box)
            cv2.rectangle(canvas, p0, p1, COLOR_TEXT, thickness)

    solid = []
    for box in boxes:
        if box.other_rotation:
            continue
        (x0, y0), (x1, y1) = corners(box)
        solid.append(BoxAnnotation(x=x0, y=y0, width=x1 - x0, height=y1 - y0,
                                   pii_type="/".join(box.labels)))
    canvas = _draw_header(canvas, solid, lines, top)

    text_scale = _text_scale(width, height)
    for box in boxes:
        if box.other_rotation:
            p0, p1 = corners(box)
            _dashed_rectangle(canvas, p0, p1, _OTHER_ROTATION_COLOR, thickness)
    for box in boxes:
        (x0, y0), _p1 = corners(box)
        colour = _OTHER_ROTATION_COLOR if box.other_rotation else COLOR_PII
        _put_label(canvas, "/".join(box.labels) or "?", (x0, y0 - 3), colour, text_scale,
                   top)
    return canvas, scale


# ────────────────────────────────────────────────────────────── writing ──
def write_page_image(page_pixels: np.ndarray, rows: Sequence[Mapping], *, review_dir,
                     run_id: str, doc_index: int, page_number: int, flagged: bool,
                     first_rotation: int, ink_no_text: bool = False,
                     detect_all_text: bool = False,
                     max_side: int = MAX_SIDE) -> Optional[PageImageFile]:
    """Write the review image of one page, if it needs one; see the module docstring.

    *page_pixels* is the page as rendered (``PageImage.pixels``: HxWx3 BGR,
    or grey); *rows* the image scan's rows of this page (a row of another
    page raises ``ValueError``; a row without a label is not a finding);
    *flagged* whether orientation flagged the page; *first_rotation* the
    first rotation the scan read (``scan_rotations[0]``); *ink_no_text*
    whether the page's ``image_state`` is ``ink_no_text``;
    *detect_all_text* the run's setting -- with it, boxes read with no
    finding are drawn in amber. Returns None, and creates nothing, for an
    unflagged page with no finding and no ink-without-text.
    """
    match = RUN_ID_RE.match(run_id) if isinstance(run_id, str) else None
    if match is None or match.group(1) != run_id:
        raise ValueError("run_id must be one minted by new_run_id()")
    doc_index = _whole(doc_index, "doc_index")
    page_number = _whole(page_number, "page_number")
    if first_rotation not in _ROTATIONS or isinstance(first_rotation, bool):
        raise ValueError("first_rotation must be 0, 90, 180 or 270")
    max_side = _whole(max_side, "max_side")

    boxes, text_boxes = _boxes(list(rows), page_number, first_rotation,
                               bool(detect_all_text))
    if not flagged and not boxes and not ink_no_text:
        return None
    review = refuse_if_in_git_repo(review_dir, what="PDF page images")

    canvas, scale = _draw(page_pixels, boxes, text_boxes, doc_index=doc_index,
                          page_number=page_number, flagged=bool(flagged), max_side=max_side,
                          ink_no_text=bool(ink_no_text),
                          detect_all_text=bool(detect_all_text))
    ok, encoded = cv2.imencode(".png", canvas)
    if not ok:                                                    # pragma: no cover
        raise RuntimeError("could not encode a page image")

    folder = review / stamped(run_id, PAGE_IMAGES_DIR)
    folder.mkdir(parents=True, exist_ok=True)
    target = folder / f"{doc_index}_p{page_number}.png"
    partial = folder / f".{target.name}.part"
    partial.write_bytes(encoded.tobytes())
    os.replace(partial, target)

    other = sum(box.other_rotation for box in boxes)
    logger.debug("Page image written: %d box(es), %d only at another rotation, %d without "
                 "a finding, scale %.3f", len(boxes), other, len(text_boxes), scale)
    return PageImageFile(path=target, boxes=len(boxes), other_rotation_boxes=other,
                         scale=scale, text_boxes=len(text_boxes))
