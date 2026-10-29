"""Draw what OCR read onto an image a person can look at.

Nothing else in the package writes an image. Scan mode
(:func:`~deid_lab.redaction.ocr_pii.PixelRedactor.draw_boxes_on_pii`) outlines
boxes, but into a DICOM and without saying what each box was read as -- so
"inspect the pixel data by eye" needs a DICOM viewer and still does not show
the classifier's opinion.

The point of the labelling is one distinction:

- **red** -- classified as PII, so a redaction run *would* cover it.
- **amber** -- read by OCR and classified as nothing, so it **would be left on
  the image**. This is the category worth looking at.

Anything OCR never read appears in neither colour, which is the limit of what
a picture can tell you and why the eye is still required.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Sequence, Tuple

import cv2
import numpy as np
from pydicom.dataset import Dataset

from deid_lab.processors.pixels import normalize_to_uint8

logger = logging.getLogger(__name__)

#: BGR, because that is what OpenCV draws in.
COLOR_PII = (60, 60, 230)        # red
COLOR_TEXT = (40, 190, 250)      # amber
COLOR_RULE = (120, 230, 120)     # green -- a bounding-box rule's own region
COLOR_HEADER_BG = (32, 32, 32)
COLOR_HEADER_FG = (240, 240, 240)

_FONT = cv2.FONT_HERSHEY_SIMPLEX


@dataclass
class BoxAnnotation:
    """One OCR box and what the classifier made of it."""

    x: int
    y: int
    width: int
    height: int
    text: str = ""
    pii_type: Optional[str] = None

    @property
    def is_pii(self) -> bool:
        return bool(self.pii_type)

    @property
    def category(self) -> str:
        """``pii`` -- would be redacted; ``text`` -- would be left on the image."""
        return "pii" if self.is_pii else "text"

    @classmethod
    def from_text_box(cls, box) -> "BoxAnnotation":
        """Build from an :class:`~deid_lab.redaction.ocr_pii.TextBox`."""
        return cls(
            x=int(box.x), y=int(box.y),
            width=int(box.width), height=int(box.height),
            text=getattr(box, "text", "") or "",
            pii_type=getattr(box, "pii_type", None),
        )


def frame_for_display(
    array: np.ndarray,
    dcm: Optional[Dataset] = None,
) -> np.ndarray:
    """Return a uint8 3-channel BGR image of *array*, as a person would see it.

    Two corrections that matter for reading text off the result:

    - **MONOCHROME1 is inverted for display.** On MONOCHROME1, 0 *is* white --
      the same fact behind bugs #2, #11 and #15. Shown raw, a chest radiograph
      appears as a photographic negative and light-on-dark overlay text becomes
      dark-on-light, which is legible but misleading about what the burn-in
      actually looks like.
    - **Native YBR is converted.** pydicom's JPEG handlers already return RGB,
      so only *uncompressed* YBR needs it; converting the rest would wreck the
      colours. Detected from the transfer syntax rather than guessed from the
      pixel statistics.

    The returned image is for looking at. It is **not** the array the pipeline
    redacts, and must never be written back to a DICOM.
    """
    frame = np.asarray(array)
    photometric = str(dcm.get("PhotometricInterpretation", "")) if dcm is not None else ""

    if frame.ndim == 3 and frame.shape[-1] in (3, 4) and photometric.startswith("YBR"):
        meta = getattr(dcm, "file_meta", None)
        uid = getattr(meta, "TransferSyntaxUID", None) if meta else None
        is_compressed = bool(getattr(uid, "is_compressed", False)) if uid else False
        if not is_compressed:
            try:
                from pydicom.pixels import convert_color_space
            except ImportError:                             # pragma: no cover
                from pydicom.pixel_data_handlers.util import convert_color_space
            frame = convert_color_space(frame, photometric.replace("_422", ""), "RGB")

    if frame.dtype != np.uint8:
        frame = normalize_to_uint8(frame)

    if frame.ndim == 2:
        if photometric == "MONOCHROME1":
            frame = 255 - frame
        return cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR)

    if frame.ndim == 3 and frame.shape[-1] == 4:
        frame = frame[..., :3]
    if frame.ndim == 3 and frame.shape[-1] == 3:
        return cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)

    raise ValueError(f"Cannot display an array of shape {frame.shape}")


def _scaled(value: float, image: np.ndarray, *, floor: float) -> float:
    """Scale a drawing constant with the image, so a 2330px render is legible
    and a 512px one is not covered in ink."""
    return max(floor, value * max(image.shape[0], image.shape[1]) / 1000.0)


def _put_label(
    image: np.ndarray,
    text: str,
    anchor: Tuple[int, int],
    color: Tuple[int, int, int],
    scale: float,
    thickness: int,
) -> None:
    """Draw *text* on a filled plate so it stays readable over any pixels."""
    (tw, th), baseline = cv2.getTextSize(text, _FONT, scale, thickness)
    x, y = anchor
    x = max(0, min(x, image.shape[1] - tw - 4))
    y = max(th + baseline + 2, min(y, image.shape[0] - 2))
    cv2.rectangle(image, (x - 2, y - th - baseline - 2), (x + tw + 2, y + 2),
                  COLOR_HEADER_BG, -1)
    cv2.putText(image, text, (x, y - baseline + 1), _FONT, scale, color,
                thickness, cv2.LINE_AA)


def annotate_frame(
    display: np.ndarray,
    annotations: Sequence[BoxAnnotation],
    *,
    title: str = "",
    label_text: bool = True,
    max_label_chars: int = 28,
    header: Optional[str] = None,
) -> np.ndarray:
    """Outline every annotation on a copy of *display* and label it.

    *display* is not modified -- the caller usually wants the clean frame too.

    *header*, when given, is the header line drawn exactly as written, in
    place of ``"<title>  |  N would be redacted (red) ..."`` -- the PDF
    review's page images redact nothing and say so (decided 2026-10-28).
    ``None``, the default and what DICOM passes, draws exactly as before.
    """
    canvas = display.copy()
    scale = _scaled(0.38, canvas, floor=0.34)
    thickness = int(_scaled(1.6, canvas, floor=1))

    for ann in annotations:
        color = COLOR_PII if ann.is_pii else COLOR_TEXT
        cv2.rectangle(canvas, (ann.x, ann.y),
                      (ann.x + ann.width, ann.y + ann.height), color, thickness)
        if not label_text:
            continue
        label = ann.text.strip() or "?"
        if len(label) > max_label_chars:
            label = label[:max_label_chars - 1] + "…"
        if ann.pii_type:
            label = f"{label} [{ann.pii_type}]"
        _put_label(canvas, label, (ann.x, ann.y - 3), color, scale, 1)

    n_pii = sum(1 for a in annotations if a.is_pii)
    n_text = len(annotations) - n_pii
    if header is None:
        header = (f"{title}  |  " if title else "") + \
            f"{n_pii} would be redacted (red)   {n_text} left on image (amber)"
    _put_label(canvas, header, (6, int(_scaled(22, canvas, floor=16))),
               COLOR_HEADER_FG, scale, 1)
    return canvas


def draw_rule_boxes(
    canvas: np.ndarray,
    boxes: Sequence,
    *,
    labels: Optional[Sequence[str]] = None,
) -> np.ndarray:
    """Outline bounding-box **rule** regions in green, over a copy of *canvas*.

    Drawn over an annotated frame, this is what makes a near miss visible: the
    green rectangle sits beside the amber text it was supposed to cover instead
    of around it. That difference is invisible in any report and obvious in the
    picture, which is the whole reason this function exists.

    *boxes* must already be **resolved** -- call
    :meth:`~deid_lab.types.Coordinate.resolve` first, or the green rectangle
    will not be where the redaction goes.
    """
    out = canvas.copy()
    scale = _scaled(0.42, out, floor=0.36)
    thickness = max(2, int(_scaled(2.2, out, floor=2)))
    for index, box in enumerate(boxes):
        x, y = int(box.x), int(box.y)
        cv2.rectangle(out, (x, y), (x + int(box.width), y + int(box.height)),
                      COLOR_RULE, thickness)
        label = labels[index] if labels and index < len(labels) else f"rule box {index + 1}"
        _put_label(out, label, (x, y + int(box.height) + int(_scaled(18, out, floor=14))),
                   COLOR_RULE, scale, 1)
    return out


def save_png(path, image: np.ndarray) -> str:
    """Write *image* as a PNG, creating the parent directory.

    ⚠️ The result carries burned-in text by construction. Write it outside the
    repository -- a render of a patient banner is the thing being de-identified.
    """
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    # cv2.imwrite cannot handle non-ASCII paths on Windows; encode and write.
    ok, buffer = cv2.imencode(target.suffix or ".png", image)
    if not ok:                                              # pragma: no cover
        raise RuntimeError(f"Could not encode an image for {target}")
    target.write_bytes(buffer.tobytes())
    return str(target)


# 9c: ``annotations_from_boxes`` removed -- a one-line comprehension over
# ``BoxAnnotation.from_text_box`` with no caller anywhere, not even a test.
