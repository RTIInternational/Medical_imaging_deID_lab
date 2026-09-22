"""One builder for the audit's detection shapes (Phase 5e).

``_apply_pixel_redaction`` built these by hand at **twelve** sites -- nine
``append`` calls across three branches and three list comprehensions in the
fourth, which is why an AST walk counting appends reported nine. Every site
wrote the same keys in the same order, and each was one typo away from a
column the CSV export reads by name.

**Three shapes, deliberately.** They are not an accident to be normalised
away; each answers a different question, and you confirmed all three:

    pii       what was identified as PHI, and where
    text      everything OCR read, PII or not -- only when detect_all_text
    regions   what was actually overwritten, per frame

``regions`` is the one that differs most between branches. Frame-0 redaction
records a single row at frame 0 even though every frame was overwritten with
those boxes; per-frame redaction records a row per frame; segment redaction
records a row per *applied* frame while recording the PII at the frame that
was OCR'd. All three are correct for their branch, and the CSV export reads
``frame`` directly -- so the decomposition preserves them rather than
unifying them.

What is unified is the *construction*: one function per shape, and a
:class:`DetectionLog` that accumulates across frames and writes once.
"""
from __future__ import annotations

from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

__all__ = [
    "pii_entries",
    "text_entries",
    "region_entries",
    "DetectionLog",
]

#: Key order is part of the contract: ``audit/logger.py`` and the detection
#: CSV read these by name, and the frozen API pins the CSV's ten columns.
_PII_KEYS = ("text", "pii_type", "frame", "x", "y", "width", "height")
_TEXT_KEYS = ("text", "pii_type", "is_pii", "frame", "x", "y", "width", "height")
_REGION_KEYS = ("frame", "x", "y", "width", "height")


def pii_entries(boxes: Iterable, frame: int) -> List[Dict[str, Any]]:
    """The PII subset of *boxes*, as audit dicts at *frame*.

    Filters on ``pii_type is not None``. That is a no-op for scan mode, which
    passes the list ``draw_boxes_on_pii`` already filtered -- its docstring
    guarantees the second return value is "always the PII subset, whatever was
    drawn", so ``detect_all_text`` cannot widen it. Filtering anyway means one
    function serves all four branches.
    """
    return [
        {
            "text": box.text,
            "pii_type": box.pii_type,
            "frame": frame,
            "x": box.x,
            "y": box.y,
            "width": box.width,
            "height": box.height,
        }
        for box in boxes
        if box.pii_type is not None
    ]


def text_entries(boxes: Iterable, frame: int) -> List[Dict[str, Any]]:
    """Every box, PII or not, with ``is_pii`` spelled out.

    The redundancy is deliberate: a reviewer reading the CSV should not have
    to know that an empty ``pii_type`` means "not PII".
    """
    return [
        {
            "text": box.text,
            "pii_type": box.pii_type,
            "is_pii": box.pii_type is not None,
            "frame": frame,
            "x": box.x,
            "y": box.y,
            "width": box.width,
            "height": box.height,
        }
        for box in boxes
    ]


def region_entries(
    rects: Iterable[Tuple[int, int, int, int]], frame: int
) -> List[Dict[str, Any]]:
    """``(x, y, w, h)`` tuples from a redactor, as audit dicts at *frame*."""
    return [
        {"frame": frame, "x": x, "y": y, "width": w, "height": h}
        for x, y, w, h in rects
    ]


class DetectionLog:
    """Accumulates the three shapes across frames, then writes them once.

    Every branch used to carry three parallel lists, three append blocks and
    a four-line tail assigning them to the audit -- including the
    ``if self.detect_all_text`` guard, which had to be repeated because
    assigning an empty ``detected_text`` is not the same as leaving it alone.

    Frame indices are per call, not per log, because segment redaction records
    regions at the frames it *overwrote* and PII at the frame it *OCR'd*.
    Collapsing that into one index would silently change the audit.
    """

    def __init__(self, *, detect_all_text: bool) -> None:
        self.detect_all_text = detect_all_text
        self.pii: List[Dict[str, Any]] = []
        self.text: List[Dict[str, Any]] = []
        self.regions: List[Dict[str, Any]] = []

    def add_detections(
        self,
        boxes: Sequence,
        frame: int,
        *,
        pii_boxes: Optional[Sequence] = None,
    ) -> None:
        """Record one OCR'd frame's boxes.

        Args:
            boxes: every box OCR returned for this frame.
            frame: the index to record them at.
            pii_boxes: the PII subset, when the caller already has it. Scan
                mode does, from ``draw_boxes_on_pii``. Defaults to filtering
                *boxes*, which is equivalent -- see :func:`pii_entries`.
        """
        self.pii.extend(
            pii_entries(boxes if pii_boxes is None else pii_boxes, frame)
        )
        if self.detect_all_text:
            self.text.extend(text_entries(boxes, frame))

    def add_regions(
        self, rects: Iterable[Tuple[int, int, int, int]], frame: int
    ) -> None:
        """Record what was overwritten on *frame*."""
        self.regions.extend(region_entries(rects, frame))

    @property
    def found_anything(self) -> bool:
        """Scan mode's emptiness test: no PII *and* no text means no output."""
        return bool(self.pii or self.text)

    def write_to(self, audit, *, include_regions: bool = True) -> None:
        """Copy the accumulated shapes onto the audit log.

        ⚠️ **Both guards below are currently redundant, and kept on purpose.**
        ``FileAuditLog.detected_text`` and ``pixel_regions_redacted`` both
        default to ``[]``, so assigning an empty list is indistinguishable
        from not assigning at all -- mutation testing proved it by removing
        each guard and finding the suite unmoved. An earlier version of this
        docstring claimed otherwise; it was wrong.

        They stay because they say what the branch *meant*: scan mode marks
        pixels rather than overwriting them and has no regions to report, and
        ``detect_all_text=False`` means all-text recording was not asked for.
        If either field ever gains a non-empty default, or the audit is ever
        reused across files, the guards become load-bearing -- and the cost of
        keeping them is two lines.
        """
        audit.detected_pii = self.pii
        if self.detect_all_text:
            audit.detected_text = self.text
        if include_regions:
            audit.pixel_regions_redacted = self.regions
