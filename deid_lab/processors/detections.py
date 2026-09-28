"""One builder for the audit's detection shapes, and for the CSV they export to.

Phase 5e built the audit shapes; 5f added :data:`DETECTION_FIELDNAMES` and
:func:`detection_rows`, the export side, because the two belong together: the
CSV reads the audit dicts by key, so a column and the field it comes from
should be changed in one place and seen in one place.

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
    "DETECTION_FIELDNAMES",
    "detection_rows",
]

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

    # 9c: ``found_anything`` removed. Its docstring called it "scan mode's
    # emptiness test" and scan mode never called it -- defect #23's fix
    # settled that question in ``dicom.py`` with ``select_boxes`` instead.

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


# ---------------------------------------------------------------------------
# The detection CSV
# ---------------------------------------------------------------------------
#: The ten columns, in this exact order. **Frozen API** -- the plan pins
#: ``pii_output_file``'s schema, and ``process_dicom_bytes`` appends to that
#: file as a side effect, so a column moving mid-run changes the shape of a
#: file already being written. Three writers held byte-identical copies of
#: this list before Phase 5f.
DETECTION_FIELDNAMES = [
    "filename", "filepath", "frame", "is_pii",
    "pii_type", "detected_text", "x", "y", "width", "height",
]


def detection_rows(
    *,
    filename: str,
    filepath: str,
    detected_text: Optional[Iterable[Dict[str, Any]]],
    detected_pii: Optional[Iterable[Dict[str, Any]]],
    include_all_text: bool,
) -> List[Dict[str, Any]]:
    """CSV rows for one file's detections, in :data:`DETECTION_FIELDNAMES` order.

    **All-text or PII, never both.** With *include_all_text* and a non-empty
    ``detected_text``, every OCR box is exported and ``is_pii`` distinguishes
    them; otherwise only the PII. The ``elif`` matters: a file with
    ``detect_all_text`` on but no text recorded still falls through to its PII
    rather than exporting nothing.

    ``filename`` and ``filepath`` are passed separately rather than derived
    here, because the three callers disagree about the missing-path case and
    5f is not the place to settle it: the JSONL exporter writes ``unknown``
    for a basename with no path while the other two write an empty string.
    Preserved rather than unified.

    Args:
        filename: basename, as the caller computes it.
        filepath: full path, as the caller computes it.
        detected_text: the audit's ``detected_text``, or None.
        detected_pii: the audit's ``detected_pii``, or None.
        include_all_text: the caller's ``detect_all_text`` setting.
    """
    rows: List[Dict[str, Any]] = []
    if include_all_text and detected_text:
        for entry in detected_text:
            rows.append({
                "filename": filename,
                "filepath": filepath,
                "frame": entry.get("frame", 0),
                "is_pii": entry.get("is_pii", False),
                # ``or ""`` rather than a default: the key is present and
                # None for a non-PII box, so a default would never fire.
                "pii_type": entry.get("pii_type") or "",
                "detected_text": entry.get("text", ""),
                "x": entry.get("x", ""),
                "y": entry.get("y", ""),
                "width": entry.get("width", ""),
                "height": entry.get("height", ""),
            })
    elif detected_pii:
        for pii in detected_pii:
            rows.append({
                "filename": filename,
                "filepath": filepath,
                "frame": pii.get("frame", 0),
                # Everything in detected_pii is PII by construction, and
                # "unknown" records that a box was classified without the
                # detector naming a type.
                "is_pii": True,
                "pii_type": pii.get("pii_type", "unknown"),
                "detected_text": pii.get("text", ""),
                "x": pii.get("x", ""),
                "y": pii.get("y", ""),
                "width": pii.get("width", ""),
                "height": pii.get("height", ""),
            })
    return rows
