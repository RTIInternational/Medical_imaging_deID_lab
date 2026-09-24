"""Core data types and models."""
from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, List, Optional
from datetime import datetime


class FilterType(str, Enum):
    """Recipe filter type."""
    WHITELIST = "whitelist"
    GRAYLIST = "graylist"
    BLACKLIST = "blacklist"


class ActionType(str, Enum):
    """Header action type."""
    BLANK = "blank"
    REPLACE = "replace"
    REMOVE = "remove"


class FillColor(str, Enum):
    """Pixel redaction fill color."""
    BLACK = "black"
    WHITE = "white"


class BoxMode(str, Enum):
    """Drawing mode for tag-based bounding boxes."""
    OUTLINE = "outline"
    FILLED = "filled"


class HeaderMode(str, Enum):
    """What a run does to the DICOM header. Phase 7d.

    Independent of :class:`PixelMode`. The two used to be one setting --
    ``mode`` meant *scan* (mark pixels, de-identify headers) or *redact*
    (obscure pixels, de-identify headers), and header de-identification ran
    unconditionally on every path with no switch at all. So of the four things
    an operator actually wants -- header review, pixel review, header
    redaction, pixel redaction -- only three were reachable, and one of those
    by accident.

    ``REDACT``
        Apply the recipe's BLANK / REPLACE / REMOVE actions and write the
        resolved patient ID into the header. The default, and what every run
        did before 7d.
    ``REVIEW``
        Change nothing. Record the current value of every tag the recipe
        names, so a run reports what is in the headers it was pointed at.
        ⚠️ Those values are PHI: they are the originals.
    ``OFF``
        Change nothing and record nothing.

    ID *resolution* runs under all three, because it decides whether a file is
    skipped and where its output lands -- neither of which is a header edit.
    Only the write into ``PatientID`` / ``PatientName`` is gated.
    """
    OFF = "off"
    REVIEW = "review"
    REDACT = "redact"


class PixelMode(str, Enum):
    """What a run does to the pixel data. Phase 7d.

    Maps exactly onto the two switches it replaces, so every alias is a
    rename rather than a behaviour change:

    ==========  ======================================================
    ``OFF``     ``enable_ocr=False``
    ``REVIEW``  ``enable_ocr=True,  mark_pii_mode=True``  (old *scan*)
    ``REDACT``  ``enable_ocr=True,  mark_pii_mode=False`` (old *redact*)
    ==========  ======================================================

    ⚠️ **Tag-based bounding boxes are not on this axis.** They are drawn
    whenever ``bounding_box_rules`` is supplied, under every mode, exactly as
    before -- they are an input like a lookup table, not a mode. That means a
    ``REVIEW`` run still obscures whatever those rules cover. It is today's
    behaviour and 7d does not change it; making it an axis would be a second
    decision bundled into a rename.
    """
    OFF = "off"
    REVIEW = "review"
    REDACT = "redact"


@dataclass
class Coordinate:
    """Rectangle coordinates (x, y, width, height).

    ``x`` and ``y`` may be **negative**, which is MIRC CTP's way of anchoring a
    region to the far edge: a negative ``x`` spaces the region in from the
    *right* side of the image and a negative ``y`` up from the *bottom*. That
    is the size-independent spelling of a box, and the only one that survives a
    scanner producing the same layout at two frame sizes.

    Nothing may use ``x``/``y`` as array indices directly. Call
    :meth:`resolve` first.
    """
    x: int
    y: int
    width: int
    height: int

    def resolve(self, width: int, height: int) -> Optional["Coordinate"]:
        """Return this box in absolute pixels for a *width* × *height* frame.

        Resolves CTP's negative anchoring, then clips to the frame. Returns
        ``None`` when nothing is left inside it -- a box entirely off the
        image, or one given a non-positive size.

        ⚠️ **This is not cosmetic.** Before Phase 6b the drawing path used
        ``max(0, x)`` and ``min(w, x + width)`` and then sliced with the
        result, so a negative ``x`` produced a *negative* right edge and numpy
        read it as an offset from the end. Measured on a 200×100 image, the
        CTP box ``(-50, -60, 40, 50)`` -- 2,000 pixels at the bottom right --
        blanked **13,300 pixels starting at the top left**, silently. Defect
        #21. A rule written the documented way destroyed most of the image and
        reported success.
        """
        if self.width <= 0 or self.height <= 0:
            return None

        left = self.x if self.x >= 0 else width + self.x
        top = self.y if self.y >= 0 else height + self.y

        x0 = max(0, left)
        y0 = max(0, top)
        x1 = min(width, left + self.width)
        y1 = min(height, top + self.height)

        if x1 <= x0 or y1 <= y0:
            return None
        return Coordinate(x=x0, y=y0, width=x1 - x0, height=y1 - y0)

    @property
    def is_edge_anchored(self) -> bool:
        """True when this box is expressed relative to the right or bottom."""
        return self.x < 0 or self.y < 0


@dataclass
class PredicateComparison:
    """A single predicate comparison (e.g., 'contains Manufacturer GE')."""
    operator: str  # 'contains', 'missing', 'empty', 'equals'
    tag_name: str
    value: Optional[str] = None  # Value to match (if applicable)


@dataclass
class Rule:
    """A LABEL rule from the recipe."""
    label: str
    filter_type: FilterType
    predicates: List[List[PredicateComparison]]  # List of AND groups; outer list is OR
    pixel_redaction: List[Coordinate] = field(default_factory=list)
    fill_color: FillColor = FillColor.BLACK


@dataclass
class BoundingBoxRule:
    """Rule to draw bounding boxes on an image based on DICOM header tag values.

    When all conditions in an AND-group are satisfied (groups are OR-ed),
    the specified boxes are drawn on the image in the chosen mode.

    Attributes:
        name: Human-readable name for this rule (e.g. "GE Ultrasound Patient Banner").
        conditions: Predicate groups using the same structure as recipe rules —
                    outer list is OR, inner list is AND.
        boxes: Bounding box coordinates to draw when conditions are met.
        mode: ``BoxMode.OUTLINE`` draws a rectangle border;
              ``BoxMode.FILLED`` fills the rectangle to obscure content.
        color: RGB tuple for the box colour (default black).
        thickness: Line thickness in pixels for outline mode (ignored when filled).
    """
    name: str
    conditions: List[List[PredicateComparison]]
    boxes: List[Coordinate]
    mode: BoxMode = BoxMode.FILLED
    color: tuple = (0, 0, 0)
    thickness: int = 2


@dataclass
class HeaderAction:
    """A header de-identification action."""
    tag_name: str
    action_type: ActionType
    value: Optional[str] = None  # For REPLACE actions, e.g., 'func:set_year'


@dataclass
class RegexRemoval:
    """A regex-based tag removal."""
    pattern: str  # E.g., '^50.{6}$'


@dataclass
class Recipe:
    """Parsed de-identification recipe."""
    rules: List[Rule] = field(default_factory=list)
    header_actions: List[HeaderAction] = field(default_factory=list)
    regex_removals: List[RegexRemoval] = field(default_factory=list)


@dataclass
class JobMetadata:
    """Metadata for a de-identification job."""
    job_id: str
    created_at: datetime
    recipe_path: str
    input_dir: str
    output_dir: str
    status: str  # 'running', 'completed', 'failed'
    total_files: int = 0
    processed_files: int = 0
    failed_files: int = 0
    errors: List[str] = field(default_factory=list)


@dataclass
class FileAuditLog:
    """Audit log for a single file."""
    file_path: str
    file_type: str  # 'dicom', 'nifti'
    input_hash: str
    output_hash: str = ""
    applied_rules: List[str] = field(default_factory=list)
    tags_blanked: List[str] = field(default_factory=list)
    tags_replaced: Dict[str, Any] = field(default_factory=dict)
    tags_removed: List[str] = field(default_factory=list)
    pixel_regions_redacted: List[Dict[str, int]] = field(default_factory=list)
    tag_based_boxes_drawn: List[Dict[str, Any]] = field(default_factory=list)
    detected_pii: List[Dict[str, Any]] = field(default_factory=list)
    detected_text: List[Dict[str, Any]] = field(default_factory=list)
    # Layout transitions discarded by smart sampling's min_segment_length.
    # Non-empty means some frames were never OCR'd and carry an earlier
    # layout's boxes -- a coverage gap that would otherwise be invisible.
    transitions_dropped: List[Dict[str, int]] = field(default_factory=list)
    # Which rule of deid_lab.ids decided this file's patient ID, and what it
    # saw. errors already carries the skip messages, but counting them would
    # mean matching on their text, and a header/path disagreement has two IDs
    # that no message format can be relied on to carry. See
    # IdResolution.as_audit_dict. Empty when resolution did not run, i.e. for
    # a non-DICOM file.
    #: Original values of the tags the recipe names, recorded only when
    #: ``header_mode`` is ``review`` (7d). ⚠️ **This is PHI** -- they are the
    #: values *before* de-identification, which is the point of a review run.
    #: Empty under ``redact`` and ``off``, so an ordinary run never carries it.
    header_values: Dict[str, Any] = field(default_factory=dict)
    id_resolution: Dict[str, Any] = field(default_factory=dict)
    processing_time_sec: float = 0.0
    errors: List[str] = field(default_factory=list)
    success: bool = True
