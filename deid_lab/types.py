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
    """What a run *does* with the text it finds in the pixels. Phase 7d.

    One of two dimensions; the other is :class:`PixelScope`, which says
    *which* text. Together they give the seven behaviours an operator needs::

        off                      1. nothing -- no OCR, no boxes, no report
        review  x pii/all_text   2. and 3. report it, pixels untouched
        mark    x pii/all_text   4. and 5. outline it, image still legible
        redact  x pii/all_text   6. and 7. obscure it

    They were one dimension answered in four places. ``mark_pii_mode`` chose
    mark-or-redact; ``detect_all_text`` chose the scope, but only for marking
    and for the report; redaction scope was never a parameter at all --
    ``redact_preclassified`` simply skipped boxes with no ``pii_type``, which
    is why *redact all text* did not exist. And no branch could leave pixels
    alone, because each ended in ``dcm.PixelData = ...``.

    ⚠️ **In 7d-i, ``REVIEW`` still behaves as ``MARK``.** This step lands the
    vocabulary and the surface with the pixel path untouched, so that the
    alias mapping can be proved before behaviour moves. 7d-ii makes ``apply``
    a no-op for ``REVIEW`` and teaches ``REDACT`` the scope.

    **Tag-based bounding boxes draw only under ``REDACT``.** They are a
    redaction mechanism: :class:`BoxMode` defaults to ``FILLED`` and that is
    what ``triage.rule_for_group`` and ``triage.rules_from_recipe`` both emit,
    so a rule that fires obscures part of the image -- which destroys the
    thing a review is reviewing. Before 7d they hung off
    ``bounding_box_rules`` being supplied rather than off what the run was
    for, so a scan run obscured pixels. ``BoxMode.OUTLINE`` goes with them,
    and that is a small real loss: it is the one tag-box use that marks
    rather than redacts, though nothing in the project generates it.
    A skipped pass is recorded in ``FileAuditLog.tag_based_boxes_skipped``, so
    "drew no boxes" and "did not try" stay distinguishable.

    ⚠️ ``enable_ocr`` is **not** this axis. It says which detector runs.
    ``enable_ocr=False`` with bounding-box rules is box-only redaction -- the
    fallback for burned-in text OCR cannot reach -- and is still a ``REDACT``
    run. An earlier draft derived ``OFF`` from it and silently disabled that
    path. Only ``OFF`` constrains the detector, because no pixel work at all
    means no OCR either.
    """
    OFF = "off"
    REVIEW = "review"
    MARK = "mark"
    REDACT = "redact"


class PixelScope(str, Enum):
    """*Which* text the pixel action applies to. Phase 7d.

    ``PII``
        Only regions the detector classified -- GLiNER, then the pattern
        dictionary, then patient-tag matching. The default, and what every
        run did before.
    ``ALL_TEXT``
        Every text region OCR found, classified or not.

    This is the older ``detect_all_text``, promoted from a reporting switch to
    the scope of the action. ⚠️ **That widens what a redaction run obscures**:
    ``redact`` with ``ALL_TEXT`` blanks every text region on the image, not
    only the PII. It is a wanted mode -- reading a batch where OCR is trusted
    more than the classifier -- but it is not what ``--detect-all-text`` used
    to do, so ``validate()`` says so before the run starts.

    ⚠️ In 7d-i the widening is **not** wired into redaction yet; scope still
    only affects marking and the report, exactly as ``detect_all_text`` did.
    7d-ii connects it.
    """
    PII = "pii"
    ALL_TEXT = "all_text"


class FrameSampling(str, Enum):
    """*Which frames* of a multi-frame image get OCR'd. Phase 7l.

    ``FIRST_FRAME``
        Frame 0 only, its result covering the whole clip. The default, and
        what every run did before smart sampling existed.
    ``ALL_FRAMES``
        Every frame OCR'd, each covering only itself. Thorough and slow.
    ``SMART``
        One frame per detected layout, its result covering that layout's whole
        segment. See :func:`deid_lab.processors.frames.redaction_segments`.

    Single-frame images ignore this entirely; there is one frame and it is
    read.

    This replaces two booleans, ``ocr_all_frames`` and
    ``smart_frame_sampling``, which between them expressed three states in
    four combinations. ⚠️ **They were never independent**: ``ocr_all_frames``
    won when both were set, so ``(True, True)`` and ``(True, False)`` were the
    same run, and nothing said so at the call site. A caller who set both --
    reasonably enough, wanting "thorough" -- got no smart sampling and no
    indication of it.
    """
    FIRST_FRAME = "first_frame"
    ALL_FRAMES = "all_frames"
    SMART = "smart"

    @classmethod
    def from_legacy(cls, *, ocr_all_frames: bool,
                    smart_frame_sampling: bool) -> "FrameSampling":
        """The mapping the old precedence implied, in one place.

        ``ocr_all_frames`` first, because that is the order
        ``_coverage_plan`` tested them in and therefore the behaviour every
        existing caller has.
        """
        if ocr_all_frames:
            return cls.ALL_FRAMES
        if smart_frame_sampling:
            return cls.SMART
        return cls.FIRST_FRAME

    def as_legacy(self) -> Dict[str, bool]:
        """The two booleans this is equivalent to.

        Written back onto the config and the processor so nothing downstream
        can read a stale pair that disagrees with the axis -- the failure
        ``mode`` and ``mark_pii_mode`` had before 7d.

        ⚠️ **Not a round-trip for ``(True, True)``**, which resolves to
        ``ALL_FRAMES`` and writes back ``(True, False)``. The run is
        unchanged, because the second flag was already dead in that
        combination; what changes is that the config now *says* so.
        """
        return {
            "ocr_all_frames": self is FrameSampling.ALL_FRAMES,
            "smart_frame_sampling": self is FrameSampling.SMART,
        }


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
    #: Set to the pixel mode when bounding-box rules were supplied but not
    #: evaluated, because they redact and the run did not (7d). Empty when
    #: they ran, and when there were none -- so an empty
    #: ``tag_based_boxes_drawn`` can be told apart from a skipped pass.
    tag_based_boxes_skipped: str = ""
    detected_pii: List[Dict[str, Any]] = field(default_factory=list)
    detected_text: List[Dict[str, Any]] = field(default_factory=list)
    # Layout transitions discarded by smart sampling's min_segment_length.
    # Non-empty means some frames were never OCR'd and carry an earlier
    # layout's boxes -- a coverage gap that would otherwise be invisible.
    transitions_dropped: List[Dict[str, int]] = field(default_factory=list)
    #: UID masking (``uid_lookup``), per tag keyword: how many values were
    #: replaced from that tag's table; how many were **blanked** because the
    #: file's value had no row in it; and, for ``SOPInstanceUID`` only, how
    #: many had no row and were given a **newly generated UID** instead of
    #: being blanked. Counts and keywords only -- never a UID.
    #: ``SOPInstanceUID`` counts once, though ``MediaStorageSOPInstanceUID``
    #: in the file meta changed with it. Empty unless ``header_mode`` is
    #: ``redact`` and a table was given.
    uids_masked: Dict[str, int] = field(default_factory=dict)
    uids_blanked: Dict[str, int] = field(default_factory=dict)
    uids_generated: Dict[str, int] = field(default_factory=dict)
    #: Whether the UIDs counted in ``uids_generated`` were derived from the
    #: ``DEID_UID_SECRET`` key -- the same in every run -- rather than random.
    #: False when nothing was generated. Never the key itself.
    uids_generated_from_secret: bool = False
    #: ``header_mode="review"`` only: what masking *would* do per tag with a
    #: table -- ``"mask"``, ``"generate"`` (no row, ``SOPInstanceUID``),
    #: ``"blank"`` (no row) or ``"absent"`` -- with the dataset left unchanged.
    uid_lookup_review: Dict[str, str] = field(default_factory=dict)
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
    #: What the GLiNER header scan found (``header_gliner``, 2026-12-02):
    #: ``mode``, ``values_scanned``, ``values_with_findings``,
    #: ``values_rewritten``, ``findings`` (tag, keyword, label, count),
    #: ``truncated`` (tag, keyword, vr, max_length, count) and ``skipped``
    #: (reason: count). **Tags, labels and counts only -- never a value or the
    #: text of a span.** Empty when the scan did not run.
    header_gliner: Dict[str, Any] = field(default_factory=dict)
    id_resolution: Dict[str, Any] = field(default_factory=dict)
    processing_time_sec: float = 0.0
    errors: List[str] = field(default_factory=list)
    success: bool = True
