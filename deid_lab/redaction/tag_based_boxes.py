"""Draw bounding boxes on DICOM images based on header-tag conditions.

This module lets callers define rules of the form:

    "If Manufacturer contains 'GE' AND Modality equals 'US',
     draw these boxes (filled / outline) at these coordinates."

Rules can be built programmatically or loaded from a JSON file.

Example JSON file
-----------------
.. code-block:: json

    [
      {
        "name": "GE Ultrasound Patient Banner",
        "conditions": [
          [
            {"operator": "contains", "tag": "Manufacturer", "value": "GE"},
            {"operator": "equals",   "tag": "Modality",     "value": "US"}
          ]
        ],
        "boxes": [
          {"x": 0, "y": 0, "width": 500, "height": 60}
        ],
        "mode": "filled",
        "color": [0, 0, 0],
        "thickness": 2
      }
    ]

``conditions`` is a list of AND-groups (outer list is OR-ed).
Each AND-group is a list of predicate objects with ``operator``,
``tag``, and (optionally) ``value``.

Supported operators: ``contains``, ``equals``, ``missing``, ``empty``.
"""
from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Optional

import cv2
import numpy as np
from pydicom.dataset import Dataset

from deid_lab.recipe.engine import RuleEngine
from deid_lab.redaction.fill import image_fill_context, resolve_for
from deid_lab.types import (
    BoundingBoxRule,
    BoxMode,
    Coordinate,
    PredicateComparison,
    Rule,
    FilterType,
)

logger = logging.getLogger(__name__)

# Reuse the rule engine for predicate evaluation
_rule_engine = RuleEngine()


# ---------------------------------------------------------------------------
# Public helpers
# ---------------------------------------------------------------------------

def load_rules_from_json(path: str | Path) -> list[BoundingBoxRule]:
    """Load bounding-box rules from a JSON file.

    Parameters
    ----------
    path : str | Path
        Path to a JSON file containing an array of rule objects.

    Returns
    -------
    list[BoundingBoxRule]
        Parsed rules ready for :func:`evaluate_and_draw`.

    Raises
    ------
    FileNotFoundError
        If *path* does not exist.
    ValueError
        If the JSON structure is invalid.
    """
    path = Path(path)
    with path.open("r", encoding="utf-8") as fh:
        data = json.load(fh)

    if not isinstance(data, list):
        raise ValueError(
            f"Expected a JSON array at the top level in {path}, got {type(data).__name__}"
        )

    rules: list[BoundingBoxRule] = []
    for idx, entry in enumerate(data):
        try:
            rules.append(_parse_rule_entry(entry))
        except Exception as exc:
            logger.warning("Skipping bounding-box rule #%d in %s: %s", idx, path, exc)

    logger.info("Loaded %d bounding-box rule(s) from %s", len(rules), path)
    return rules


def evaluate_rules(
    dcm: Dataset,
    rules: list[BoundingBoxRule],
) -> list[BoundingBoxRule]:
    """Return the subset of *rules* whose conditions match the DICOM dataset.

    Parameters
    ----------
    dcm : Dataset
        A pydicom ``Dataset`` to evaluate against.
    rules : list[BoundingBoxRule]
        Candidate rules.

    Returns
    -------
    list[BoundingBoxRule]
        Only rules whose conditions are satisfied by *dcm*.
    """
    matched: list[BoundingBoxRule] = []
    for rule in rules:
        # Build a temporary Rule so we can reuse RuleEngine
        tmp = Rule(
            label=rule.name,
            filter_type=FilterType.BLACKLIST,  # arbitrary; not used
            predicates=rule.conditions,
        )
        if _rule_engine.evaluate_dataset(dcm, tmp):
            matched.append(rule)
            logger.debug("Bounding-box rule matched: %s", rule.name)
    return matched


def draw_boxes(
    image: np.ndarray,
    rules: list[BoundingBoxRule],
    dcm: Optional[Dataset] = None,
) -> np.ndarray:
    """Draw bounding boxes defined by *rules* onto *image*.

    Parameters
    ----------
    image : np.ndarray
        Pixel array (2-D grayscale or 3-D RGB/YBR).
    rules : list[BoundingBoxRule]
        Rules whose boxes should be drawn.  Each rule carries its own
        ``mode``, ``color``, and ``thickness``.
    dcm : Dataset, optional
        The dataset the pixels came from.  Supplies PhotometricInterpretation
        and BitsStored so a colour is written in the units this image
        actually uses -- without it MONOCHROME2 is assumed, which renders a
        MONOCHROME1 box inverted and a 12-bit-stored box over-bright.

    Returns
    -------
    np.ndarray
        A **copy** of *image* with boxes drawn.
    """
    result = image.copy()
    context = image_fill_context(dcm, result)
    height, width = result.shape[0], result.shape[1]

    for rule in rules:
        for box in rule.boxes:
            # Resolve before touching the array. Clamping with max()/min() and
            # slicing the result was defect #21: a negative x -- CTP's
            # right-edge anchor -- gave a negative right edge, numpy read it
            # as an offset from the end, and a 40x30 box at the bottom right
            # blanked two thirds of the image from the top left, silently.
            resolved = box.resolve(width, height)
            if resolved is None:
                # WARNING, not DEBUG: a box that draws nothing is coverage the
                # operator asked for and did not get.
                logger.warning(
                    "Rule %r: box (x=%d, y=%d, %dx%d) falls outside a %dx%d "
                    "frame and was not drawn",
                    rule.name, box.x, box.y, box.width, box.height, width, height,
                )
                continue

            x1, y1 = resolved.x, resolved.y
            x2, y2 = resolved.x + resolved.width, resolved.y + resolved.height

            if rule.mode == BoxMode.FILLED:
                _fill_rect(result, x1, y1, x2, y2, rule.color, context)
            else:
                _outline_rect(
                    result, x1, y1, x2, y2, rule.color, rule.thickness, context
                )

    return result


def box_audit_entries(
    matched: list[BoundingBoxRule],
    *,
    width: Optional[int] = None,
    height: Optional[int] = None,
) -> list[dict]:
    """One audit dict per drawn box, in rule then box order.

    Shared by :func:`evaluate_and_draw` and
    ``DICOMProcessor._apply_tag_based_boxes``, which had identical copies of
    this loop. The seven keys are read by ``audit/logger.py``, so they are a
    contract: don't reorder or rename without checking that writer.

    ⚠️ **Pass the frame size.** With *width* and *height* the entries carry the
    coordinates that were actually drawn, and a box falling outside the frame
    is omitted -- because it was not drawn either. Without them the rule's own
    numbers are recorded, which for an edge-anchored box (a negative ``x``,
    CTP's right-edge anchor) describes a rectangle that exists nowhere. An
    audit naming a region the run did not touch is worse than no audit: it is
    the record someone checks when asking whether PHI was covered.
    """
    entries: list[dict] = []
    for rule in matched:
        for box in rule.boxes:
            drawn = box
            if width is not None and height is not None:
                resolved = box.resolve(width, height)
                if resolved is None:
                    continue
                drawn = resolved
            entries.append({
                "rule_name": rule.name,
                "mode": rule.mode.value,
                "x": drawn.x,
                "y": drawn.y,
                "width": drawn.width,
                "height": drawn.height,
                "color": list(rule.color),
            })
    return entries


def evaluate_and_draw(
    dcm: Dataset,
    image: np.ndarray,
    rules: list[BoundingBoxRule],
) -> tuple[np.ndarray, list[dict]]:
    """Evaluate rules against *dcm* and draw matching boxes on *image*.

    ⚠️ **``DICOMProcessor`` does not call this**, and this docstring used to
    claim it did. That claim is how bug #15 survived three phases: bug #11's
    fix was applied here, while ``_apply_tag_based_boxes`` composed
    :func:`evaluate_rules`, :func:`draw_boxes` and :func:`box_audit_entries`
    itself -- and dropped the ``dcm`` argument on the way. It composes them
    because it has to loop frames, which this single-image helper cannot do.

    This is the convenience entry point for a caller with one image. The three
    functions it composes are the real surface.

    Parameters
    ----------
    dcm : Dataset
        DICOM dataset (used for tag evaluation only).
    image : np.ndarray
        Pixel array to draw on.
    rules : list[BoundingBoxRule]
        All candidate rules.

    Returns
    -------
    (modified_image, audit_entries)
        *modified_image* is a copy of *image* with boxes drawn.
        *audit_entries* is a list of dicts describing what was drawn, suitable
        for inclusion in the file audit log.
    """
    matched = evaluate_rules(dcm, rules)
    if not matched:
        return image, []

    modified = draw_boxes(image, matched, dcm)
    audit_entries = box_audit_entries(
        matched, width=image.shape[1], height=image.shape[0])

    logger.info(
        "Applied %d bounding-box rule(s), drew %d box(es)",
        len(matched),
        len(audit_entries),
    )
    return modified, audit_entries


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _fill_rect(
    image: np.ndarray,
    x1: int,
    y1: int,
    x2: int,
    y2: int,
    color: tuple,
    context: Optional[dict] = None,
) -> None:
    """Fill a rectangular region in-place, in the image's own pixel space."""
    value = resolve_for(color, image, context)
    if len(image.shape) == 3:
        # Multi-channel (RGB / YBR)
        image[y1:y2, x1:x2, :] = value[:image.shape[2]]
    else:
        image[y1:y2, x1:x2] = value


def _outline_rect(
    image: np.ndarray,
    x1: int,
    y1: int,
    x2: int,
    y2: int,
    color: tuple,
    thickness: int,
    context: Optional[dict] = None,
) -> None:
    """Draw a rectangle outline using OpenCV."""
    value = resolve_for(color, image, context)
    draw_color = value if len(image.shape) == 2 else tuple(value[:3])
    cv2.rectangle(image, (x1, y1), (x2, y2), draw_color, thickness)


def _parse_rule_entry(entry: dict) -> BoundingBoxRule:
    """Parse a single JSON rule object into a :class:`BoundingBoxRule`."""
    name = entry.get("name", "unnamed")

    # --- conditions ---------------------------------------------------------
    raw_conditions = entry.get("conditions", [])
    conditions: list[list[PredicateComparison]] = []
    for group in raw_conditions:
        if not isinstance(group, list):
            # Flat list of predicates → treat as a single AND-group
            group = [group]
        and_group: list[PredicateComparison] = []
        for pred in group:
            and_group.append(
                PredicateComparison(
                    operator=pred["operator"],
                    tag_name=pred["tag"],
                    value=pred.get("value"),
                )
            )
        conditions.append(and_group)

    # --- boxes --------------------------------------------------------------
    raw_boxes = entry.get("boxes", [])
    boxes = [
        Coordinate(x=b["x"], y=b["y"], width=b["width"], height=b["height"])
        for b in raw_boxes
    ]

    # --- mode / color / thickness -------------------------------------------
    mode_str = entry.get("mode", "filled").lower()
    mode = BoxMode.FILLED if mode_str == "filled" else BoxMode.OUTLINE

    color_raw = entry.get("color", [0, 0, 0])
    color = tuple(color_raw) if isinstance(color_raw, list) else (0, 0, 0)

    thickness = int(entry.get("thickness", 2))

    return BoundingBoxRule(
        name=name,
        conditions=conditions,
        boxes=boxes,
        mode=mode,
        color=color,
        thickness=thickness,
    )
