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
from deid_lab.redaction.fill import image_fill_context, resolve_rgb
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

    for rule in rules:
        for box in rule.boxes:
            x1 = max(0, box.x)
            y1 = max(0, box.y)
            x2 = min(result.shape[1], box.x + box.width)
            y2 = min(result.shape[0], box.y + box.height)

            if rule.mode == BoxMode.FILLED:
                _fill_rect(result, x1, y1, x2, y2, rule.color, context)
            else:
                _outline_rect(
                    result, x1, y1, x2, y2, rule.color, rule.thickness, context
                )

    return result


def box_audit_entries(matched: list[BoundingBoxRule]) -> list[dict]:
    """One audit dict per drawn box, in rule then box order.

    Shared by :func:`evaluate_and_draw` and
    ``DICOMProcessor._apply_tag_based_boxes``, which had identical copies of
    this loop. The keys are read by ``audit/logger.py``, so they are a
    contract: don't reorder or rename without checking that writer.
    """
    return [
        {
            "rule_name": rule.name,
            "mode": rule.mode.value,
            "x": box.x,
            "y": box.y,
            "width": box.width,
            "height": box.height,
            "color": list(rule.color),
        }
        for rule in matched
        for box in rule.boxes
    ]


def evaluate_and_draw(
    dcm: Dataset,
    image: np.ndarray,
    rules: list[BoundingBoxRule],
) -> tuple[np.ndarray, list[dict]]:
    """Evaluate rules against *dcm* and draw matching boxes on *image*.

    This is the main entry point used by :class:`DICOMProcessor`.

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
    audit_entries = box_audit_entries(matched)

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
    value = _resolve(color, image, context)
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
    value = _resolve(color, image, context)
    draw_color = value if len(image.shape) == 2 else tuple(value[:3])
    cv2.rectangle(image, (x1, y1), (x2, y2), draw_color, thickness)


def _resolve(color, image: np.ndarray, context: Optional[dict]):
    """Map *color* into *image*'s pixel space.

    *context* comes from :func:`~deid_lab.redaction.fill.image_fill_context`
    and carries the photometric interpretation and BitsStored.  Without it
    the array alone is used, which assumes MONOCHROME2 -- adequate for a
    direct caller, but :func:`evaluate_and_draw` always has the dataset and
    passes it.
    """
    resolved = image_fill_context(None, image) if context is None else dict(context)
    resolved["dtype"] = image.dtype
    return resolve_rgb(color, **resolved)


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
