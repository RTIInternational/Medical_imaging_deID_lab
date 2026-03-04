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

import cv2
import numpy as np
from pydicom.dataset import Dataset

from deid_lab.recipe.engine import RuleEngine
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
) -> np.ndarray:
    """Draw bounding boxes defined by *rules* onto *image*.

    Parameters
    ----------
    image : np.ndarray
        Pixel array (2-D grayscale or 3-D RGB/BGR).
    rules : list[BoundingBoxRule]
        Rules whose boxes should be drawn.  Each rule carries its own
        ``mode``, ``color``, and ``thickness``.

    Returns
    -------
    np.ndarray
        A **copy** of *image* with boxes drawn.
    """
    result = image.copy()

    for rule in rules:
        for box in rule.boxes:
            x1 = max(0, box.x)
            y1 = max(0, box.y)
            x2 = min(result.shape[1], box.x + box.width)
            y2 = min(result.shape[0], box.y + box.height)

            if rule.mode == BoxMode.FILLED:
                _fill_rect(result, x1, y1, x2, y2, rule.color)
            else:
                _outline_rect(result, x1, y1, x2, y2, rule.color, rule.thickness)

    return result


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

    modified = draw_boxes(image, matched)

    audit_entries: list[dict] = []
    for rule in matched:
        for box in rule.boxes:
            audit_entries.append(
                {
                    "rule_name": rule.name,
                    "mode": rule.mode.value,
                    "x": box.x,
                    "y": box.y,
                    "width": box.width,
                    "height": box.height,
                    "color": list(rule.color),
                }
            )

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
) -> None:
    """Fill a rectangular region in-place."""
    if len(image.shape) == 3:
        # Multi-channel (RGB / BGR)
        image[y1:y2, x1:x2, :] = color[:image.shape[2]]
    else:
        # Grayscale — use the first channel value or luminance
        if isinstance(color, (list, tuple)) and len(color) >= 3:
            lum = int(0.299 * color[0] + 0.587 * color[1] + 0.114 * color[2])
        else:
            lum = int(color) if not isinstance(color, (list, tuple)) else int(color[0])
        image[y1:y2, x1:x2] = lum


def _outline_rect(
    image: np.ndarray,
    x1: int,
    y1: int,
    x2: int,
    y2: int,
    color: tuple,
    thickness: int,
) -> None:
    """Draw a rectangle outline using OpenCV."""
    if len(image.shape) == 2:
        # Grayscale — convert colour to luminance scalar
        if isinstance(color, (list, tuple)) and len(color) >= 3:
            draw_color = int(0.299 * color[0] + 0.587 * color[1] + 0.114 * color[2])
        else:
            draw_color = int(color) if not isinstance(color, (list, tuple)) else int(color[0])
    else:
        draw_color = tuple(int(c) for c in color[:3])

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
