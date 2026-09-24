"""Turn boxes on a picture into a bounding-box rule you can actually load.

The step this exists to remove is the arithmetic between "I can see the banner
is there" and a working rule. The output is the JSON that
:func:`deid_lab.redaction.tag_based_boxes.load_rules_from_json` reads, so the
path from triage to redaction is paste, not transcription.

⚠️ **These are candidates, not answers.** The clustering merges boxes that sit
near each other, which is right for a banner and wrong for two unrelated
fields that happen to be adjacent. Render the rule back over the image before
trusting it: a box that misses by twenty pixels looks exactly like a box that
works.
"""
from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

from deid_lab.triage.grouping import MISSING as _MISSING
from deid_lab.types import Coordinate

logger = logging.getLogger(__name__)

#: How the group's key fields become predicates. Anything not named here is
#: left out of the stub -- a predicate the operator did not ask for is a
#: predicate that silently narrows the rule, which is the recipe's own failure
#: mode (see the fifteen ``||`` rules).
_PREDICATE_OPERATORS: Dict[str, str] = {
    "Manufacturer": "contains",
    "ManufacturerModelName": "contains",
    "Modality": "equals",
    "Rows": "equals",
    "Columns": "equals",
    "PhotometricInterpretation": "equals",
}


@dataclass
class BoxCandidate:
    """A proposed rectangle and the text that fell inside it."""

    x: int
    y: int
    width: int
    height: int
    texts: List[str] = field(default_factory=list)
    #: How many of the sampled files contributed a box to this cluster.
    files: int = 1

    def as_coordinate(self) -> Coordinate:
        return Coordinate(x=self.x, y=self.y, width=self.width, height=self.height)

    def as_json(self) -> Dict[str, int]:
        return {"x": self.x, "y": self.y, "width": self.width, "height": self.height}


def _rects_touch(a: Tuple[int, int, int, int], b: Tuple[int, int, int, int],
                 gap: int) -> bool:
    ax0, ay0, ax1, ay1 = a
    bx0, by0, bx1, by1 = b
    return not (ax1 + gap < bx0 or bx1 + gap < ax0
                or ay1 + gap < by0 or by1 + gap < ay0)


def cluster_boxes(
    boxes: Sequence,
    *,
    gap: int = 12,
    pad: int = 2,
    texts: Optional[Sequence[str]] = None,
) -> List[BoxCandidate]:
    """Merge boxes that touch or sit within *gap* pixels into covering rectangles.

    Iterates to a fixed point, so a chain of three boxes merges into one even
    when the first and last do not touch -- which is what a line of text is.
    On the Philips form screen this turns the split date of birth
    (``04``, ``20``, ``1996``, three boxes) into one rectangle, which is the
    shape a rule needs.

    *gap* is the whole behaviour of this function: too small and a line
    fragments, too large and the banner swallows the image. 12px suits the
    ~1000px-wide frames this was written against; scale it with the frame.
    """
    rects: List[Tuple[int, int, int, int]] = []
    labels: List[List[str]] = []
    for i, b in enumerate(boxes):
        x, y = int(b.x), int(b.y)
        rects.append((x, y, x + int(b.width), y + int(b.height)))
        if texts is not None:
            labels.append([texts[i]] if i < len(texts) else [])
        else:
            labels.append([str(getattr(b, "text", "") or "")])

    merged = True
    while merged:
        merged = False
        for i in range(len(rects)):
            if rects[i] is None:
                continue
            for j in range(i + 1, len(rects)):
                if rects[j] is None:
                    continue
                if _rects_touch(rects[i], rects[j], gap):
                    a, b = rects[i], rects[j]
                    rects[i] = (min(a[0], b[0]), min(a[1], b[1]),
                                max(a[2], b[2]), max(a[3], b[3]))
                    labels[i] = labels[i] + labels[j]
                    rects[j] = None
                    labels[j] = []
                    merged = True

    out: List[BoxCandidate] = []
    for rect, label in zip(rects, labels):
        if rect is None:
            continue
        x0, y0, x1, y1 = rect
        out.append(BoxCandidate(
            x=max(0, x0 - pad),
            y=max(0, y0 - pad),
            width=(x1 - x0) + 2 * pad,
            height=(y1 - y0) + 2 * pad,
            texts=[t for t in label if t],
        ))
    out.sort(key=lambda c: (c.y, c.x))
    return out


def predicates_for_key(key_fields: Dict[str, str]) -> List[List[Dict[str, str]]]:
    """Build one AND-group of predicates from a layout key.

    Only the fields in :data:`_PREDICATE_OPERATORS` with a real value are used.
    A missing value is skipped rather than turned into ``missing X``: a stub
    that asserts absence is a stub that will match files nobody looked at.
    """
    group = [
        {"operator": op, "tag": tag, "value": key_fields[tag]}
        for tag, op in _PREDICATE_OPERATORS.items()
        if key_fields.get(tag) not in (None, "", _MISSING)
    ]
    return [group] if group else []


def rule_for_group(
    name: str,
    key_fields: Dict[str, str],
    candidates: Iterable[BoxCandidate],
    *,
    mode: str = "filled",
    color: Sequence[int] = (0, 0, 0),
) -> Dict:
    """Build one JSON rule entry for a layout.

    ⚠️ ``color`` is an RGB triple and defaults to black, which is **not** black
    on MONOCHROME1 -- there 0 is white. The drawing path resolves the fill for
    the photometric interpretation (Phase 5g's ``resolve_for``), so the default
    is right for the common case; a MONOCHROME1 layout is worth checking on the
    render before the rule is used.
    """
    boxes = [c.as_json() for c in candidates]
    rule: Dict = {
        "name": name,
        "conditions": predicates_for_key(key_fields),
        "boxes": boxes,
        "mode": mode,
        "color": list(color),
    }
    if not rule["conditions"]:
        # A rule with no conditions matches every file by the engine's own
        # `len(predicates) == 0` branch. Emitting one would hand the operator a
        # rule that blacks out a rectangle on the entire batch.
        logger.warning(
            "Layout %r produced no usable predicates; the emitted rule would "
            "match every file. Add conditions before using it.", name)
        rule["_warning"] = (
            "NO CONDITIONS -- this rule would match every file. "
            "Add conditions before use."
        )
    return rule


def rules_from_recipe(recipe, *, only_with_coordinates: bool = True) -> List[Dict]:
    """Convert a parsed recipe's coordinate-carrying rules to box-rule JSON.

    For carrying the CTP template's regions across into the bounding-box path
    without retyping 105 rectangles.

    ⚠️ **Six of those 105 rules are narrowed by the parser's missing ``||``
    support** and will convert with fewer alternatives than the recipe text
    says. Measured, so the cost is known and small: the ``||`` forms cluster in
    ``LABEL`` blocks that carry no coordinates -- ``Burned In Annotation`` among
    them -- so 99 convert faithfully. ``recipe/conformance.py`` names the
    affected rules; read those six against the recipe text by hand. This
    function cannot detect the narrowing, because by the time it sees a rule
    the alternatives are already gone.

    The filter type is **not** carried over. A bounding-box rule draws boxes;
    it has no whitelist/graylist/blacklist semantics, and pretending otherwise
    would imply a precedence that nothing implements.
    """
    out: List[Dict] = []
    for rule in getattr(recipe, "rules", []):
        boxes = list(getattr(rule, "pixel_redaction", []) or [])
        if only_with_coordinates and not boxes:
            continue
        conditions = [
            [
                {"operator": p.operator, "tag": p.tag_name,
                 **({"value": p.value} if p.value is not None else {})}
                for p in group
            ]
            for group in getattr(rule, "predicates", [])
        ]
        entry: Dict = {
            "name": rule.label,
            "conditions": conditions,
            "boxes": [{"x": b.x, "y": b.y, "width": b.width, "height": b.height}
                      for b in boxes],
            "mode": "filled",
            "color": [0, 0, 0],
        }
        if not conditions:
            logger.warning(
                "Recipe rule %r has no predicates; as a box rule it would match "
                "every file.", rule.label)
            entry["_warning"] = (
                "NO CONDITIONS -- this rule would match every file. "
                "Add conditions before use."
            )
        out.append(entry)
    logger.info("Converted %d recipe rule(s) to bounding-box rules", len(out))
    return out


def write_rules_json(path, rules: Sequence[Dict]) -> str:
    """Write *rules* as the JSON array ``load_rules_from_json`` expects."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(list(rules), indent=2), encoding="utf-8")
    logger.info("Wrote %d candidate rule(s) to %s", len(rules), target)
    return str(target)
