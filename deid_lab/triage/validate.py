"""Check a bounding-box rule against a real file before trusting it.

A box that misses by twenty pixels looks exactly like a box that works: the
run reports success, the audit lists a redacted region, and the text is still
on the image. The only way to tell them apart is to ask what the box actually
covers, on a file it is supposed to cover it on.

Three outcomes per rule, and the middle one is why this module exists:

- **covered** -- OCR text wholly inside the box. What the rule is for.
- **grazed** -- text that overlaps the box without being inside it, or sits
  within a margin of its edge. **A near miss, and the failure that looks like
  success.**
- **uncovered** -- text no box touches. Fine when OCR classifies it; the
  problem when it does not.

⚠️ Everything here is measured against **text OCR read**. A box that covers
burned-in text the OCR never detected reports as covering nothing, and a box
that covers nothing may still be doing its job. The render is the arbiter.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

from deid_lab.types import BoundingBoxRule, Coordinate

logger = logging.getLogger(__name__)

#: A box this far from text is treated as a near miss rather than a clean one.
#: 20px is roughly the height of a line of overlay text on a 1000px frame --
#: the distance at which "it looks right" and "it misses" are indistinguishable
#: by eye on a thumbnail.
DEFAULT_MARGIN = 20


def _rect(box) -> Tuple[int, int, int, int]:
    return int(box.x), int(box.y), int(box.x) + int(box.width), int(box.y) + int(box.height)


def _contains(outer, inner) -> bool:
    ax0, ay0, ax1, ay1 = _rect(outer)
    bx0, by0, bx1, by1 = _rect(inner)
    return ax0 <= bx0 and ay0 <= by0 and ax1 >= bx1 and ay1 >= by1


def _overlaps(a, b, margin: int = 0) -> bool:
    ax0, ay0, ax1, ay1 = _rect(a)
    bx0, by0, bx1, by1 = _rect(b)
    return not (ax1 + margin <= bx0 or bx1 + margin <= ax0
                or ay1 + margin <= by0 or by1 + margin <= ay0)


@dataclass
class BoxCoverage:
    """What one resolved box actually covers on one frame."""

    box: Coordinate
    #: The box as the rule wrote it, which differs when it is edge-anchored.
    declared: Coordinate
    covered: List[str] = field(default_factory=list)
    grazed: List[str] = field(default_factory=list)

    @property
    def is_empty(self) -> bool:
        """Covers no text OCR read. Suspicious, not necessarily wrong."""
        return not self.covered and not self.grazed

    @property
    def has_near_miss(self) -> bool:
        return bool(self.grazed)


@dataclass
class RuleCoverage:
    """One rule's verdict on one frame."""

    rule_name: str
    matched: bool
    boxes: List[BoxCoverage] = field(default_factory=list)
    #: Boxes that resolved to nothing on this frame -- off the image entirely.
    unresolvable: List[Coordinate] = field(default_factory=list)

    @property
    def covered(self) -> List[str]:
        return [t for b in self.boxes for t in b.covered]

    @property
    def grazed(self) -> List[str]:
        return [t for b in self.boxes for t in b.grazed]

    @property
    def problems(self) -> List[str]:
        """Human-readable reasons to look at the render before using this rule."""
        out: List[str] = []
        if not self.matched:
            return ["does not match this file"]
        if self.unresolvable:
            out.append(f"{len(self.unresolvable)} box(es) fall outside the frame")
        near = sum(1 for b in self.boxes if b.has_near_miss)
        if near:
            out.append(f"{near} box(es) NEARLY MISS text -- check the render")
        empty = sum(1 for b in self.boxes if b.is_empty)
        if empty:
            out.append(f"{empty} box(es) cover no detected text")
        return out


@dataclass
class CoverageReport:
    """Every rule against one frame, plus what nothing covered."""

    frame_width: int
    frame_height: int
    rules: List[RuleCoverage] = field(default_factory=list)
    #: Text no box touched, split by whether the classifier would catch it.
    uncovered_pii: List[str] = field(default_factory=list)
    uncovered_text: List[str] = field(default_factory=list)

    @property
    def clean(self) -> bool:
        """No rule has a problem worth reading the render for.

        Deliberately **not** "the file is safe" -- ``uncovered_text`` can be
        full of PHI the classifier did not name, and text OCR never read is
        invisible to all of this.
        """
        return not any(r.problems for r in self.rules if r.matched)


def check_rule_coverage(
    rules: Sequence[BoundingBoxRule],
    text_boxes: Sequence,
    frame_shape: Tuple[int, ...],
    *,
    matched_names: Optional[Sequence[str]] = None,
    margin: int = DEFAULT_MARGIN,
) -> CoverageReport:
    """Report what *rules* cover of *text_boxes* on a frame of *frame_shape*.

    *matched_names* is the subset of rule names whose conditions matched the
    dataset -- from :func:`~deid_lab.redaction.tag_based_boxes.evaluate_rules`.
    Passing it keeps the two questions apart: a rule can be written correctly
    and simply not apply to this file, which is not a fault in the rule.
    Omitting it treats every rule as matching.
    """
    height, width = int(frame_shape[0]), int(frame_shape[1])
    report = CoverageReport(frame_width=width, frame_height=height)
    names = None if matched_names is None else set(matched_names)

    claimed: List[int] = []

    for rule in rules:
        matched = names is None or rule.name in names
        coverage = RuleCoverage(rule_name=rule.name, matched=matched)
        report.rules.append(coverage)
        if not matched:
            continue

        for declared in rule.boxes:
            resolved = declared.resolve(width, height)
            if resolved is None:
                coverage.unresolvable.append(declared)
                continue
            entry = BoxCoverage(box=resolved, declared=declared)
            for index, tb in enumerate(text_boxes):
                text = (getattr(tb, "text", "") or "").strip()
                if not text:
                    continue
                if _contains(resolved, tb):
                    entry.covered.append(text)
                    claimed.append(index)
                elif _overlaps(resolved, tb, margin):
                    # Overlapping-but-not-contained is the dangerous case: the
                    # box clips the text and leaves the rest legible.
                    entry.grazed.append(text)
                    claimed.append(index)
            coverage.boxes.append(entry)

    seen = set(claimed)
    for index, tb in enumerate(text_boxes):
        if index in seen:
            continue
        text = (getattr(tb, "text", "") or "").strip()
        if not text:
            continue
        if getattr(tb, "pii_type", None):
            report.uncovered_pii.append(text)
        else:
            report.uncovered_text.append(text)

    return report


def format_report(report: CoverageReport) -> str:
    """A terminal summary. The render is still the arbiter."""
    lines = [f"frame {report.frame_width}x{report.frame_height}"]
    for rule in report.rules:
        if not rule.matched:
            lines.append(f"  [ -- ] {rule.rule_name}: does not match this file")
            continue
        flag = "OK  " if not rule.problems else "LOOK"
        lines.append(f"  [{flag}] {rule.rule_name}")
        for box in rule.boxes:
            where = (f"({box.box.x},{box.box.y}) {box.box.width}x{box.box.height}")
            if box.declared.is_edge_anchored:
                where += (f"  <- declared ({box.declared.x},{box.declared.y}), "
                          f"edge-anchored")
            lines.append(f"         {where}")
            if box.covered:
                lines.append(f"           covers : {', '.join(box.covered[:6])}")
            if box.grazed:
                lines.append(f"           GRAZES : {', '.join(box.grazed[:6])}"
                             f"   <- clipped, not covered")
            if box.is_empty:
                lines.append("           covers no detected text")
        for declared in rule.unresolvable:
            lines.append(f"         ({declared.x},{declared.y}) "
                         f"{declared.width}x{declared.height}  <- OUTSIDE THE FRAME")
    if report.uncovered_pii:
        lines.append(f"  classified as PII and not in any box "
                     f"({len(report.uncovered_pii)}): "
                     f"{', '.join(report.uncovered_pii[:8])}")
    lines.append(f"  read but unclassified and not in any box: "
                 f"{len(report.uncovered_text)}")
    return "\n".join(lines)
