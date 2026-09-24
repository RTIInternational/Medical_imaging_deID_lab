"""Characterisation of ``deid_lab.redaction.tag_based_boxes``.

This module had **no test coverage at all** before Phase 2, which is why
bug #2 (the 8-bit luminance model) survived in it. These tests pin what the
module does today so the fill work in 2b has a safety net, and they cover
the parts 2b does not change: JSON loading, rule evaluation, box geometry
and the audit entries.

Written against the module's public surface -- ``load_rules_from_json``,
``evaluate_rules``, ``draw_boxes``, ``evaluate_and_draw`` -- rather than its
internals, so the fill rework is free to move ``_fill_rect``.
"""
from __future__ import annotations

import json

import numpy as np
import pytest
from pydicom.dataset import Dataset

from deid_lab.redaction.tag_based_boxes import (
    draw_boxes,
    evaluate_and_draw,
    evaluate_rules,
    load_rules_from_json,
)
from deid_lab.types import BoundingBoxRule, BoxMode, Coordinate, PredicateComparison


def rule(
    *,
    name="test rule",
    conditions=None,
    boxes=((0, 0, 10, 10),),
    mode=BoxMode.FILLED,
    color=(0, 0, 0),
    thickness=2,
) -> BoundingBoxRule:
    """Build a BoundingBoxRule from terse tuples."""
    return BoundingBoxRule(
        name=name,
        conditions=conditions if conditions is not None else [],
        boxes=[Coordinate(x=x, y=y, width=w, height=h) for x, y, w, h in boxes],
        mode=mode,
        color=color,
        thickness=thickness,
    )


def predicate(operator, tag, value=None) -> PredicateComparison:
    return PredicateComparison(operator=operator, tag_name=tag, value=value)


def dataset(**tags) -> Dataset:
    ds = Dataset()
    for key, value in tags.items():
        setattr(ds, key, value)
    return ds


# ───────────────────────────────────────────────────────────────────────────
# JSON loading
# ───────────────────────────────────────────────────────────────────────────
class TestLoadRulesFromJson:
    def test_loads_a_well_formed_rule(self, tmp_path):
        path = tmp_path / "rules.json"
        path.write_text(json.dumps([{
            "name": "GE US banner",
            "conditions": [[
                {"operator": "contains", "tag": "Manufacturer", "value": "GE"},
                {"operator": "equals", "tag": "Modality", "value": "US"},
            ]],
            "boxes": [{"x": 0, "y": 0, "width": 500, "height": 60}],
            "mode": "filled",
            "color": [0, 0, 0],
            "thickness": 2,
        }]))

        rules = load_rules_from_json(path)

        assert len(rules) == 1
        assert rules[0].name == "GE US banner"
        assert rules[0].mode == BoxMode.FILLED
        assert len(rules[0].conditions) == 1
        assert len(rules[0].conditions[0]) == 2, "one AND-group of two predicates"

    def test_defaults_are_filled_black_thickness_two(self, tmp_path):
        path = tmp_path / "rules.json"
        path.write_text(json.dumps([{"name": "bare", "boxes": []}]))

        loaded = load_rules_from_json(path)[0]

        assert loaded.mode == BoxMode.FILLED
        assert loaded.color == (0, 0, 0)
        assert loaded.thickness == 2

    def test_a_flat_predicate_becomes_a_single_and_group(self, tmp_path):
        """A condition that is not wrapped in a list is treated as one group."""
        path = tmp_path / "rules.json"
        path.write_text(json.dumps([{
            "name": "flat",
            "conditions": [{"operator": "missing", "tag": "Manufacturer"}],
            "boxes": [],
        }]))

        loaded = load_rules_from_json(path)[0]

        assert len(loaded.conditions) == 1
        assert len(loaded.conditions[0]) == 1

    def test_a_malformed_entry_is_skipped_and_the_rest_survive(self, tmp_path):
        """Per-entry failure is logged and skipped -- it does not abort the load.

        Note the file still loads "successfully": a typo'd rule silently
        protects nothing, which is the same failure shape as a typo'd REMOVE
        pattern.
        """
        path = tmp_path / "rules.json"
        path.write_text(json.dumps([
            {"name": "broken", "conditions": [[{"tag": "Manufacturer"}]]},  # no operator
            {"name": "good", "boxes": [{"x": 1, "y": 2, "width": 3, "height": 4}]},
        ]))

        rules = load_rules_from_json(path)

        assert [r.name for r in rules] == ["good"]

    def test_top_level_must_be_an_array(self, tmp_path):
        path = tmp_path / "rules.json"
        path.write_text(json.dumps({"name": "not a list"}))

        with pytest.raises(ValueError, match="array"):
            load_rules_from_json(path)

    def test_missing_file_raises(self, tmp_path):
        with pytest.raises(FileNotFoundError):
            load_rules_from_json(tmp_path / "nope.json")


# ───────────────────────────────────────────────────────────────────────────
# Rule evaluation
# ───────────────────────────────────────────────────────────────────────────
class TestEvaluateRules:
    def test_and_group_requires_every_predicate(self):
        ds = dataset(Manufacturer="GE MEDICAL", Modality="US")
        both = rule(conditions=[[
            predicate("contains", "Manufacturer", "GE"),
            predicate("equals", "Modality", "US"),
        ]])
        one_wrong = rule(conditions=[[
            predicate("contains", "Manufacturer", "GE"),
            predicate("equals", "Modality", "CT"),
        ]])

        assert evaluate_rules(ds, [both]) == [both]
        assert evaluate_rules(ds, [one_wrong]) == []

    def test_groups_are_or_ed(self):
        ds = dataset(Manufacturer="SIEMENS", Modality="US")
        either = rule(conditions=[
            [predicate("contains", "Manufacturer", "GE")],
            [predicate("equals", "Modality", "US")],
        ])

        assert evaluate_rules(ds, [either]) == [either]

    def test_missing_and_empty_operators(self):
        ds = dataset(Manufacturer="", Modality="US")
        is_missing = rule(conditions=[[predicate("missing", "InstitutionName")]])
        is_empty = rule(conditions=[[predicate("empty", "Manufacturer")]])

        assert evaluate_rules(ds, [is_missing, is_empty]) == [is_missing, is_empty]

    def test_pipe_separated_alternatives_in_equals(self):
        ds = dataset(Modality="US")
        alt = rule(conditions=[[predicate("equals", "Modality", "CT|US|MR")]])

        assert evaluate_rules(ds, [alt]) == [alt]

    def test_a_rule_with_no_conditions_matches_every_dataset(self):
        """RuleEngine.evaluate_dataset ends ``return len(rule.predicates) == 0``.

        So a bounding-box rule whose ``conditions`` are absent or were dropped
        during parsing draws its boxes on *every* file. Pinned as a defect:
        the same engine behaviour is listed as a Phase 6 hazard for recipe
        filters, and it reaches tag-based boxes by the same route.
        """
        ds = dataset(Manufacturer="ANYTHING")
        unconditional = rule(conditions=[])

        assert evaluate_rules(ds, [unconditional]) == [unconditional]

    def test_unknown_tag_does_not_raise(self):
        ds = dataset(Modality="US")
        bogus = rule(conditions=[[predicate("contains", "NoSuchTagName", "x")]])

        assert evaluate_rules(ds, [bogus]) == []


# ───────────────────────────────────────────────────────────────────────────
# Geometry
# ───────────────────────────────────────────────────────────────────────────
class TestDrawBoxesGeometry:
    def test_returns_a_copy_and_leaves_the_input_untouched(self):
        image = np.zeros((20, 20), dtype=np.uint8)
        result = draw_boxes(image, [rule(boxes=((0, 0, 5, 5),), color=(255, 255, 255))])

        assert result is not image
        assert image.max() == 0, "input array unmodified"

    def test_filled_box_covers_exactly_its_rectangle(self):
        image = np.zeros((20, 20), dtype=np.uint8)
        result = draw_boxes(
            image, [rule(boxes=((2, 3, 4, 5),), color=(255, 255, 255))]
        )

        # x=2,y=3,w=4,h=5 -> rows 3:8, cols 2:6
        assert (result[3:8, 2:6] != 0).all()
        assert result[0:3, :].max() == 0, "nothing above"
        assert result[8:, :].max() == 0, "nothing below"
        assert result[:, 0:2].max() == 0, "nothing left"
        assert result[:, 6:].max() == 0, "nothing right"

    def test_oversized_box_is_clipped_to_the_image_bounds(self):
        image = np.zeros((10, 10), dtype=np.uint8)
        result = draw_boxes(
            image, [rule(boxes=((0, 0, 100, 100),), color=(255, 255, 255))]
        )

        assert (result != 0).all(), "clipped to the whole image, no IndexError"

    def test_negative_origin_is_an_edge_anchor_not_a_clamp(self):
        """Rewritten in Phase 6b: this asserted the old meaning of a negative.

        It used to pass ``(-5, -5, 100, 100)`` and expect the whole 10x10 image
        to fill, on the reading that a negative coordinate clamps to zero. CTP
        defines it as an anchor to the far edge -- ``-5`` is five pixels in
        from the right -- so the box starts at (5, 5) and only the bottom-right
        quadrant is covered.

        The old reading was not merely a different convention, it was
        defect #21: ``max(0, x)`` with ``min(w, x + width)`` produced a
        *negative* right edge whenever the box was small, and numpy read that
        as an offset from the end. On a 200x100 frame the CTP box
        ``(-50, -60, 40, 30)`` blanked 13,300 pixels from the top left instead
        of 1,200 at the bottom right. This case happened to survive it because
        ``width=100`` is larger than the image.
        """
        image = np.zeros((10, 10), dtype=np.uint8)
        result = draw_boxes(
            image, [rule(boxes=((-5, -5, 100, 100),), color=(255, 255, 255))]
        )

        assert (result[5:, 5:] != 0).all(), "the anchored corner is filled"
        assert result[:5, :].max() == 0, "nothing above it"
        assert result[:, :5].max() == 0, "nothing left of it"

    def test_outline_mode_leaves_the_interior_alone(self):
        image = np.zeros((40, 40), dtype=np.uint8)
        result = draw_boxes(
            image,
            [rule(boxes=((5, 5, 30, 30),), mode=BoxMode.OUTLINE,
                  color=(255, 255, 255), thickness=1)],
        )

        assert result[5, 5] != 0, "border drawn"
        assert result[20, 20] == 0, "interior untouched"

    def test_multiple_rules_and_boxes_all_draw(self):
        image = np.zeros((30, 30), dtype=np.uint8)
        result = draw_boxes(image, [
            rule(name="a", boxes=((0, 0, 5, 5), (10, 10, 5, 5)), color=(255, 255, 255)),
            rule(name="b", boxes=((20, 20, 5, 5),), color=(255, 255, 255)),
        ])

        assert (result[0:5, 0:5] != 0).all()
        assert (result[10:15, 10:15] != 0).all()
        assert (result[20:25, 20:25] != 0).all()


# ───────────────────────────────────────────────────────────────────────────
# evaluate_and_draw
# ───────────────────────────────────────────────────────────────────────────
class TestEvaluateAndDraw:
    def test_no_match_returns_the_original_array_object(self):
        ds = dataset(Modality="CT")
        image = np.zeros((10, 10), dtype=np.uint8)

        result, audit = evaluate_and_draw(
            ds, image, [rule(conditions=[[predicate("equals", "Modality", "US")]])]
        )

        assert result is image, "not even copied when nothing matches"
        assert audit == []

    def test_audit_entry_per_box_carries_geometry_and_colour(self):
        ds = dataset(Modality="US")
        image = np.zeros((40, 40), dtype=np.uint8)
        matching = rule(
            name="banner",
            conditions=[[predicate("equals", "Modality", "US")]],
            boxes=((1, 2, 3, 4), (5, 6, 7, 8)),
            color=(0, 0, 0),
        )

        _result, audit = evaluate_and_draw(ds, image, [matching])

        assert audit == [
            {"rule_name": "banner", "mode": "filled",
             "x": 1, "y": 2, "width": 3, "height": 4, "color": [0, 0, 0]},
            {"rule_name": "banner", "mode": "filled",
             "x": 5, "y": 6, "width": 7, "height": 8, "color": [0, 0, 0]},
        ]

    def test_only_matching_rules_are_drawn_and_audited(self):
        ds = dataset(Modality="US")
        image = np.zeros((40, 40), dtype=np.uint8)

        _result, audit = evaluate_and_draw(ds, image, [
            rule(name="hit", conditions=[[predicate("equals", "Modality", "US")]],
                 boxes=((0, 0, 5, 5),)),
            rule(name="miss", conditions=[[predicate("equals", "Modality", "CT")]],
                 boxes=((0, 0, 5, 5),)),
        ])

        assert [e["rule_name"] for e in audit] == ["hit"]
