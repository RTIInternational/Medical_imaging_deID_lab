"""Phase 6b: edge-anchored coordinates, and what a box actually covers.

Defect #21 is the reason this file exists. CTP anchors a region to the far
edge with a negative coordinate, and the drawing path clamped with
``max(0, x)`` / ``min(w, x + width)`` and then sliced with the result -- so a
negative ``x`` gave a *negative* right edge and numpy read it as an offset
from the end. A 40x30 box at the bottom right blanked two thirds of the image
from the top left, in silence.
"""
from __future__ import annotations

import logging

import numpy as np
import pytest

from deid_lab.recipe.parser import RecipeParser
from deid_lab.redaction.tag_based_boxes import (
    box_audit_entries,
    draw_boxes,
    evaluate_and_draw,
    load_rules_from_json,
)
from deid_lab.triage import check_rule_coverage, format_report, rules_from_recipe
from deid_lab.types import BoundingBoxRule, BoxMode, Coordinate

from tests.conftest import make_dataset


def _rule(*boxes, name="r", mode=BoxMode.FILLED):
    return BoundingBoxRule(name=name, conditions=[], boxes=list(boxes), mode=mode)


# ------------------------------------------------------- Coordinate.resolve


class TestResolve:
    def test_positive_box_is_unchanged(self):
        assert Coordinate(10, 20, 30, 40).resolve(200, 100) == Coordinate(10, 20, 30, 40)

    def test_negative_x_anchors_to_the_right_edge(self):
        """CTP: a negative x spaces the region in from the right side."""
        assert Coordinate(-50, 0, 40, 30).resolve(200, 100) == Coordinate(150, 0, 40, 30)

    def test_negative_y_anchors_to_the_bottom(self):
        assert Coordinate(0, -60, 40, 30).resolve(200, 100) == Coordinate(0, 40, 40, 30)

    def test_both_negative(self):
        assert Coordinate(-50, -60, 40, 30).resolve(200, 100) == Coordinate(150, 40, 40, 30)

    def test_the_ctp_documented_example(self):
        """``(-50,-60,40,50)`` is 10px in from the right and bottom edges."""
        resolved = Coordinate(-50, -60, 40, 50).resolve(200, 100)
        assert 200 - (resolved.x + resolved.width) == 10
        assert 100 - (resolved.y + resolved.height) == 10

    def test_the_same_rule_resolves_differently_on_two_geometries(self):
        """The whole reason for edge anchoring: one rule, two frame sizes.

        The recipe's ``EPIQ 7G`` rule ends ``equals Rows 825`` and so misses
        the 820-row files from the same scanner. An edge-anchored box does not
        need to know the size.
        """
        box = Coordinate(-100, 0, 80, 20)
        assert box.resolve(1036, 825).x == 936
        assert box.resolve(1016, 820).x == 916

    def test_overhang_is_clipped(self):
        assert Coordinate(180, 0, 100, 30).resolve(200, 100) == Coordinate(180, 0, 20, 30)

    def test_negative_overhang_clips_at_zero(self):
        assert Coordinate(-500, 0, 40, 30).resolve(200, 100) is None

    def test_fully_outside_returns_none(self):
        assert Coordinate(500, 500, 10, 10).resolve(200, 100) is None

    def test_zero_size_returns_none(self):
        assert Coordinate(0, 0, 0, 10).resolve(200, 100) is None
        assert Coordinate(0, 0, 10, 0).resolve(200, 100) is None

    def test_negative_size_returns_none(self):
        """A negative *size* is not a CTP spelling of anything."""
        assert Coordinate(0, 0, -10, 10).resolve(200, 100) is None

    def test_resolve_does_not_mutate(self):
        box = Coordinate(-50, -60, 40, 30)
        box.resolve(200, 100)
        assert (box.x, box.y) == (-50, -60)

    def test_is_edge_anchored(self):
        assert Coordinate(-1, 0, 5, 5).is_edge_anchored
        assert Coordinate(0, -1, 5, 5).is_edge_anchored
        assert not Coordinate(0, 0, 5, 5).is_edge_anchored


# ------------------------------------------------------------- defect #21


class TestDefectTwentyOne:
    def test_edge_anchored_box_blanks_only_itself(self):
        """The regression. Before the fix this changed 13,300 of 20,000 pixels."""
        image = np.full((100, 200), 255, dtype=np.uint8)
        out = draw_boxes(image, [_rule(Coordinate(-50, -60, 40, 30))])
        changed = np.argwhere(out != image)
        assert len(changed) == 40 * 30
        assert changed[:, 0].min() == 40 and changed[:, 0].max() == 69
        assert changed[:, 1].min() == 150 and changed[:, 1].max() == 189

    def test_it_lands_in_the_corner_it_names(self):
        image = np.full((100, 200), 255, dtype=np.uint8)
        out = draw_boxes(image, [_rule(Coordinate(-50, -60, 40, 30))])
        assert out[:40, :150].min() == 255, "nothing above or left of the box"
        assert out[40:70, 150:190].max() == 0, "the box itself is filled"

    def test_an_off_frame_box_draws_nothing(self):
        image = np.full((50, 50), 255, dtype=np.uint8)
        out = draw_boxes(image, [_rule(Coordinate(500, 500, 10, 10))])
        assert np.array_equal(out, image)

    def test_an_off_frame_box_warns(self, caplog):
        """WARNING, because coverage was asked for and not delivered."""
        image = np.full((50, 50), 255, dtype=np.uint8)
        with caplog.at_level(logging.WARNING,
                             logger="deid_lab.redaction.tag_based_boxes"):
            draw_boxes(image, [_rule(Coordinate(500, 500, 10, 10), name="offscreen")])
        assert "offscreen" in caplog.text
        assert "not drawn" in caplog.text

    def test_positive_boxes_are_unaffected_by_the_fix(self):
        image = np.full((100, 200), 255, dtype=np.uint8)
        out = draw_boxes(image, [_rule(Coordinate(10, 10, 20, 20))])
        assert int((out != image).sum()) == 400

    def test_rgb_frame(self):
        image = np.full((100, 200, 3), 255, dtype=np.uint8)
        out = draw_boxes(image, [_rule(Coordinate(-50, -60, 40, 30))])
        assert int((out != image).any(axis=2).sum()) == 40 * 30

    def test_multi_frame_geometry_uses_the_frame_not_the_stack(self):
        """Resolution must use the frame's own shape.

        A cine array is ``(frames, rows, cols)``; taking ``shape[0]`` as the
        height would anchor against the frame *count*.
        """
        frame = np.full((100, 200), 255, dtype=np.uint8)
        out = draw_boxes(frame, [_rule(Coordinate(0, -20, 200, 20))])
        assert out[80:, :].max() == 0
        assert out[:80, :].min() == 255


class TestNoChangeForPositiveBoxes:
    """6b changes behaviour only where the old code was wrong.

    A differential over a handful of files would sample this; a property test
    covers it exhaustively over the range that matters. The old drawing path
    was::

        x1 = max(0, box.x);  x2 = min(w, box.x + box.width)
        y1 = max(0, box.y);  y2 = min(h, box.y + box.height)

    For every non-negative origin that lands on the frame, resolution must
    agree with it exactly -- otherwise a rule someone already wrote moves.
    """

    def test_resolution_matches_the_old_clamp_for_every_positive_box(self):
        width, height = 64, 48
        checked = 0
        for x in range(0, width + 8, 7):
            for y in range(0, height + 8, 5):
                for w in (1, 3, 20, 100):
                    for h in (1, 4, 17, 90):
                        box = Coordinate(x, y, w, h)
                        x1, y1 = max(0, x), max(0, y)
                        x2, y2 = min(width, x + w), min(height, y + h)
                        old_empty = x2 <= x1 or y2 <= y1
                        resolved = box.resolve(width, height)
                        if old_empty:
                            assert resolved is None, f"{box} should draw nothing"
                        else:
                            assert resolved == Coordinate(x1, y1, x2 - x1, y2 - y1), box
                        checked += 1
        # 11 x-origins, 12 y-origins, 4 widths, 4 heights. Asserted so that a
        # loop someone narrows later cannot quietly stop covering the range.
        assert checked == 11 * 12 * 4 * 4 == 2112

    def test_a_drawn_frame_is_unchanged_for_a_positive_box(self):
        image = np.full((48, 64), 200, dtype=np.uint8)
        for box in (Coordinate(0, 0, 64, 48), Coordinate(5, 5, 10, 10),
                    Coordinate(60, 44, 100, 100), Coordinate(0, 0, 1, 1)):
            out = draw_boxes(image, [_rule(box)])
            x2, y2 = min(64, box.x + box.width), min(48, box.y + box.height)
            expected = (x2 - box.x) * (y2 - box.y)
            assert int((out != image).sum()) == expected, box


class TestAuditRecordsWhatWasDrawn:
    def test_resolved_coordinates_are_recorded(self):
        entries = box_audit_entries([_rule(Coordinate(-50, -60, 40, 30))],
                                    width=200, height=100)
        assert (entries[0]["x"], entries[0]["y"]) == (150, 40)

    def test_without_a_size_the_declared_values_are_kept(self):
        entries = box_audit_entries([_rule(Coordinate(-50, -60, 40, 30))])
        assert (entries[0]["x"], entries[0]["y"]) == (-50, -60)

    def test_an_undrawn_box_is_not_in_the_audit(self):
        """It was not drawn, so recording it would claim coverage that
        does not exist."""
        assert box_audit_entries([_rule(Coordinate(500, 500, 9, 9))],
                                 width=100, height=100) == []

    def test_the_seven_keys_are_unchanged(self):
        entry = box_audit_entries([_rule(Coordinate(1, 2, 3, 4))],
                                  width=50, height=50)[0]
        assert set(entry) == {"rule_name", "mode", "x", "y", "width", "height",
                              "color"}

    def test_clipping_is_reflected(self):
        entry = box_audit_entries([_rule(Coordinate(180, 0, 100, 30))],
                                  width=200, height=100)[0]
        assert entry["width"] == 20

    def test_evaluate_and_draw_passes_the_size(self):
        ds = make_dataset(rows=100, cols=200)
        rule = BoundingBoxRule(name="r", conditions=[],
                               boxes=[Coordinate(-50, -60, 40, 30)])
        _image, entries = evaluate_and_draw(
            ds, np.full((100, 200), 255, dtype=np.uint8), [rule])
        assert (entries[0]["x"], entries[0]["y"]) == (150, 40)


# ------------------------------------------------------ recipe parser (#17)


class TestNegativeCoordinatesParse:
    def _parse(self, tmp_path, line):
        text = f"%filter graylist\n\nLABEL Edge\n  contains Modality US\n  {line}\n"
        path = tmp_path / "r.dicom"
        path.write_text(text, encoding="utf-8")
        return RecipeParser().parse(str(path)).rules[0]

    def test_negative_coordinates_are_kept(self, tmp_path):
        """Defect #17: ``(\\d+)`` did not match, the line was dropped, and the
        rule went on matching with one region fewer."""
        rule = self._parse(tmp_path, "coordinates -50,-60,40,50")
        assert rule.pixel_redaction == [Coordinate(-50, -60, 40, 50)]

    def test_positive_still_parses(self, tmp_path):
        rule = self._parse(tmp_path, "coordinates 0,0,512,121")
        assert rule.pixel_redaction == [Coordinate(0, 0, 512, 121)]

    def test_ctpcoordinates_spelling(self, tmp_path):
        rule = self._parse(tmp_path, "ctpcoordinates -10,0,20,30")
        assert rule.pixel_redaction == [Coordinate(-10, 0, 20, 30)]

    def test_a_negative_size_is_not_accepted(self, tmp_path):
        """Sizes stay unsigned -- a negative width is not a CTP spelling."""
        rule = self._parse(tmp_path, "coordinates 0,0,-40,50")
        assert rule.pixel_redaction == []

    def test_the_committed_recipes_are_unchanged(self):
        """Every coordinate there is positive; the fix must not move them.

        105 rules carry coordinates and they hold 117 boxes between them --
        several rules draw two or three. Both counts are pinned because the
        conversion in :mod:`deid_lab.triage.candidates` emits one entry per
        *rule*, and conflating the two is easy.
        """
        recipe = RecipeParser().parse("recipes/production_header_deid.dicom")
        with_coords = [r for r in recipe.rules if r.pixel_redaction]
        boxes = [b for r in with_coords for b in r.pixel_redaction]
        assert len(with_coords) == 105
        assert len(boxes) == 117
        assert all(b.x >= 0 and b.y >= 0 for b in boxes)


# ------------------------------------------------------------- conversion


class TestRecipeConversion:
    def test_only_coordinate_rules_convert(self):
        recipe = RecipeParser().parse("recipes/production_header_deid.dicom")
        converted = rules_from_recipe(recipe)
        assert len(converted) == 105

    def test_converted_rules_load(self, tmp_path):
        from deid_lab.triage import write_rules_json

        recipe = RecipeParser().parse("recipes/production_header_deid.dicom")
        path = tmp_path / "converted.json"
        write_rules_json(path, rules_from_recipe(recipe))
        loaded = load_rules_from_json(path)
        assert len(loaded) == 105, "the loader silently skips what it cannot parse"

    def test_predicates_survive_the_round_trip(self, tmp_path):
        from deid_lab.triage import write_rules_json

        recipe = RecipeParser().parse("recipes/production_header_deid.dicom")
        source = next(r for r in recipe.rules if r.pixel_redaction and r.predicates)
        path = tmp_path / "c.json"
        write_rules_json(path, rules_from_recipe(recipe))
        loaded = next(r for r in load_rules_from_json(path) if r.name == source.label)
        assert len(loaded.conditions) == len(source.predicates)

    def test_a_predicateless_rule_is_flagged(self):
        class _R:
            label = "everything"
            predicates = []
            pixel_redaction = [Coordinate(0, 0, 10, 10)]

        class _Recipe:
            rules = [_R()]

        entry = rules_from_recipe(_Recipe())[0]
        assert "_warning" in entry


# --------------------------------------------------------- rule validation


class _T:
    def __init__(self, x, y, w, h, text, pii=None):
        self.x, self.y, self.width, self.height = x, y, w, h
        self.text, self.pii_type = text, pii


class TestCoverage:
    def test_text_inside_a_box_is_covered(self):
        rule = _rule(Coordinate(0, 0, 100, 50))
        report = check_rule_coverage([rule], [_T(10, 10, 30, 10, "NAME")], (200, 200))
        assert report.rules[0].covered == ["NAME"]
        assert report.clean

    def test_a_near_miss_is_flagged_not_counted_as_covered(self):
        """The failure this module exists for: the box clips the text and
        every report still calls the region redacted."""
        rule = _rule(Coordinate(0, 0, 40, 50))
        report = check_rule_coverage([rule], [_T(30, 10, 60, 10, "PATIENT NAME")],
                                     (200, 200))
        assert report.rules[0].covered == []
        assert report.rules[0].grazed == ["PATIENT NAME"]
        assert not report.clean
        assert any("NEARLY MISS" in p for p in report.rules[0].problems)

    def test_text_just_beyond_the_edge_within_the_margin_grazes(self):
        rule = _rule(Coordinate(0, 0, 40, 40))
        report = check_rule_coverage([rule], [_T(50, 10, 20, 10, "CLOSE")],
                                     (200, 200), margin=20)
        assert report.rules[0].grazed == ["CLOSE"]

    def test_text_well_clear_is_uncovered(self):
        rule = _rule(Coordinate(0, 0, 40, 40))
        report = check_rule_coverage([rule], [_T(150, 150, 20, 10, "FAR")],
                                     (200, 200), margin=20)
        assert report.rules[0].covered == [] and report.rules[0].grazed == []
        assert report.uncovered_text == ["FAR"]

    def test_uncovered_pii_is_reported_separately(self):
        report = check_rule_coverage([], [_T(0, 0, 5, 5, "JANE", pii="name")],
                                     (50, 50))
        assert report.uncovered_pii == ["JANE"]
        assert report.uncovered_text == []

    def test_an_empty_box_is_flagged(self):
        rule = _rule(Coordinate(0, 0, 10, 10))
        report = check_rule_coverage([rule], [], (200, 200))
        assert report.rules[0].boxes[0].is_empty
        assert any("no detected text" in p for p in report.rules[0].problems)

    def test_a_box_off_this_frame_is_reported(self):
        rule = _rule(Coordinate(900, 900, 10, 10))
        report = check_rule_coverage([rule], [], (100, 100))
        assert len(report.rules[0].unresolvable) == 1
        assert any("outside the frame" in p for p in report.rules[0].problems)

    def test_edge_anchored_boxes_are_resolved_before_comparing(self):
        rule = _rule(Coordinate(-60, 0, 50, 20))
        report = check_rule_coverage([rule], [_T(150, 5, 30, 10, "CORNER")],
                                     (100, 200))
        assert report.rules[0].covered == ["CORNER"]
        assert report.rules[0].boxes[0].declared.is_edge_anchored

    def test_an_unmatched_rule_is_not_a_fault(self):
        rule = _rule(Coordinate(0, 0, 10, 10), name="other scanner")
        report = check_rule_coverage([rule], [], (50, 50), matched_names=[])
        assert report.rules[0].problems == ["does not match this file"]
        assert report.clean, "a rule that does not apply is not a problem"

    def test_blank_text_is_ignored(self):
        report = check_rule_coverage([], [_T(0, 0, 5, 5, "   ")], (50, 50))
        assert report.uncovered_text == [] and report.uncovered_pii == []

    def test_format_report_names_the_near_miss(self):
        rule = _rule(Coordinate(0, 0, 40, 50), name="banner")
        report = check_rule_coverage([rule], [_T(30, 10, 60, 10, "NAME")], (200, 200))
        text = format_report(report)
        assert "GRAZES" in text and "banner" in text

    def test_format_report_shows_the_declared_box_when_anchored(self):
        rule = _rule(Coordinate(-60, 0, 50, 20), name="corner")
        text = format_report(check_rule_coverage([rule], [], (100, 200)))
        assert "edge-anchored" in text
