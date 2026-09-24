"""Phase 6a: the batch triage package.

The point of these living in the suite rather than in the ``tools/`` script is
that the four existing tools have no tests, and the 0c harness raised
``TypeError`` at model-init for five months -- from ``4b07917`` to ``f91af6c``
-- while the plan kept calling it the gate protecting every behaviour-changing
phase. The script stays a thin driver; the logic is here.

No model loads: the OCR and PII stubs in ``conftest`` are not even needed,
because this package never calls either one. It takes boxes it is given.
"""
from __future__ import annotations

import json

import numpy as np
import pytest

from deid_lab.redaction.tag_based_boxes import evaluate_rules, load_rules_from_json
from deid_lab.triage import (
    BoxAnnotation,
    annotate_frame,
    cluster_boxes,
    frame_for_display,
    group_by_layout,
    read_layout_fields,
    rule_for_group,
    save_png,
    write_rules_json,
)
from deid_lab.triage.candidates import predicates_for_key
from deid_lab.triage.grouping import DEFAULT_KEY_TAGS, MISSING

from tests.conftest import make_dataset


# ---------------------------------------------------------------- grouping


def _write(tmp_path, name, **kwargs):
    ds = make_dataset(**kwargs)
    path = tmp_path / name
    ds.save_as(str(path), enforce_file_format=True)
    return str(path)


class TestGrouping:
    def test_same_layout_groups_together(self, tmp_path):
        paths = [_write(tmp_path, f"a{i}.dcm", rows=64, cols=64) for i in range(3)]
        groups = group_by_layout(paths)
        assert len(groups) == 1
        assert groups[0].size == 3

    def test_different_geometry_splits(self, tmp_path):
        """A box is only valid for the geometry it was drawn on.

        The production recipe's own ``EPIQ 7G`` rule ends ``equals Rows 825``
        and so misses the 820-row files from the same study. Geometry has to
        split, or one rule silently covers half a group.
        """
        small = _write(tmp_path, "small.dcm", rows=64, cols=64)
        tall = _write(tmp_path, "tall.dcm", rows=80, cols=64)
        groups = group_by_layout([small, tall])
        assert len(groups) == 2

    def test_frame_count_does_not_split_a_cine_layout(self, tmp_path):
        """61, 62, 91 and 92 frames are one layout, not four.

        Keying on the exact count is the mistake this guards; the counts are
        reported as a variation instead.
        """
        a = _write(tmp_path, "a.dcm", rows=32, cols=32, frames=3)
        b = _write(tmp_path, "b.dcm", rows=32, cols=32, frames=5)
        groups = group_by_layout([a, b])
        assert len(groups) == 1
        assert sorted(groups[0].variations["NumberOfFrames"]) == ["3", "5"]

    def test_single_and_multi_frame_do_split(self, tmp_path):
        one = _write(tmp_path, "one.dcm", rows=32, cols=32)
        many = _write(tmp_path, "many.dcm", rows=32, cols=32, frames=4)
        assert len(group_by_layout([one, many])) == 2

    def test_image_type_keys_on_the_first_two_elements_only(self, tmp_path):
        """Vendor-defined trailing elements must not fragment a layout.

        The GE study in the local corpus differs only at position four --
        ``0001`` against ``0011`` -- and is one layout.
        """
        a = _write(tmp_path, "a.dcm", rows=32, cols=32,
                   extra={"ImageType": ["DERIVED", "PRIMARY", "", "0001"]})
        b = _write(tmp_path, "b.dcm", rows=32, cols=32,
                   extra={"ImageType": ["DERIVED", "PRIMARY", "", "0011"]})
        groups = group_by_layout([a, b])
        assert len(groups) == 1, "trailing vendor elements should not split"
        assert len(groups[0].variations["ImageType"]) == 2, "but must be reported"

    def test_image_type_head_does_split(self, tmp_path):
        a = _write(tmp_path, "a.dcm", rows=32, cols=32,
                   extra={"ImageType": ["ORIGINAL", "PRIMARY"]})
        b = _write(tmp_path, "b.dcm", rows=32, cols=32,
                   extra={"ImageType": ["DERIVED", "PRIMARY"]})
        assert len(group_by_layout([a, b])) == 2

    def test_groups_are_ordered_largest_first(self, tmp_path):
        few = [_write(tmp_path, "s.dcm", rows=16, cols=16)]
        many = [_write(tmp_path, f"b{i}.dcm", rows=32, cols=32) for i in range(4)]
        groups = group_by_layout(few + many)
        assert [g.size for g in groups] == [4, 1]

    def test_unreadable_file_is_grouped_not_raised(self, tmp_path):
        """One bad file must not stop a survey of thousands."""
        junk = tmp_path / "junk.dcm"
        junk.write_bytes(b"not a dicom at all")
        good = _write(tmp_path, "good.dcm", rows=16, cols=16)
        groups = group_by_layout([str(junk), good])
        assert sum(g.size for g in groups) == 2

    def test_read_layout_fields_accepts_a_dataset(self):
        fields = read_layout_fields(make_dataset(rows=8, cols=8))
        assert fields["Rows"] == "8"

    def test_key_is_hashable_and_labelled(self, tmp_path):
        groups = group_by_layout([_write(tmp_path, "a.dcm", rows=16, cols=16)])
        key = groups[0].key
        assert isinstance(hash(key), int)
        assert "16x16" in key.label


class TestSampling:
    """Deterministic, and spread across the group.

    A triage pass gets repeated -- after a config change, or by a second
    person -- and a sample that moves between runs cannot be compared with the
    one before it. Same reasoning as ``_list_s3_objects`` returning sorted
    results.
    """

    def _group(self, tmp_path, n):
        paths = [_write(tmp_path, f"f{i:02d}.dcm", rows=16, cols=16) for i in range(n)]
        return group_by_layout(paths)[0]

    def test_sample_is_stable_across_calls(self, tmp_path):
        group = self._group(tmp_path, 10)
        assert group.sample(3) == group.sample(3)

    def test_sample_spans_first_and_last(self, tmp_path):
        group = self._group(tmp_path, 10)
        picked = group.sample(3)
        ordered = sorted(group.paths)
        assert picked[0] == ordered[0]
        assert picked[-1] == ordered[-1]

    def test_sample_larger_than_group_returns_all(self, tmp_path):
        group = self._group(tmp_path, 2)
        assert len(group.sample(5)) == 2

    def test_sample_of_zero_or_less_is_empty(self, tmp_path):
        group = self._group(tmp_path, 3)
        assert group.sample(0) == []
        assert group.sample(-1) == []

    def test_sample_never_repeats_a_file(self, tmp_path):
        group = self._group(tmp_path, 3)
        picked = group.sample(3)
        assert len(picked) == len(set(picked))


# ---------------------------------------------------------------- rendering


class TestFrameForDisplay:
    def test_grayscale_becomes_three_channel_uint8(self):
        ds = make_dataset(rows=8, cols=8)
        out = frame_for_display(np.zeros((8, 8), dtype=np.uint8), ds)
        assert out.shape == (8, 8, 3)
        assert out.dtype == np.uint8

    def test_monochrome1_is_inverted_for_display(self):
        """On MONOCHROME1, 0 *is* white -- the fact behind bugs #2, #11 and #15.

        Shown raw, a chest radiograph appears as a negative and light-on-dark
        overlay text reads dark-on-light, which misleads about what the burn-in
        looks like.
        """
        ds = make_dataset(rows=4, cols=4, photometric="MONOCHROME1")
        out = frame_for_display(np.zeros((4, 4), dtype=np.uint8), ds)
        assert out.min() == 255, "0 on MONOCHROME1 is white, so it must display white"

    def test_monochrome2_is_not_inverted(self):
        ds = make_dataset(rows=4, cols=4, photometric="MONOCHROME2")
        out = frame_for_display(np.zeros((4, 4), dtype=np.uint8), ds)
        assert out.max() == 0

    def test_sixteen_bit_is_normalised(self):
        ds = make_dataset(rows=4, cols=4)
        array = np.array([[0, 1023], [512, 256]], dtype=np.uint16)
        out = frame_for_display(array, ds)
        assert out.dtype == np.uint8
        assert out.max() == 255

    def test_rgb_channel_order_is_swapped_for_opencv(self):
        """Input is RGB; OpenCV draws in BGR, so red must land in channel 2."""
        ds = make_dataset(rows=1, cols=1, photometric="RGB", samples=3)
        array = np.zeros((1, 1, 3), dtype=np.uint8)
        array[0, 0] = (255, 0, 0)          # red, RGB
        out = frame_for_display(array, ds)
        assert tuple(out[0, 0]) == (0, 0, 255)

    def test_no_dataset_is_accepted(self):
        out = frame_for_display(np.zeros((4, 4), dtype=np.uint8))
        assert out.shape == (4, 4, 3)

    def test_unusable_shape_raises(self):
        with pytest.raises(ValueError):
            frame_for_display(np.zeros((2, 2, 2, 2), dtype=np.uint8))

    def test_display_does_not_mutate_the_input(self):
        array = np.zeros((4, 4), dtype=np.uint8)
        frame_for_display(array, make_dataset(rows=4, cols=4,
                                              photometric="MONOCHROME1"))
        assert array.max() == 0


class TestAnnotate:
    def _boxes(self):
        return [
            BoxAnnotation(x=2, y=20, width=30, height=8, text="JOHN", pii_type="name"),
            BoxAnnotation(x=2, y=40, width=30, height=8, text="1996", pii_type=None),
        ]

    def test_categories(self):
        pii, text = self._boxes()
        assert pii.category == "pii" and pii.is_pii
        assert text.category == "text" and not text.is_pii

    def test_annotation_does_not_modify_the_source_frame(self):
        display = np.zeros((80, 80, 3), dtype=np.uint8)
        annotate_frame(display, self._boxes())
        assert display.max() == 0, "the clean frame is usually wanted too"

    def test_pii_and_non_pii_get_different_colours(self):
        """The whole point of the render is telling those two apart."""
        from deid_lab.triage.render import COLOR_PII, COLOR_TEXT

        assert COLOR_PII != COLOR_TEXT

    def test_something_is_drawn(self):
        display = np.zeros((80, 80, 3), dtype=np.uint8)
        out = annotate_frame(display, self._boxes())
        assert out.max() > 0

    def test_empty_annotation_list_still_renders_a_header(self):
        display = np.zeros((60, 200, 3), dtype=np.uint8)
        out = annotate_frame(display, [], title="nothing found")
        assert out.shape == display.shape
        assert out.max() > 0

    def test_box_at_the_frame_edge_does_not_raise(self):
        """Label placement must clamp; OCR returns boxes flush to the edge."""
        display = np.zeros((40, 40, 3), dtype=np.uint8)
        edge = [BoxAnnotation(x=0, y=0, width=39, height=6, text="EDGE")]
        annotate_frame(display, edge)

    def test_from_text_box(self):
        class Fake:
            x, y, width, height = 1, 2, 3, 4
            text = "hi"
            pii_type = "name"

        ann = BoxAnnotation.from_text_box(Fake())
        assert (ann.x, ann.y, ann.width, ann.height) == (1, 2, 3, 4)
        assert ann.pii_type == "name"

    def test_save_png_writes_a_real_png(self, tmp_path):
        target = tmp_path / "nested" / "out.png"
        save_png(target, np.zeros((8, 8, 3), dtype=np.uint8))
        assert target.exists()
        assert target.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"


# --------------------------------------------------------------- candidates


class _Box:
    def __init__(self, x, y, w, h, text=""):
        self.x, self.y, self.width, self.height, self.text = x, y, w, h, text


class TestClustering:
    def test_adjacent_boxes_merge(self):
        """The split date of birth -- ``04``, ``20``, ``1996`` -- is one region.

        Three boxes on one line, none of which means anything alone. A rule
        needs the rectangle, not the fragments.
        """
        boxes = [_Box(205, 156, 20, 18, "04"),
                 _Box(230, 156, 20, 18, "20"),
                 _Box(255, 156, 40, 18, "1996")]
        clusters = cluster_boxes(boxes, gap=12)
        assert len(clusters) == 1
        assert sorted(clusters[0].texts) == ["04", "1996", "20"]

    def test_merging_is_transitive(self):
        """A chain merges even though the ends do not touch each other."""
        boxes = [_Box(0, 0, 10, 10), _Box(15, 0, 10, 10), _Box(30, 0, 10, 10)]
        assert len(cluster_boxes(boxes, gap=6)) == 1

    def test_distant_boxes_stay_apart(self):
        boxes = [_Box(0, 0, 10, 10, "top"), _Box(0, 500, 10, 10, "bottom")]
        assert len(cluster_boxes(boxes, gap=12)) == 2

    def test_cluster_covers_every_member(self):
        boxes = [_Box(10, 10, 20, 10), _Box(25, 12, 30, 10)]
        cluster = cluster_boxes(boxes, gap=4, pad=0)[0]
        assert cluster.x <= 10 and cluster.y <= 10
        assert cluster.x + cluster.width >= 55
        assert cluster.y + cluster.height >= 22

    def test_padding_never_goes_negative(self):
        cluster = cluster_boxes([_Box(0, 0, 5, 5)], pad=4)[0]
        assert cluster.x == 0 and cluster.y == 0

    def test_clusters_are_ordered_top_to_bottom(self):
        boxes = [_Box(0, 300, 5, 5), _Box(0, 10, 5, 5), _Box(0, 150, 5, 5)]
        clusters = cluster_boxes(boxes, gap=2)
        assert [c.y for c in clusters] == sorted(c.y for c in clusters)

    def test_empty_input(self):
        assert cluster_boxes([]) == []


class TestRuleEmission:
    KEY = {
        "Manufacturer": "Philips Medical Systems",
        "ManufacturerModelName": "EPIQ 7C",
        "Modality": "US",
        "Rows": "825",
        "Columns": "1036",
        "PhotometricInterpretation": "MONOCHROME2",
        "BurnedInAnnotation": "YES",
    }

    def test_predicates_use_the_recipe_s_operators(self):
        group = predicates_for_key(self.KEY)[0]
        ops = {p["tag"]: p["operator"] for p in group}
        assert ops["Manufacturer"] == "contains"
        assert ops["Rows"] == "equals"

    def test_missing_fields_are_skipped_not_asserted_absent(self):
        """A stub asserting absence would match files nobody looked at."""
        group = predicates_for_key({**self.KEY, "ManufacturerModelName": MISSING})[0]
        assert all(p["tag"] != "ManufacturerModelName" for p in group)
        assert all(p["operator"] != "missing" for p in group)

    def test_burned_in_is_not_a_predicate(self):
        """It is in the grouping key but must not narrow the emitted rule --
        a sibling file with the tag absent would then be missed."""
        group = predicates_for_key(self.KEY)[0]
        assert all(p["tag"] != "BurnedInAnnotation" for p in group)

    def test_round_trips_through_the_real_loader(self, tmp_path):
        """The contract that matters: what this writes, redaction must load."""
        clusters = cluster_boxes([_Box(203, 57, 100, 20, "FALL TEST")])
        rule = rule_for_group("epiq form", self.KEY, clusters)
        path = tmp_path / "boxes.json"
        write_rules_json(path, [rule])

        loaded = load_rules_from_json(path)
        assert len(loaded) == 1, "the loader silently skips a rule it cannot parse"
        assert loaded[0].boxes[0].x == clusters[0].x
        assert loaded[0].boxes[0].width == clusters[0].width

    def test_the_emitted_rule_matches_the_file_it_came_from(self, tmp_path):
        """End to end: group a file, emit its rule, evaluate it back."""
        ds = make_dataset(rows=64, cols=32)
        ds.Manufacturer = "Acme Imaging"
        ds.ManufacturerModelName = "Scanner 9000"
        fields = read_layout_fields(ds, tags=DEFAULT_KEY_TAGS)
        rule = rule_for_group("acme", fields,
                              cluster_boxes([_Box(0, 0, 20, 10, "banner")]))
        path = tmp_path / "r.json"
        write_rules_json(path, [rule])
        assert evaluate_rules(ds, load_rules_from_json(path)) != []

    def test_the_emitted_rule_does_not_match_another_scanner(self, tmp_path):
        ds = make_dataset(rows=64, cols=32)
        ds.Manufacturer = "Acme Imaging"
        other = make_dataset(rows=64, cols=32)
        other.Manufacturer = "Globex"
        rule = rule_for_group("acme", read_layout_fields(ds, tags=DEFAULT_KEY_TAGS),
                              cluster_boxes([_Box(0, 0, 20, 10)]))
        path = tmp_path / "r.json"
        write_rules_json(path, [rule])
        assert evaluate_rules(other, load_rules_from_json(path)) == []

    def test_a_rule_with_no_predicates_is_flagged_loudly(self):
        """``evaluate_dataset`` ends ``return len(rule.predicates) == 0``, so a
        conditionless rule matches every file and blacks out a rectangle on the
        whole batch. It must never be emitted silently."""
        rule = rule_for_group("nothing known", {}, [])
        assert rule["conditions"] == []
        assert "_warning" in rule
        assert "every file" in rule["_warning"]

    def test_the_warning_key_does_not_break_the_loader(self, tmp_path):
        path = tmp_path / "r.json"
        write_rules_json(path, [rule_for_group("nothing known", {}, [])])
        load_rules_from_json(path)          # must not raise

    def test_written_json_is_a_top_level_array(self, tmp_path):
        path = tmp_path / "r.json"
        write_rules_json(path, [rule_for_group("a", self.KEY, [])])
        assert isinstance(json.loads(path.read_text(encoding="utf-8")), list)

    def test_default_mode_is_filled(self):
        """Outline would draw a border around the PHI and leave it readable."""
        assert rule_for_group("a", self.KEY, [])["mode"] == "filled"
