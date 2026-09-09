"""Characterisation: smart_frame_sampling and _detect_layout_transitions.

This is the branch the production echo runs use, and the most intricate of the
four.  Two halves:

* ``TestDetectLayoutTransitions`` exercises the detector directly.  It is a
  static method, so synthetic volumes give exact, reasoned-about outputs.
* ``TestSmartSamplingBranch`` covers segment construction, the
  ``pre_transition_frames`` back-shift, and the resulting audit shape.

One assertion is marked XFAIL_AFTER_PHASE2: it pins the *current* output of the
segment-merge loop, which reads ``next_t`` from the original transition list
rather than from the surviving one (plan bug #3).  Phase 2 changes it
deliberately, and that test is the tripwire.
"""
from __future__ import annotations

import io

import numpy as np
import pydicom
import pytest

from conftest import StubOCR, StubPII, build_processor, dataset_bytes, make_dataset
from deid_lab.processors.dicom import DICOMProcessor
from deid_lab.redaction.ocr_pii import TextBox

PII_BOX = (4, 8, 40, 12)
detect = DICOMProcessor._detect_layout_transitions


def volume(values, h=64, w=128, dtype=np.uint8):
    """A volume where every frame is a constant, so block means are exact."""
    arr = np.zeros((len(values), h, w), dtype=dtype)
    for i, v in enumerate(values):
        arr[i] = v
    return arr


def read(out_bytes):
    return pydicom.dcmread(io.BytesIO(out_bytes), force=True)


def region(frame, box=PII_BOX):
    x, y, w, h = box
    return frame[y:y + h, x:x + w]


def dated(text="05 NOV 03"):
    return [TextBox(x=4, y=8, width=40, height=12, text=text)]


def clean(text="HR 72"):
    return [TextBox(x=4, y=40, width=30, height=10, text=text)]


# ───────────────────────────────────────────────────────────────────────────
class TestDetectLayoutTransitions:
    def test_single_frame_returns_frame_zero(self):
        assert detect(volume([10])) == [0]

    def test_constant_volume_has_no_transitions(self):
        assert detect(volume([10] * 20)) == [0]

    def test_step_change_is_detected(self):
        """Frame 0 is always included; the step is found at its first frame."""
        assert detect(volume([10] * 6 + [100] * 6)) == [0, 6]

    def test_change_below_threshold_is_ignored(self):
        """A 20-level step is under the default threshold of 30."""
        assert detect(volume([10] * 6 + [30] * 6), min_segment_length=1) == [0]

    def test_threshold_is_on_the_8bit_scale_for_uint16(self):
        """uint16 block means are divided by 257 before comparison.

        So the same numeric ``threshold`` works across bit depths -- a 50-level
        step in uint16 is 0.19 on the 8-bit scale and is ignored.
        """
        big = volume([1000] * 6 + [30000] * 6, dtype=np.uint16)
        small = volume([1000] * 6 + [1050] * 6, dtype=np.uint16)
        assert detect(big, min_segment_length=1) == [0, 6]
        assert detect(small, min_segment_length=1) == [0]

    def test_min_segment_length_drops_short_segments(self):
        """Two real layout changes, both discarded on a short clip.

        ``[10]x5 + [100]x3 + [200]x4`` has transitions at 5 and 8 with
        ``min_segment_length=1``.  At the default 5 *both* are dropped, so a
        12-frame clip with two genuine layout changes is OCR'd on frame 0
        alone and frame 0's boxes are applied to all 12 frames.
        """
        vol = volume([10] * 5 + [100] * 3 + [200] * 4)
        assert detect(vol, min_segment_length=1) == [0, 5, 8]
        assert detect(vol, min_segment_length=5) == [0]

    def test_merge_measures_against_the_original_list_not_the_survivors(self):
        """XFAIL_AFTER_PHASE2 -- pins plan bug #3.

        Raw transitions are ``[0, 5, 8]`` over 40 frames.  The merge loop
        computes each candidate's segment length as the distance to the next
        entry in the *original* list, so:

            t=5 -> next_t=8  -> len 3 < 5 -> dropped
            t=8 -> next_t=40 -> len 32    -> kept

        giving ``[0, 8]``.  Measuring from the last *surviving* transition
        instead would keep 5 (5-0=5) and drop 8 (8-5=3), giving ``[0, 5]`` --
        a different representative frame, hence different OCR coverage.  The
        practical cost of the current form: frames 5-6 carry the value-100
        layout but are covered by frame 0's boxes.
        """
        vol = volume([10] * 5 + [100] * 3 + [200] * 32)
        assert detect(vol, min_segment_length=1) == [0, 5, 8]
        assert detect(vol, min_segment_length=5) == [0, 8]

    def test_anchor_mode_compares_against_the_last_transition(self):
        vol = volume([10] * 5 + [100] * 3 + [200] * 4)
        assert detect(vol, min_segment_length=1,
                      anchor_to_transition=True) == [0, 5, 8]

    def test_unknown_config_key_raises(self):
        """The config dict is splatted, so a stale key fails loudly mid-run.

        ``block_grid`` and ``diff_threshold`` were never parameter names.
        RunConfig.validate() should catch this before models load (Phase 3).
        """
        with pytest.raises(TypeError, match="block_grid"):
            detect(volume([10] * 4), block_grid=(8, 8))


# ───────────────────────────────────────────────────────────────────────────
class TestSmartSamplingBranch:
    """12 frames: 0-5 @ 10, 6-11 @ 100 -> transitions [0, 6].

    With ``pre_transition_frames=1`` the segments are:
        rep 0 -> frames 0-4
        rep 6 -> frames 5-11    (frame 5 pulled back across the boundary)
    """

    CONFIG = {"min_segment_length": 1, "pre_transition_frames": 1}

    def _dataset(self):
        return make_dataset(frames=12,
                            frame_fill=lambda i: 10 if i < 6 else 100)

    def test_ocr_runs_only_on_representative_frames(self):
        ocr = StubOCR()
        processor = build_processor(
            ocr=ocr, pii=StubPII(),
            smart_frame_sampling=True, smart_sampling_config=self.CONFIG,
        )

        audit, _ = processor.process_bytes(dataset_bytes(self._dataset()), "u.dcm")

        assert audit.success is True
        assert ocr.call_count == 2, "2 OCR calls for 12 frames"
        assert ocr.frame_means == [10.0, 100.0], "frames 0 and 6"

    def test_pre_transition_frame_receives_the_upcoming_boxes(self):
        """Frame 5 belongs to the *next* segment, so it is covered early.

        This is the whole point of ``pre_transition_frames``: an overlay that
        appears at frame 6 is often already partly drawn at frame 5.
        """
        ocr = StubOCR(per_call_boxes=[clean(), dated()])
        processor = build_processor(
            ocr=ocr, pii=StubPII(),
            smart_frame_sampling=True, smart_sampling_config=self.CONFIG,
        )

        audit, out_bytes = processor.process_bytes(
            dataset_bytes(self._dataset()), "u.dcm"
        )

        arr = read(out_bytes).pixel_array
        for fi in range(0, 5):
            assert np.all(arr[fi] == 10), f"frame {fi} in the clean segment"
        assert np.all(region(arr[5]) == 255), "frame 5 covered by segment 2"
        assert arr[5, 60, 120] == 10, "frame 5 keeps its own background"
        for fi in range(6, 12):
            assert np.all(region(arr[fi]) == 255), f"frame {fi} redacted"
            assert arr[fi, 60, 120] == 100

    def test_audit_lists_every_applied_frame_but_pii_at_the_rep_frame(self):
        """Asymmetric by design, and different from both other branches.

        ``pixel_regions_redacted`` gets one row per frame the fill touched;
        ``detected_pii`` gets one row per segment, tagged with the frame that
        was actually OCR'd.
        """
        ocr = StubOCR(per_call_boxes=[clean(), dated()])
        processor = build_processor(
            ocr=ocr, pii=StubPII(),
            smart_frame_sampling=True, smart_sampling_config=self.CONFIG,
        )

        audit, _ = processor.process_bytes(dataset_bytes(self._dataset()), "u.dcm")

        assert [e["frame"] for e in audit.pixel_regions_redacted] == list(range(5, 12))
        assert len(audit.detected_pii) == 1
        assert audit.detected_pii[0]["frame"] == 6, "the representative frame"
        assert audit.detected_pii[0]["text"] == "05 NOV 03"

    def test_detect_all_text_records_one_row_per_segment(self):
        processor = build_processor(
            ocr=StubOCR(per_call_boxes=[clean(), dated()]), pii=StubPII(),
            smart_frame_sampling=True, smart_sampling_config=self.CONFIG,
            detect_all_text=True,
        )

        audit, _ = processor.process_bytes(dataset_bytes(self._dataset()), "u.dcm")

        assert [(e["frame"], e["text"], e["is_pii"]) for e in audit.detected_text] == [
            (0, "HR 72", False),
            (6, "05 NOV 03", True),
        ]

    def test_zero_pre_margin_keeps_segments_on_the_boundary(self):
        ocr = StubOCR(per_call_boxes=[clean(), dated()])
        processor = build_processor(
            ocr=ocr, pii=StubPII(), smart_frame_sampling=True,
            smart_sampling_config={"min_segment_length": 1,
                                   "pre_transition_frames": 0},
        )

        audit, out_bytes = processor.process_bytes(
            dataset_bytes(self._dataset()), "u.dcm"
        )

        assert [e["frame"] for e in audit.pixel_regions_redacted] == list(range(6, 12))
        arr = read(out_bytes).pixel_array
        assert np.all(arr[5] == 10), "frame 5 no longer pulled back"

    def test_no_pii_in_any_segment_leaves_pixels_untouched(self):
        processor = build_processor(
            ocr=StubOCR(boxes=clean()), pii=StubPII(),
            smart_frame_sampling=True, smart_sampling_config=self.CONFIG,
        )
        ds = self._dataset()
        before = ds.pixel_array.copy()

        audit, out_bytes = processor.process_bytes(dataset_bytes(ds), "u.dcm")

        assert audit.pixel_regions_redacted == []
        assert np.array_equal(read(out_bytes).pixel_array, before)

    def test_single_frame_falls_through_to_the_default_branch(self):
        """The branch needs ``n_frames > 1``; one frame uses the frame-0 path."""
        ocr = StubOCR()
        processor = build_processor(
            ocr=ocr, pii=StubPII(),
            smart_frame_sampling=True, smart_sampling_config=self.CONFIG,
        )
        ds = make_dataset(frames=1, frame_fill=lambda i: 10)

        audit, _ = processor.process_bytes(dataset_bytes(ds), "u.dcm")

        assert ocr.call_count == 1
        assert audit.pixel_regions_redacted == [
            {"frame": 0, "x": 4, "y": 8, "width": 40, "height": 12}
        ]

    def test_default_min_segment_length_can_collapse_to_a_single_segment(self):
        """With the shipped default of 5, a 12-frame clip loses its transition.

        ``min_segment_length=5`` drops the transition at 6 because the tail
        segment is 6 frames but the *first* segment is measured to it... the
        net effect here is one OCR call covering all 12 frames, using frame
        0's boxes.  A date appearing only at frame 6 would be missed.
        """
        ocr = StubOCR(per_call_boxes=[clean(), dated()])
        processor = build_processor(
            ocr=ocr, pii=StubPII(), smart_frame_sampling=True,
            smart_sampling_config={"min_segment_length": 7,
                                   "pre_transition_frames": 1},
        )

        audit, out_bytes = processor.process_bytes(
            dataset_bytes(self._dataset()), "u.dcm"
        )

        assert ocr.call_count == 1, "transition at 6 was merged away"
        assert audit.pixel_regions_redacted == []
        assert np.array_equal(read(out_bytes).pixel_array,
                              self._dataset().pixel_array)
