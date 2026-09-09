"""Characterisation: the ocr_all_frames pixel redaction branch (Phase 0a).

Unlike the frame-0 default, this branch OCRs every frame independently, so
per-frame text differences are honoured and the audit log carries a real frame
index for each redaction.  Second of the four branches Phase 4 collapses.
"""
from __future__ import annotations

import io

import numpy as np
import pydicom

from conftest import StubOCR, StubPII, build_processor, dataset_bytes, make_dataset
from deid_lab.redaction.ocr_pii import TextBox

PII_BOX = (4, 8, 40, 12)
CLEAN_BOX = (4, 40, 30, 10)


def read(out_bytes):
    return pydicom.dcmread(io.BytesIO(out_bytes), force=True)


def region(frame, box):
    x, y, w, h = box
    return frame[y:y + h, x:x + w]


def dated(text="05 NOV 03"):
    return [TextBox(x=4, y=8, width=40, height=12, text=text)]


def clean(text="HR 72"):
    return [TextBox(x=4, y=40, width=30, height=10, text=text)]


class TestPerFrameOcr:
    def test_ocr_runs_once_per_frame(self):
        ocr = StubOCR()
        processor = build_processor(ocr=ocr, pii=StubPII(), ocr_all_frames=True)
        ds = make_dataset(frames=6, frame_fill=lambda i: 10 + i)

        audit, _ = processor.process_bytes(dataset_bytes(ds), "unit.dcm")

        assert audit.success is True
        assert ocr.call_count == 6, "one OCR call per frame"
        assert all(c["shape"] == (64, 128) for c in ocr.calls)

    def test_each_call_sees_its_own_frame(self):
        """Frame i is handed to OCR before frame i is redacted."""
        ocr = StubOCR()
        processor = build_processor(ocr=ocr, pii=StubPII(), ocr_all_frames=True)
        ds = make_dataset(frames=6, frame_fill=lambda i: 10 + i)

        processor.process_bytes(dataset_bytes(ds), "unit.dcm")

        assert ocr.frame_means == [10.0, 11.0, 12.0, 13.0, 14.0, 15.0]

    def test_per_frame_boxes_are_honoured(self):
        """Frames 0-2 carry a date, frames 3-5 do not; only 0-2 are redacted."""
        ocr = StubOCR(per_call_boxes=[
            dated(), dated(), dated(), clean(), clean(), clean(),
        ])
        processor = build_processor(ocr=ocr, pii=StubPII(), ocr_all_frames=True)
        ds = make_dataset(frames=6, frame_fill=lambda i: 10 + i)

        audit, out_bytes = processor.process_bytes(dataset_bytes(ds), "unit.dcm")

        arr = read(out_bytes).pixel_array
        for fi in (0, 1, 2):
            assert np.all(region(arr[fi], PII_BOX) == 255), f"frame {fi} redacted"
        for fi in (3, 4, 5):
            assert np.all(arr[fi] == 10 + fi), f"frame {fi} untouched"

    def test_audit_carries_a_real_frame_index_per_redaction(self):
        """Contrast with the frame-0 branch, which only ever records frame 0."""
        ocr = StubOCR(per_call_boxes=[
            dated(), dated(), dated(), clean(), clean(), clean(),
        ])
        processor = build_processor(ocr=ocr, pii=StubPII(), ocr_all_frames=True)
        ds = make_dataset(frames=6, frame_fill=lambda i: 10 + i)

        audit, _ = processor.process_bytes(dataset_bytes(ds), "unit.dcm")

        assert audit.pixel_regions_redacted == [
            {"frame": 0, "x": 4, "y": 8, "width": 40, "height": 12},
            {"frame": 1, "x": 4, "y": 8, "width": 40, "height": 12},
            {"frame": 2, "x": 4, "y": 8, "width": 40, "height": 12},
        ]
        assert [e["frame"] for e in audit.detected_pii] == [0, 1, 2]

    def test_identical_text_on_every_frame_produces_n_audit_rows(self):
        """The audit grows linearly with frame count.

        A 300-frame cine with a date on every frame yields 300 rows in
        ``detected_pii`` and 300 in ``pixel_regions_redacted`` -- all
        describing the same overlay.  Pinned because it is what drives CSV
        size on this branch.
        """
        processor = build_processor(
            ocr=StubOCR(boxes=dated()), pii=StubPII(), ocr_all_frames=True,
        )
        ds = make_dataset(frames=12, frame_fill=lambda i: 10 + i)

        audit, _ = processor.process_bytes(dataset_bytes(ds), "unit.dcm")

        assert len(audit.pixel_regions_redacted) == 12
        assert len(audit.detected_pii) == 12
        assert {e["text"] for e in audit.detected_pii} == {"05 NOV 03"}

    def test_detect_all_text_records_every_box_on_every_frame(self):
        processor = build_processor(
            ocr=StubOCR(), pii=StubPII(),
            ocr_all_frames=True, detect_all_text=True,
        )
        ds = make_dataset(frames=4, frame_fill=lambda i: 10 + i)

        audit, _ = processor.process_bytes(dataset_bytes(ds), "unit.dcm")

        assert len(audit.detected_text) == 8, "2 boxes x 4 frames"
        assert [e["frame"] for e in audit.detected_text] == [0, 0, 1, 1, 2, 2, 3, 3]
        assert {(e["text"], e["is_pii"]) for e in audit.detected_text} == {
            ("05 NOV 03", True), ("HR 72", False),
        }


class TestBranchSelection:
    def test_single_frame_file_ignores_the_flag(self):
        """The branch requires ``multi_frame``; a single frame uses the default.

        So ``ocr_all_frames=True`` on a single-frame file behaves exactly like
        the frame-0 path -- one OCR call, audit frame 0.
        """
        ocr = StubOCR()
        processor = build_processor(ocr=ocr, pii=StubPII(), ocr_all_frames=True)
        ds = make_dataset(frames=1, frame_fill=lambda i: 10)

        audit, _ = processor.process_bytes(dataset_bytes(ds), "unit.dcm")

        assert ocr.call_count == 1
        assert audit.pixel_regions_redacted == [
            {"frame": 0, "x": 4, "y": 8, "width": 40, "height": 12}
        ]

    def test_ocr_all_frames_takes_precedence_over_smart_sampling(self):
        """Both flags set: ocr_all_frames wins (it is tested first)."""
        ocr = StubOCR()
        processor = build_processor(
            ocr=ocr, pii=StubPII(),
            ocr_all_frames=True,
            smart_frame_sampling=True,
            smart_sampling_config={"min_segment_length": 2},
        )
        ds = make_dataset(frames=8, frame_fill=lambda i: 10 + i)

        audit, _ = processor.process_bytes(dataset_bytes(ds), "unit.dcm")

        assert ocr.call_count == 8, "every frame OCR'd, not just transitions"
        assert [e["frame"] for e in audit.pixel_regions_redacted] == list(range(8))


class TestNoRedaction:
    def test_no_pii_on_any_frame_leaves_pixels_untouched(self):
        ocr = StubOCR(boxes=clean())
        processor = build_processor(ocr=ocr, pii=StubPII(), ocr_all_frames=True)
        ds = make_dataset(frames=5, frame_fill=lambda i: 10 + i)
        before = ds.pixel_array.copy()

        audit, out_bytes = processor.process_bytes(dataset_bytes(ds), "unit.dcm")

        assert audit.success is True
        assert ocr.call_count == 5
        assert audit.pixel_regions_redacted == []
        assert np.array_equal(read(out_bytes).pixel_array, before)

    def test_detected_text_survives_the_no_redaction_early_return(self):
        """``detect_all_text`` output is recorded even when nothing is redacted.

        The audit fields are assigned before the ``if not all_redacted_boxes``
        return, so a scan-style run on this branch still reports every OCR
        box while writing no pixel changes.
        """
        processor = build_processor(
            ocr=StubOCR(boxes=clean()), pii=StubPII(),
            ocr_all_frames=True, detect_all_text=True,
        )
        ds = make_dataset(frames=5, frame_fill=lambda i: 10 + i)

        audit, _ = processor.process_bytes(dataset_bytes(ds), "unit.dcm")

        assert audit.pixel_regions_redacted == []
        assert len(audit.detected_text) == 5, "one clean box per frame, recorded"
        assert all(e["is_pii"] is False for e in audit.detected_text)

    def test_empty_ocr_result_on_a_frame_is_skipped_not_fatal(self):
        """A frame yielding no boxes is passed over; later frames still run."""
        ocr = StubOCR(per_call_boxes=[dated(), [], dated(), [], dated()])
        processor = build_processor(ocr=ocr, pii=StubPII(), ocr_all_frames=True)
        ds = make_dataset(frames=5, frame_fill=lambda i: 10 + i)

        audit, out_bytes = processor.process_bytes(dataset_bytes(ds), "unit.dcm")

        assert audit.success is True
        assert [e["frame"] for e in audit.pixel_regions_redacted] == [0, 2, 4]
        arr = read(out_bytes).pixel_array
        assert np.all(region(arr[1], PII_BOX) == 11), "frame 1 untouched"
        assert np.all(region(arr[3], PII_BOX) == 13), "frame 3 untouched"
