"""Characterisation: mark_pii_mode, the scan branch (Phase 0a).

Scan mode draws outlines around detected PII instead of filling it, and is the
fourth and last of the ``_apply_pixel_redaction`` branches.

Two defects are pinned here, both grayscale-only, which is why they have never
surfaced in production (echo data is RGB/YBR):

  BUG #6  single-frame grayscale -> corrupt output.  ``draw_boxes_on_pii``
          returns a 3-channel BGR image for a 2-D input, and the result is
          written to PixelData without updating SamplesPerPixel or
          PhotometricInterpretation.  8192 bytes become 24576; pydicom reads
          the file back as three phantom frames.

  BUG #7  multi-frame grayscale -> silent total failure.  Assigning the
          (H,W,3) marked frame into the (H,W) slot raises, the blanket
          ``except Exception`` swallows it, and the audit reports no PII at
          all while claiming success.

Both are marked XFAIL_AFTER_PHASE2 -- they are tripwires, not endorsements.
"""
from __future__ import annotations

import io

import numpy as np
import pydicom
import pytest

from conftest import StubOCR, StubPII, build_processor, dataset_bytes, make_dataset
from deid_lab.redaction.ocr_pii import TextBox

PII_BOX = (4, 8, 40, 12)


def read(out_bytes):
    return pydicom.dcmread(io.BytesIO(out_bytes), force=True)


def dated(text="05 NOV 03"):
    return [TextBox(x=4, y=8, width=40, height=12, text=text)]


def clean(text="HR 72"):
    return [TextBox(x=4, y=40, width=30, height=10, text=text)]


# ───────────────────────────────────────────────────────────────────────────
class TestRgbHappyPath:
    """RGB is the geometry scan mode actually handles correctly."""

    def test_marks_pii_without_changing_pixel_data_size(self):
        ocr = StubOCR()
        processor = build_processor(ocr=ocr, pii=StubPII(), mark_pii_mode=True)
        ds = make_dataset(frames=6, samples=3, frame_fill=lambda i: 10 + i)
        original_len = len(ds.PixelData)

        audit, out_bytes = processor.process_bytes(dataset_bytes(ds), "u.dcm")

        assert audit.success is True
        result = read(out_bytes)
        assert len(result.PixelData) == original_len
        assert result.SamplesPerPixel == 3
        assert result.PhotometricInterpretation == "RGB"
        assert result.pixel_array.shape == (6, 64, 128, 3)

    def test_records_detected_pii_but_redacts_nothing(self):
        processor = build_processor(
            ocr=StubOCR(), pii=StubPII(), mark_pii_mode=True,
        )
        ds = make_dataset(frames=6, samples=3, frame_fill=lambda i: 10 + i)

        audit, out_bytes = processor.process_bytes(dataset_bytes(ds), "u.dcm")

        # Scan mode never populates pixel_regions_redacted
        assert audit.pixel_regions_redacted == []
        assert len(audit.detected_pii) == 1
        assert audit.detected_pii[0]["text"] == "05 NOV 03"
        assert audit.detected_pii[0]["pii_type"] == "DATE_TEXT"
        assert audit.detected_pii[0]["frame"] == 0

        # The PII region is outlined, not filled -- interior is not all one value
        arr = read(out_bytes).pixel_array
        x, y, w, h = PII_BOX
        block = arr[0, y:y + h, x:x + w]
        assert not np.all(block == 255), "outlined, not filled"
        assert block.max() > 10, "something was drawn"

    def test_non_pii_boxes_are_not_marked(self):
        processor = build_processor(
            ocr=StubOCR(boxes=clean()), pii=StubPII(), mark_pii_mode=True,
        )
        ds = make_dataset(frames=4, samples=3, frame_fill=lambda i: 10 + i)
        before = ds.pixel_array.copy()

        audit, out_bytes = processor.process_bytes(dataset_bytes(ds), "u.dcm")

        assert audit.detected_pii == []
        assert np.array_equal(read(out_bytes).pixel_array, before)


class TestFrameSelection:
    """Scan mode picks frames differently from redact mode."""

    def test_default_scans_frame_zero_only(self):
        ocr = StubOCR()
        processor = build_processor(ocr=ocr, pii=StubPII(), mark_pii_mode=True)
        ds = make_dataset(frames=10, samples=3, frame_fill=lambda i: 10 + i)

        processor.process_bytes(dataset_bytes(ds), "u.dcm")

        assert ocr.call_count == 1

    def test_ocr_all_frames_scans_every_frame(self):
        ocr = StubOCR()
        processor = build_processor(
            ocr=ocr, pii=StubPII(), mark_pii_mode=True, ocr_all_frames=True,
        )
        ds = make_dataset(frames=10, samples=3, frame_fill=lambda i: 10 + i)

        audit, _ = processor.process_bytes(dataset_bytes(ds), "u.dcm")

        assert ocr.call_count == 10
        assert [e["frame"] for e in audit.detected_pii] == list(range(10))

    def test_smart_sampling_scans_a_window_not_a_segment(self):
        """Scan mode scans ``t - pre_margin .. t`` around each transition.

        Redact mode builds full *segments* covering every frame; scan mode only
        visits a narrow window per transition.  For 12 frames with transitions
        [0, 6] and pre_margin 1 that is frames [0, 5, 6] -- three calls, and
        frames 1-4 and 7-11 are never looked at.
        """
        ocr = StubOCR()
        processor = build_processor(
            ocr=ocr, pii=StubPII(), mark_pii_mode=True,
            smart_frame_sampling=True,
            smart_sampling_config={"min_segment_length": 1,
                                   "pre_transition_frames": 1},
        )
        ds = make_dataset(frames=12, samples=3,
                          frame_fill=lambda i: 10 if i < 6 else 100)

        audit, _ = processor.process_bytes(dataset_bytes(ds), "u.dcm")

        assert ocr.call_count == 3
        assert ocr.frame_means == [10.0, 10.0, 100.0], "frames 0, 5, 6"
        assert [e["frame"] for e in audit.detected_pii] == [0, 5, 6]


class TestEarlyReturn:
    def test_no_text_at_all_returns_false_and_writes_nothing(self):
        processor = build_processor(
            ocr=StubOCR(boxes=[]), pii=StubPII(), mark_pii_mode=True,
        )
        ds = make_dataset(frames=4, samples=3, frame_fill=lambda i: 10 + i)
        before = ds.pixel_array.copy()

        audit, out_bytes = processor.process_bytes(dataset_bytes(ds), "u.dcm")

        assert audit.detected_pii == []
        assert np.array_equal(read(out_bytes).pixel_array, before)

    def test_detect_all_text_alone_is_enough_to_write(self):
        """The early return needs *both* lists empty.

        With ``detect_all_text=True`` and only non-PII text, the branch still
        writes PixelData -- differing from the redact branches, which key off
        redactions alone.
        """
        processor = build_processor(
            ocr=StubOCR(boxes=clean()), pii=StubPII(),
            mark_pii_mode=True, detect_all_text=True,
        )
        ds = make_dataset(frames=4, samples=3, frame_fill=lambda i: 10 + i)

        audit, _ = processor.process_bytes(dataset_bytes(ds), "u.dcm")

        assert audit.detected_pii == []
        assert len(audit.detected_text) == 1
        assert audit.detected_text[0]["is_pii"] is False


# ───────────────────────────────────────────────────────────────────────────
class TestGrayscaleDefects:
    """XFAIL_AFTER_PHASE2 -- pins bugs #6 and #7."""

    def test_single_frame_grayscale_corrupts_pixel_data(self):
        """BUG #6: PixelData triples without updating the geometry tags.

        ``draw_boxes_on_pii`` returns BGR for a 2-D input, the result is
        written straight to PixelData, and SamplesPerPixel stays 1 with
        PhotometricInterpretation still MONOCHROME2.  pydicom then reads the
        file back as three phantom frames and warns about excess data.
        The audit reports success.
        """
        processor = build_processor(
            ocr=StubOCR(), pii=StubPII(), mark_pii_mode=True,
        )
        ds = make_dataset(frames=1, frame_fill=lambda i: 10)
        original_len = len(ds.PixelData)

        audit, out_bytes = processor.process_bytes(dataset_bytes(ds), "u.dcm")

        assert audit.success is True, "reported as successful"
        result = read(out_bytes)

        assert len(result.PixelData) == original_len * 3, "8192 -> 24576"
        assert result.SamplesPerPixel == 1, "not updated to 3"
        assert result.PhotometricInterpretation == "MONOCHROME2", "not updated"
        assert result.Rows == 64 and result.Columns == 128

        # The file is malformed: pydicom infers three frames from the byte count
        with pytest.warns(UserWarning, match="sufficient to contain 3 frames"):
            assert result.pixel_array.shape == (3, 64, 128)

    def test_multi_frame_grayscale_silently_finds_nothing(self):
        """BUG #7: the broadcast error is swallowed; scan reports no PII.

        ``final_array[fi] = marked_frame`` cannot fit (64,128,3) into
        (64,128).  The blanket ``except Exception`` logs a warning and returns
        False, so a scan over multi-frame grayscale reports zero detections
        for every file while claiming success.  The only evidence is one log
        line.
        """
        ocr = StubOCR()
        processor = build_processor(
            ocr=ocr, pii=StubPII(), mark_pii_mode=True,
        )
        ds = make_dataset(frames=6, frame_fill=lambda i: 10 + i)
        before = ds.pixel_array.copy()

        audit, out_bytes = processor.process_bytes(dataset_bytes(ds), "u.dcm")

        assert audit.success is True, "no error surfaces to the caller"
        assert audit.errors == [], "nothing recorded in the audit"
        assert ocr.call_count == 1, "OCR ran -- the failure is downstream"
        assert audit.detected_pii == [], "the detection is thrown away"
        assert np.array_equal(read(out_bytes).pixel_array, before)

    def test_multi_frame_grayscale_fails_on_every_frame_selection(self):
        """The defect is independent of which frames are scanned."""
        for kwargs in (
            {"ocr_all_frames": True},
            {"smart_frame_sampling": True,
             "smart_sampling_config": {"min_segment_length": 1}},
            {},
        ):
            processor = build_processor(
                ocr=StubOCR(), pii=StubPII(), mark_pii_mode=True, **kwargs
            )
            ds = make_dataset(frames=6, frame_fill=lambda i: 10 + i)

            audit, _ = processor.process_bytes(dataset_bytes(ds), "u.dcm")

            assert audit.detected_pii == [], f"{kwargs}: still no detections"
