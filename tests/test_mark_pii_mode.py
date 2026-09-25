"""mark_pii_mode, the scan branch.

Scan mode draws outlines around detected text instead of filling it, and is
the fourth and last of the ``_apply_pixel_redaction`` branches.

Written in Phase 0a as characterisation. Three defects pinned here were fixed
in Phase 2c, and those tests are now specifications of the fixed behaviour:

  BUG #6  single-frame grayscale produced a corrupt file. ``draw_boxes_on_pii``
          converted a 2-D input to 3-channel BGR for OpenCV's benefit, and the
          result was written to PixelData without updating SamplesPerPixel or
          PhotometricInterpretation -- 8192 bytes became 24576 and pydicom
          read the file back as three phantom frames.

  BUG #7  multi-frame grayscale failed silently. Assigning the (H,W,3) marked
          frame into the (H,W) slot raised, the blanket ``except Exception``
          swallowed it, and the audit reported no PII at all while claiming
          success.

  BUG #12 ``detect_all_text`` did not reach the drawing. Only PII was ever
          outlined, so an all-text visual review was impossible.

Both grayscale defects were invisible in production, where the data is
RGB/YBR -- the conversion only triggered on a 2-D input.
"""
from __future__ import annotations

import io

import numpy as np
import pydicom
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

    def test_smart_sampling_uses_the_same_segments_as_redaction(self):
        """Changed in 7d-iii: scan and redact now examine the same frames.

        This test used to assert the opposite, and said so -- scan visited a
        narrow ``t - pre_margin .. t`` window per transition (frames [0, 5, 6]
        here) while redact built segments covering the clip. Same file, same
        config, **different frames examined**, so a scan reported detections
        on frames the redaction pass never OCR'd. The two chose frames in
        different functions, which is what let them drift.

        There is now one :meth:`_coverage_plan` for every mode, so the
        divergence has nowhere to live. For 12 frames with transitions [0, 6]
        and pre_margin 1 that is two segments, read at frames 0 and 5.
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

        marked = [e["frame"] for e in audit.detected_pii]
        assert ocr.call_count == len(marked)

        # The same config through a redaction run must agree, which is the
        # whole point -- asserted here rather than described.
        redact_ocr = StubOCR()
        redactor = build_processor(
            ocr=redact_ocr, pii=StubPII(),
            smart_frame_sampling=True,
            smart_sampling_config={"min_segment_length": 1,
                                   "pre_transition_frames": 1},
        )
        redact_audit, _ = redactor.process_bytes(dataset_bytes(ds), "u.dcm")

        assert redact_ocr.call_count == ocr.call_count
        assert redact_ocr.frame_means == ocr.frame_means
        assert [e["frame"] for e in redact_audit.detected_pii] == marked

    def test_ocr_all_frames_takes_precedence_over_smart_sampling(self):
        """Both flags set: ``ocr_all_frames`` wins, as it does in redact mode.

        The redact branch has had this test since Phase 0a
        (``test_pixel_redaction_all_frames.py``). **This site did not**, and
        Rev. 13 of the plan recorded "no test sets both to True, at either of
        the two decision sites" -- half wrong, and this is the half that was
        right. Written in 5d before the selection logic moved to
        ``processors/frames.py``, so the move has something to preserve.

        It matters more here than in redact mode: scan mode's smart-sampling
        window is narrower than redact mode's segments (three frames against
        two, on the same file), so a precedence flip would change *which*
        frames get reported, not just how many.
        """
        ocr = StubOCR()
        processor = build_processor(
            ocr=ocr, pii=StubPII(), mark_pii_mode=True,
            ocr_all_frames=True,
            smart_frame_sampling=True,
            smart_sampling_config={"min_segment_length": 1,
                                   "pre_transition_frames": 1},
        )
        ds = make_dataset(frames=12, samples=3,
                          frame_fill=lambda i: 10 if i < 6 else 100)

        audit, _ = processor.process_bytes(dataset_bytes(ds), "u.dcm")

        assert ocr.call_count == 12, "every frame scanned, not the window"
        assert [e["frame"] for e in audit.detected_pii] == list(range(12))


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
class TestGrayscaleScanning:
    """Bugs #6 and #7 -- scan mode no longer changes the pixel format.

    Both defects had one cause: ``draw_boxes_on_pii`` converted a 2-D input
    to 3-channel BGR so OpenCV could draw on it. The outline is now drawn by
    array slicing in the source dtype, so nothing is converted.
    """

    def test_single_frame_grayscale_keeps_its_pixel_format(self):
        """Bug #6: PixelData used to triple while the geometry tags stood still.

        8192 bytes became 24576 with SamplesPerPixel still 1 and
        PhotometricInterpretation still MONOCHROME2, so pydicom read the file
        back as three phantom frames -- and the audit reported success.
        """
        processor = build_processor(
            ocr=StubOCR(), pii=StubPII(), mark_pii_mode=True,
        )
        ds = make_dataset(frames=1, frame_fill=lambda i: 10)
        original_len = len(ds.PixelData)

        audit, out_bytes = processor.process_bytes(dataset_bytes(ds), "u.dcm")

        assert audit.success is True
        result = read(out_bytes)

        assert len(result.PixelData) == original_len, "byte count unchanged"
        assert result.SamplesPerPixel == 1
        assert result.PhotometricInterpretation == "MONOCHROME2"
        assert result.Rows == 64 and result.Columns == 128
        assert result.pixel_array.shape == (64, 128), "one frame, not three"

    def test_multi_frame_grayscale_reports_its_detections(self):
        """Bug #7: assigning (H,W,3) into an (H,W) slot raised and was swallowed.

        The blanket ``except Exception`` turned a shape error into "no PII
        found", so scanning multi-frame grayscale reported zero detections for
        every file while claiming success. The only evidence was one log line.
        """
        ocr = StubOCR()
        processor = build_processor(
            ocr=ocr, pii=StubPII(), mark_pii_mode=True,
        )
        ds = make_dataset(frames=6, frame_fill=lambda i: 10 + i)
        before = ds.pixel_array.copy()

        audit, out_bytes = processor.process_bytes(dataset_bytes(ds), "u.dcm")

        assert audit.success is True
        assert audit.errors == []
        assert ocr.call_count == 1
        assert len(audit.detected_pii) == 1, "the detection survives"
        assert audit.detected_pii[0]["frame"] == 0

        after = read(out_bytes).pixel_array
        assert after.shape == before.shape == (6, 64, 128)
        assert not np.array_equal(after, before), "frame 0 was marked"
        # 7d-iii: every frame the plan covers is marked, not only the one
        # read. Frame 0's boxes are applied to the whole clip in redact mode,
        # so a mark run showing them on frame 0 alone was previewing
        # something other than what redaction would do.
        assert not np.array_equal(after[1:], before[1:]), (
            "the rest of the clip is marked too, as redaction would fill it"
        )

    def test_every_frame_selection_works_on_grayscale(self):
        """The defect was independent of which frames were scanned; so is the fix."""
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

            assert audit.detected_pii, f"{kwargs}: detections reported"

    def test_the_outline_is_white_in_the_arrays_own_dtype(self):
        """Grayscale gets a white outline box, not a rescaled BGR image."""
        processor = build_processor(
            ocr=StubOCR(), pii=StubPII(), mark_pii_mode=True,
        )
        ds = make_dataset(frames=1, dtype=np.uint16, frame_fill=lambda i: 10)

        _audit, out_bytes = processor.process_bytes(dataset_bytes(ds), "u.dcm")

        arr = read(out_bytes).pixel_array
        assert arr.dtype == np.uint16
        x, y, w, h = PII_BOX
        assert arr[y, x] == 65535, "white at 16-bit, not 255"
        assert arr[y + h // 2, x + w // 2] == 10, "interior untouched"

    def test_monochrome1_outline_is_zero(self):
        """White is 0 on MONOCHROME1 -- the same resolver as the fill path."""
        processor = build_processor(
            ocr=StubOCR(), pii=StubPII(), mark_pii_mode=True,
        )
        ds = make_dataset(frames=1, photometric="MONOCHROME1",
                          frame_fill=lambda i: 200)

        _audit, out_bytes = processor.process_bytes(dataset_bytes(ds), "u.dcm")

        arr = read(out_bytes).pixel_array
        x, y, _w, _h = PII_BOX
        assert arr[y, x] == 0


class TestDetectAllTextDrawsBoxes:
    """Bug #12 -- scan mode drew PII-only regardless of detect_all_text."""

    def test_all_text_is_outlined_when_requested(self):
        processor = build_processor(
            ocr=StubOCR(boxes=clean()), pii=StubPII(),
            mark_pii_mode=True, detect_all_text=True,
        )
        ds = make_dataset(frames=4, samples=3, frame_fill=lambda i: 10 + i)
        before = ds.pixel_array.copy()

        audit, out_bytes = processor.process_bytes(dataset_bytes(ds), "u.dcm")

        assert audit.detected_pii == [], "none of it is PII"
        assert len(audit.detected_text) == 1
        assert not np.array_equal(read(out_bytes).pixel_array, before), (
            "the non-PII box is outlined because detect_all_text is on"
        )

    def test_pii_only_when_not_requested(self):
        """The default is unchanged: no PII, nothing drawn."""
        processor = build_processor(
            ocr=StubOCR(boxes=clean()), pii=StubPII(), mark_pii_mode=True,
        )
        ds = make_dataset(frames=4, samples=3, frame_fill=lambda i: 10 + i)
        before = ds.pixel_array.copy()

        _audit, out_bytes = processor.process_bytes(dataset_bytes(ds), "u.dcm")

        assert np.array_equal(read(out_bytes).pixel_array, before)
