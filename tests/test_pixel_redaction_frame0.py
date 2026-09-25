"""Characterisation: the default frame-0 pixel redaction branch (Phase 0a).

This is the branch taken when neither ``ocr_all_frames`` nor
``smart_frame_sampling`` is set -- OCR runs once on frame 0 and the resulting
boxes are stamped onto every frame.  It is the path used by the production
runs, and the first of the four branches Phase 4 collapses into one.

The stub OCR returns two boxes on every call:
    (4,  8, 40, 12)  "05 NOV 03"  -> PII   (month token)
    (4, 40, 30, 10)  "HR 72"      -> not PII
"""
from __future__ import annotations

import io

import numpy as np
import pydicom
import pytest

from conftest import StubOCR, StubPII, build_processor, dataset_bytes, make_dataset
from deid_lab.types import FillColor

PII_BOX = (4, 8, 40, 12)      # x, y, w, h
CLEAN_BOX = (4, 40, 30, 10)


def read(out_bytes):
    return pydicom.dcmread(io.BytesIO(out_bytes), force=True)


def region(frame, box):
    x, y, w, h = box
    return frame[y:y + h, x:x + w]


class TestSingleFrame:
    def test_redacts_pii_box_and_leaves_clean_box_alone(self):
        ocr = StubOCR()
        processor = build_processor(ocr=ocr, pii=StubPII())
        ds = make_dataset(frame_fill=lambda i: 10)

        audit, out_bytes = processor.process_bytes(dataset_bytes(ds), "unit.dcm")

        assert audit.success is True
        assert ocr.call_count == 1

        arr = read(out_bytes).pixel_array
        assert np.all(region(arr, PII_BOX) == 255), "PII box filled with dtype max"
        assert np.all(region(arr, CLEAN_BOX) == 10), "non-PII box untouched"

    def test_audit_records_only_the_redacted_box(self):
        processor = build_processor(ocr=StubOCR(), pii=StubPII())
        ds = make_dataset(frame_fill=lambda i: 10)

        audit, _ = processor.process_bytes(dataset_bytes(ds), "unit.dcm")

        assert audit.pixel_regions_redacted == [
            {"frame": 0, "x": 4, "y": 8, "width": 40, "height": 12}
        ]
        assert audit.detected_pii == [
            {
                "text": "05 NOV 03", "pii_type": "DATE_TEXT", "frame": 0,
                "x": 4, "y": 8, "width": 40, "height": 12,
            }
        ]

    def test_detect_all_text_records_every_box_with_is_pii_flag(self):
        processor = build_processor(
            ocr=StubOCR(), pii=StubPII(), detect_all_text=True,
        )
        ds = make_dataset(frame_fill=lambda i: 10)

        audit, _ = processor.process_bytes(dataset_bytes(ds), "unit.dcm")

        assert len(audit.detected_text) == 2
        assert [(t["text"], t["is_pii"]) for t in audit.detected_text] == [
            ("05 NOV 03", True),
            ("HR 72", False),
        ]
        # detected_pii still holds only the PII box
        assert len(audit.detected_pii) == 1

    def test_no_text_boxes_leaves_pixels_untouched(self):
        """An empty OCR result returns False and writes no PixelData."""
        ocr = StubOCR(boxes=[])
        processor = build_processor(ocr=ocr, pii=StubPII())
        ds = make_dataset(frame_fill=lambda i: 10)
        before = ds.pixel_array.copy()

        audit, out_bytes = processor.process_bytes(dataset_bytes(ds), "unit.dcm")

        assert audit.success is True
        assert ocr.call_count == 1
        assert audit.pixel_regions_redacted == []
        assert audit.detected_pii == []
        assert np.array_equal(read(out_bytes).pixel_array, before)

    def test_no_pii_detected_still_writes_but_records_nothing(self):
        """Boxes found, none classified as PII: nothing is filled."""
        ocr = StubOCR(boxes=[
            type(StubOCR()._boxes[0])(x=4, y=8, width=40, height=12, text="HR 72"),
        ])
        processor = build_processor(ocr=ocr, pii=StubPII())
        ds = make_dataset(frame_fill=lambda i: 10)

        audit, out_bytes = processor.process_bytes(dataset_bytes(ds), "unit.dcm")

        assert audit.pixel_regions_redacted == []
        arr = read(out_bytes).pixel_array
        assert np.all(region(arr, PII_BOX) == 10), "no fill applied"


class TestMultiFrame:
    """Frame 0 is OCR'd once; its boxes are applied to every frame."""

    def test_ocr_runs_once_regardless_of_frame_count(self):
        ocr = StubOCR()
        processor = build_processor(ocr=ocr, pii=StubPII())
        ds = make_dataset(frames=24, frame_fill=lambda i: 10 + i)

        audit, out_bytes = processor.process_bytes(dataset_bytes(ds), "unit.dcm")

        assert audit.success is True
        assert ocr.call_count == 1, "one OCR call for 24 frames"
        assert ocr.calls[0]["shape"] == (64, 128), "frame 0 only, not the volume"

    def test_boxes_are_applied_to_every_frame(self):
        processor = build_processor(ocr=StubOCR(), pii=StubPII())
        ds = make_dataset(frames=24, frame_fill=lambda i: 10 + i)

        _, out_bytes = processor.process_bytes(dataset_bytes(ds), "unit.dcm")

        arr = read(out_bytes).pixel_array
        assert arr.shape == (24, 64, 128)
        for fi in range(24):
            assert np.all(region(arr[fi], PII_BOX) == 255), f"frame {fi} not redacted"
            # background still carries its per-frame value
            assert arr[fi, 60, 120] == 10 + fi
            assert np.all(region(arr[fi], CLEAN_BOX) == 10 + fi)

    def test_the_audit_records_every_frame_it_filled(self):
        """Fixed in 7d-iii. This test used to pin the under-report.

        It previously asserted a single row at frame 0 for a change applied to
        all 24 frames, and said so: "a reviewer counting redactions from the
        audit log sees one entry". The segment branch already recorded per
        filled frame; only this one did not, because each branch wrote its own
        audit rows. One loop, one convention.

        Detections stay at the frame actually read -- regions say where pixels
        changed, detections say where text was found, and on this path those
        are deliberately different.
        """
        processor = build_processor(ocr=StubOCR(), pii=StubPII())
        ds = make_dataset(frames=24, frame_fill=lambda i: 10 + i)

        audit, _ = processor.process_bytes(dataset_bytes(ds), "unit.dcm")

        assert [e["frame"] for e in audit.pixel_regions_redacted] ==             list(range(24))
        assert all(
            (e["x"], e["y"], e["width"], e["height"]) == (4, 8, 40, 12)
            for e in audit.pixel_regions_redacted
        ), "the same region on every frame"
        assert {e["frame"] for e in audit.detected_pii} == {0}

    def test_rgb_multiframe_fills_all_channels(self):
        processor = build_processor(ocr=StubOCR(), pii=StubPII())
        ds = make_dataset(frames=6, samples=3, frame_fill=lambda i: 10 + i)

        audit, out_bytes = processor.process_bytes(dataset_bytes(ds), "unit.dcm")

        arr = read(out_bytes).pixel_array
        assert arr.shape == (6, 64, 128, 3)
        for fi in range(6):
            block = region(arr[fi], PII_BOX)
            assert block.shape == (12, 40, 3)
            assert np.all(block == 255), f"frame {fi}: all 3 channels filled"


class TestFillValue:
    """The fill is resolved per image, not taken from the dtype alone.

    ``fill_color`` defaults to WHITE, which on MONOCHROME2 is dtype max --
    the value the old dtype-only code produced, so default output is
    unchanged.  What changes is everything the dtype does not describe:
    MONOCHROME1's inverted scale, YBR's chroma, and BitsStored.
    """

    @pytest.mark.parametrize(
        "dtype,expected",
        [(np.uint8, 255), (np.uint16, 65535)],
        ids=["uint8", "uint16"],
    )
    def test_fill_is_dtype_max(self, dtype, expected):
        processor = build_processor(ocr=StubOCR(), pii=StubPII())
        ds = make_dataset(dtype=dtype, frames=4, frame_fill=lambda i: 10 + i)

        _, out_bytes = processor.process_bytes(dataset_bytes(ds), "unit.dcm")

        arr = read(out_bytes).pixel_array
        assert arr.dtype == dtype
        for fi in range(4):
            assert np.all(region(arr[fi], PII_BOX) == expected)

    def test_monochrome1_inverts_so_white_is_zero(self):
        """Bug #11 -- MONOCHROME1 runs the other way: 0 is white, max is black.

        Filling it with dtype max, as the old code did, drew a *black* box
        while the caller asked for white.  The request is the same as on
        MONOCHROME2; only the number that satisfies it differs.
        """
        processor = build_processor(ocr=StubOCR(), pii=StubPII())
        ds = make_dataset(photometric="MONOCHROME1", frame_fill=lambda i: 10)

        _, out_bytes = processor.process_bytes(dataset_bytes(ds), "unit.dcm")

        result = read(out_bytes)
        assert result.PhotometricInterpretation == "MONOCHROME1"
        assert np.all(region(result.pixel_array, PII_BOX) == 0), "0 is white here"

    def test_monochrome2_is_unchanged_by_the_resolver(self):
        """The default path must produce exactly what it produced before."""
        processor = build_processor(ocr=StubOCR(), pii=StubPII())
        ds = make_dataset(photometric="MONOCHROME2", frame_fill=lambda i: 10)

        _, out_bytes = processor.process_bytes(dataset_bytes(ds), "unit.dcm")

        assert np.all(region(read(out_bytes).pixel_array, PII_BOX) == 255)

    def test_black_fill_is_selectable_and_inverts_too(self):
        for photometric, expected in [("MONOCHROME2", 0), ("MONOCHROME1", 255)]:
            processor = build_processor(
                ocr=StubOCR(), pii=StubPII(), fill_color=FillColor.BLACK
            )
            ds = make_dataset(photometric=photometric, frame_fill=lambda i: 10)

            _, out_bytes = processor.process_bytes(dataset_bytes(ds), "unit.dcm")

            assert np.all(region(read(out_bytes).pixel_array, PII_BOX) == expected), (
                f"{photometric}: black should be {expected}"
            )

    def test_bits_stored_bounds_the_fill(self):
        """A 12-bit-stored image must not receive a 16-bit white."""
        processor = build_processor(ocr=StubOCR(), pii=StubPII())
        ds = make_dataset(dtype=np.uint16, frame_fill=lambda i: 10)
        ds.BitsStored = 12
        ds.HighBit = 11

        _, out_bytes = processor.process_bytes(dataset_bytes(ds), "unit.dcm")

        assert np.all(region(read(out_bytes).pixel_array, PII_BOX) == 4095)


class TestBoxGeometry:
    """Box coordinates are (x, y, width, height) with x,y the top-left corner."""

    def test_slice_is_y_to_y_plus_height_and_x_to_x_plus_width(self):
        from deid_lab.redaction.ocr_pii import TextBox

        ocr = StubOCR(boxes=[TextBox(x=10, y=20, width=5, height=3,
                                     text="05 NOV 03")])
        processor = build_processor(ocr=ocr, pii=StubPII())
        ds = make_dataset(frame_fill=lambda i: 10)

        _, out_bytes = processor.process_bytes(dataset_bytes(ds), "unit.dcm")

        arr = read(out_bytes).pixel_array
        assert np.all(arr[20:23, 10:15] == 255), "exactly h rows x w cols"
        # one pixel outside on every side is untouched
        assert arr[19, 10] == 10
        assert arr[23, 10] == 10
        assert arr[20, 9] == 10
        assert arr[20, 15] == 10

    def test_boxes_are_clamped_to_image_bounds(self):
        """A box running off the edge is clipped rather than raising."""
        from deid_lab.redaction.ocr_pii import TextBox

        ocr = StubOCR(boxes=[TextBox(x=120, y=60, width=40, height=20,
                                     text="05 NOV 03")])
        processor = build_processor(ocr=ocr, pii=StubPII())
        ds = make_dataset(frame_fill=lambda i: 10)

        audit, out_bytes = processor.process_bytes(dataset_bytes(ds), "unit.dcm")

        assert audit.success is True
        arr = read(out_bytes).pixel_array
        assert np.all(arr[60:64, 120:128] == 255)
        # The audit reports the box as requested, not as clipped
        assert audit.pixel_regions_redacted == [
            {"frame": 0, "x": 120, "y": 60, "width": 40, "height": 20}
        ]
