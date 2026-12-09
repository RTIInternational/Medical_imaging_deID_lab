"""1-bit pixel data written back must be packed again.

``pixel_array`` unpacks ``BitsAllocated`` 1 data to one byte per pixel, and
every write-back wrote ``array.tobytes()`` under a header still saying one
bit. pydicom then read eight times the data as eight times as many frames;
the run reported success. Found 2026-12-08 planning the big-endian fix, on
pydicom's own ``liver_1frame.dcm``: a box on a 512x512 mask came out as
8 x 512 x 512 with nothing outside the box matching the source.

pydicom's bundled test data only (``get_testdata_file``), never the local
test set.
"""
from __future__ import annotations

import io
import pathlib

import numpy as np
import pydicom
import pytest
from pydicom.data import get_testdata_file
from pydicom.pixels import pack_bits

from conftest import StubOCR, build_processor
from deid_lab.processors.pixels import encode_pixels, write_pixels
from deid_lab.redaction.ocr_pii import TextBox
from deid_lab.types import (BoundingBoxRule, BoxMode, Coordinate, PixelMode,
                            PredicateComparison)

ONE_BIT = "liver_1frame.dcm"          # 512x512 MONOCHROME2, 1 bit, little endian
BOX = (0, 0, 16, 16)


def _bytes(name=ONE_BIT):
    return pathlib.Path(get_testdata_file(name)).read_bytes()


def _three_frames():
    """liver_1frame repeated as three frames, packed contiguously."""
    ds = pydicom.dcmread(io.BytesIO(_bytes()))
    stack = np.stack([ds.pixel_array] * 3)
    ds.NumberOfFrames = 3
    ds.PixelData = pack_bits(stack)
    buf = io.BytesIO()
    ds.save_as(buf, enforce_file_format=True)
    return buf.getvalue(), stack


def _rule(colour=(255, 255, 255)):
    return BoundingBoxRule(
        name="banner",
        conditions=[[PredicateComparison(operator="equals", tag_name="BitsAllocated",
                                         value="1")]],
        boxes=[Coordinate(x=BOX[0], y=BOX[1], width=BOX[2], height=BOX[3])],
        mode=BoxMode.FILLED, color=colour, thickness=1)


def _run(processor, data):
    audit, out = processor.process_bytes(data, "x.dcm")
    assert audit.success, audit.errors
    return audit, pydicom.dcmread(io.BytesIO(out))      # no force: Part 10


class TestEncoding:
    def test_one_bit_is_packed(self):
        ds = pydicom.dcmread(io.BytesIO(_bytes()))
        assert encode_pixels(ds, ds.pixel_array) == ds.PixelData

    def test_eight_bit_is_unchanged(self):
        ds = pydicom.dcmread(get_testdata_file("examples_rgb_color.dcm"))
        assert encode_pixels(ds, ds.pixel_array) == ds.pixel_array.tobytes()

    def test_write_pixels_round_trips(self):
        ds = pydicom.dcmread(io.BytesIO(_bytes()))
        before = ds.pixel_array.copy()
        write_pixels(ds, before)
        assert np.array_equal(ds.pixel_array, before)


class TestBoxes:
    @pytest.mark.parametrize("compression", ["none", "rle"])
    def test_a_box_on_one_frame(self, compression):
        data = _bytes()
        source = pydicom.dcmread(io.BytesIO(data))
        before = source.pixel_array
        _audit, out = _run(build_processor(enable_ocr=False, compression=compression,
                                           bounding_box_rules=[_rule()]), data)
        if compression == "none":
            assert out.BitsAllocated == 1
            assert len(out.PixelData) == len(source.PixelData)
        after = out.pixel_array
        assert after.shape == before.shape
        assert (after[:16, :16] == 1).all()                 # white on MONOCHROME2
        assert np.array_equal(after[16:, :], before[16:, :])
        assert np.array_equal(after[:, 16:], before[:, 16:])

    def test_a_box_on_every_frame(self):
        data, before = _three_frames()
        _audit, out = _run(build_processor(enable_ocr=False,
                                           bounding_box_rules=[_rule((0, 0, 0))]), data)
        after = out.pixel_array
        assert after.shape == before.shape == (3, 512, 512)
        assert (after[:, :16, :16] == 0).all()
        assert np.array_equal(after[:, 16:, :], before[:, 16:, :])


class TestRedaction:
    def test_ocr_redaction(self):
        data = _bytes()
        before = pydicom.dcmread(io.BytesIO(data)).pixel_array
        ocr = StubOCR(boxes=[TextBox(x=4, y=8, width=40, height=12, text="05 NOV 03")])
        audit, out = _run(build_processor(ocr=ocr), data)
        assert audit.detected_pii
        after = out.pixel_array
        assert after.shape == before.shape
        assert len(out.PixelData) == len(pydicom.dcmread(io.BytesIO(data)).PixelData)
        assert np.array_equal(after[100:, :], before[100:, :])
        assert (after[8:20, 4:44] == 1).all()                # redacted white

    def test_mark_mode_is_readable(self):
        ocr = StubOCR(boxes=[TextBox(x=4, y=8, width=40, height=12, text="05 NOV 03")])
        _audit, out = _run(build_processor(ocr=ocr, pixel_mode=PixelMode.MARK), _bytes())
        assert out.pixel_array.shape == (512, 512)
