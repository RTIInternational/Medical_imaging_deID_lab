"""Big-endian input whose pixels are rewritten or compressed is converted.

Explicit VR Big Endian files were refused by every run that changed the
pixels or compressed: rewritten files are written little endian, and
pydicom's ``save_as`` will not convert byte order. All seven big-endian
files in pydicom's own test data failed with boxes, with RLE and with both
(found 2026-12-07); a header-only run wrote them as read, and still does.
See :mod:`deid_lab.processors.byte_order` for what has to be swapped.

pydicom's bundled test data only, plus a big-endian file built here from
one of them -- none of the bundled ones carries an overlay, a lookup table,
float data or a UN value.
"""
from __future__ import annotations

import io
import logging
import pathlib

import numpy as np
import pydicom
import pytest
from pydicom.data import get_testdata_file
from pydicom.dataset import Dataset
from pydicom.sequence import Sequence
from pydicom.uid import ExplicitVRBigEndian, ExplicitVRLittleEndian, RLELossless

from conftest import StubOCR, build_processor
from deid_lab.processors import byte_order
from deid_lab.processors.pixels import encode_pixels
from deid_lab.redaction.fill import image_fill_context, resolve_for
from deid_lab.redaction.ocr_pii import TextBox
from deid_lab.types import (BoundingBoxRule, BoxMode, Coordinate,
                            PredicateComparison)

BIG_ENDIAN = [
    "ExplVR_BigEnd.dcm",                 # 8-bit RGB
    "SC_rgb_small_odd_big_endian.dcm",   # 8-bit RGB, 3x3
    "MR_small_bigendian.dcm",            # 16-bit signed
    "MR_small_expb.dcm",                 # 16-bit signed
    "rtdose_expb.dcm",                   # 32-bit, 15 frames
    "rtdose_expb_1frame.dcm",            # 32-bit
    "liver_expb_1frame.dcm",             # 1-bit
]
BOX = 2                                  # a BOX x BOX square at the origin


def _bytes(name):
    return pathlib.Path(get_testdata_file(name)).read_bytes()


def _rule_for(ds, colour=(0, 0, 0)):
    return BoundingBoxRule(
        name="corner",
        conditions=[[PredicateComparison(operator="equals", tag_name="Rows",
                                         value=str(ds.Rows))]],
        boxes=[Coordinate(x=0, y=0, width=BOX, height=BOX)],
        mode=BoxMode.FILLED, color=colour, thickness=1)


def _run(processor, data):
    audit, out = processor.process_bytes(data, "x.dcm")
    assert audit.success, audit.errors
    return audit, pydicom.dcmread(io.BytesIO(out))      # no force: Part 10


def _frames(arr, ds):
    """*arr* as (frames, rows, cols[, samples])."""
    return arr if int(ds.get("NumberOfFrames", 1) or 1) > 1 else arr[None]


# ───────────────────────────────────────────── the seven bundled files ──
@pytest.mark.parametrize("name", BIG_ENDIAN)
@pytest.mark.parametrize("compression", ["none", "rle"])
@pytest.mark.parametrize("boxes", [True, False])
def test_rewritten_or_compressed_big_endian_is_written(name, compression, boxes):
    if not boxes and compression == "none":
        pytest.skip("header-only: see test_an_untouched_file_stays_big_endian")
    data = _bytes(name)
    source = pydicom.dcmread(io.BytesIO(data))
    before = _frames(source.pixel_array, source)
    rules = [_rule_for(source)] if boxes else None
    _audit, out = _run(build_processor(enable_ocr=False, compression=compression,
                                       bounding_box_rules=rules), data)

    assert out.file_meta.TransferSyntaxUID in (ExplicitVRLittleEndian, RLELossless)
    after = _frames(out.pixel_array, out)
    assert after.shape == before.shape
    assert after.dtype.newbyteorder("=") == before.dtype.newbyteorder("=")
    if boxes:
        black = resolve_for((0, 0, 0), source.pixel_array,
                            image_fill_context(source, source.pixel_array))
        assert (after[:, :BOX, :BOX] == np.asarray(black, dtype=after.dtype)).all()
        assert np.array_equal(after[:, BOX:], before[:, BOX:])
        assert np.array_equal(after[:, :, BOX:], before[:, :, BOX:])
    else:
        assert np.array_equal(after, before)
    # Everything else read the same.
    for keyword in ("Rows", "Columns", "BitsAllocated", "PixelRepresentation",
                    "SOPClassUID"):
        assert out.get(keyword) == source.get(keyword)


@pytest.mark.parametrize("name", BIG_ENDIAN)
def test_an_untouched_file_stays_big_endian(name):
    data = _bytes(name)
    source = pydicom.dcmread(io.BytesIO(data))
    _audit, out = _run(build_processor(enable_ocr=False), data)
    assert out.file_meta.TransferSyntaxUID == ExplicitVRBigEndian
    assert out.PixelData == source.PixelData


def test_ocr_redaction_of_big_endian():
    data = _bytes("MR_small_bigendian.dcm")
    before = pydicom.dcmread(io.BytesIO(data)).pixel_array
    ocr = StubOCR(boxes=[TextBox(x=4, y=8, width=40, height=12, text="05 NOV 03")])
    audit, out = _run(build_processor(ocr=ocr, compression="rle"), data)
    assert audit.detected_pii
    assert out.file_meta.TransferSyntaxUID == RLELossless
    after = out.pixel_array
    assert np.array_equal(after[30:, :], before[30:, :])
    assert (after[8:20, 4:44] == after[8, 4]).all()             # one fill value


# ─────────────────────────────── values held as raw bytes are swapped ──
WORDS = np.arange(1, 9)


def _with_byte_ordered_values():
    """MR_small_bigendian plus one value of each byte-ordered type, a
    nested icon image, a private UN value, written back big endian."""
    ds = pydicom.dcmread(get_testdata_file("MR_small_bigendian.dcm"))
    ds.add_new(0x60000010, "US", 4)                   # overlay rows
    ds.add_new(0x60000011, "US", 4)                   # overlay columns
    ds.add_new(0x60003000, "OW", WORDS.astype(">u2").tobytes())       # OverlayData
    ds.add_new(0x00281201, "OW", WORDS.astype(">u2").tobytes())       # Red LUT data
    ds.add_new(0x00660016, "OF", WORDS.astype(">f4").tobytes())       # point coords
    ds.add_new(0x00660040, "OL", WORDS.astype(">u4").tobytes())       # index list
    ds.add_new(0x00660022, "OD", WORDS.astype(">f8").tobytes())       # double coords
    icon = Dataset()
    icon.Rows, icon.Columns = 2, 4
    icon.add_new(0x7FE00010, "OW", WORDS.astype(">u2").tobytes())
    ds.IconImageSequence = Sequence([icon])
    ds.add_new(0x00090010, "LO", "DEID TEST")
    ds.add_new(0x00091001, "UN", b"\x00\x01\x02\x03")
    buf = io.BytesIO()
    ds.save_as(buf, enforce_file_format=True)          # big endian, as read
    return buf.getvalue()


class TestByteOrderedValues:
    @pytest.fixture(params=["box", "rle"])
    def converted(self, request):
        data = _with_byte_ordered_values()
        assert pydicom.dcmread(io.BytesIO(data)).file_meta.TransferSyntaxUID \
            == ExplicitVRBigEndian
        source = pydicom.dcmread(io.BytesIO(data))
        kw = (dict(bounding_box_rules=[_rule_for(source)]) if request.param == "box"
              else dict(compression="rle"))
        return _run(build_processor(enable_ocr=False, **kw), data)[1]

    @pytest.mark.parametrize("tag,dtype", [
        (0x60003000, "<u2"), (0x00281201, "<u2"), (0x00660016, "<f4"),
        (0x00660040, "<u4"), (0x00660022, "<f8")])
    def test_each_keeps_its_values(self, converted, tag, dtype):
        assert np.array_equal(np.frombuffer(converted[tag].value, dtype=dtype), WORDS)

    def test_a_nested_value_is_swapped_too(self, converted):
        icon = converted.IconImageSequence[0]
        assert np.array_equal(np.frombuffer(icon.PixelData, dtype="<u2"), WORDS)

    def test_numbers_and_text_read_the_same(self, converted):
        assert (converted[0x60000010].value, converted[0x60000011].value) == (4, 4)
        assert converted[0x00090010].value == "DEID TEST"
        assert converted.Rows == 64

    def test_a_un_value_is_kept_as_read(self, converted):
        assert converted[0x00091001].value == b"\x00\x01\x02\x03"


def test_kept_un_values_are_logged(caplog):
    data = _with_byte_ordered_values()
    source = pydicom.dcmread(io.BytesIO(data))
    with caplog.at_level(logging.INFO, logger="deid_lab"):
        _run(build_processor(enable_ocr=False,
                             bounding_box_rules=[_rule_for(source)]), data)
    text = caplog.text
    assert "Converted from Explicit VR Big Endian" in text
    assert "1 UN value(s) kept" in text


# ────────────────────────────────────────────────────────── the parts ──
class TestTheConverter:
    def test_little_endian_is_left_alone(self):
        ds = pydicom.dcmread(get_testdata_file("CT_small.dcm"))
        assert not byte_order.is_big_endian(ds)
        assert byte_order.to_little_endian(ds) == byte_order.Conversion()
        assert ds.file_meta.TransferSyntaxUID != ExplicitVRBigEndian

    def test_it_is_safe_to_call_twice(self):
        ds = pydicom.dcmread(io.BytesIO(_with_byte_ordered_values()))
        first = byte_order.to_little_endian(ds)
        assert first.swapped == 6 and first.kept_un == 1
        assert byte_order.to_little_endian(ds) == byte_order.Conversion()
        assert np.array_equal(np.frombuffer(ds[0x60003000].value, "<u2"), WORDS)

    def test_pixel_data_is_left_to_the_caller(self):
        ds = pydicom.dcmread(get_testdata_file("MR_small_bigendian.dcm"))
        raw = ds.PixelData
        byte_order.to_little_endian(ds)
        assert ds.PixelData == raw
        assert ds.file_meta.TransferSyntaxUID == ExplicitVRLittleEndian

    def test_encode_pixels_writes_little_endian(self):
        ds = pydicom.dcmread(get_testdata_file("MR_small_bigendian.dcm"))
        arr = ds.pixel_array
        assert arr.dtype.byteorder == ">"
        assert encode_pixels(ds, arr) == arr.astype("<i2").tobytes()
