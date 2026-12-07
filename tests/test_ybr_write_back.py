"""Colour pixels written back must be labelled as what was decoded.

pydicom 3's ``pixel_array`` hands back **RGB** for ``YBR_FULL``,
``YBR_FULL_422``, ``YBR_ICT`` and ``YBR_RCT``, always pixel-interleaved. Every
place that wrote a decoded array back to ``PixelData`` kept the header's YBR
label (and its ``PlanarConfiguration``), and the fill colour was resolved for
YBR and painted onto the RGB array. Found 2026-12-07 measuring the local test
set:

* ``YBR_FULL_422`` (every ultrasound cine in it): RGB bytes are a third more
  than the header allows, so pydicom refused the output -- 26 of 27 redacted
  files unreadable in a normal redaction run, all 27 under ``--compression
  rle``.
* ``YBR_FULL``: readable, every colour shifted (by up to 135 levels).
* Either: "white" boxes salmon, ``(255, 128, 128)``.
* RGB stored plane by plane (``PlanarConfiguration`` 1): written back
  interleaved under a planar label, so scrambled.

The files used here are pydicom's own test data, shipped inside the pydicom
wheel and read through ``get_testdata_file`` -- nothing from the local test
set, which must never enter this repository. They are also the first
JPEG-compressed inputs the suite has had.
"""
from __future__ import annotations

import io
import pathlib

import numpy as np
import pydicom
import pytest
from pydicom.data import get_testdata_file
from pydicom.pixels import get_decoder

from conftest import build_processor
from deid_lab.processors.pixels import (
    DECODED_AS_RGB,
    decoded_photometric,
    label_as_decoded,
)
from deid_lab.redaction.fill import image_fill_context
from deid_lab.types import (
    BoundingBoxRule,
    BoxMode,
    Coordinate,
    PixelMode,
    PredicateComparison,
)

YBR_422_JPEG = "SC_rgb_dcmtk_+eb+cy+s2.dcm"        # like the test-set ultrasound
YBR_FULL_JPEG = "SC_rgb_jpeg_dcmtk.dcm"
YBR_422_NATIVE = "SC_ybr_full_422_uncompressed.dcm"
YBR_RCT_J2K = "GDCMJ2K_TextGBR.dcm"
RGB_INTERLEAVED = "examples_rgb_color.dcm"          # native RGB, little endian
BOX = (0, 0, 20, 20)                                 # x, y, width, height


def _path(name):
    return get_testdata_file(name)


def _source(name):
    ds = pydicom.dcmread(_path(name))
    return ds, ds.pixel_array


def _box_rule(ds, color=(255, 255, 255)):
    return BoundingBoxRule(
        name="banner",
        conditions=[[PredicateComparison(
            operator="equals", tag_name="PhotometricInterpretation",
            value=str(ds.PhotometricInterpretation))]],
        boxes=[Coordinate(x=BOX[0], y=BOX[1], width=BOX[2], height=BOX[3])],
        mode=BoxMode.FILLED, color=color, thickness=2,
    )


def _run(processor, name):
    audit, out = processor.process_bytes(pathlib.Path(_path(name)).read_bytes(),
                                         "x.dcm")
    assert audit.success, audit.errors
    return audit, pydicom.dcmread(io.BytesIO(out))   # no force: must be Part 10


def _outside(arr):
    """Everything right of and below the box."""
    return arr[..., BOX[1] + BOX[3]:, BOX[0] + BOX[2]:, :]


# ───────────────────────────────────────────── the rule matches pydicom ──
def _colour_test_files():
    root = pathlib.Path(pydicom.__file__).parent / "data" / "test_files"
    out = []
    for p in sorted(root.glob("*.dcm")):
        try:
            ds = pydicom.dcmread(p, stop_before_pixels=True)
        except Exception:
            continue
        if int(ds.get("SamplesPerPixel", 1) or 1) >= 3:
            out.append(p.name)
    return out


@pytest.mark.parametrize("name", _colour_test_files())
def test_decoded_photometric_agrees_with_pydicoms_decoder(name):
    """A pydicom upgrade that changes what pixel_array returns fails here."""
    ds = pydicom.dcmread(_path(name))
    decoder = get_decoder(ds.file_meta.TransferSyntaxUID)
    if not decoder.is_available:
        pytest.skip("no plugin for this transfer syntax")
    _arr, meta = decoder.as_array(ds, index=0)
    assert decoded_photometric(ds) == meta["photometric_interpretation"]
    assert meta.get("planar_configuration", 0) == 0


def test_every_ybr_form_is_covered_by_a_bundled_file():
    seen = {str(pydicom.dcmread(_path(n), stop_before_pixels=True)
                .PhotometricInterpretation) for n in _colour_test_files()}
    assert {"YBR_FULL", "YBR_FULL_422", "YBR_RCT"} <= seen
    assert DECODED_AS_RGB >= {"YBR_FULL", "YBR_FULL_422", "YBR_ICT", "YBR_RCT"}


def test_monochrome_and_rgb_keep_their_label():
    ds = pydicom.Dataset()
    ds.PhotometricInterpretation, ds.SamplesPerPixel = "MONOCHROME1", 1
    assert decoded_photometric(ds) == "MONOCHROME1"
    label_as_decoded(ds)
    assert ds.PhotometricInterpretation == "MONOCHROME1"
    assert "PlanarConfiguration" not in ds


def test_label_as_decoded_is_idempotent():
    ds, _ = _source(YBR_422_JPEG)
    label_as_decoded(ds)
    label_as_decoded(ds)
    assert (ds.PhotometricInterpretation, ds.PlanarConfiguration) == ("RGB", 0)


def test_the_fill_context_describes_the_decoded_array():
    ds, arr = _source(YBR_422_JPEG)
    assert image_fill_context(ds, arr)["photometric"] == "RGB"


# ──────────────────────────────────────────────── bounding-box write ──
class TestBoxWriteBack:
    @pytest.mark.parametrize("name", [YBR_422_JPEG, YBR_FULL_JPEG,
                                      YBR_422_NATIVE, YBR_RCT_J2K])
    @pytest.mark.parametrize("compression", ["none", "rle", "jpeg2000"])
    def test_readable_rgb_white_box_rest_unchanged(self, name, compression):
        ds, before = _source(name)
        audit, out = _run(build_processor(enable_ocr=False, compression=compression,
                                          bounding_box_rules=[_box_rule(ds)]), name)
        assert audit.tag_based_boxes_drawn
        after = out.pixel_array                     # raised for YBR_FULL_422
        assert out.PhotometricInterpretation == "RGB"
        assert out.PlanarConfiguration == 0
        assert tuple(after[5, 5]) == (255, 255, 255), "white, not salmon"
        assert np.array_equal(_outside(after), _outside(before)), \
            "no colour shift outside the box"

    def test_black_is_black(self):
        ds, _ = _source(YBR_422_JPEG)
        _audit, out = _run(build_processor(
            enable_ocr=False, bounding_box_rules=[_box_rule(ds, (0, 0, 0))]),
            YBR_422_JPEG)
        assert tuple(out.pixel_array[5, 5]) == (0, 0, 0)

    def test_planar_rgb_is_written_interleaved_and_says_so(self):
        """Built from a little-endian RGB file: the bundled planar one is big
        endian, which the processor cannot save at all (a separate issue)."""
        ds, before = _source(RGB_INTERLEAVED)
        ds.PixelData = before.transpose(2, 0, 1).tobytes()     # plane by plane
        ds.PlanarConfiguration = 1
        assert np.array_equal(ds.pixel_array, before)
        buf = io.BytesIO()
        ds.save_as(buf, enforce_file_format=True)

        audit, data = build_processor(
            enable_ocr=False, bounding_box_rules=[_box_rule(ds)]
        ).process_bytes(buf.getvalue(), "x.dcm")
        assert audit.success, audit.errors
        out = pydicom.dcmread(io.BytesIO(data))
        assert out.PlanarConfiguration == 0
        after = out.pixel_array
        assert tuple(after[5, 5]) == (255, 255, 255)
        assert np.array_equal(_outside(after), _outside(before)), "not scrambled"


# ──────────────────────────────────────────────── OCR redaction write ──
class TestRedactionWriteBack:
    """The stub OCR reports a date at (4, 8, 40x12) on every frame."""

    @pytest.mark.parametrize("compression", ["none", "rle"])
    def test_redacted_ultrasound_is_readable_and_white(self, compression):
        _ds, before = _source(YBR_422_JPEG)
        audit, out = _run(build_processor(compression=compression), YBR_422_JPEG)
        assert audit.detected_pii
        after = out.pixel_array
        assert out.PhotometricInterpretation == "RGB"
        assert tuple(after[10, 10]) == (255, 255, 255)
        assert np.array_equal(after[60:, 60:], before[60:, 60:])

    def test_mark_mode_outline_is_readable(self):
        _audit, out = _run(build_processor(pixel_mode=PixelMode.MARK),
                           YBR_422_JPEG)
        assert out.PhotometricInterpretation == "RGB"
        out.pixel_array


# ─────────────────────────────────────────── decompression for encode ──
def test_an_untouched_file_compressed_is_readable_and_unchanged():
    _ds, before = _source(YBR_422_JPEG)
    _audit, out = _run(build_processor(enable_ocr=False, compression="rle"),
                       YBR_422_JPEG)
    assert out.file_meta.TransferSyntaxUID == pydicom.uid.RLELossless
    assert out.PhotometricInterpretation == "RGB"
    assert np.array_equal(out.pixel_array, before)


def test_an_untouched_file_uncompressed_keeps_its_jpeg_and_label():
    _audit, out = _run(build_processor(enable_ocr=False), YBR_422_JPEG)
    assert out.file_meta.TransferSyntaxUID == pydicom.uid.JPEGBaseline8Bit
    assert out.PhotometricInterpretation == "YBR_FULL_422"
