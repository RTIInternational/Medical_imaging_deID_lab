"""The photometric-aware fill resolver (bugs #2 and #11).

``deid_lab.redaction.fill`` is the single place that answers "what number is
white in *this* image". Phase 5 routes every fill path through it and Phase 6
uses it for filter coordinates, so the table below is a contract, not an
implementation detail.
"""
from __future__ import annotations

import numpy as np
import pytest
from pydicom.dataset import Dataset

from deid_lab.redaction.fill import image_fill_context, resolve_fill, resolve_rgb
from deid_lab.types import FillColor


class TestThePhotometricTable:
    """The four rows the plan specifies, at 8-bit."""

    @pytest.mark.parametrize(
        "photometric,samples,white,black",
        [
            ("MONOCHROME2", 1, 255, 0),
            ("MONOCHROME1", 1, 0, 255),
            ("RGB", 3, (255, 255, 255), (0, 0, 0)),
            ("YBR_FULL", 3, (255, 128, 128), (0, 128, 128)),
            ("YBR_FULL_422", 3, (255, 128, 128), (0, 128, 128)),
        ],
    )
    def test_white_and_black(self, photometric, samples, white, black):
        ctx = {"photometric": photometric, "dtype": np.uint8, "samples": samples}

        assert resolve_fill(FillColor.WHITE, **ctx) == white
        assert resolve_fill(FillColor.BLACK, **ctx) == black

    def test_ybr_white_is_not_all_channels_max(self):
        """All-channels-max on YBR is a saturated green-yellow, not white."""
        white = resolve_fill(
            FillColor.WHITE, photometric="YBR_FULL", dtype=np.uint8, samples=3
        )
        assert white != (255, 255, 255)
        assert white[1] == white[2] == 128, "neutral chroma"

    def test_monochrome1_is_the_exact_inverse_of_monochrome2(self):
        for colour in (FillColor.WHITE, FillColor.BLACK):
            two = resolve_fill(colour, photometric="MONOCHROME2", dtype=np.uint8)
            one = resolve_fill(colour, photometric="MONOCHROME1", dtype=np.uint8)
            assert two + one == 255


class TestDtypeAndBitsStored:
    """Bug #2 -- the 8-bit luminance model wrote 255 into everything."""

    @pytest.mark.parametrize(
        "dtype,expected",
        [(np.uint8, 255), (np.uint16, 65535), (np.uint32, 4294967295)],
    )
    def test_white_scales_to_the_dtype(self, dtype, expected):
        assert resolve_fill(FillColor.WHITE, dtype=dtype) == expected

    @pytest.mark.parametrize("bits,expected", [(8, 255), (10, 1023), (12, 4095), (16, 65535)])
    def test_bits_stored_bounds_white(self, bits, expected):
        assert resolve_fill(FillColor.WHITE, dtype=np.uint16, bits_stored=bits) == expected

    def test_bits_stored_wider_than_the_dtype_is_ignored(self):
        assert resolve_fill(FillColor.WHITE, dtype=np.uint8, bits_stored=16) == 255

    def test_signed_uses_the_signed_extremes(self):
        assert resolve_fill(FillColor.WHITE, dtype=np.int16) == 32767
        assert resolve_fill(FillColor.BLACK, dtype=np.int16) == -32768

    @pytest.mark.parametrize("dtype", [np.float32, np.float64])
    def test_float_is_exactly_zero_and_one(self, dtype):
        """Not 0.9999999999999999 -- the luma weights sum to 1 only in decimal."""
        assert resolve_fill(FillColor.WHITE, dtype=dtype) == 1.0
        assert resolve_fill(FillColor.BLACK, dtype=dtype) == 0.0

    def test_monochrome1_float_is_exact_too(self):
        assert resolve_fill(
            FillColor.WHITE, photometric="MONOCHROME1", dtype=np.float32
        ) == 0.0


class TestArbitraryColours:
    """tag_based_boxes supplies RGB triples from JSON, not just black/white."""

    def test_grey_is_preserved_exactly_at_any_depth(self):
        assert resolve_rgb((128, 128, 128), dtype=np.uint8) == 128
        # 128/255 of full scale, rounded
        assert resolve_rgb((128, 128, 128), dtype=np.uint16) == 32896

    def test_primaries_become_their_luma_on_grayscale(self):
        assert resolve_rgb((255, 0, 0), dtype=np.uint8) == 76    # 0.299
        assert resolve_rgb((0, 255, 0), dtype=np.uint8) == 150   # 0.587
        assert resolve_rgb((0, 0, 255), dtype=np.uint8) == 29    # 0.114

    def test_rgb_passes_through_on_three_samples(self):
        assert resolve_rgb((10, 20, 30), photometric="RGB", dtype=np.uint8,
                           samples=3) == (10, 20, 30)

    def test_out_of_gamut_ybr_is_clamped_not_wrapped(self):
        """Saturated primaries overflow BT.601; clamping is correct, wrapping is not."""
        for channel in resolve_rgb((0, 0, 255), photometric="YBR_FULL",
                                   dtype=np.uint8, samples=3):
            assert 0 <= channel <= 255

    def test_a_scalar_colour_is_accepted(self):
        assert resolve_rgb(200, dtype=np.uint8) == 200


class TestImageFillContext:
    def test_reads_photometric_samples_and_bits_from_the_dataset(self):
        ds = Dataset()
        ds.PhotometricInterpretation = "MONOCHROME1"
        ds.SamplesPerPixel = 1
        ds.BitsStored = 12

        ctx = image_fill_context(ds, np.zeros((4, 4), dtype=np.uint16))

        assert ctx == {
            "photometric": "MONOCHROME1",
            "dtype": np.dtype(np.uint16),
            "samples": 1,
            "bits_stored": 12,
        }

    def test_falls_back_to_the_array_when_there_is_no_dataset(self):
        ctx = image_fill_context(None, np.zeros((4, 4, 3), dtype=np.uint8))

        assert ctx["photometric"] == "RGB"
        assert ctx["samples"] == 3
        assert ctx["bits_stored"] is None

    def test_a_silent_dataset_does_not_raise(self):
        ctx = image_fill_context(Dataset(), np.zeros((4, 4), dtype=np.uint8))

        assert ctx["photometric"] == "MONOCHROME2"
        assert ctx["samples"] == 1

    def test_unparseable_bits_stored_is_ignored(self):
        ds = Dataset()
        ds.PhotometricInterpretation = "MONOCHROME2"
        ds.BitsStored = "not a number"

        assert image_fill_context(ds, np.zeros((4, 4), np.uint16))["bits_stored"] is None


class TestPaletteColor:
    def test_treated_as_monochrome_rather_than_raising(self):
        """Documented limitation: indices into a LUT are not predictable.

        Any constant still obscures the region, which is what redaction
        needs; the rendered colour depends on the palette.
        """
        value = resolve_fill(
            FillColor.BLACK, photometric="PALETTE COLOR", dtype=np.uint8, samples=1
        )
        assert value == 0
