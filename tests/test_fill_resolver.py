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

from deid_lab.redaction.fill import (
    image_fill_context, resolve_fill, resolve_for, resolve_rgb)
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


class TestResolveFor:
    """``resolve_for`` -- the one "this colour, on this array" entry point.

    Phase 5g. Two callers had written its two steps themselves:
    ``tag_based_boxes._resolve`` and ``PixelRedactor.draw_boxes_on_pii``.
    Both steps are easy to get subtly wrong, and both were being got right
    twice rather than once.
    """

    def test_it_defaults_the_context_from_the_array(self):
        """No dataset means MONOCHROME2 at the array's dtype."""
        array = np.zeros((4, 4), dtype=np.uint16)

        assert resolve_for(FillColor.WHITE, array) == 65535
        assert resolve_for(FillColor.BLACK, array) == 0

    def test_a_supplied_context_wins_over_the_array(self):
        """The array alone cannot tell MONOCHROME1 from MONOCHROME2."""
        array = np.zeros((4, 4), dtype=np.uint16)
        context = {"photometric": "MONOCHROME1", "dtype": np.uint16,
                   "samples": 1, "bits_stored": None}

        assert resolve_for(FillColor.WHITE, array, context) == 0

    def test_the_arrays_dtype_overrides_the_contexts(self):
        """The context may describe a different array than the one written to.

        A cine's context is built once from frame 0 or from the whole stack;
        the value has to land in the dtype of whatever is being drawn on. A
        stale dtype is how white becomes 255 out of 65535 -- bug #11's
        original shape.
        """
        array = np.zeros((4, 4), dtype=np.uint16)
        stale = {"photometric": "MONOCHROME2", "dtype": np.uint8,
                 "samples": 1, "bits_stored": None}

        assert resolve_for(FillColor.WHITE, array, stale) == 65535

    def test_it_takes_an_rgb_triple_as_well_as_a_fillcolor(self):
        """Tag-based rules supply JSON triples; scan mode supplies a
        FillColor. One function rather than two."""
        array = np.zeros((4, 4), dtype=np.uint8)

        assert resolve_for((255, 255, 255), array) == 255
        assert resolve_for(FillColor.WHITE, array) == 255

    def test_it_takes_a_bare_scalar_grey_level(self):
        array = np.zeros((4, 4), dtype=np.uint8)

        assert resolve_for(200, array) == 200

    def test_bits_stored_from_the_context_is_respected(self):
        array = np.zeros((4, 4), dtype=np.uint16)
        context = {"photometric": "MONOCHROME2", "dtype": np.uint16,
                   "samples": 1, "bits_stored": 12}

        assert resolve_for(FillColor.WHITE, array, context) == 4095


class TestTheFillValueDefaultIsNotAColour:
    """``redact_*``'s ``fill_value=0`` default, pinned rather than trusted.

    The signature is frozen API and predates the resolver, so the default
    stays. What it *means* is worth stating in a test: 0 is a raw pixel value,
    so it is black on MONOCHROME2 and white on MONOCHROME1 -- the exact
    confusion bug #11 was.
    """

    def test_zero_is_black_on_monochrome2_and_white_on_monochrome1(self):
        for photometric, expected_for_black in (
            ("MONOCHROME2", 0), ("MONOCHROME1", 65535),
        ):
            context = {"photometric": photometric, "dtype": np.uint16,
                       "samples": 1, "bits_stored": None}
            resolved = resolve_fill(FillColor.BLACK, **context)
            assert resolved == expected_for_black, photometric

    def test_every_redaction_call_in_the_package_passes_fill_value(self):
        """The default must never be reached in production code.

        Counted in the source: a call that omits it would silently fill with
        0, which is correct on MONOCHROME2 by luck and wrong on MONOCHROME1.
        """
        import ast
        import pathlib

        from deid_lab.processors import dicom as dicom_module

        root = pathlib.Path(dicom_module.__file__).resolve().parent.parent
        bare = []
        for path in sorted(root.rglob("*.py")):
            if "tests" in path.parts:
                continue
            tree = ast.parse(path.read_text(encoding="utf-8"))
            for node in ast.walk(tree):
                if (isinstance(node, ast.Call)
                        and isinstance(node.func, ast.Attribute)
                        and node.func.attr in ("redact_rectangles",
                                               "redact_preclassified")):
                    passed = {kw.arg for kw in node.keywords}
                    if "fill_value" not in passed and len(node.args) < 3:
                        bare.append(
                            f"{path.relative_to(root).as_posix()}:{node.lineno}")

        assert bare == [], f"redaction without an explicit fill: {bare}"


class TestResolveForSurvivors:
    """Three gaps a first round of mutations found in ``resolve_for``.

    Each one is a case the obvious test misses because a 2-D grayscale array
    hides it.
    """

    def test_a_bare_colour_array_is_recognised_as_colour(self):
        """``image_fill_context(None, array)`` reads samples off the shape.

        Falling back to ``resolve_rgb``'s own defaults instead -- samples=1,
        MONOCHROME2 -- collapses an RGB triple to a single luma value, so a
        three-channel box would be filled with one number. Invisible on the
        grayscale arrays the other tests use.
        """
        rgb = np.zeros((4, 4, 3), dtype=np.uint8)

        assert resolve_for((255, 0, 0), rgb) == (255, 0, 0)
        assert resolve_for(FillColor.WHITE, rgb) == (255, 255, 255)

    def test_the_callers_context_is_not_mutated(self):
        """``dict(context)``, not ``context``.

        ``draw_boxes`` builds one context and reuses it for every rectangle;
        writing the dtype back into it would corrupt a context a caller
        intended to reuse across arrays.
        """
        context = {"photometric": "MONOCHROME1", "dtype": np.uint8,
                   "samples": 1, "bits_stored": None}
        before = dict(context)

        resolve_for(FillColor.WHITE, np.zeros((4, 4), dtype=np.uint16), context)

        assert context == before, "resolve_for wrote into the caller's dict"


class TestScanModeOutlineColour:
    """``draw_boxes_on_pii``'s ``box_color``.

    ⚠️ **Nothing in the package or the notebooks passes it.** A mutation
    hard-coding white survived because of that. It is kept rather than removed
    because it is pre-existing public API and Phase 5's contract is that no
    behaviour changes -- but it is a candidate for Phase 9's hygiene pass if
    it still has no callers then. Meanwhile this makes it real.
    """

    def test_an_explicit_outline_colour_is_used(self):
        from deid_lab.redaction.ocr_pii import PixelRedactor, TextBox

        image = np.zeros((20, 20), dtype=np.uint8)
        boxes = [TextBox(x=2, y=2, width=10, height=6, text="05 NOV 03",
                         pii_type="DATE_TEXT")]

        marked, _pii = PixelRedactor.draw_boxes_on_pii(
            image, boxes, pii_detector=None, box_color=(255, 0, 0),
            thickness=1,
        )

        # (255, 0, 0) is pure red: luma 0.299 * 255 = 76 on a grayscale image.
        assert 76 in np.unique(marked), (
            f"expected the red outline to resolve to 76, got "
            f"{sorted(np.unique(marked))}"
        )

    def test_the_default_outline_is_white_for_the_image(self):
        from deid_lab.redaction.ocr_pii import PixelRedactor, TextBox

        image = np.zeros((20, 20), dtype=np.uint8)
        boxes = [TextBox(x=2, y=2, width=10, height=6, text="05 NOV 03",
                         pii_type="DATE_TEXT")]

        marked, _pii = PixelRedactor.draw_boxes_on_pii(
            image, boxes, pii_detector=None, thickness=1,
        )

        assert 255 in np.unique(marked)
