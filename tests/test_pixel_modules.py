"""The 5c extraction is an alias, not a copy.

Phase 5c lifted the pixel codec out of ``processors/dicom.py`` into
``processors/pixels.py`` and ``processors/compression.py``, by AST span rather
than retyped. ``DICOMProcessor`` keeps every moved name bound, because two
tools call them off the class as unbound statics and because a traceback
should land on the real function.

That arrangement has one failure mode: someone "fixes" an alias by pasting the
body back. These tests assert **object identity**, not behaviour, so a copy
that behaves identically today still fails. It is the same guard ``cli.py``'s
eleven module aliases already carry, for the same reason.

The encode lock gets its own section. Two lock objects would serialise nothing
while looking exactly like correct code, and the failure they permit is a
Windows access violation with no traceback -- the process simply vanishes. An
identity assertion is the only thing that catches it.
"""
from __future__ import annotations

import ast
import pathlib
import threading
import warnings

import numpy as np
import pytest

from conftest import build_processor, make_dataset
from deid_lab.processors import compression, pixels
from deid_lab.processors import dicom as dicom_module
from deid_lab.processors.dicom import DICOMProcessor

PACKAGE = pathlib.Path(dicom_module.__file__).resolve().parent.parent


# ───────────────────────────────────────────────────────────────────────────
# The aliases are the module functions
# ───────────────────────────────────────────────────────────────────────────
class TestAliasesAreIdentity:
    @pytest.mark.parametrize(
        "attribute,target",
        [
            ("_safe_pixel_array", "safe_pixel_array"),
            ("_decompress_if_needed", "decompress_if_needed"),
            ("_normalize_to_uint8", "normalize_to_uint8"),
            ("_has_pixel_data", "has_pixel_data"),
        ],
    )
    def test_class_static_is_the_pixels_function(self, attribute, target):
        assert getattr(DICOMProcessor, attribute) is getattr(pixels, target), (
            f"DICOMProcessor.{attribute} is no longer pixels.{target} -- "
            f"a copy has crept back in"
        )

    @pytest.mark.parametrize(
        "name", ["apply_windowing", "monochrome_to_rgb"]
    )
    def test_module_level_reexport_is_the_pixels_function(self, name):
        assert getattr(dicom_module, name) is getattr(pixels, name)

    def test_the_tools_calling_convention_still_works(self):
        """``tools/audit_layout_coverage.py`` calls these unbound.

        ``DICOMProcessor._safe_pixel_array(ds)`` with no instance. Both tools
        do it, and CLAUDE.md records that they break against a stale install
        -- so this is the assertion that says which spelling they rely on.
        """
        ds = make_dataset(rows=8, cols=8)

        frames = DICOMProcessor._safe_pixel_array(ds)
        normalised = DICOMProcessor._normalize_to_uint8(frames)

        assert frames.shape == (8, 8)
        assert normalised.dtype == np.uint8


# ───────────────────────────────────────────────────────────────────────────
# One lock, two names
# ───────────────────────────────────────────────────────────────────────────
class TestTheEncodeLockIsShared:
    def test_both_spellings_are_the_same_object(self):
        assert dicom_module._ENCODE_LOCK is compression._ENCODE_LOCK, (
            "two locks serialise nothing"
        )

    def test_it_is_still_a_real_lock(self):
        assert isinstance(compression._ENCODE_LOCK, type(threading.Lock()))

    #: Every ``threading.Lock()`` the package constructs, and the job it does.
    #: Exactly one may be an encode lock. A new entry needs a reason that is
    #: *not* "serialise the encoder" -- that job already has its lock.
    LOCKS = {
        "processors/compression.py": "the encode lock, shared with dicom.py",
        "triage/survey.py": (
            "the S3 header reader's request tally, bumped from the survey's "
            "thread pool. Serialises a Counter, never an encoder."
        ),
    }

    def test_the_package_constructs_only_the_listed_locks(self):
        """Counted in the source, so a second one cannot appear unnoticed.

        Identity above proves the two *known* names agree; this proves nobody
        added a third module with its own ``threading.Lock()`` for the same
        job. Each lock is listed with what it is for, and each module may
        construct one.

        ⚠️ This was "exactly one lock in the package" until the concurrent
        header survey needed a lock for an unrelated counter. Widened by name,
        not loosened: a second lock anywhere else still fails.
        """
        constructions = []
        for path in sorted(PACKAGE.rglob("*.py")):
            if "tests" in path.parts:
                continue
            tree = ast.parse(path.read_text(encoding="utf-8"))
            for node in ast.walk(tree):
                if (isinstance(node, ast.Call)
                        and isinstance(node.func, ast.Attribute)
                        and node.func.attr == "Lock"):
                    constructions.append(path.relative_to(PACKAGE).as_posix())

        assert constructions == sorted(self.LOCKS), (
            f"expected exactly these threading.Lock() constructions, one each: "
            f"{sorted(self.LOCKS)}; found {constructions}"
        )


# ───────────────────────────────────────────────────────────────────────────
# The three that could not be plain aliases
# ───────────────────────────────────────────────────────────────────────────
class TestCompressionDelegatesPassTheSetting:
    """``self.compression`` is the only processor state these ever read.

    That is what let them move at all -- and it is also the thing a delegate
    can silently get wrong, by passing a default instead of the instance's
    value. Each test below would pass against a delegate that forwarded
    nothing, so each asserts on an effect of the *specific* setting.
    """

    def test_validate_rejects_an_unknown_method_through_the_delegate(self):
        with pytest.raises(ValueError, match="Invalid compression method"):
            build_processor(enable_ocr=False, compression="zip")

    def test_validate_accepts_every_documented_method(self):
        for method in sorted(compression.VALID_COMPRESSION_METHODS):
            build_processor(enable_ocr=False, compression=method)

    def test_apply_compression_uses_the_instance_setting(self):
        """``rle`` must actually encode; ``none`` must leave the syntax alone.

        A delegate hard-coding ``"none"`` passes a "did not crash" test and
        fails this one.
        """
        from pydicom.uid import ExplicitVRLittleEndian, RLELossless

        arr = np.arange(64, dtype=np.uint8).reshape(8, 8)

        compressed = make_dataset(rows=8, cols=8)
        compressed.PixelData = arr.tobytes()
        build_processor(enable_ocr=False, compression="rle") \
            ._apply_compression(compressed)

        untouched = make_dataset(rows=8, cols=8)
        untouched.PixelData = arr.tobytes()
        build_processor(enable_ocr=False, compression="none") \
            ._apply_compression(untouched)

        assert compressed.file_meta.TransferSyntaxUID == RLELossless
        assert untouched.file_meta.TransferSyntaxUID == ExplicitVRLittleEndian

    @pytest.mark.parametrize("method", ["rle"])
    def test_pixels_survive_a_compress_decompress_round_trip(self, method):
        """The equivalence harness cannot check this, so a test must.

        Output bytes are not comparable across runs -- ``compress()`` assigns
        a fresh ``SOPInstanceUID`` every call, so the same input twice gives
        different bytes and a different ``audit.output_hash``. Decoded pixels
        *are* comparable, and both of these methods are lossless.

        This is the only coverage that runs 5c's moved compression path end to
        end: none of the four equivalence configurations enables compression.

        ⚠️ The fixture is 32x32 because **JPEG 2000 cannot encode a 16x16
        image here**: OpenJPEG returns a bare failure from
        ``opj_start_compress()``, the encoder raises, and the code does the
        documented thing -- warns and keeps the file uncompressed. Measured at
        16 (fails), 32, 64 and 128 (all fine). A smaller fixture makes correct
        fallback behaviour look like a broken encoder.
        """
        from pydicom.pixels.encoders.base import get_encoder

        try:
            encoder = get_encoder(
                {"rle": "1.2.840.10008.1.2.5",
                 "jpeg2000": "1.2.840.10008.1.2.4.90"}[method]
            )
        except (NotImplementedError, KeyError):  # pragma: no cover
            pytest.skip(f"no {method} encoder registered")
        if not encoder.is_available:  # pragma: no cover
            pytest.skip(f"{method}: {encoder.missing_dependencies}")

        arr = (np.arange(32 * 32, dtype=np.uint32) % 256).astype(
            np.uint8).reshape(32, 32)
        ds = make_dataset(rows=32, cols=32)
        ds.PixelData = arr.tobytes()

        build_processor(enable_ocr=False, compression=method) \
            ._apply_compression(ds)
        assert ds.file_meta.TransferSyntaxUID.is_compressed, (
            f"{method} silently fell back to uncompressed"
        )

        pixels.decompress_if_needed(ds, pixel_already_raw=False)

        assert np.array_equal(ds.pixel_array, arr)

    def test_jpeg2000_converts_monochrome_to_rgb_on_the_way_out(self):
        """Deliberate, documented, and lossless in value -- not in shape.

        ``prepare_for_compression`` converts MONOCHROME to RGB for JPEG 2000,
        so a grayscale input comes back three-channel with the value
        replicated. That is why it is not folded into the round-trip test
        above: JPEG 2000 here preserves *values*, not the array's shape, and a
        test asserting identity would be asserting the wrong contract.

        Nothing covered this before 5c, which is how a plausible-looking
        identity assertion got written in the first place.
        """
        from pydicom.pixels.encoders.base import get_encoder

        try:
            encoder = get_encoder("1.2.840.10008.1.2.4.90")
        except (NotImplementedError, KeyError):  # pragma: no cover
            pytest.skip("no JPEG 2000 encoder registered")
        if not encoder.is_available:  # pragma: no cover
            pytest.skip(f"jpeg2000: {encoder.missing_dependencies}")

        arr = (np.arange(32 * 32, dtype=np.uint32) % 256).astype(
            np.uint8).reshape(32, 32)
        ds = make_dataset(rows=32, cols=32)
        ds.PixelData = arr.tobytes()

        build_processor(enable_ocr=False, compression="jpeg2000") \
            ._apply_compression(ds)
        assert ds.file_meta.TransferSyntaxUID.is_compressed
        pixels.decompress_if_needed(ds, pixel_already_raw=False)

        out = ds.pixel_array
        assert out.shape == (32, 32, 3), "monochrome was not promoted to RGB"
        assert ds.PhotometricInterpretation == "RGB"
        assert ds.SamplesPerPixel == 3
        assert np.array_equal(out[..., 0], out[..., 1])
        assert np.array_equal(out[..., 0], out[..., 2])
        assert np.array_equal(out[..., 0], arr), "values were not preserved"

    def test_prepare_for_compression_is_a_no_op_below_jpeg2000(self):
        """It only converts for JPEG 2000, and reads the setting to know."""
        ds = make_dataset(rows=8, cols=8)
        before = bytes(ds.PixelData)

        build_processor(enable_ocr=False, compression="rle") \
            ._prepare_for_compression(ds)

        assert bytes(ds.PixelData) == before
        assert ds.PhotometricInterpretation == "MONOCHROME2"


# ───────────────────────────────────────────────────────────────────────────
# The guard Phase 1 kept, and nobody had tested
# ───────────────────────────────────────────────────────────────────────────
class TestConstantFrames:
    """A frame where every pixel is the same value divides by zero.

    Phase 1 deleted a dead ``_apply_windowing`` / ``_monochrome_to_rgb`` twin
    and recorded *why* it mattered: the dead copy normalised without a guard,
    so a constant frame divided by zero, while the live copy checked
    ``max_val > min_val`` first. That was the argument for the deletion.

    **The guard in the surviving copies was never tested**, and the obvious
    test does not test it. Two mutations replacing it with ``if True:``
    survived the 856-test suite, and they survived a first round of these
    tests too: unguarded, ``0 / 0 * 255`` is ``nan``, and ``nan`` cast to
    ``uint8`` is **0** -- exactly what the guard returns. The value is
    identical either way.

    What actually differs is that the unguarded path raises two
    ``RuntimeWarning``s, *invalid value encountered in divide* and *in cast*,
    and relies on an undefined float-to-integer conversion for its answer. So
    these assert on the warnings as well as the values. An all-black or
    all-white frame is ordinary: cine padding, a blanked frame, a calibration
    image.
    """

    def test_normalize_to_uint8_returns_zeros_for_a_flat_frame(self):
        flat = np.full((8, 8), 200, dtype=np.uint16)

        with warnings.catch_warnings():
            warnings.simplefilter("error", RuntimeWarning)
            out = pixels.normalize_to_uint8(flat)

        assert out.dtype == np.uint8
        assert (out == 0).all(), f"got {np.unique(out)}"

    def test_monochrome_to_rgb_returns_zeros_for_a_flat_frame(self):
        """The guard is here, not in ``apply_windowing``, which only clips."""
        flat = np.full((8, 8), 200, dtype=np.uint16)
        ds = make_dataset(rows=8, cols=8)

        with warnings.catch_warnings():
            warnings.simplefilter("error", RuntimeWarning)
            out = pixels.monochrome_to_rgb(ds, flat)

        assert out.shape == (8, 8, 3)
        assert (out == 0).all(), f"got {np.unique(out)}"

    def test_monochrome_to_rgb_still_scales_a_varying_frame(self):
        """The control: without it, ``if False:`` would also pass above."""
        varying = np.arange(64, dtype=np.uint16).reshape(8, 8)
        ds = make_dataset(rows=8, cols=8)

        out = pixels.monochrome_to_rgb(ds, varying)

        assert out[0, 0, 0] == 0
        assert out[7, 7, 0] == 255

    def test_a_flat_frame_survives_the_whole_processor(self):
        """End to end, because the unit guards are only half the story."""
        ds = make_dataset(rows=8, cols=8)
        ds.PixelData = np.full((8, 8), 77, dtype=np.uint8).tobytes()

        audit, payload = build_processor(enable_ocr=False).process_bytes(
            bytes(_as_part10(ds)), "flat.dcm"
        )

        assert audit.success is True
        assert payload is not None


def _as_part10(ds):
    from conftest import dataset_bytes

    return dataset_bytes(ds)


# ───────────────────────────────────────────────────────────────────────────
# Dependency direction
# ───────────────────────────────────────────────────────────────────────────
class TestTheNewModulesDoNotImportBack:
    @pytest.mark.parametrize("module", ["pixels.py", "compression.py"])
    def test_no_import_of_the_processor_they_were_cut_from(self, module):
        """A cycle here would be invisible until an unlucky import order.

        ``dicom.py`` imports both; either importing ``dicom`` back closes the
        loop. ``compression`` importing ``pixels`` is fine and intended.
        """
        source = (PACKAGE / "processors" / module).read_text(encoding="utf-8")
        tree = ast.parse(source)

        imported = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom) and node.module:
                imported.add(node.module)
            elif isinstance(node, ast.Import):
                imported.update(alias.name for alias in node.names)

        assert not any("processors.dicom" in name for name in imported), (
            f"{module} imports the module it was extracted from"
        )
