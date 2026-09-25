"""Phase 7c -- what a run writes when it was not asked to change anything.

Two defects, one theme: a step that ran because a file *could* be processed
rather than because it *was*.

#23  ``decompress_if_needed`` was called for every file with pixel data, so a
     compressed input was decoded and rewritten raw even when nothing had
     touched it. Over the corpus: **94.7 MB in, 1.64 GB out across 18 JPEG
     Baseline files**, and the original encoded bytes gone.

#24  ``deid-lab scan --output`` was accepted and discarded. The boxes were
     drawn and thrown away one layer up.

⚠️ These tests assert on **PixelData bytes and the transfer syntax**, not on
``pixel_array``. An existing compressed no-match test
(``test_tag_based_boxes_processor.py``) compares arrays, and arrays survive a
decompression -- which is exactly why #23 lived through it.
"""
from __future__ import annotations

import numpy as np
import pytest
from pydicom.uid import (
    ExplicitVRLittleEndian,
    ImplicitVRLittleEndian,
    RLELossless,
)

import pydicom

from conftest import build_processor, dataset_bytes, make_dataset
from deid_lab.runner.processing import wants_output


def read_back(payload: bytes):
    """conftest's ``read_back`` is a fixture over a path; this is bytes."""
    from io import BytesIO
    return pydicom.dcmread(BytesIO(payload), force=True)


# ───────────────────────────────────────────────────────────────────────────
# #23 -- _needs_uncompressed
# ───────────────────────────────────────────────────────────────────────────
class TestNeedsUncompressed:
    """Two reasons to want raw pixels, and "the file has some" is not one."""

    @pytest.mark.parametrize("already_raw,compression,expected", [
        (False, "none",     False),   # the case #23 got wrong
        (True,  "none",     True),    # a prior step decoded them
        (False, "jpeg2000", True),    # compress() needs a raw source
        (True,  "jpeg2000", True),
        (False, "rle",      True),
        (False, "jpeg",     True),
    ])
    def test_the_truth_table(self, already_raw, compression, expected):
        processor = build_processor(enable_ocr=False, compression=compression)
        ds = make_dataset()
        assert processor._needs_uncompressed(ds, already_raw) is expected

    def test_a_file_with_no_pixels_never_needs_it(self):
        """Short-circuits before the other two, whatever they say."""
        processor = build_processor(enable_ocr=False, compression="jpeg2000")
        ds = make_dataset()
        del ds.PixelData
        assert processor._needs_uncompressed(ds, True) is False


# ───────────────────────────────────────────────────────────────────────────
# #23 -- end to end
# ───────────────────────────────────────────────────────────────────────────
def _compressed():
    """A genuinely RLE-compressed dataset.

    Uncompressed input hides this defect entirely: there is nothing to
    decompress, so the old path and the new one agree.
    """
    arr = np.arange(256, dtype=np.uint8).reshape(16, 16)
    ds = make_dataset(rows=16, cols=16)
    ds.PixelData = arr.tobytes()
    ds.compress(RLELossless)
    return ds, arr


class TestCompressedPixelsSurviveAHeaderOnlyRun:
    def test_the_bytes_are_identical(self):
        ds, _arr = _compressed()
        before = bytes(ds.PixelData)

        processor = build_processor(enable_ocr=False)
        _audit, payload = processor.process_bytes(dataset_bytes(ds), "unit.dcm")

        assert bytes(read_back(payload).PixelData) == before

    def test_the_transfer_syntax_is_preserved(self):
        ds, _arr = _compressed()
        _audit, payload = build_processor(enable_ocr=False).process_bytes(
            dataset_bytes(ds), "unit.dcm")
        assert read_back(payload).file_meta.TransferSyntaxUID == RLELossless

    def test_it_does_not_inflate(self):
        """The corpus measured 17x. Any growth at all is the defect."""
        ds, _arr = _compressed()
        before = len(ds.PixelData)
        _audit, payload = build_processor(enable_ocr=False).process_bytes(
            dataset_bytes(ds), "unit.dcm")
        assert len(read_back(payload).PixelData) <= before

    def test_the_header_is_still_de_identified(self):
        """Preserving pixels must not mean skipping the actual work."""
        from conftest import recipe_with

        ds, _arr = _compressed()
        _audit, payload = build_processor(
            recipe_with(blank=("PatientName",)), enable_ocr=False,
        ).process_bytes(dataset_bytes(ds), "unit.dcm")

        out = read_back(payload)
        assert not out.PatientName
        assert out.file_meta.TransferSyntaxUID == RLELossless, "and still compressed"


class TestUncompressedInputIsLeftAlone:
    def test_implicit_vr_is_not_rewritten_to_explicit(self):
        """The old path retagged *every* file, not only compressed ones.

        Pixel bytes were unaffected, but an Implicit VR dataset came back
        Explicit VR -- a whole-dataset re-encoding nobody asked for.
        """
        ds = make_dataset(rows=16, cols=16)
        ds.file_meta.TransferSyntaxUID = ImplicitVRLittleEndian
        ds.is_implicit_VR = True

        _audit, payload = build_processor(enable_ocr=False).process_bytes(
            dataset_bytes(ds), "unit.dcm")

        assert read_back(payload).file_meta.TransferSyntaxUID == ImplicitVRLittleEndian


class TestModifiedPixelsStillGetDecompressed:
    """The other half of the fix: nothing changes when a step *did* run.

    Without these, "skip the decompression" passes by skipping it always --
    which writes a dataset whose transfer syntax says compressed over raw
    bytes, and that is unreadable rather than merely large.
    """

    def _rule(self, **kw):
        from deid_lab.types import BoundingBoxRule, BoxMode, Coordinate
        return BoundingBoxRule(
            name="corner", conditions=[],
            boxes=[Coordinate(x=0, y=0, width=8, height=8)],
            mode=BoxMode.FILLED, **kw)

    def test_a_matching_box_rule_forces_an_uncompressed_output(self):
        ds, _arr = _compressed()
        processor = build_processor(
            enable_ocr=False, bounding_box_rules=[self._rule()])
        _audit, payload = processor.process_bytes(dataset_bytes(ds), "unit.dcm")

        out = read_back(payload)
        assert out.file_meta.TransferSyntaxUID == ExplicitVRLittleEndian
        assert np.all(out.pixel_array[:8, :8] == 0), "the box was drawn"

    def test_a_rule_that_matches_but_draws_nothing_leaves_the_file_alone(self):
        """#23's third route, and the one no report would show.

        A rule can match and still draw nothing: every box may resolve to
        nothing against this frame, which is what an edge-anchored CTP box
        does on an image smaller than itself. 6b already logs "was not drawn"
        and keeps it out of the audit -- and the file was rewritten anyway,
        at the same 11.9x as a real redaction, measured over the corpus.

        ``matched`` being non-empty is not the same question as anything
        having been drawn.
        """
        from deid_lab.types import Coordinate

        ds, _arr = _compressed()
        before = bytes(ds.PixelData)
        offscreen = self._rule()
        offscreen.boxes = [Coordinate(x=99000, y=99000, width=40, height=30)]

        processor = build_processor(enable_ocr=False,
                                    bounding_box_rules=[offscreen])
        audit, payload = processor.process_bytes(dataset_bytes(ds), "unit.dcm")

        out = read_back(payload)
        assert bytes(out.PixelData) == before
        assert out.file_meta.TransferSyntaxUID == RLELossless
        assert not audit.tag_based_boxes_drawn, "nothing was drawn"

    def test_a_matching_rule_carrying_no_boxes_leaves_the_file_alone(self):
        ds, _arr = _compressed()
        before = bytes(ds.PixelData)
        empty = self._rule()
        empty.boxes = []

        _audit, payload = build_processor(
            enable_ocr=False, bounding_box_rules=[empty],
        ).process_bytes(dataset_bytes(ds), "unit.dcm")

        assert bytes(read_back(payload).PixelData) == before

    def test_a_redaction_run_that_finds_nothing_leaves_the_file_alone(self):
        """#23's fourth route: OCR ran, found no PII, wrote nothing.

        ``_commit_pixels`` must refuse an unchanged array. Without that guard
        the branch reports ``pixel_modified=True``, the file is decompressed
        for a change that did not happen, and a clean compressed study comes
        out ~12x larger. Caught by a mutation, not by the corpus -- every
        corpus differential runs with OCR off.
        """
        from conftest import StubOCR, StubPII, TextBox
        from conftest import build_processor as bp

        ds, _arr = _compressed()
        before = bytes(ds.PixelData)

        # Boxes OCR *found* but the classifier cleared. A stub returning no
        # boxes at all returns earlier, before the guard this is about -- the
        # first version of this test did that and the mutation survived it.
        clean = [TextBox(x=0, y=0, width=6, height=4, text="HR 72")]
        processor = bp(ocr=StubOCR(boxes=clean), pii=StubPII(),
                       pixel_mode="redact")
        audit, payload = processor.process_bytes(dataset_bytes(ds), "unit.dcm")

        out = read_back(payload)
        assert bytes(out.PixelData) == before
        assert out.file_meta.TransferSyntaxUID == RLELossless
        assert audit.pixel_regions_redacted == []

    def test_a_mark_run_that_selects_nothing_leaves_the_file_alone(self):
        """#23's fifth route, through marking.

        ``draw_boxes_on_pii`` returns a copy whether or not it drew anything.
        Assigning that copy back reports ``pixel_modified=True``, so a
        compressed file with no PII in scope is decompressed for a change that
        did not happen. ``_act_on_frame`` checks the selection first.
        """
        from conftest import StubOCR, StubPII, TextBox
        from conftest import build_processor as bp

        ds, _arr = _compressed()
        before = bytes(ds.PixelData)

        clean = [TextBox(x=0, y=0, width=6, height=4, text="HR 72")]
        processor = bp(ocr=StubOCR(boxes=clean), pii=StubPII(),
                       pixel_mode="mark")
        _audit, payload = processor.process_bytes(dataset_bytes(ds), "unit.dcm")

        out = read_back(payload)
        assert bytes(out.PixelData) == before
        assert out.file_meta.TransferSyntaxUID == RLELossless

    def test_requesting_compression_still_transcodes_an_untouched_file(self):
        """Nothing modified the pixels, but the caller asked for a re-encode."""
        ds = make_dataset(rows=16, cols=16)
        ds.file_meta.TransferSyntaxUID = ImplicitVRLittleEndian
        ds.is_implicit_VR = True

        processor = build_processor(enable_ocr=False, compression="rle")
        _audit, payload = processor.process_bytes(dataset_bytes(ds), "unit.dcm")

        assert read_back(payload).file_meta.TransferSyntaxUID == RLELossless


# ───────────────────────────────────────────────────────────────────────────
# #24 -- scan --output
# ───────────────────────────────────────────────────────────────────────────
class TestWantsOutput:
    @pytest.mark.parametrize("mode", ["scan", "redact"])
    def test_a_destination_means_write(self, mode):
        assert wants_output(mode, "/some/dir") is True

    @pytest.mark.parametrize("mode", ["scan", "redact"])
    def test_no_destination_means_do_not(self, mode):
        assert wants_output(mode, None) is False
        assert wants_output(mode, "") is False

    def test_scan_is_not_special_cased(self):
        """The whole of #24. Pinned as an equality, not two asserts."""
        assert wants_output("scan", "/d") == wants_output("redact", "/d")


class TestScanHonoursItsOutputDirectory:
    """``scan --output`` offers marked-up DICOMs; it used to deliver none."""

    def _write(self, tmp_path, ds, name="in.dcm"):
        tmp_path.mkdir(parents=True, exist_ok=True)
        path = tmp_path / name
        path.write_bytes(dataset_bytes(ds))
        return path

    def _pipeline(self, tmp_path, **kw):
        from deid_lab.pipeline.batch import BatchPipeline
        recipe = tmp_path / "r.dicom"
        recipe.write_text(
            "FORMAT dicom\n\n%header\n\nBLANK InstitutionName\n",
            encoding="utf-8")
        return BatchPipeline(recipe_path=str(recipe), enable_ocr=False, **kw)

    def test_scan_with_an_output_dir_writes_the_file(self, tmp_path):
        from deid_lab.runner.processing import process_local_dicom

        src = self._write(tmp_path / "in", make_dataset())
        out = tmp_path / "out"
        audit = process_local_dicom(str(src), self._pipeline(tmp_path), str(out),
                                    str(tmp_path / "in"), "scan")

        assert audit.success
        assert (out / "in.dcm").exists(), "scan --output wrote nothing (#24)"

    def test_scan_without_an_output_dir_writes_nothing(self, tmp_path):
        from deid_lab.runner.processing import process_local_dicom

        src = self._write(tmp_path / "in", make_dataset())
        audit = process_local_dicom(str(src), self._pipeline(tmp_path), None,
                                    str(tmp_path / "in"), "scan")

        assert audit.success
        assert list(tmp_path.rglob("*.dcm")) == [src], "only the input"

    def test_redact_is_unchanged(self, tmp_path):
        from deid_lab.runner.processing import process_local_dicom

        src = self._write(tmp_path / "in", make_dataset())
        out = tmp_path / "out"
        process_local_dicom(str(src), self._pipeline(tmp_path), str(out),
                            str(tmp_path / "in"), "redact")
        assert (out / "in.dcm").exists()

    def test_the_tree_below_the_input_root_is_reproduced(self, tmp_path):
        """Bug #4's shape, re-checked on the path that could not write before."""
        from deid_lab.runner.processing import process_local_dicom

        nested = tmp_path / "in" / "PT1" / "Visit_1"
        nested.mkdir(parents=True)
        src = self._write(nested, make_dataset())
        out = tmp_path / "out"
        process_local_dicom(str(src), self._pipeline(tmp_path), str(out),
                            str(tmp_path / "in"), "scan")

        assert (out / "PT1" / "Visit_1" / "in.dcm").exists()
