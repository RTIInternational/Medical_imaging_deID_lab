"""``DICOMProcessor._ocr_frame`` -- the step all four branches share (5e).

Normalise to uint8, OCR, fuzzy-match against the patient tags, log. Four
copies before 5e; one now.

**The normalisation had no test.** A mutation disabling it survived the
900-test suite, because ``StubOCR`` accepts any array it is handed and returns
the same boxes regardless. Real PaddleOCR does not: a 16-bit frame passed
through raw reads as noise, and the run reports success having detected
nothing. The stub's tolerance is the whole reason this needs asserting
explicitly rather than trusting an end-to-end test.
"""
from __future__ import annotations

import logging

import numpy as np
import pytest

from conftest import StubOCR, StubPII, build_processor


class RecordingOcr(StubOCR):
    """StubOCR, but keeps the actual arrays so dtype can be asserted."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.arrays: list = []

    def extract_text_boxes(self, image):
        self.arrays.append(image)
        return super().extract_text_boxes(image)


def processor(**kwargs):
    ocr = RecordingOcr()
    return build_processor(ocr=ocr, pii=StubPII(), **kwargs), ocr


class TestNormalisation:
    @pytest.mark.parametrize("dtype", [np.uint16, np.int16, np.float32])
    def test_a_non_uint8_frame_is_normalised_before_ocr(self, dtype):
        """PaddleOCR takes uint8. Anything else has to be scaled first."""
        proc, ocr = processor()
        frame = (np.arange(256, dtype=np.uint32) % 256).astype(dtype).reshape(
            16, 16)

        proc._ocr_frame(
            frame, patient_tokens=None, input_path="u.dcm",
            frame_index=0, debug=False,
        )

        assert ocr.arrays[0].dtype == np.uint8, (
            f"{dtype} reached the OCR engine unnormalised"
        )

    def test_a_uint8_frame_is_passed_through_untouched(self):
        """Not merely equal -- the same object, so no copy is made.

        ``.copy()`` calls were removed from the hot path deliberately in the
        Round 2 perf work; re-introducing one here would be invisible except
        on a 276 MB volume.
        """
        proc, ocr = processor()
        frame = np.arange(256, dtype=np.uint8).reshape(16, 16)

        proc._ocr_frame(
            frame, patient_tokens=None, input_path="u.dcm",
            frame_index=0, debug=False,
        )

        assert ocr.arrays[0] is frame

    def test_normalisation_spans_the_full_range(self):
        proc, ocr = processor()
        frame = np.linspace(1000, 2000, 256, dtype=np.uint16).reshape(16, 16)

        proc._ocr_frame(
            frame, patient_tokens=None, input_path="u.dcm",
            frame_index=0, debug=False,
        )

        handed = ocr.arrays[0]
        assert handed.min() == 0
        assert handed.max() == 255


class TestPatientTagMatching:
    def test_tokens_are_matched_when_supplied(self):
        """The fuzzy pass runs *before* the PII detector, so it can label
        boxes the detector would otherwise miss."""
        proc, ocr = processor(match_patient_tags=True)
        frame = np.zeros((16, 16), dtype=np.uint8)

        boxes = proc._ocr_frame(
            frame, patient_tokens={"05 nov 03": "PatientName"},
            input_path="u.dcm", frame_index=0, debug=False,
        )

        assert any(b.pii_type for b in boxes), "no box was labelled"

    def test_no_tokens_means_no_matching_pass(self):
        proc, _ocr = processor()
        frame = np.zeros((16, 16), dtype=np.uint8)

        boxes = proc._ocr_frame(
            frame, patient_tokens=None, input_path="u.dcm",
            frame_index=0, debug=False,
        )

        assert all(b.pii_type is None for b in boxes), (
            "something classified the boxes before the detector ran"
        )


class TestDebugLogging:
    """The two message forms are the only thing that differed between the
    four copies, and they are what an operator greps."""

    def test_a_frame_index_puts_the_frame_number_in_the_message(self, caplog):
        proc, _ocr = processor()
        frame = np.zeros((16, 16), dtype=np.uint8)

        with caplog.at_level(logging.DEBUG, logger="deid_lab.processors.dicom"):
            proc._ocr_frame(
                frame, patient_tokens=None, input_path="u.dcm",
                frame_index=7, debug=True,
            )

        assert "u.dcm frame 7: 2 text boxes detected" in caplog.text

    def test_no_frame_index_omits_it(self, caplog):
        """The frame-0 branch OCRs once for the whole clip, so a frame number
        would be misleading rather than merely absent."""
        proc, _ocr = processor()
        frame = np.zeros((16, 16), dtype=np.uint8)

        with caplog.at_level(logging.DEBUG, logger="deid_lab.processors.dicom"):
            proc._ocr_frame(
                frame, patient_tokens=None, input_path="u.dcm",
                frame_index=None, debug=True,
            )

        assert "u.dcm: 2 text boxes detected" in caplog.text
        assert "frame" not in caplog.text

    def test_debug_false_logs_nothing(self, caplog):
        proc, _ocr = processor()
        frame = np.zeros((16, 16), dtype=np.uint8)

        with caplog.at_level(logging.DEBUG, logger="deid_lab.processors.dicom"):
            proc._ocr_frame(
                frame, patient_tokens=None, input_path="u.dcm",
                frame_index=0, debug=False,
            )

        assert "text boxes detected" not in caplog.text


class TestEveryBranchGoesThroughIt:
    """Four call sites; a branch that stopped using it would keep working.

    Counted in the source rather than exercised, because the failure mode is
    a *reintroduced copy*, which behaves identically until the day it drifts.
    """

    def test_no_branch_calls_the_ocr_engine_directly(self):
        import ast
        import pathlib

        from deid_lab.processors import dicom as dicom_module

        source = pathlib.Path(dicom_module.__file__).read_text(encoding="utf-8")
        tree = ast.parse(source)

        callers = []
        for node in ast.walk(tree):
            if not isinstance(node, ast.FunctionDef):
                continue
            for inner in ast.walk(node):
                if (isinstance(inner, ast.Call)
                        and isinstance(inner.func, ast.Attribute)
                        and inner.func.attr == "extract_text_boxes"):
                    callers.append(node.name)

        assert callers == ["_ocr_frame"], (
            f"a branch reaches the OCR engine without normalising: {callers}"
        )
