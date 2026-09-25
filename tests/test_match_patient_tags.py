"""Characterisation: match_patient_tags fuzzy matching (Phase 0a).

When enabled, OCR text is fuzzy-matched against the file's *original*
PatientName and PatientID before the PII detector runs, using
``SequenceMatcher`` with a 0.75 threshold.  Matches are labelled
``PATIENT_NAME`` / ``PATIENT_ID`` and take precedence over the detector.

Tokens are captured *before* header de-identification, so lookup-table
replacement does not hide the original identifiers from the matcher.

Measured ratios used below:
    'doe'      vs 'doe'      1.000  match
    'doe.'     vs 'doe'      0.857  match
    'pt0O1234' vs 'pt001234' 0.875  match   (OCR misread 0 as O)
    'pt00123'  vs 'pt001234' 0.933  match
    'd0e'      vs 'doe'      0.667  no match
    'hr 72'    vs 'pt001234' 0.154  no match
"""
from __future__ import annotations

import numpy as np
import pydicom
import pytest

from conftest import StubOCR, StubPII, build_processor, dataset_bytes, make_dataset
from deid_lab.processors.dicom import DICOMProcessor
from deid_lab.redaction.ocr_pii import TextBox


def boxes(*texts):
    return [
        TextBox(x=4, y=8 + 14 * i, width=40, height=12, text=t)
        for i, t in enumerate(texts)
    ]


def labels(audit):
    return {(e["text"], e["pii_type"]) for e in audit.detected_pii}


class TestTokenExtraction:
    """_extract_patient_tokens turns the two tags into a lookup dict."""

    def test_name_components_are_split_on_caret(self):
        ds = make_dataset(patient_name="DOE^JANE^MIDDLE", patient_id="PT001234")

        tokens = DICOMProcessor._extract_patient_tokens(ds)

        assert tokens == {
            "doe": "PATIENT_NAME",
            "jane": "PATIENT_NAME",
            "middle": "PATIENT_NAME",
            "pt001234": "PATIENT_ID",
        }

    def test_short_components_are_dropped(self):
        """Parts under two characters are excluded, to avoid matching noise."""
        ds = make_dataset(patient_name="DOE^J^X", patient_id="A")

        tokens = DICOMProcessor._extract_patient_tokens(ds)

        assert tokens == {"doe": "PATIENT_NAME"}
        assert "j" not in tokens and "a" not in tokens

    def test_absent_tags_yield_no_tokens(self):
        ds = make_dataset(patient_name=None, patient_id=None)

        assert DICOMProcessor._extract_patient_tokens(ds) == {}


class TestMatching:
    def test_exact_name_and_id_are_labelled(self):
        processor = build_processor(
            ocr=StubOCR(boxes=boxes("DOE", "PT001234", "HR 72")),
            pii=StubPII(),
            match_patient_tags=True,
        )
        ds = make_dataset(patient_name="DOE^JANE", patient_id="PT001234")

        audit, _ = processor.process_bytes(dataset_bytes(ds), "u.dcm")

        assert labels(audit) == {
            ("DOE", "PATIENT_NAME"),
            ("PT001234", "PATIENT_ID"),
        }
        assert "HR 72" not in {e["text"] for e in audit.detected_pii}

    def test_ocr_misreads_within_threshold_still_match(self):
        """'PT0O1234' -- a zero read as a capital O -- is caught at 0.875."""
        processor = build_processor(
            ocr=StubOCR(boxes=boxes("PT0O1234", "DOE.")),
            pii=StubPII(),
            match_patient_tags=True,
        )
        ds = make_dataset(patient_name="DOE^JANE", patient_id="PT001234")

        audit, _ = processor.process_bytes(dataset_bytes(ds), "u.dcm")

        assert labels(audit) == {
            ("PT0O1234", "PATIENT_ID"),
            ("DOE.", "PATIENT_NAME"),
        }

    def test_misreads_below_threshold_do_not_match(self):
        """'D0E' vs 'doe' is 0.667 -- under 0.75, so it is left to the detector."""
        processor = build_processor(
            ocr=StubOCR(boxes=boxes("D0E")),
            pii=StubPII(),
            match_patient_tags=True,
        )
        ds = make_dataset(patient_name="DOE^JANE", patient_id="PT001234")

        audit, _ = processor.process_bytes(dataset_bytes(ds), "u.dcm")

        assert audit.detected_pii == []

    def test_unrelated_text_is_untouched(self):
        processor = build_processor(
            ocr=StubOCR(boxes=boxes("HR 72", "MI 1.2", "TIS 0.4")),
            pii=StubPII(),
            match_patient_tags=True,
        )
        ds = make_dataset(patient_name="DOE^JANE", patient_id="PT001234")

        audit, _ = processor.process_bytes(dataset_bytes(ds), "u.dcm")

        assert audit.detected_pii == []

    def test_disabled_by_default(self):
        """Without the flag, patient tags are never consulted."""
        processor = build_processor(
            ocr=StubOCR(boxes=boxes("DOE", "PT001234")),
            pii=StubPII(),
        )
        ds = make_dataset(patient_name="DOE^JANE", patient_id="PT001234")

        audit, _ = processor.process_bytes(dataset_bytes(ds), "u.dcm")

        assert audit.detected_pii == [], "stub PII only flags month tokens"


class TestPrecedence:
    def test_patient_tag_label_wins_over_the_detector(self):
        """Matching runs first, and classify_boxes only fills empty slots.

        A box that is both a patient-name match and a detector hit is
        labelled PATIENT_NAME, not the detector's label.
        """
        processor = build_processor(
            ocr=StubOCR(boxes=boxes("NOVAK")),
            pii=StubPII(),  # would call this DATE_TEXT -- contains 'NOV'
            match_patient_tags=True,
        )
        ds = make_dataset(patient_name="NOVAK^JAN", patient_id="PT001234")

        audit, _ = processor.process_bytes(dataset_bytes(ds), "u.dcm")

        assert labels(audit) == {("NOVAK", "PATIENT_NAME")}

    def test_detector_still_runs_on_unmatched_boxes(self):
        processor = build_processor(
            ocr=StubOCR(boxes=boxes("DOE", "05 NOV 03")),
            pii=StubPII(),
            match_patient_tags=True,
        )
        ds = make_dataset(patient_name="DOE^JANE", patient_id="PT001234")

        audit, _ = processor.process_bytes(dataset_bytes(ds), "u.dcm")

        assert labels(audit) == {
            ("DOE", "PATIENT_NAME"),
            ("05 NOV 03", "DATE_TEXT"),
        }


class TestTokensCapturedBeforeDeIdentification:
    def test_lookup_replacement_does_not_hide_the_original_id(self):
        """Tokens are snapshotted before the header is rewritten.

        The header ends up carrying BLIND_0001, but burned-in text still
        showing the original PT001234 is matched -- which is the whole point.
        """
        processor = build_processor(
            ocr=StubOCR(boxes=boxes("PT001234")),
            pii=StubPII(),
            match_patient_tags=True,
            lookup_table_dict={"PT001234": "BLIND_0001"},
        )
        ds = make_dataset(patient_name="DOE^JANE", patient_id="PT001234")

        audit, out_bytes = processor.process_bytes(dataset_bytes(ds), "u.dcm")

        assert labels(audit) == {("PT001234", "PATIENT_ID")}
        assert audit.tags_replaced["PatientID"] == "BLIND_0001"

        import io

        result = pydicom.dcmread(io.BytesIO(out_bytes), force=True)
        assert result.PatientID == "BLIND_0001", "header was still de-identified"

    def test_blanked_name_is_still_matchable(self):
        from conftest import recipe_with

        processor = build_processor(
            recipe_with(blank=["PatientName"]),
            ocr=StubOCR(boxes=boxes("DOE")),
            pii=StubPII(),
            match_patient_tags=True,
        )
        ds = make_dataset(patient_name="DOE^JANE", patient_id="PT001234")

        audit, _ = processor.process_bytes(dataset_bytes(ds), "u.dcm")

        assert labels(audit) == {("DOE", "PATIENT_NAME")}
        assert audit.tags_blanked == ["PatientName"]


class TestRedactionIntegration:
    def test_matched_boxes_are_actually_filled(self):
        processor = build_processor(
            ocr=StubOCR(boxes=boxes("DOE", "HR 72")),
            pii=StubPII(),
            match_patient_tags=True,
        )
        ds = make_dataset(frames=4, frame_fill=lambda i: 10 + i,
                          patient_name="DOE^JANE", patient_id="PT001234")

        audit, out_bytes = processor.process_bytes(dataset_bytes(ds), "u.dcm")

        # 7d-iii: one row per frame filled, not one for the whole clip.
        # See test_pixel_redaction_frame0's audit test for why that changed.
        assert len(audit.pixel_regions_redacted) == 4
        assert audit.pixel_regions_redacted[0] == {
            "frame": 0, "x": 4, "y": 8, "width": 40, "height": 12
        }

        import io

        arr = pydicom.dcmread(io.BytesIO(out_bytes), force=True).pixel_array
        for fi in range(4):
            assert np.all(arr[fi, 8:20, 4:44] == 255), f"frame {fi} redacted"
            assert np.all(arr[fi, 22:34, 4:44] == 10 + fi), "'HR 72' box untouched"

    def test_matching_applies_on_every_branch(self):
        """The matcher is invoked in all four pixel branches."""
        for kwargs in (
            {},
            {"ocr_all_frames": True},
            {"smart_frame_sampling": True,
             "smart_sampling_config": {"min_segment_length": 1}},
            {"mark_pii_mode": True},
        ):
            samples = 3 if kwargs.get("mark_pii_mode") else 1
            processor = build_processor(
                ocr=StubOCR(boxes=boxes("DOE")),
                pii=StubPII(),
                match_patient_tags=True,
                **kwargs,
            )
            ds = make_dataset(frames=4, samples=samples,
                              frame_fill=lambda i: 10 + i,
                              patient_name="DOE^JANE", patient_id="PT001234")

            audit, _ = processor.process_bytes(dataset_bytes(ds), "u.dcm")

            assert audit.detected_pii, f"{kwargs}: no detection"
            assert all(e["pii_type"] == "PATIENT_NAME" for e in audit.detected_pii)
