"""Characterisation: match_patient_tags fuzzy matching (Phase 0a).

When enabled, OCR text is fuzzy-matched against the file's *original*
PatientName and PatientID before the PII detector runs, using
``SequenceMatcher`` with a 0.75 threshold.  Matches are labelled
``PATIENT_NAME`` / ``PATIENT_ID`` and take precedence over the detector.

Tokens are captured *before* header de-identification, so lookup-table
replacement does not hide the original identifiers from the matcher.

Two checks, either of which flags a box:

1. **Whole box.** The box text, stripped and lowercased, against each token.
   This is the original check and is kept exactly, so nothing it caught is
   lost and the label it gives is unchanged.
2. **Any word.** The lowercased box text split on anything outside a-z and
   0-9 (``[^0-9a-z]+``), words under two characters dropped -- the same
   minimum the tokens have -- and each word against each token. The first
   token, in token order, that any word matches gives the label.

The second check exists because the whole-box ratio falls as OCR reads more
of the name: for PatientName ``FALL TEST^JOHN``, a box reading ``FALL TEST``
scores 0.615 against 'fall' and 0.571 against 'test' and was missed, so the
surname stayed on the image.  Over-redacting a label that shares a word with
the name (``TEST PATTERN`` when the surname is TEST) is accepted.

Measured ratios used below, whole box:
    'doe'      vs 'doe'      1.000  match
    'doe.'     vs 'doe'      0.857  match
    'pt0O1234' vs 'pt001234' 0.875  match   (OCR misread 0 as O)
    'pt00123'  vs 'pt001234' 0.933  match
    'text'     vs 'test'     0.750  match   (exactly at the threshold)
    'pt001234 doe' vs 'pt001234' 0.800  match   (so it stays PATIENT_ID)
    'd0e'      vs 'doe'      0.667  no match
    'hr 72'    vs 'pt001234' 0.154  no match
    'fall test'       vs 'fall' 0.615, vs 'test' 0.571  no match
    'name: fall test' vs 'fall' 0.421                    no match
    'fall test john'  vs 'john' 0.444                    no match
    'doe, jane'       vs 'jane' 0.615                    no match
    'patient id: pt001234' vs 'pt001234' 0.571           no match
    'id pt001234 doe' vs 'pt001234' 0.696                no match

and best single word against any token:
    'fall', 'test', 'john', 'doe', 'pt001234'  1.000  match
    'text'    vs 'test'  0.750  match
    'johnson' vs 'john'  0.727  no match
    'first'   vs 'test'  0.444  no match
    'middle'  vs 'test'  0.200  no match
    a one-character word vs a two-character token: at most 0.667, so it
    could never reach 0.75 -- dropping such words only matters below that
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


NAME, ID = "PATIENT_NAME", "PATIENT_ID"
FALL_TEST_JOHN = {"fall": NAME, "test": NAME, "john": NAME}


def match(texts, tokens, **kwargs):
    """Run the matcher on fresh boxes; return each box's pii_type."""
    found = boxes(*texts)
    DICOMProcessor._apply_patient_tag_matching(found, tokens, **kwargs)
    return [b.pii_type for b in found]


class TestAnyWordMatching:
    """A box is flagged if the whole box, or any one word of it, matches.

    Calls ``_apply_patient_tag_matching`` directly, with the name tokens of
    ``FALL TEST^JOHN``. The ratios are in the module docstring.
    """

    @pytest.mark.parametrize("text, expected", [
        ("JOHN", NAME),
        ("123789", None),
        ("First Name", None),
        ("Middle", None),
        ("FALL TEST", NAME),            # missed by the whole-box check
        ("04", None),
        ("20", None),
        ("1996", None),
        ("Name: FALL TEST", NAME),
        ("FALL TEST JOHN", NAME),
        ("JOHN FALL TEST", NAME),
        ("TEST PATTERN", NAME),         # over-redaction, accepted
        ("Text", NAME),                 # 0.75 vs 'test', whole box and word
        ("Fall Risk", NAME),            # over-redaction, accepted
        ("Johnson", None),              # 0.727 vs 'john'
    ])
    def test_name_strings(self, text, expected):
        assert match([text], FALL_TEST_JOHN) == [expected]

    def test_a_surname_read_as_two_words_is_caught(self):
        """The case the whole-box check missed: 0.615 and 0.571."""
        assert match(["FALL TEST"], FALL_TEST_JOHN) == [NAME]

    def test_an_id_after_its_label_is_caught(self):
        """'Patient ID: PT001234' scores 0.571 whole; the word is 1.0."""
        assert match(["Patient ID: PT001234"], {"pt001234": ID}) == [ID]

    def test_an_id_misread_inside_a_longer_box_is_caught(self):
        """The word check uses the same fuzzy threshold as the whole box."""
        assert match(["ID: PT0O1234"], {"pt001234": ID}) == [ID]

    def test_a_comma_separates_words(self):
        """'DOE, JANE' scores 0.615 against 'jane' whole."""
        assert match(["DOE, JANE"], {"doe": NAME, "jane": NAME}) == [NAME]

    def test_punctuation_with_no_space_separates_words(self):
        """Split on any non-alphanumeric, not on whitespace alone.

        'doe,jane' as one word is 0.545 against 'doe' and 0.667 against
        'jane'; 'name:doe' is 0.545 against 'doe'.
        """
        tokens = {"doe": NAME, "jane": NAME}
        assert match(["DOE,JANE", "Name:DOE"], tokens) == [NAME, NAME]

    def test_a_word_exactly_at_the_threshold_matches(self):
        """'jahn' vs 'john' is 0.75; the whole box 'name: jahn' is 0.43."""
        assert match(["Name: JAHN"], FALL_TEST_JOHN) == [NAME]

    def test_trailing_punctuation_still_matches(self):
        assert match(["DOE."], {"doe": NAME, "jane": NAME}) == [NAME]

    def test_both_labels_are_matched_by_word(self):
        tokens = {"doe": NAME, "jane": NAME, "pt001234": ID}
        assert match(["Name: DOE", "Pt. ID: PT001234"], tokens) == [NAME, ID]

    def test_a_box_already_typed_is_left_alone(self):
        """Whole-box and word matches alike: an existing label is kept."""
        found = boxes("JOHN", "FALL TEST")
        for box in found:
            box.pii_type = "DATE_TEXT"

        DICOMProcessor._apply_patient_tag_matching(found, FALL_TEST_JOHN)

        assert [b.pii_type for b in found] == ["DATE_TEXT", "DATE_TEXT"]

    def test_two_character_words_are_compared(self):
        """Two characters is the token minimum, so it is the word minimum."""
        assert match(["JO SMITH"], {"jo": NAME}) == [NAME]

    def test_one_character_words_are_ignored(self):
        """Visible only below 0.75: 'x' vs 'xz' is 0.667.

        At the default threshold no one-character word can reach a
        two-character token, so the threshold is lowered to show the word
        is dropped rather than merely failing to score. The whole box,
        'x q' vs 'xz', is 0.4.
        """
        assert match(["X Q"], {"xz": NAME}, threshold=0.6) == [None]

    def test_the_whole_box_label_is_kept(self):
        """'PT001234 DOE' matched PATIENT_ID as a whole box (0.8) before.

        Word matching would have found 'doe' first, in token order; the
        whole-box check runs first so the label it gave is unchanged.
        """
        tokens = {"doe": NAME, "jane": NAME, "pt001234": ID}
        assert match(["PT001234 DOE"], tokens) == [ID]

    def test_word_matches_take_the_first_token_in_token_order(self):
        """'ID PT001234 DOE' is 0.696 whole; 'doe' precedes 'pt001234'.

        Not the first word in the box: the label is deterministic in the
        token order, as the whole-box loop is.
        """
        tokens = {"doe": NAME, "jane": NAME, "pt001234": ID}
        assert match(["ID PT001234 DOE"], tokens) == [NAME]

    def test_unrelated_multi_word_text_is_untouched(self):
        tokens = {"doe": NAME, "jane": NAME, "pt001234": ID}
        assert match(["HR 72", "MI 1.2", "TIS 0.4", "05 NOV 03"], tokens) == [
            None, None, None, None]

    def test_empty_and_one_character_boxes_are_skipped(self):
        assert match(["", " ", "J"], {"jo": NAME}) == [None, None, None]

    def test_no_tokens_matches_nothing(self):
        assert match(["FALL TEST"], {}) == [None]


class TestAnyWordMatchingEndToEnd:
    def test_multi_word_boxes_are_labelled_and_filled(self):
        """Through process_bytes: the surname box is redacted on the image."""
        processor = build_processor(
            ocr=StubOCR(boxes=boxes(
                "FALL TEST", "Patient ID: PT001234", "Johnson", "HR 72")),
            pii=StubPII(),
            match_patient_tags=True,
        )
        ds = make_dataset(frame_fill=lambda i: 10,
                          patient_name="FALL TEST^JOHN", patient_id="PT001234")

        audit, out_bytes = processor.process_bytes(dataset_bytes(ds), "u.dcm")

        assert labels(audit) == {
            ("FALL TEST", "PATIENT_NAME"),
            ("Patient ID: PT001234", "PATIENT_ID"),
        }

        import io

        arr = pydicom.dcmread(io.BytesIO(out_bytes), force=True).pixel_array
        assert np.all(arr[8:20, 4:44] == 255), "'FALL TEST' box redacted"
        assert np.all(arr[22:34, 4:44] == 255), "ID box redacted"
        assert np.all(arr[36:48, 4:44] == 10), "'Johnson' box untouched"
        assert np.all(arr[50:62, 4:44] == 10), "'HR 72' box untouched"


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
