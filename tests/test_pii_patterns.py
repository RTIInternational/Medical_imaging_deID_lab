"""Phase 6c: the built-in regex patterns, with GLiNER off.

``use_gliner=False`` throughout, so these exercise the patterns rather than the
model. That matters for the case this file was added for: GLiNER returns
``date`` for ``05 NOV 03`` and **nothing at all** for ``05NOV03``, so the model
hides the gap on the spaced form and the pattern is what has to close it.

⚠️ No model loads here, so these are fast. Don't add a case that needs GLiNER
to this file -- it will pass for the wrong reason.
"""
from __future__ import annotations

import pytest

from deid_lab.redaction.ocr_pii import PIIDetector
from deid_lab.utils.date_text import MONTH_NAME_DATE_RE


@pytest.fixture(scope="module")
def detector():
    return PIIDetector(use_gliner=False)


class TestMonthNameDateHole:
    """OCR losing the spaces was enough to leave a date on the image.

    Nothing caught ``05NOV03``: ``DATE_OF_BIRTH`` is all-numeric, ``MRN``
    needs 6-10 digits, and the model returns nothing. The run reported
    success. This is the ``05 NOV`` case named in the project's own
    instruction not to remove anything that does not look like a month.
    """

    @pytest.mark.parametrize("text", [
        "05NOV03", "05 NOV 03", "05-NOV-03", "5-Nov-2003",
        "Nov 5, 2003", "NOV2003", "31DEC99", "1 Jan 2020", "05 NOV",
    ])
    def test_month_name_dates_are_pii(self, detector, text):
        assert detector.detect_pii(text) == "DATE_TEXT"

    @pytest.mark.parametrize("text", [
        "MV Dec Slope",     # mitral-valve deceleration, observed in the corpus
        "MV Decel Time",    # ditto
        "DecT 180ms",
        "Dec 150",          # 150 is neither a day nor a year
        "MAY", "NOV", "SEPTAL", "MARKER", "MAYO",
        "TIS0.3", "MI 1.2", "15cm", "2D / MM", "100mm/s", "HPen",
    ])
    def test_clinical_text_is_not_redacted(self, detector, text):
        """Over-redaction destroys the measurements the image exists for."""
        assert detector.detect_pii(text) is None

    def test_the_pattern_is_shared_not_copied(self):
        """One spelling of "what looks like a date".

        A second copy is a second thing to keep in step, and the boundary
        rules here are subtle enough that a drifting copy would be wrong in a
        way nobody notices.
        """
        assert PIIDetector(use_gliner=False).pii_patterns["DATE_TEXT"] == \
            MONTH_NAME_DATE_RE.pattern


class TestExistingPatternsUnchanged:
    """6c adds a pattern; it must not move the others.

    ``detect_pii`` returns the *first* matching pattern in dict order, so a new
    entry can silently relabel text an existing pattern used to claim.
    ``DATE_TEXT`` sits after ``DATE_OF_BIRTH`` and before ``MRN`` for that
    reason.
    """

    @pytest.mark.parametrize("text,expected", [
        ("555-123-4567", "PHONE"),
        ("123-45-6789", "SSN"),
        ("jane@example.com", "EMAIL"),
        ("20230418", "DATE_OF_BIRTH"),
        ("1234567", "MRN"),
        ("PT001234", "PATIENT_ID"),
    ])
    def test_each_pattern_still_claims_its_own(self, detector, text, expected):
        assert detector.detect_pii(text) == expected

    def test_a_numeric_date_is_still_a_date_not_a_month_name(self, detector):
        assert detector.detect_pii("04/20/1996") == "DATE_OF_BIRTH"

    def test_plain_text_is_still_nothing(self, detector):
        assert detector.detect_pii("Adult Echo") is None

    def test_empty_and_blank(self, detector):
        assert detector.detect_pii("") is None
        assert detector.detect_pii("   ") is None


class TestBuiltinsCanStillBeDisabled:
    def test_no_builtins_means_no_date_text(self):
        bare = PIIDetector(use_gliner=False, use_builtin_patterns=False)
        assert bare.detect_pii("05NOV03") is None
