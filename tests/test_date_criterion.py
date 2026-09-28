"""Phase 0c -- the fixture set behind the validation harness's date criterion.

The harness decides whether an enhanced-OCR run recovered a residual burned-in
date. That judgement is the gate on every behaviour-changing phase of the
refactor, so it needs to be right before it is trusted.

The criterion it replaces produced **10 false flags out of 13** on a real run.
Both causes are covered below:

  * ``1.8/3.6`` -- an ultrasound measurement -- parsed as a date because the
    old numeric pattern allowed different separators on either side.
  * ``5.08`` and ``2.13`` were flagged because GLiNER labels them as dates and
    the label was OR-ed into the decision.

TRUE_POSITIVES are the shapes a leaked date actually takes in this data.
TRUE_NEGATIVES are drawn from real overlay text on the same frames.
"""
from __future__ import annotations

import pytest

from deid_lab.utils.date_text import (
    MONTH_NAME_DATE_RE,
    date_match_reason,
    has_dicom_date,
    has_month_token,
    has_separated_date,
    label_hints_date,
    looks_like_date,
)

# ── Must be flagged ──────────────────────────────────────────────────────
TRUE_POSITIVES = [
    # The leak this whole exercise started from
    ("05 NOV 03", "month"),
    ("05 NOV", "month"),
    ("NOV", "month"),
    ("05NOV03", "month"),
    ("5 November 2003", "month"),
    ("NOVEMBER", "month"),
    ("1 JAN 2020", "month"),
    ("31-DEC-99", "month"),
    ("SEP 12", "month"),
    # Month tokens the user accepted as collateral
    ("SEP", "month"),
    ("DEC", "month"),
    # Numeric, one consistent separator
    ("11/05/03", "separated"),
    ("2003-11-05", "separated"),
    ("05.11.03", "separated"),
    ("1/1/2020", "separated"),
    ("31.12.1999", "separated"),
    # DICOM DA, as a burned-in header date would appear
    ("20031105", "dicom_da"),
    ("19760616", "dicom_da"),
    # Embedded in surrounding text
    ("DOB 05 NOV 03", "month"),
    ("Study 2003-11-05 complete", "separated"),
]

# ── Must NOT be flagged ──────────────────────────────────────────────────
TRUE_NEGATIVES = [
    # The three that drove the false-flag rate
    "1.8/3.6",
    "5.08",
    "2.13",
    # Real overlay text from the same frames
    "HR 72",
    "MI 1.2",
    "TIS 0.4",
    "38 mm",
    "C 5-1",
    "LV",
    "4C",
    "S1",
    "PW",
    "2/2/D/H1",
    "EF 55%",
    "2.5 MHz",
    "Depth 16cm",
    # Month prefixes inside longer words -- the missing trailing boundary
    "MARKER",
    "MAYO",
    "MARGIN",
    "DECIMAL",
    "AUGMENT",
    "SEPTAL",          # common in echo reports
    "JANUS",
    "OCTAVE",
    "FEBRILE",
    # Numeric shapes that are not dates
    "1.100.3",         # three-digit component
    "0.0.0",           # zero components
    "1234.56.78",      # four-digit lead outside the year window
    "192.168.1.1",     # IP address
    "12345678",        # eight digits, not a valid YYYYMMDD
    "20031345",        # eight digits, month 13
    "20030001",        # eight digits, month 00
    # Empty / missing
    "",
    None,
]


@pytest.mark.parametrize("text,expected_rule", TRUE_POSITIVES,
                         ids=[t for t, _ in TRUE_POSITIVES])
def test_true_positives_are_flagged(text, expected_rule):
    assert looks_like_date(text) is True, f"{text!r} should be treated as a date"
    assert date_match_reason(text) == expected_rule


@pytest.mark.parametrize("text", TRUE_NEGATIVES,
                         ids=[repr(t) for t in TRUE_NEGATIVES])
def test_true_negatives_are_not_flagged(text):
    assert looks_like_date(text) is False, f"{text!r} must not be treated as a date"
    assert date_match_reason(text) is None


class TestSeparatorConsistency:
    """The backreference is what fixed the largest false-positive class."""

    def test_mixed_separators_are_rejected(self):
        for text in ("1.8/3.6", "11/05.03", "2003-11.05", "1/2.3"):
            assert has_separated_date(text) is False, text

    def test_matching_separators_are_accepted(self):
        for text in ("11/05/03", "11.05.03", "11-05-03"):
            assert has_separated_date(text) is True, text

    def test_two_components_are_not_enough(self):
        for text in ("5.08", "11/05", "2003-11"):
            assert has_separated_date(text) is False, text


class TestComponentRanges:
    def test_three_digit_components_rejected(self):
        assert has_separated_date("1.100.3") is False
        assert has_separated_date("100.1.1") is False

    def test_zero_components_rejected(self):
        assert has_separated_date("0.0.0") is False
        assert has_separated_date("11.0.03") is False

    def test_two_digit_years_accepted(self):
        """45 is not a valid day but is a plausible two-digit year."""
        assert has_separated_date("11.05.45") is True

    def test_four_digit_years_must_be_in_window(self):
        assert has_separated_date("1999-11-05") is True
        assert has_separated_date("2099-11-05") is True
        assert has_separated_date("1899-11-05") is False
        assert has_separated_date("2100-11-05") is False


class TestMonthBoundary:
    """The old pattern had no trailing boundary."""

    @pytest.mark.parametrize("word", ["MARKER", "MAYO", "MARGIN", "DECIMAL",
                                      "AUGMENT", "SEPTAL", "JANUS", "OCTAVE"])
    def test_month_prefix_inside_a_word_is_not_a_month(self, word):
        assert has_month_token(word) is False

    @pytest.mark.parametrize("word", ["MAR", "MAY", "DEC", "AUG", "SEP",
                                      "SEPT", "JAN", "OCT", "MARCH",
                                      "SEPTEMBER", "DECEMBER"])
    def test_real_month_tokens_match(self, word):
        assert has_month_token(word) is True

    def test_case_insensitive(self):
        for text in ("nov", "Nov", "NOV", "nOv"):
            assert has_month_token(text) is True

    @pytest.mark.parametrize("text", ["05NOV03", "12MAR", "MAR12", "1JAN2020",
                                      "05-NOV-03", "05/NOV/03"])
    def test_digit_adjacent_months_match(self, text):
        """OCR routinely loses the spaces in "05 NOV 03".

        A word boundary would reject these -- a digit next to a letter is not
        a boundary -- which is why the pattern excludes only letters. The
        original criterion missed this shape too.
        """
        assert has_month_token(text) is True

    @pytest.mark.parametrize("text", ["NOVA", "XNOV", "ANOVA", "DECK"])
    def test_letter_adjacent_months_still_rejected(self, text):
        assert has_month_token(text) is False


class TestDicomDateForm:
    def test_valid_yyyymmdd(self):
        assert has_dicom_date("20031105") is True
        assert has_dicom_date("19760616") is True

    def test_invalid_month_or_day(self):
        assert has_dicom_date("20031345") is False, "month 13"
        assert has_dicom_date("20030001") is False, "month 00"
        assert has_dicom_date("20031100") is False, "day 00"
        assert has_dicom_date("20031132") is False, "day 32"

    def test_century_window(self):
        assert has_dicom_date("18031105") is False
        assert has_dicom_date("21031105") is False

    def test_not_part_of_a_longer_digit_run(self):
        assert has_dicom_date("120031105") is False
        assert has_dicom_date("200311050") is False

    def test_scrubbed_header_dates_are_still_dates(self):
        """func:set_year output is YYYY0101 -- a valid DA, so still flagged.

        Relevant because a *scrubbed* date burned into pixels is not PHI, but
        the harness cannot tell the difference from the text alone. Flagging it
        is the conservative direction.
        """
        assert looks_like_date("20230101") is True


class TestLabelIsReportOnly:
    """The label is recorded but must not drive the decision."""

    def test_label_hints_are_still_detectable(self):
        assert label_hints_date("date") is True
        assert label_hints_date("date of birth") is True
        assert label_hints_date("dob") is True
        assert label_hints_date("PATIENT_NAME") is False
        assert label_hints_date(None) is False

    @pytest.mark.parametrize("text", ["5.08", "2.13", "1.8/3.6", "HR 72"])
    def test_a_date_label_does_not_promote_non_date_text(self, text):
        """GLiNER calls these dates. The criterion must not.

        This is the exact regression that produced 10 false flags: the old
        criterion was ``is_date_label(label) or is_date_text(text)``.
        """
        assert label_hints_date("date") is True
        assert looks_like_date(text) is False


class TestKnownRunOutcome:
    """Reproduce the recorded validation run's real signal.

    Of 8 FIXED verdicts, three were genuine leaks and five were not. The
    criterion must keep the three and drop the five.
    """

    REAL_LEAKS = ["05 NOV 03", "05 NOV", "05 NOV 03"]        # _106, _28, _33
    FALSE_FLAGS = ["1.8/3.6", "5.08", "2.13", "2/2/D/H1", "MI 1.2"]

    def test_all_three_real_leaks_survive(self):
        assert all(looks_like_date(t) for t in self.REAL_LEAKS)

    def test_all_five_false_flags_are_dropped(self):
        assert not any(looks_like_date(t) for t in self.FALSE_FLAGS)

    def test_signal_to_noise(self):
        flagged = [t for t in self.REAL_LEAKS + self.FALSE_FLAGS
                   if looks_like_date(t)]
        assert len(flagged) == 3, (
            f"expected exactly the 3 real leaks, got {flagged}"
        )


# ===========================================================================
# Phase 6c
# ===========================================================================


class TestRunTogetherDateAndTime:
    """Defect #18 -- OCR runs the date into the time that follows it.

    The GE Vivid E95 banner reads as one token. The criterion's trailing ``\b``
    then failed, because the character after the year is a digit, and a date
    plainly present in the text came back False. Harness-only -- the detector
    classifies the same string as PII, so no pixels were at risk -- but the
    run scored those files ``BOTH_MISS``, which reads as "still failing" and
    invites tuning the OCR config against a phantom.

    Measured over the 476 boxes the 6a triage run recorded: **4 strings gained,
    0 lost.**
    """

    OBSERVED = [
        "04/18/202307:20:36AM",
        "04/18/202307:21:02AM",
        "04/18/202307:25:38AM",
        "04/18/202307:27:05AM",
    ]

    @pytest.mark.parametrize("text", OBSERVED)
    def test_the_observed_banner_strings_are_flagged(self, text):
        assert looks_like_date(text)
        assert date_match_reason(text) == "separated"

    def test_a_space_before_the_time_always_worked(self):
        assert looks_like_date("04/18/2023 07:20:36AM")

    def test_the_boundary_still_rejects_a_longer_number(self):
        """What the ``\b`` was for. A fifth digit is not a time."""
        assert not looks_like_date("11.2.20235")

    def test_a_trailing_digit_that_is_not_a_time_is_rejected(self):
        assert not looks_like_date("04/18/202307")

    @pytest.mark.parametrize("text", ["1.8/3.6", "1.100.3", "125/75", "2/2/D/H1"])
    def test_the_original_false_flags_stay_rejected(self, text):
        assert not looks_like_date(text)


class TestMonthNameDate:
    """A month name with a plausible date number beside it.

    Added in 6c for the detector, which had no pattern for a month-name date at
    all: ``DATE_OF_BIRTH`` is all-numeric and ``MRN`` needs 6-10 digits, so
    ``05NOV03`` classified as nothing and stayed on the image.
    """

    @pytest.mark.parametrize("text", [
        "05NOV03", "05 NOV 03", "05-NOV-03", "5-Nov-2003",
        "Nov 5, 2003", "NOV2003", "31DEC99", "1 Jan 2020",
    ])
    def test_dates_match(self, text):
        assert MONTH_NAME_DATE_RE.search(text) is not None

    @pytest.mark.parametrize("text", [
        "MV Dec Slope",     # mitral-valve deceleration, from the corpus
        "MV Decel Time",    # ditto
        "DecT 180ms",
        "MARKER", "MAYO", "SEPTAL", "AUGMENT",
        "MAY", "NOV", "Dec",          # a bare month is not a date
        "Dec 150",                    # 150 is not a day or a year
        "TIS0.3", "MI 1.2", "15cm", "100mm/s",
    ])
    def test_non_dates_do_not_match(self, text):
        assert not MONTH_NAME_DATE_RE.search(text) is not None

    def test_it_is_stricter_than_has_month_token(self):
        """The looser test is what would black out ``MV Dec Slope``."""
        assert has_month_token("MV Dec Slope")
        assert not MONTH_NAME_DATE_RE.search("MV Dec Slope")

    def test_a_bare_month_token_is_not_a_date(self):
        assert has_month_token("MAY")
        assert not MONTH_NAME_DATE_RE.search("MAY")
