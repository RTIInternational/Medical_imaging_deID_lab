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

from deid_lab.redaction.ocr_pii import DEFAULT_PII_PATTERNS, PIIDetector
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
        assert PIIDetector(use_gliner=False).custom_pii_patterns["DATE_TEXT"] == \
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


class TestAnMrnGluedToItsLabelIsStillAnMrn:
    r"""Defect #39. OCR drops the space between a label and its value.

    Found in the PDF pipeline's Phase 0 (M5b): on a small-print sweep OCR read
    ``MRN 22618841`` as ``MRN22618841`` on every line, and ``MRN`` was
    ``\b\d{6,10}\b``. There is no word boundary between ``N`` and ``2`` --
    both are word characters -- so 5 of 5 were missed, and GLiNER missed them
    too. ``MRN:80979912`` was caught only because the colon makes a boundary.
    The same failure class as 6c's ``05NOV03``: a routine OCR reading with the
    spaces lost, and the identifier stays on the image.

    The anchors are now "no digit either side", so a run of 6-10 digits is
    found whatever letters it is glued to, and a longer run is still not
    sliced into an MRN.
    """

    @pytest.mark.parametrize("text", [
        "MRN22618841",          # the reported reading
        "MRN:80979912",         # worked before; must still
        "MRN 1234567",
        "Record reference MRN22618841 confirmed",
        "ID22618841X",          # glued on both sides
        "1234567",
    ])
    def test_found(self, detector, text):
        assert detector.detect_pii(text) == "MRN", text

    @pytest.mark.parametrize("text", [
        "12345",                # five digits: too short (ZIP claims it)
        "MRN12345",
        "12345678901",          # eleven digits: not sliced (PHONE claims it)
        "A12345678901B",        # eleven, glued: still not sliced
        "Visit_2",
        "LVEF 55%",
    ])
    def test_not_an_mrn(self, detector, text):
        # "Not an MRN", not "nothing": other patterns may rightly claim these.
        assert detector.detect_pii(text) != "MRN", text

    def test_the_pattern_reads_as_intended(self):
        """A pinned spelling, so the boundary rule cannot drift back to ``\\b``
        through a well-meant tidy-up without this test saying why."""
        assert DEFAULT_PII_PATTERNS["MRN"] == r"(?<!\d)\d{6,10}(?!\d)"

    def test_the_specific_id_is_checked_before_the_generic_one(self, detector):
        """Glued digits now match MRN, so MRN must come after PATIENT_ID or it
        claims ``PT001234``. First match wins (6c)."""
        order = list(DEFAULT_PII_PATTERNS)
        assert order.index("PATIENT_ID") < order.index("MRN")
        assert detector.detect_pii("PT001234") == "PATIENT_ID"
        assert detector.detect_pii("ID: 12345678") == "PATIENT_ID"


class TestASpacedPhoneNumberIsStillAPhoneNumber:
    r"""Defect #41. PHONE allowed ``-`` or ``.`` between groups, or nothing --
    never a space. So ``(919) 555-0155``, the way most people write a US
    number, matched nothing, and neither did ``555 123 4567`` or
    ``+1 919 555 0155``; only GLiNER stood between them and the image. Found
    by the PDF pipeline's 1b agent (2026-10-06) while tabling what each
    pattern claims. A single space is now allowed wherever a separator is."""

    @pytest.mark.parametrize("text", [
        "(555) 123-4567",           # the reported form
        "(919) 555-0155",
        "Phone:(919) 555-0155",
        "555 123 4567",
        "Tel 919 555 0155",
        "+1 919 555 0155",
        "1 919 555 0155",
        # worked before; must still
        "919.555.0155",
        "919-555-0155",
        "(919)555-0155",
        "5551234567",
    ])
    def test_found(self, detector, text):
        assert detector.detect_pii(text) == "PHONE", text

    @pytest.mark.parametrize("text,expected", [
        ("123-45-6789", "SSN"),     # 3-2-4 is not 3-3-4
        ("22618841", "MRN"),
        ("20230418", "DATE_OF_BIRTH"),
        ("12 345 6789", None),      # wrong grouping
        ("2024 03 14", None),
        ("LVEF 55%", None),
        ("555  123  4567", None),   # one space, not a run of them
    ])
    def test_not_a_phone(self, detector, text, expected):
        assert detector.detect_pii(text) == expected, text

    def test_the_pattern_reads_as_intended(self):
        assert DEFAULT_PII_PATTERNS["PHONE"] == (
            r"\b(?:\+?1[-. ]?)?\(?[0-9]{3}\)?[-. ]?[0-9]{3}[-. ]?[0-9]{4}\b")


class TestBuiltinsCanStillBeDisabled:
    def test_no_builtins_means_no_date_text(self):
        bare = PIIDetector(use_gliner=False, use_builtin_patterns=False)
        assert bare.detect_pii("05NOV03") is None


# ===========================================================================
# Phase 6d -- one dictionary
# ===========================================================================


class TestOneDictionary:
    """There is no built-in/custom distinction; there is one set of patterns.

    What used to be two dictionaries was two *priorities* around the model, not
    two kinds of thing. Both are regexes for the PII GLiNER cannot capture, so
    both live in one dict checked after it.
    """

    def test_the_defaults_seed_the_one_dict(self, detector):
        assert list(detector.custom_pii_patterns) == list(DEFAULT_PII_PATTERNS)

    # 9c: removed with the ``pii_patterns`` alias. It existed to prove
    # the deprecated name was not a second dictionary; there is no
    # second name now.

    def test_supplied_patterns_are_checked_before_the_examples(self):
        r"""A specific rule must not be swallowed by a generic one.

        ``MRN`` is ``\d{6,10}`` and would claim ``ACC12345678``'s digits if it
        came first on a string it happened to match.
        """
        d = PIIDetector(use_gliner=False,
                        custom_patterns={"ACCESSION": r"\bACC-\d{8}\b"})
        assert list(d.custom_pii_patterns)[0] == "ACCESSION"

    def test_a_supplied_name_replaces_the_example(self):
        """Narrowing a greedy example must not leave the greedy one behind."""
        d = PIIDetector(use_gliner=False,
                        custom_patterns={"MRN": r"\bMRN[\s:]*\d{7}\b"})
        assert d.custom_pii_patterns["MRN"] == r"\bMRN[\s:]*\d{7}\b"
        assert len(d.custom_pii_patterns) == len(DEFAULT_PII_PATTERNS)
        assert d.detect_pii("1234567") is None, "the greedy example is gone"
        assert d.detect_pii("MRN:1234567") == "MRN"
        assert d.detect_pii("05NOV03") == "DATE_TEXT", "the others survive"

    def test_examples_off_leaves_only_what_was_supplied(self):
        d = PIIDetector(use_gliner=False, use_builtin_patterns=False,
                        custom_patterns={"ONLY": r"\bONLY\b"})
        assert list(d.custom_pii_patterns) == ["ONLY"]

    def test_the_module_level_defaults_are_never_mutated(self):
        """A detector must copy, not alias.

        Aliasing would make one run's supplied patterns leak into every
        detector built afterwards in the same process -- and the batch
        pipeline builds more than one.
        """
        before = dict(DEFAULT_PII_PATTERNS)
        PIIDetector(use_gliner=False, custom_patterns={"LEAK": r"leak"})
        assert DEFAULT_PII_PATTERNS == before
        assert "LEAK" not in DEFAULT_PII_PATTERNS
        assert "LEAK" not in PIIDetector(use_gliner=False).custom_pii_patterns


class TestGlinerRunsFirst:
    """The patterns are the net for what the model misses, so it goes first.

    Tested with a stub model rather than the real one: this is about call
    order, and loading GLiNER to assert an ordering would make the test slow
    and its failure ambiguous.
    """

    class _StubModel:
        def __init__(self, label=None):
            self.label = label
            self.calls = 0

        def predict_entities(self, text, entities, threshold=0.5):
            self.calls += 1
            return [{"label": self.label}] if self.label else []

    def _with_model(self, model, **kwargs):
        d = PIIDetector(use_gliner=False, **kwargs)
        d.model = model
        d.use_gliner = True
        return d

    def test_a_model_hit_wins_over_a_pattern(self):
        model = self._StubModel("date of birth")
        d = self._with_model(model)
        assert d.detect_pii("05NOV03") == "date of birth"
        assert model.calls == 1

    def test_the_patterns_catch_what_the_model_misses(self):
        model = self._StubModel(None)
        d = self._with_model(model)
        assert d.detect_pii("05NOV03") == "DATE_TEXT"
        assert model.calls == 1

    def test_a_supplied_pattern_does_not_pre_empt_the_model(self):
        """The one behaviour 6d changes, and it is deliberate.

        A supplied pattern used to be checked before GLiNER. Under "the
        patterns exist for what GLiNER cannot capture" it comes after. The
        redaction decision is unaffected either way -- both paths return a
        non-None label -- only the name in the audit changes.
        """
        model = self._StubModel("name")
        d = self._with_model(model, custom_patterns={"SITE": r"\bWARD\b"})
        assert d.detect_pii("WARD") == "name"

    def test_no_model_means_patterns_only(self):
        d = PIIDetector(use_gliner=False)
        assert d.detect_pii("05NOV03") == "DATE_TEXT"


class TestNothingLoadedIsAnError:
    def test_gliner_off_and_no_patterns_logs_an_error(self, caplog):
        import logging

        with caplog.at_level(logging.ERROR, logger="deid_lab.redaction.ocr_pii"):
            PIIDetector(use_gliner=False, use_builtin_patterns=False)
        assert "nothing can ever be detected" in caplog.text

    def test_gliner_off_with_patterns_is_fine(self, caplog):
        import logging

        with caplog.at_level(logging.ERROR, logger="deid_lab.redaction.ocr_pii"):
            PIIDetector(use_gliner=False)
        assert "nothing can ever be detected" not in caplog.text


class TestCommentKeysAreIgnored:
    """JSON has no comments, and a pattern file is exactly what needs one.

    Without this, "EXAMPLE ONLY -- rebuild per batch" becomes a pattern: it
    compiles as a valid regex, so it loads without a warning and sits in the
    count as though it were real.
    """

    def test_underscore_keys_are_not_patterns(self):
        d = PIIDetector(use_gliner=False, use_builtin_patterns=False,
                        custom_patterns={"_comment": "EXAMPLE ONLY, rebuild per batch",
                                         "REAL": r"\bREAL\d{3}\b"})
        assert list(d.custom_pii_patterns) == ["REAL"]

    def test_the_comment_text_never_matches(self):
        d = PIIDetector(use_gliner=False, use_builtin_patterns=False,
                        custom_patterns={"_comment": "EXAMPLE", "R": r"\bR\d\b"})
        assert d.detect_pii("EXAMPLE") is None

    @pytest.mark.parametrize("name", [
        "custom_pii_patterns.example.json",
        "custom_pii_patterns.generated.json",
    ])
    def test_the_shipped_example_files_load_and_match(self, name):
        """`generated.json` shipped double-escaped and matched nothing.

        ``"\\b"`` in JSON decodes to a literal backslash plus ``b``, which is
        a *valid* regex -- so the compile check passed, nothing warned, and the
        patterns simply never fired.
        """
        import pathlib

        path = pathlib.Path("examples") / name
        d = PIIDetector(use_gliner=False, use_builtin_patterns=False,
                        custom_patterns_path=str(path))
        assert d.custom_pii_patterns, f"{name} loaded no patterns"
        assert not any(k.startswith("_") for k in d.custom_pii_patterns)
        assert d.detect_pii("AB-1234-XYZ") == "SITE_SPECIFIC_ID", (
            f"{name}'s patterns load but do not match"
        )
