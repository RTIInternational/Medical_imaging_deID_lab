"""PDF pipeline Phase 1b: ``PIIDetector.match_patterns``, and defect #40.

``match_patterns`` is the regex step of ``detect_pii`` given a name, so the PDF
review can ask "would a pattern flag this?" without the model. It must be the
*same* step, not a second copy: the pattern loop lives in exactly one place,
and ``detect_pii`` hands over to it.

Defect #40 (found 2026-10-05 by the plan review, fixed here on the operator's
decision of 2026-10-06): ``detect_pii`` wrapped the GLiNER call and the
pattern loop in one ``try``, so when GLiNER raised, the patterns never ran and
an MRN on the frame was reported as "no PII". The DICOM pipeline shares
``detect_pii``, so that text stayed burned in and the file reported success.

⚠️ No real model loads here. Every GLiNER case uses a stub: these tests are
about control flow, and a real model would make them slow and their failures
ambiguous (see ``test_pii_patterns.TestGlinerRunsFirst``).
"""
from __future__ import annotations

import ast
import logging
import pathlib
import random
import re
import sys

import pytest

from deid_lab.redaction import ocr_pii
from deid_lab.redaction.ocr_pii import PIIDetector

LOGGER = "deid_lab.redaction.ocr_pii"


# ---------------------------------------------------------------------------
# Inputs
# ---------------------------------------------------------------------------

#: Hand-picked strings, with the label the **default** patterns gave them at
#: de0cffc, before 1b. 1b is a refactor of the regex step plus a fix to the
#: GLiNER error path, so with GLiNER off none of these may move.
#:
#: ⚠️ Some of these labels are today's quirks, recorded rather than endorsed:
#: ``27709-1234`` (ZIP+4) reads as SSN because SSN is checked first.
#: ``(555) 123-4567`` was missed here -- PHONE allowed no space -- until #41
#: changed it on purpose, which is why its row now says PHONE.
#: Changing a pattern on purpose means updating this table on purpose.
HAND_PICKED = [
    # #39: an MRN glued to its label, and its neighbours
    ("MRN22618841", "MRN"),
    ("MRN 22618841", "MRN"),
    ("MRN:80979912", "MRN"),
    ("Record reference MRN22618841 confirmed", "MRN"),
    ("ID22618841X", "MRN"),
    ("1234567", "MRN"),
    ("12345678901", "PHONE"),
    ("A12345678901B", None),
    ("MRN12345", None),
    # PATIENT_ID sits before MRN since #39
    ("PT001234", "PATIENT_ID"),
    ("pt001234", "PATIENT_ID"),
    ("ID: 12345678", "PATIENT_ID"),
    ("id:12345678", "PATIENT_ID"),
    # the other examples
    ("555-123-4567", "PHONE"),
    ("(555) 123-4567", "PHONE"),       # None before #41
    ("+1 555.123.4567", "PHONE"),
    ("123-45-6789", "SSN"),
    ("000-12-3456", None),
    ("123456789", "SSN"),
    ("27709", "ZIP"),
    ("27709-1234", "SSN"),
    ("jane@example.com", "EMAIL"),
    ("JANE.DOE@EXAMPLE.ORG", "EMAIL"),
    ("04/20/1996", "DATE_OF_BIRTH"),
    ("20230418", "DATE_OF_BIRTH"),
    ("1996-04-20", "DATE_OF_BIRTH"),
    # 6c: a month name with a number attached
    ("05NOV03", "DATE_TEXT"),
    ("05nov03", "DATE_TEXT"),
    ("5-Nov-2003", "DATE_TEXT"),
    ("Nov 5, 2003", "DATE_TEXT"),
    ("31DEC99", "DATE_TEXT"),
    # decoys: clinical text that must survive
    ("MV Dec Slope", None),
    ("DecT 180ms", None),
    ("LVEF 55%", None),
    ("TIS0.3", None),
    ("100mm/s", None),
    ("Adult Echo", None),
    ("Visit_2", None),
    ("5.08", None),
    # blank
    ("", None),
    ("   ", None),
    ("\t\n", None),
]

_PIECES = [
    "MRN", "mrn", "PT", "ID", "ID:", "ACC-", "Nov", "DEC", "jan", "@", ".com",
    "x", "LVEF", "Dr", "-", "/", ".", ":", " ", "  ", "(", ")", "+1", "\t",
]


def _random_strings(n: int = 300) -> list:
    """Seeded strings mixing digit runs of every length 1-11 with label
    fragments, separators and decoys -- the shapes the patterns argue over.
    Seeded, so a failure names a string that will be there next run."""
    rng = random.Random(0)
    out = []
    for _ in range(n):
        parts = []
        for _ in range(rng.randint(1, 5)):
            if rng.random() < 0.45:
                parts.append("".join(rng.choice("0123456789")
                                     for _ in range(rng.randint(1, 11))))
            else:
                parts.append(rng.choice(_PIECES))
        out.append("".join(parts))
    return out


STRINGS = [s for s, _ in HAND_PICKED] + _random_strings()

#: The five detector setups the plan names.
SETUPS = {
    "defaults": dict(),
    "supplied_first": dict(custom_patterns={"ACCESSION": r"\bACC-?\d{4,8}\b"}),
    "only_one": dict(use_builtin_patterns=False,
                     custom_patterns={"ONLY": r"\bMRN\s*\d{3,}"}),
    "none": dict(use_builtin_patterns=False),
    "catch_all": dict(custom_patterns={"ANY": r".*"}),
}


def _detector(**kwargs) -> PIIDetector:
    return PIIDetector(use_gliner=False, **kwargs)


class _StubModel:
    """Stands in for GLiNER. ``label`` -> one prediction; ``raises`` -> the
    call raises it. Counts calls either way."""

    def __init__(self, label=None, raises=None, predictions=None):
        self.label = label
        self.raises = raises
        self.predictions = predictions
        self.calls = 0

    def predict_entities(self, text, entities, threshold=0.5):
        self.calls += 1
        if self.raises is not None:
            raise self.raises
        if self.predictions is not None:
            return self.predictions
        return [{"label": self.label}] if self.label else []


def _with_model(model, **kwargs) -> PIIDetector:
    d = _detector(**kwargs)
    d.model = model
    d.use_gliner = True
    return d


# ---------------------------------------------------------------------------
# Equivalence: match_patterns is detect_pii's regex step, no more, no less
# ---------------------------------------------------------------------------


class TestEquivalence:
    """With GLiNER off, ``detect_pii`` *is* the regex step, so the two agree
    on every string under every setup. Measured over the DICOM corpus OCR text
    too (795 boxes, 0 label differences before and after 1b) -- that run uses
    PHI, so it lives outside the repo and this table stands in for it.

    ⚠️ Both sides share ``match_patterns`` after 1b, so this table cannot see a
    change inside it (``IGNORECASE`` dropped, order reversed). Those have their
    own tests below, and :class:`TestDefaultLabels` pins the default labels.
    """

    @pytest.mark.parametrize("setup", list(SETUPS))
    def test_agrees_with_detect_pii(self, setup):
        d = _detector(**SETUPS[setup])
        differ = [s for s in STRINGS if d.match_patterns(s) != d.detect_pii(s)]
        assert not differ, f"{setup}: {len(differ)} differ, e.g. {differ[:5]!r}"

    def test_the_setups_are_not_all_saying_none(self):
        """An equivalence that is ``None == None`` everywhere proves nothing."""
        for setup, kwargs in SETUPS.items():
            d = _detector(**kwargs)
            flagged = sum(d.match_patterns(s) is not None for s in STRINGS)
            if setup == "none":
                assert flagged == 0
            else:
                assert flagged > 10, setup

    def test_a_supplied_pattern_is_checked_first(self):
        d = _detector(**SETUPS["supplied_first"])
        # MRN would claim these digits if it came first.
        assert d.match_patterns("ACC-12345678") == "ACCESSION"

    @pytest.mark.parametrize("setup", list(SETUPS))
    def test_gliner_requested_but_no_model_is_patterns_only(self, setup):
        """``use_gliner`` set but the model absent: the regex step alone."""
        d = _detector(**SETUPS[setup])
        d.use_gliner = True
        d.model = None
        assert [d.detect_pii(s) for s in STRINGS] == \
            [d.match_patterns(s) for s in STRINGS]

    def test_gliner_unavailable_at_load_is_patterns_only(self, monkeypatch):
        """The real path to "no model": GLiNER asked for, and not importable."""
        monkeypatch.setitem(sys.modules, "gliner", None)
        monkeypatch.setitem(sys.modules, "torch", None)
        monkeypatch.setattr(PIIDetector, "_configure_windows_torch_dll_paths",
                            staticmethod(lambda: None))
        d = PIIDetector(use_gliner=True)
        assert d.model is None and d.use_gliner is False
        assert [d.detect_pii(s) for s in STRINGS] == \
            [d.match_patterns(s) for s in STRINGS]


class TestDefaultLabels:
    """The default patterns' labels at de0cffc. Unlike the equivalence table,
    this has an oracle that is not ``match_patterns`` itself."""

    @pytest.mark.parametrize("text,expected", HAND_PICKED)
    def test_match_patterns(self, text, expected):
        assert _detector().match_patterns(text) == expected

    @pytest.mark.parametrize("text,expected", HAND_PICKED)
    def test_detect_pii(self, text, expected):
        assert _detector().detect_pii(text) == expected


# ---------------------------------------------------------------------------
# What match_patterns promises
# ---------------------------------------------------------------------------


class TestMatchPatterns:
    @pytest.mark.parametrize("order", [("SHORT", "LONG"), ("LONG", "SHORT")])
    def test_first_match_in_dict_order_wins(self, order):
        """Both patterns match ``12345``; whichever is first in the dict is
        the answer. Not the longest match, not the last."""
        pats = {"SHORT": r"\d{3}", "LONG": r"\d{5}"}
        d = _detector(use_builtin_patterns=False,
                      custom_patterns={k: pats[k] for k in order})
        assert list(d.custom_pii_patterns) == list(order)
        assert d.match_patterns("12345") == order[0]
        assert d.detect_pii("12345") == order[0]

    def test_a_later_pattern_still_answers_when_earlier_ones_miss(self):
        d = _detector(use_builtin_patterns=False,
                      custom_patterns={"A": r"\bAAA\b", "B": r"\bBBB\b",
                                       "C": r"\bCCC\b"})
        assert d.match_patterns("x BBB y") == "B"
        assert d.match_patterns("x CCC y") == "C"
        assert d.match_patterns("x DDD y") is None

    def test_case_is_ignored(self):
        """Its own test: the equivalence table cannot see this, because both
        of its sides share the function. OCR case is unreliable, so a pattern
        written in one case must match the other."""
        d = _detector(use_builtin_patterns=False,
                      custom_patterns={"LOWER": r"mrn\d+", "UPPER": r"ACC\d+"})
        assert d.match_patterns("MRN123") == "LOWER"
        assert d.match_patterns("acc123") == "UPPER"
        assert _detector().match_patterns("pt001234") == "PATIENT_ID"

    @pytest.mark.parametrize("text", ["", "   ", "\t\n", None])
    def test_blank_is_none_even_when_a_pattern_matches_empty(self, text):
        """``.*`` matches the empty string. Blank text is not PII however the
        patterns are written -- OCR emits empty boxes routinely."""
        d = _detector(use_builtin_patterns=False,
                      custom_patterns={"ANY": r".*", "SPACE": r"\s"})
        assert d.match_patterns(text) is None

    def test_no_patterns_is_none(self):
        assert _detector(use_builtin_patterns=False).match_patterns("MRN 1234567") is None

    def test_never_consults_the_model(self):
        """The PDF review asks the patterns alone; a model call would be
        both slow and a different question."""
        model = _StubModel(raises=AssertionError("match_patterns called GLiNER"))
        d = _with_model(model)
        assert d.match_patterns("MRN 22618841") == "MRN"
        assert d.match_patterns("Adult Echo") is None
        assert model.calls == 0

    def test_a_non_string_fails_loudly(self):
        """Not "no PII". A caller passing the wrong thing must find out."""
        d = _detector()
        with pytest.raises(TypeError):
            d.match_patterns(b"MRN 22618841")
        with pytest.raises(AttributeError):
            d.match_patterns(22618841)

    def test_a_broken_pattern_fails_loudly(self):
        """A pattern set directly, bypassing the load-time compile check."""
        d = _detector(use_builtin_patterns=False)
        d.custom_pii_patterns["BAD"] = "("
        with pytest.raises(re.error):
            d.match_patterns("anything")


# ---------------------------------------------------------------------------
# detect_pii hands over to match_patterns
# ---------------------------------------------------------------------------


class TestDetectPiiDelegates:
    def test_the_regex_step_is_match_patterns(self, monkeypatch):
        d = _detector()
        seen = []

        def fake(text):
            seen.append(text)
            return "SENTINEL"

        monkeypatch.setattr(d, "match_patterns", fake)
        assert d.detect_pii("Adult Echo") == "SENTINEL"
        assert seen == ["Adult Echo"]

    def test_blank_never_reaches_it(self, monkeypatch):
        d = _detector()
        monkeypatch.setattr(d, "match_patterns",
                            lambda text: pytest.fail("called on blank text"))
        assert d.detect_pii("   ") is None

    def test_a_gliner_hit_skips_the_patterns(self, monkeypatch):
        model = _StubModel(label="name")
        d = _with_model(model)
        calls = []
        monkeypatch.setattr(d, "match_patterns",
                            lambda text: calls.append(text) or "MRN")
        assert d.detect_pii("MRN 22618841") == "name"
        assert calls == []
        assert model.calls == 1

    def test_a_gliner_miss_runs_the_patterns(self):
        model = _StubModel(predictions=[])
        d = _with_model(model)
        assert d.detect_pii("MRN 22618841") == "MRN"
        assert d.detect_pii("Adult Echo") is None
        assert model.calls == 2

    def test_an_error_inside_the_patterns_is_still_none(self, caplog):
        """Kept from before 1b, deliberately: #40 is the GLiNER error path
        only (operator, 2026-10-06). A broken pattern logs and reads as "no
        PII" -- documented as a trap in ``detect_pii``'s docstring."""
        d = _detector(use_builtin_patterns=False)
        d.custom_pii_patterns["BAD"] = "("
        with caplog.at_level(logging.ERROR, logger=LOGGER):
            assert d.detect_pii("anything") is None
        assert "Error during PII detection" in caplog.text


# ---------------------------------------------------------------------------
# Defect #40: a GLiNER error must not switch the patterns off
# ---------------------------------------------------------------------------


class TestDefect40GlinerErrorFallsThroughToPatterns:
    """When GLiNER raised, the one ``except`` returned None and the patterns
    never ran. Behaviour changes only after a GLiNER error, and only by adding
    detections."""

    @pytest.mark.parametrize("text,expected", [
        ("MRN 22618841", "MRN"),
        ("MRN22618841", "MRN"),
        ("123-45-6789", "SSN"),
        ("05NOV03", "DATE_TEXT"),
    ])
    def test_the_patterns_still_run(self, text, expected):
        model = _StubModel(raises=RuntimeError("stub GLiNER failure"))
        d = _with_model(model)
        assert d.detect_pii(text) == expected
        assert model.calls == 1

    def test_the_failure_is_logged_at_error(self, caplog):
        """Falling through must not make the failure silent: a model that
        fails on every box would otherwise look like a regex-only run."""
        d = _with_model(_StubModel(raises=RuntimeError("stub GLiNER failure")))
        with caplog.at_level(logging.DEBUG, logger=LOGGER):
            d.detect_pii("MRN 22618841")
        errors = [r for r in caplog.records if r.levelno == logging.ERROR]
        assert len(errors) == 1, [r.getMessage() for r in caplog.records]
        msg = errors[0].getMessage()
        assert "GLiNER" in msg
        assert "stub GLiNER failure" in msg
        assert "RuntimeError" in msg

    def test_nothing_matching_is_still_none(self):
        d = _with_model(_StubModel(raises=RuntimeError("stub")))
        assert d.detect_pii("Adult Echo") is None

    def test_a_malformed_prediction_is_a_gliner_failure_too(self, caplog):
        """A prediction without a label raised ``KeyError`` inside the old
        single ``try``, with the same result: patterns skipped."""
        d = _with_model(_StubModel(predictions=[{"text": "x"}]))
        with caplog.at_level(logging.ERROR, logger=LOGGER):
            assert d.detect_pii("MRN 22618841") == "MRN"
        assert "GLiNER" in caplog.text

    def test_with_gliner_off_nothing_is_logged(self, caplog):
        with caplog.at_level(logging.ERROR, logger=LOGGER):
            _detector().detect_pii("MRN 22618841")
        assert not [r for r in caplog.records if r.levelno >= logging.ERROR]


# ---------------------------------------------------------------------------
# Structure: one loop
# ---------------------------------------------------------------------------


def _pattern_loops(tree: ast.AST) -> list:
    """Every ``for`` / comprehension over ``<x>.custom_pii_patterns.items()``,
    with the name of the function it sits in."""
    found = []

    def visit(node, func):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            func = node.name
        iters = []
        if isinstance(node, (ast.For, ast.AsyncFor)):
            iters.append(node.iter)
        if isinstance(node, ast.comprehension):
            iters.append(node.iter)
        for it in iters:
            if (isinstance(it, ast.Call) and isinstance(it.func, ast.Attribute)
                    and it.func.attr == "items"
                    and isinstance(it.func.value, ast.Attribute)
                    and it.func.value.attr == "custom_pii_patterns"):
                found.append(func)
        for child in ast.iter_child_nodes(node):
            visit(child, func)

    visit(tree, None)
    return found


class TestOneLoop:
    """The pattern loop exists in one place. Two copies drift, and a drifted
    copy disagrees with the other only on the strings nobody tested.

    ⚠️ Since 4a-2 there are exactly two, on purpose: ``match_patterns`` asks
    "does any pattern match?" (``re.search``, first pattern wins) and
    ``_pattern_spans`` asks "where is every match?" (``re.finditer``, all of
    them) for the PDF review's ``find_pii``. One cannot be written as the
    other without changing ``match_patterns``'s behaviour on zero-length
    matches, which DICOM relies on. They are tied instead:
    ``test_find_pii.TestEquivalenceWithDetectPii.
    test_match_patterns_is_the_first_pattern_span`` fails the moment they
    disagree on the shared table."""

    def test_custom_pii_patterns_is_iterated_in_exactly_these_two_places(self):
        source = pathlib.Path(ocr_pii.__file__).read_text(encoding="utf-8")
        assert _pattern_loops(ast.parse(source)) == ["match_patterns", "_pattern_spans"]

    def test_the_sweep_finds_a_loop_when_there_is_one(self):
        """The check above is only as good as its matcher."""
        src = (
            "def f(self):\n"
            "    for k, v in self.custom_pii_patterns.items():\n"
            "        pass\n"
            "    return [k for k in self.custom_pii_patterns.items()]\n"
        )
        assert _pattern_loops(ast.parse(src)) == ["f", "f"]
