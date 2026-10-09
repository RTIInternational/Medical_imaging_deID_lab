"""PDF pipeline 4a-2: ``find_pii`` / ``find_pii_many`` -- every entity, every match.

``detect_pii`` answers "is this PII?" with one label: GLiNER's first entity,
else the first pattern that matches. That was acceptable for a burned-in
DICOM box and is not for a PDF review, where one Keywords value held a study
ID and a date of birth and the date hid the ID (plan review, medium). So the
review asks a different question of the same detector -- *where* is the PII,
all of it -- through an additive API that leaves ``detect_pii`` and
``match_patterns`` exactly as they were:

* every GLiNER entity, in model order, then every match of every pattern, in
  dict order, each pattern's matches in order -- ``[start, end)`` into the
  text given;
* text longer than GLiNER's 384 words split into chunks of 352 overlapping by
  32, counted with the model's own splitter, offsets mapped back, duplicates
  merged on ``(start, end, label)``. GLiNER drops everything past word 384
  with only a Python warning: the planner's planted name was found at word
  378 and lost at 383;
* a GLiNER failure logged at ERROR and recorded by type name, the pattern
  spans kept (#40's rule);
* and for text within 384 words, ``detect_pii(t)`` is the label of the first
  GLiNER span if any, else of the first pattern span.

No real model loads here except in the ``models`` tests at the end.
"""
from __future__ import annotations

import logging
import re

import pytest

from deid_lab.redaction import ocr_pii
from deid_lab.redaction.ocr_pii import (
    GLINER_CHUNK_OVERLAP,
    GLINER_CHUNK_WORDS,
    GLINER_LABELS,
    GLINER_MAX_WORDS,
    PIIDetector,
    PiiFindings,
    PiiSpan,
)
from test_match_patterns import HAND_PICKED, SETUPS, STRINGS

LOGGER = "deid_lab.redaction.ocr_pii"

#: GLiNER's own word splitter (gliner WhitespaceTokenSplitter); each
#: punctuation mark is a word.
WORD = re.compile(r"\w+(?:[-_]\w+)*|\S")

#: The label list detect_pii passed before 4a-2, verbatim.
HISTORICAL_LABELS = (
    "name", "address", "social security number", "phone number", "email address",
    "medical record number", "vehicle identification number", "vin",
    "license plate number", "url", "ip address", "health plan id", "insurance id",
    "account id", "certificate number", "license number", "date", "date of birth",
    "zip code", "postal code", "zip", "id", "city", "state", "country", "province",
    "nationality",
)


class StubGliner:
    """Stands in for GLiNER, including its limit.

    Finds each of *names* (exact text) as *label*, but -- like the real model
    -- only within the first ``limit`` words of each text it is given; the
    rest is silently dropped. Records every call. ``raises`` raises on every
    call; ``raises_on`` raises when a batch contains that text.
    """

    def __init__(self, names=(), label="name", raises=None, raises_on=None,
                 predictions=None, limit=GLINER_MAX_WORDS):
        self.names, self.label, self.limit = tuple(names), label, limit
        self.raises, self.raises_on, self.predictions = raises, raises_on, predictions
        self.calls = []
        self.max_words = 0

    def _one(self, text):
        if self.predictions is not None:
            return list(self.predictions)
        words = list(WORD.finditer(text))
        self.max_words = max(self.max_words, len(words))
        visible = text[: words[self.limit - 1].end()] if len(words) > self.limit else text
        found = []
        for name in self.names:
            for m in re.finditer(re.escape(name), visible):
                found.append({"start": m.start(), "end": m.end(), "text": name,
                              "label": self.label, "score": 0.91})
        return sorted(found, key=lambda p: p["start"])

    def inference(self, texts, labels, threshold=0.5, batch_size=8, **_kw):
        self.calls.append({"texts": list(texts), "labels": list(labels),
                           "threshold": threshold, "batch_size": batch_size})
        if self.raises is not None:
            raise self.raises
        if self.raises_on is not None and self.raises_on in texts:
            raise RuntimeError("stub failure naming Maria Lopez")
        return [self._one(t) for t in texts]

    def predict_entities(self, text, labels, threshold=0.5, **_kw):
        return self.inference([text], labels, threshold=threshold)[0]

    @property
    def texts_seen(self):
        return [t for call in self.calls for t in call["texts"]]


def _detector(model=None, **kwargs) -> PIIDetector:
    d = PIIDetector(use_gliner=False, **kwargs)
    if model is not None:
        d.model = model
        d.use_gliner = True
    return d


def _filler(n):
    words = "the quarterly report covered routine maintenance of pumps and valves".split()
    return [words[i % len(words)] for i in range(n)]


def _text_with(n_words, plants):
    """*n_words* filler words with each ``{word_index: "Two Words"}`` planted."""
    words = _filler(n_words)
    for at, phrase in plants.items():
        parts = phrase.split()
        words[at:at + len(parts)] = parts
    return " ".join(words)


def _first_label(findings: PiiFindings):
    gliner = [s for s in findings.spans if s.source == "gliner"]
    if gliner:
        return gliner[0].label
    return findings.spans[0].label if findings.spans else None


# ─────────────────────────────────────────────────────────────── labels ──
class TestLabels:
    def test_the_list_is_detect_piis_list_verbatim(self):
        assert GLINER_LABELS == HISTORICAL_LABELS
        assert isinstance(GLINER_LABELS, tuple)

    def test_both_methods_ask_for_the_same_labels_and_threshold(self):
        model = StubGliner(names=["Maria Lopez"])
        d = _detector(model)
        d.detect_pii("Maria Lopez")
        d.find_pii("Maria Lopez")
        d.find_pii_many(["Ana Wu", "Maria Lopez"])
        assert [c["labels"] for c in model.calls] == [list(GLINER_LABELS)] * 3
        assert {c["threshold"] for c in model.calls} == {0.5}

    def test_detect_pii_reads_the_constant(self, monkeypatch):
        monkeypatch.setattr(ocr_pii, "GLINER_LABELS", ("only this",))
        model = StubGliner()
        _detector(model).detect_pii("Maria Lopez")
        assert model.calls[0]["labels"] == ["only this"]


# ───────────────────────────────────────────────────────────── patterns ──
class TestPatterns:
    def test_every_match_of_every_pattern_in_dict_then_text_order(self):
        d = _detector(use_builtin_patterns=False,
                      custom_patterns={"A": r"\d{3}", "B": r"\d{5}"})
        f = d.find_pii("12345 67890")
        assert [(s.label, s.start, s.end) for s in f.spans] == [
            ("A", 0, 3), ("A", 6, 9), ("B", 0, 5), ("B", 6, 11)]
        assert {s.source for s in f.spans} == {"pattern"}
        assert {s.score for s in f.spans} == {None}

    def test_two_mrns_are_two_spans(self):
        text = "MRN 22618841 then MRN 80979912"
        f = _detector().find_pii(text)
        mrns = [(s.start, s.end) for s in f.spans if s.label == "MRN"]
        assert mrns == [(4, 12), (22, 30)]
        assert [text[a:b] for a, b in mrns] == ["22618841", "80979912"]

    def test_case_is_ignored(self):
        d = _detector(use_builtin_patterns=False, custom_patterns={"LOWER": r"mrn\d+"})
        assert [(s.label, s.start, s.end) for s in d.find_pii("x MRN123 y").spans] == \
            [("LOWER", 2, 8)]

    def test_zero_length_matches_are_dropped(self):
        d = _detector(use_builtin_patterns=False,
                      custom_patterns={"EMPTY": r"x*", "EDGE": r"\b", "REAL": r"y+"})
        f = d.find_pii("abc yy")
        assert [(s.label, s.start, s.end) for s in f.spans] == [("REAL", 4, 6)]

    def test_patterns_still_run_when_gliner_finds_something(self):
        f = _detector(StubGliner(names=["Maria Lopez"])).find_pii("Maria Lopez MRN 22618841")
        assert [(s.source, s.label) for s in f.spans] == [("gliner", "name"), ("pattern", "MRN")]

    @pytest.mark.parametrize("text", ["", "   ", "\t\n"])
    def test_blank_text_has_no_spans_and_never_reaches_the_model(self, text):
        model = StubGliner(predictions=[{"start": 0, "end": 1, "label": "name", "score": 1.0}])
        d = _detector(model, custom_patterns={"ANY": r".*", "SPACE": r"\s+"})
        f = d.find_pii(text)
        assert f == PiiFindings(spans=(), gliner_ran=False, gliner_error=None, chunks=0)
        assert model.calls == []

    def test_a_non_string_fails_loudly(self):
        with pytest.raises(TypeError):
            _detector().find_pii(b"MRN 22618841")
        with pytest.raises(TypeError):
            _detector().find_pii(None)

    def test_a_broken_pattern_fails_loudly(self):
        d = _detector(use_builtin_patterns=False)
        d.custom_pii_patterns["BAD"] = "("
        with pytest.raises(re.error):
            d.find_pii("anything")


# ─────────────────────────────────────────────────────────────── GLiNER ──
class TestGliner:
    def test_spans_carry_label_offsets_source_and_score(self):
        text = "Seen with Maria Lopez and Ana Wu"
        f = _detector(StubGliner(names=["Maria Lopez", "Ana Wu"])).find_pii(text)
        gl = [s for s in f.spans if s.source == "gliner"]
        assert [(s.label, text[s.start:s.end], s.score) for s in gl] == [
            ("name", "Maria Lopez", 0.91), ("name", "Ana Wu", 0.91)]
        assert f.gliner_ran and f.gliner_error is None and f.chunks == 1
        assert all(isinstance(s, PiiSpan) for s in f.spans)

    def test_spans_keep_the_models_order(self):
        """Not re-sorted: the equivalence with detect_pii rests on it."""
        preds = [{"start": 10, "end": 15, "label": "date", "score": 0.6},
                 {"start": 0, "end": 5, "label": "name", "score": 0.9}]
        f = _detector(StubGliner(predictions=preds),
                      use_builtin_patterns=False).find_pii("Maria saw 04/05 then")
        assert [s.label for s in f.spans] == ["date", "name"]

    def test_no_model_is_patterns_only_and_not_an_error(self):
        d = _detector()
        d.use_gliner = True                       # asked for, never loaded
        f = d.find_pii("MRN 22618841")
        assert not f.gliner_ran and f.gliner_error is None and f.chunks == 0
        assert [s.label for s in f.spans] == ["MRN"]

    def test_a_gliner_error_keeps_the_patterns_and_is_recorded(self, caplog):
        d = _detector(StubGliner(raises=RuntimeError("stub failure naming Maria Lopez")))
        with caplog.at_level(logging.DEBUG, logger=LOGGER):
            f = d.find_pii("Maria Lopez MRN 22618841")
        assert [s.label for s in f.spans] == ["MRN"]
        assert not f.gliner_ran and f.gliner_error == "RuntimeError"
        errors = [r for r in caplog.records if r.levelno == logging.ERROR]
        assert len(errors) == 1
        assert "GLiNER" in errors[0].getMessage() and "RuntimeError" in errors[0].getMessage()
        assert "Maria" not in caplog.text and "22618841" not in caplog.text

    @pytest.mark.parametrize("bad", [
        [{"text": "x"}],                                         # no label, no offsets
        [{"start": 0, "end": 5, "score": 0.9}],                  # no label
        [{"start": 4, "end": 2, "label": "name"}],               # backwards
        [{"start": 0, "end": 999, "label": "name"}],             # past the end
        [{"start": "0", "end": 5, "label": "name"}],             # not a number
        "not a list",
    ])
    def test_a_malformed_prediction_is_a_gliner_failure(self, bad, caplog):
        d = _detector(StubGliner(predictions=bad))
        with caplog.at_level(logging.ERROR, logger=LOGGER):
            f = d.find_pii("Maria Lopez MRN 22618841")
        assert f.gliner_error and not f.gliner_ran
        assert [s.label for s in f.spans] == ["MRN"]
        assert "GLiNER" in caplog.text


# ──────────────────────────────────────────────────────────── chunking ──
class TestChunking:
    def test_the_constants(self):
        assert (GLINER_MAX_WORDS, GLINER_CHUNK_WORDS, GLINER_CHUNK_OVERLAP) == (384, 352, 32)

    def test_the_stub_loses_what_the_real_model_loses(self):
        """The test double has the defect the chunking exists for."""
        text = _text_with(600, {383: "Maria Lopez", 500: "Ana Wu"})
        model = StubGliner(names=["Maria Lopez", "Ana Wu"])
        assert model.inference([text], GLINER_LABELS)[0] == []

    def test_items_past_word_384_are_found_at_their_offsets(self):
        text = _text_with(600, {383: "Maria Lopez", 500: "Ana Wu"})
        model = StubGliner(names=["Maria Lopez", "Ana Wu"])
        f = _detector(model, use_builtin_patterns=False).find_pii(text)
        assert sorted(text[s.start:s.end] for s in f.spans) == ["Ana Wu", "Maria Lopez"]
        assert f.chunks == 2 and f.gliner_ran
        assert model.max_words <= GLINER_MAX_WORDS

    @pytest.mark.parametrize("n,chunks", [(1, 1), (384, 1), (385, 2), (600, 2), (672, 2),
                                          (673, 3), (1000, 4), (4011, 13)])
    def test_chunk_counts_and_no_chunk_over_the_limit(self, n, chunks):
        model = StubGliner()
        f = _detector(model, use_builtin_patterns=False).find_pii(" ".join(_filler(n)))
        assert f.chunks == chunks
        assert len(model.texts_seen) == chunks
        assert model.max_words <= GLINER_MAX_WORDS

    def test_text_within_the_limit_goes_to_the_model_unchanged(self):
        text = " ".join(_filler(384))
        model = StubGliner()
        _detector(model).find_pii(text)
        assert model.texts_seen == [text]

    def test_chunks_overlap_by_32_words(self):
        text = " ".join(f"w{i}" for i in range(700))
        model = StubGliner()
        _detector(model, use_builtin_patterns=False).find_pii(text)
        firsts = [WORD.findall(t)[0] for t in model.texts_seen]
        lasts = [WORD.findall(t)[-1] for t in model.texts_seen]
        assert firsts == ["w0", "w320", "w640"]
        assert lasts == ["w351", "w671", "w699"]

    def test_a_name_across_a_chunk_boundary_is_found_whole(self):
        """Words 351 and 352: the first chunk ends between them."""
        text = _text_with(600, {351: "Maria Lopez"})
        f = _detector(StubGliner(names=["Maria Lopez"]), use_builtin_patterns=False).find_pii(text)
        assert [text[s.start:s.end] for s in f.spans] == ["Maria Lopez"]

    def test_a_name_in_the_overlap_is_reported_once(self):
        """Words 330-331 are in both chunks; both find it; one span."""
        text = _text_with(600, {330: "Maria Lopez"})
        model = StubGliner(names=["Maria Lopez"])
        f = _detector(model, use_builtin_patterns=False).find_pii(text)
        assert sum("Maria Lopez" in t for t in model.texts_seen) == 2
        assert [text[s.start:s.end] for s in f.spans] == ["Maria Lopez"]

    def test_patterns_are_not_chunked(self):
        text = _text_with(600, {500: "MRN 22618841"})
        f = _detector().find_pii(text)
        assert [text[s.start:s.end] for s in f.spans if s.label == "MRN"] == ["22618841"]

    def test_the_models_own_splitter_is_used(self):
        """A splitter that counts whitespace tokens: 300 tokens of three regex
        words each is one chunk to it, though the regex counts 900."""
        text = " ".join(["a-b.c"] * 300)
        assert len(WORD.findall(text)) == 900

        class Processor:
            @staticmethod
            def words_splitter(t):
                for m in re.finditer(r"\S+", t):
                    yield m.group(), m.start(), m.end()

        model = StubGliner(limit=10_000)
        model.data_processor = Processor()
        f = _detector(model, use_builtin_patterns=False).find_pii(text)
        assert f.chunks == 1


# ──────────────────────────────────────────────────────── many at once ──
class TestFindPiiMany:
    def test_identical_strings_go_to_the_model_once(self):
        model = StubGliner(names=["Maria Lopez"])
        d = _detector(model)
        out = d.find_pii_many(["MRN 1234567", "Maria Lopez", "Maria Lopez", "", "MRN 1234567"])
        assert model.texts_seen == ["MRN 1234567", "Maria Lopez"]
        assert len(model.calls) == 1
        assert out[1] == out[2] and out[0] == out[4]
        assert out[3] == PiiFindings((), False, None, 0)
        assert [s.label for s in out[1].spans] == ["name"]

    def test_the_same_answers_as_one_at_a_time(self):
        texts = ["Maria Lopez MRN 22618841", "nothing here", _text_with(700, {600: "Ana Wu"}),
                 "Ana Wu", "  "]
        names = ["Maria Lopez", "Ana Wu"]
        many = _detector(StubGliner(names=names)).find_pii_many(texts)
        single = [_detector(StubGliner(names=names)).find_pii(t) for t in texts]
        assert many == single

    def test_the_batch_size_reaches_the_model(self):
        model = StubGliner()
        _detector(model).find_pii_many(["a b", "c d"], batch_size=3)
        assert model.calls[0]["batch_size"] == 3

    @pytest.mark.parametrize("bad", [0, -1, 1.5, True, "16"])
    def test_a_bad_batch_size_is_refused(self, bad):
        with pytest.raises(ValueError):
            _detector().find_pii_many(["x"], batch_size=bad)

    def test_nothing_is_nothing(self):
        model = StubGliner()
        assert _detector(model).find_pii_many([]) == []
        assert model.calls == []

    def test_a_failing_batch_is_retried_one_text_at_a_time(self, caplog):
        """One text that breaks the model must not cost the others GLiNER."""
        model = StubGliner(names=["Maria Lopez"], raises_on="BOOM 22618841")
        with caplog.at_level(logging.ERROR, logger=LOGGER):
            out = _detector(model).find_pii_many(["Maria Lopez", "BOOM 22618841", "Ana"])
        assert out[0].gliner_ran and [s.label for s in out[0].spans] == ["name"]
        assert out[1].gliner_error == "RuntimeError" and not out[1].gliner_ran
        assert [s.label for s in out[1].spans] == ["MRN"]
        assert out[2].gliner_ran and out[2].gliner_error is None
        assert "Maria" not in caplog.text and "BOOM" not in caplog.text

    def test_a_model_that_always_fails(self):
        out = _detector(StubGliner(raises=ValueError("x"))).find_pii_many(["Ana", "MRN 1234567"])
        assert [o.gliner_error for o in out] == ["ValueError", "ValueError"]
        assert [s.label for s in out[1].spans] == ["MRN"]


# ───────────────────────────────────────────────────────── equivalence ──
#: Strings for the GLiNER side of the equivalence: names the stub knows,
#: beside and without pattern matches.
WITH_NAMES = [
    "Maria Lopez", "Patient Maria Lopez MRN 22618841", "MRN 22618841 Maria Lopez",
    "Durham", "Seen in Durham on 04/20/1996", "LVEF 55%", "Adult Echo",
    "Call Ana Wu at 555-123-4567", "ana wu", "", "   ",
] + [s for s, _ in HAND_PICKED]


def _no_zero_length_match(d, text):
    """The equivalence's condition: no pattern's first match is empty."""
    for pattern in d.custom_pii_patterns.values():
        m = re.search(pattern, text, re.I)
        if m is not None and m.end() == m.start():
            return False
    return True


class TestEquivalenceWithDetectPii:
    """For text within 384 words with no zero-length pattern match,
    ``detect_pii(t)`` is the label of the first GLiNER span if any, else of
    the first pattern span."""

    @pytest.mark.parametrize("setup", list(SETUPS))
    def test_gliner_off(self, setup):
        d = PIIDetector(use_gliner=False, **SETUPS[setup])
        checked = [s for s in STRINGS if _no_zero_length_match(d, s)]
        assert len(checked) > 300
        differ = [s for s in checked if d.detect_pii(s) != _first_label(d.find_pii(s))]
        assert not differ, differ[:5]

    @pytest.mark.parametrize("model", [
        StubGliner(names=["Maria Lopez", "Ana Wu", "Durham"]),
        StubGliner(names=["Durham"], label="city"),
        StubGliner(raises=RuntimeError("stub")),
        StubGliner(predictions=[{"text": "x"}]),
        StubGliner(predictions=[]),
    ], ids=["names", "city", "raising", "malformed", "nothing"])
    def test_with_a_model(self, model):
        d = _detector(model)
        assert [d.detect_pii(s) for s in WITH_NAMES] == \
            [_first_label(d.find_pii(s)) for s in WITH_NAMES]

    def test_no_model(self):
        d = _detector()
        d.use_gliner = True
        assert [d.detect_pii(s) for s in WITH_NAMES] == \
            [_first_label(d.find_pii(s)) for s in WITH_NAMES]

    def test_the_equivalence_is_not_all_none(self):
        d = _detector(StubGliner(names=["Maria Lopez"]))
        labels = [_first_label(d.find_pii(s)) for s in WITH_NAMES]
        assert labels.count("name") >= 3 and "MRN" in labels and "PHONE" in labels

    @pytest.mark.parametrize("setup", list(SETUPS))
    def test_match_patterns_is_the_first_pattern_span(self, setup):
        """The second pattern loop is tied to the first, so the two cannot
        drift apart without this failing."""
        d = PIIDetector(use_gliner=False, **SETUPS[setup])
        checked = [s for s in STRINGS if _no_zero_length_match(d, s)]
        differ = [s for s in checked
                  if d.match_patterns(s) != next(
                      (sp.label for sp in d.find_pii(s).spans if sp.source == "pattern"), None)]
        assert not differ, differ[:5]


# ─────────────────────────────────────────────────── the real model ──
@pytest.fixture(scope="module")
def real_detector():
    d = PIIDetector(use_gliner=True)
    if d.model is None:
        pytest.fail("GLiNER did not load")
    return d


@pytest.mark.models
class TestTheRealModel:
    def test_its_limit_and_splitter_are_what_the_chunking_assumes(self, real_detector):
        model = real_detector.model
        assert model.config.max_len == GLINER_MAX_WORDS
        text = "MRN:22618841, Maria-Lopez_x (919) 555-0155; e.g. 04/05/1966."
        theirs = [(s, e) for _t, s, e in model.data_processor.words_splitter(text)]
        assert theirs == [(m.start(), m.end()) for m in WORD.finditer(text)]

    def test_a_name_past_word_384_is_found(self, real_detector):
        text = _text_with(600, {50: "Patient Maria Lopez was seen",
                                383: "Patient Maria Lopez was seen",
                                500: "Patient Maria Lopez was seen"})
        alone = real_detector.model.predict_entities(text, list(GLINER_LABELS), threshold=0.5)
        f = real_detector.find_pii(text)
        # Measured 2026-10-08: "Maria Lopez" twice and "Patient Maria Lopez" once.
        found = sorted(s.start for s in f.spans if "Maria Lopez" in text[s.start:s.end])
        assert len(found) == 3, (found, len(alone))
        assert len([p for p in alone if "Maria" in p["text"]]) < 3      # what chunking adds
        assert f.chunks == 2

    def test_batched_agrees_with_one_at_a_time(self, real_detector):
        texts = ["Patient Name: Maria Gonzalez", "DOB: 04/05/1966", "Call (919) 555-0155",
                 "Seen today; accompanied by Thomas Whitfield", "LVEF 55%", "Durham, NC 27701",
                 "Emergency contact: Linda Okafor", "Adult Echo"]
        many = real_detector.find_pii_many(texts, batch_size=4)
        single = [real_detector.find_pii(t) for t in texts]
        assert [[(s.label, s.start, s.end) for s in f.spans] for f in many] == \
            [[(s.label, s.start, s.end) for s in f.spans] for f in single]
