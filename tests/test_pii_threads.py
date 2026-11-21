"""PDF pipeline 4b-1: torch's thread count before every GLiNER batch, and
which texts GLiNER reads at all.

**Threads.** Building a PaddleOCR engine sets ``OMP_NUM_THREADS=1``, and every
engine build, detection, recognition and full OCR call leaves
``torch.get_num_threads()`` at 1 -- on every call, so setting the count once
per process does not stick. GLiNER one string at a time measured 0.30 s
before PaddleOCR, 1.63 s after it, 0.43 s with 6 threads set again. So a
detector given ``torch_threads`` sets it immediately before **every** GLiNER
batch, the one-at-a-time retry after a failed batch included; the default
(``None``) never touches torch. ``detect_pii`` -- the DICOM pipeline's call --
sets it before every call too (operator, 2026-11-20; it never did before,
by the 2026-10-13 decision that the DICOM thread count was a separate one).

The fake torch here has the property that matters: its fake model leaves the
count at 1 after every inference, as PaddleOCR does to the process, so a
count set once -- or set after the call -- is caught.

**Which texts.** ``find_pii_many(gliner_for=)`` sends a text to GLiNER only
when the predicate accepts it; a rejected text keeps its pattern spans and is
recorded as not read by GLiNER (not as a failure). The predicate is asked
once per distinct text. :func:`needs_gliner` is the PDF image scan's rule:
at least two letters, or at least four digits (``4/5/66``, ``555-O155``),
or a ``/`` between digits (``5/08``, ``4 / 5``; operator, 2026-10-13, made
public with its caller, the image scan, in 4b-3).

No real model loads here except in the ``models`` tests at the end.
"""
from __future__ import annotations

import sys
import types

import numpy as np
import pytest

from deid_lab.redaction import ocr_pii
from deid_lab.redaction.ocr_pii import PIIDetector, PiiFindings, set_torch_threads
from deid_lab.redaction.ocr_pii import needs_gliner
from test_find_pii import StubGliner, _detector


class FakeTorch(types.ModuleType):
    """``torch`` as far as the thread count goes; records every set."""

    def __init__(self, threads: int = 12):
        super().__init__("torch")
        self.threads = threads
        self.set_calls: list = []

    def get_num_threads(self) -> int:
        return self.threads

    def set_num_threads(self, n: int) -> None:
        self.set_calls.append(n)
        self.threads = n


class PaddleLikeGliner(StubGliner):
    """Records torch's count at every inference, then leaves it at 1."""

    def __init__(self, fake_torch: FakeTorch, **kwargs):
        super().__init__(**kwargs)
        self.torch = fake_torch
        self.threads_seen: list = []

    def inference(self, texts, labels, **kwargs):
        self.threads_seen.append(self.torch.get_num_threads())
        try:
            return super().inference(texts, labels, **kwargs)
        finally:
            self.torch.threads = 1


@pytest.fixture
def fake_torch(monkeypatch):
    fake = FakeTorch()
    monkeypatch.setitem(sys.modules, "torch", fake)
    return fake


def _no_setting(monkeypatch):
    """Make any call to set_torch_threads fail the test."""
    calls = []

    def recorder(n):
        calls.append(n)
        raise AssertionError(f"set_torch_threads({n!r}) was called")

    monkeypatch.setattr(ocr_pii, "set_torch_threads", recorder)
    return calls


# ─────────────────────────────────────────────────────── set_torch_threads ──
class TestSetTorchThreads:
    def test_sets_the_count_and_returns_the_previous_one(self, fake_torch):
        assert set_torch_threads(6) == 12
        assert fake_torch.threads == 6 and fake_torch.set_calls == [6]
        assert set_torch_threads(4) == 6

    def test_a_numpy_integer_is_a_whole_number(self, fake_torch):
        assert set_torch_threads(np.int64(3)) == 12
        assert fake_torch.set_calls == [3] and type(fake_torch.set_calls[0]) is int

    def test_none_when_torch_is_not_installed(self, monkeypatch):
        monkeypatch.setitem(sys.modules, "torch", None)      # import torch -> ImportError
        assert set_torch_threads(6) is None

    @pytest.mark.parametrize("bad", [0, -1, 1.5, 6.0, True, False, "6", None])
    def test_a_bad_count_is_refused_before_torch_is_touched(self, bad, fake_torch):
        with pytest.raises(ValueError):
            set_torch_threads(bad)
        assert fake_torch.set_calls == []

    @pytest.mark.parametrize("bad", [0, -2, 2.5, True, "6"])
    def test_the_detector_refuses_a_bad_count_too(self, bad):
        with pytest.raises(ValueError):
            PIIDetector(use_gliner=False, torch_threads=bad)

    def test_the_detector_keeps_the_count(self):
        assert PIIDetector(use_gliner=False, torch_threads=6).torch_threads == 6
        assert PIIDetector(use_gliner=False, torch_threads=np.int32(4)).torch_threads == 4

    def test_the_default_is_none(self):
        assert PIIDetector(use_gliner=False).torch_threads is None


# ────────────────────────────────────────────── the count at every batch ──
class TestThreadsBeforeEveryBatch:
    def test_every_batch_sees_the_count_though_each_one_resets_it(self, fake_torch):
        model = PaddleLikeGliner(fake_torch, names=["Maria Lopez"])
        d = _detector(model, torch_threads=6)
        fake_torch.threads = 1                    # PaddleOCR ran after the detector was built
        d.find_pii_many(["Maria Lopez", "Ana Wu"])
        d.find_pii_many(["MRN 22618841 Maria Lopez"])
        d.find_pii("Seen in Durham")
        assert model.threads_seen == [6, 6, 6]

    def test_the_retry_after_a_failed_batch_sees_it_too(self, fake_torch):
        model = PaddleLikeGliner(fake_torch, names=["Maria Lopez"], raises_on="BOOM 22618841")
        d = _detector(model, torch_threads=6)
        fake_torch.threads = 1
        out = d.find_pii_many(["Maria Lopez", "BOOM 22618841", "Ana Wu"])
        assert len(model.threads_seen) == 4       # the batch, then each text alone
        assert model.threads_seen == [6, 6, 6, 6]
        assert out[0].gliner_ran and out[1].gliner_error == "RuntimeError"

    def test_it_is_set_once_per_batch(self, fake_torch):
        model = PaddleLikeGliner(fake_torch)
        d = _detector(model, torch_threads=6)
        d.find_pii_many(["a b", "c d", "e f"], batch_size=1)
        d.find_pii_many(["g h"])
        assert fake_torch.set_calls == [6, 6]

    def test_the_findings_record_the_count_gliner_read_with(self, fake_torch):
        model = PaddleLikeGliner(fake_torch, names=["Maria Lopez"])
        out = _detector(model, torch_threads=6).find_pii_many(["Maria Lopez", "", "x y"])
        assert [f.torch_threads for f in out] == [6, None, 6]

    def test_a_failed_text_records_no_count(self, fake_torch):
        model = PaddleLikeGliner(fake_torch, raises=RuntimeError("stub"))
        f = _detector(model, torch_threads=6).find_pii("MRN 22618841")
        assert f.gliner_error == "RuntimeError" and f.torch_threads is None

    def test_without_torch_gliner_still_runs_and_no_count_is_recorded(self, monkeypatch):
        monkeypatch.setitem(sys.modules, "torch", None)
        f = _detector(StubGliner(names=["Ana Wu"]), torch_threads=6).find_pii("Ana Wu")
        assert f.gliner_ran and f.torch_threads is None

    def test_no_text_for_gliner_means_no_setting(self, fake_torch):
        model = PaddleLikeGliner(fake_torch)
        d = _detector(model, torch_threads=6)
        d.find_pii_many(["", "  "])
        d.find_pii_many(["12", "3.5"], gliner_for=needs_gliner)
        assert model.calls == [] and fake_torch.set_calls == []


class TestTheDefaultNeverTouchesThreads:
    def test_find_pii_many_and_the_retry(self, fake_torch, monkeypatch):
        calls = _no_setting(monkeypatch)
        model = PaddleLikeGliner(fake_torch, names=["Maria Lopez"], raises_on="BOOM 1234567")
        d = _detector(model)
        d.find_pii_many(["Maria Lopez", "BOOM 1234567"])
        d.find_pii("Ana Wu")
        assert calls == [] and fake_torch.set_calls == []
        assert model.threads_seen == [12, 1, 1, 1]
        assert d.find_pii("Ana Wu").torch_threads is None

    def test_building_a_detector(self, fake_torch, monkeypatch):
        calls = _no_setting(monkeypatch)
        PIIDetector(use_gliner=False)
        assert calls == [] and fake_torch.set_calls == []


class TestDetectPiiSetsThreadsToo:
    """DICOM's call (decided 2026-11-20, replacing 2026-10-13's "never").

    Step 0 measured a full DICOM redact run: GLiNER was 83.5% of it, 1,402
    ``predict_entities`` calls, every one on 1 thread -- the PDF slowdown,
    unfixed. ``detect_pii`` now sets the detector's ``torch_threads`` before
    every call, exactly as the batched path does; ``None`` still never
    touches torch.
    """

    def test_every_call_sees_the_count_though_each_one_resets_it(self, fake_torch):
        model = PaddleLikeGliner(fake_torch, names=["Maria Lopez"])
        d = _detector(model, torch_threads=6)
        fake_torch.threads = 1                    # OCR ran after the detector was built
        assert d.detect_pii("Maria Lopez") == "name"
        assert d.detect_pii("MRN 22618841") == "MRN"
        assert d.detect_pii("Seen in Durham") is None
        assert model.threads_seen == [6, 6, 6]
        assert fake_torch.set_calls == [6, 6, 6]

    def test_the_default_still_never_touches_torch(self, fake_torch, monkeypatch):
        model = PaddleLikeGliner(fake_torch, names=["Maria Lopez"])
        d = _detector(model)
        fake_torch.threads = 1
        calls = _no_setting(monkeypatch)
        assert d.detect_pii("Maria Lopez") == "name"
        assert d.detect_pii("MRN 22618841") == "MRN"
        assert calls == [] and fake_torch.set_calls == []
        assert model.threads_seen == [1, 1]

    def test_no_model_call_means_no_setting(self, fake_torch):
        model = PaddleLikeGliner(fake_torch)
        d = _detector(model, torch_threads=6)
        assert d.detect_pii("") is None and d.detect_pii("   ") is None
        assert fake_torch.set_calls == []
        patterns_only = PIIDetector(use_gliner=False, torch_threads=6)
        assert patterns_only.detect_pii("MRN 22618841") == "MRN"
        assert fake_torch.set_calls == [] and model.calls == []

    def test_a_failing_model_still_falls_back_to_the_patterns(self, fake_torch):
        """#40's rule holds with threads set: the count is set, GLiNER
        raises, the patterns answer."""
        model = PaddleLikeGliner(fake_torch, raises=RuntimeError("stub"))
        d = _detector(model, torch_threads=6)
        assert d.detect_pii("MRN 22618841") == "MRN"
        assert model.threads_seen == [6]

    def test_without_torch_gliner_still_answers(self, monkeypatch):
        monkeypatch.setitem(sys.modules, "torch", None)
        d = _detector(StubGliner(names=["Ana Wu"]), torch_threads=6)
        assert d.detect_pii("Ana Wu") == "name"

    def test_nor_the_constructor(self, fake_torch):
        PIIDetector(use_gliner=False, torch_threads=6)
        assert fake_torch.set_calls == []


# ──────────────────────────────────────────────────────────── gliner_for ──
def _digits_only(text):
    return not text.replace(" ", "").isdigit()


class TestGlinerFor:
    def test_a_rejected_text_never_reaches_the_model(self):
        model = StubGliner(names=["Maria Lopez"])
        _detector(model).find_pii_many(["123456789", "Maria Lopez", "27709"],
                                       gliner_for=_digits_only)
        assert model.texts_seen == ["Maria Lopez"]

    def test_a_rejected_text_keeps_its_pattern_spans_and_is_not_an_error(self):
        model = StubGliner(names=["Maria Lopez"])
        out = _detector(model).find_pii_many(["22618841", "Maria Lopez"],
                                             gliner_for=_digits_only)
        assert out[0] == _detector().find_pii("22618841")           # patterns only
        assert [s.label for s in out[0].spans] == ["MRN"]
        assert (out[0].gliner_ran, out[0].gliner_error, out[0].chunks) == (False, None, 0)
        assert out[0].torch_threads is None
        assert out[1].gliner_ran and [s.label for s in out[1].spans] == ["name"]

    def test_a_rejected_text_is_not_a_failure_when_the_model_fails(self):
        out = _detector(StubGliner(raises=RuntimeError("x"))).find_pii_many(
            ["22618841", "Ana Wu"], gliner_for=_digits_only)
        assert out[0].gliner_error is None and out[1].gliner_error == "RuntimeError"

    def test_everything_rejected_makes_no_model_call(self):
        model = StubGliner()
        out = _detector(model).find_pii_many(["12", "3.5", "12"], gliner_for=needs_gliner)
        assert model.calls == []
        assert [f.chunks for f in out] == [0, 0, 0]

    def test_asked_once_per_distinct_text_and_never_for_blank_text(self):
        asked = []

        def predicate(text):
            asked.append(text)
            return True

        _detector(StubGliner()).find_pii_many(["a b", "a b", "", "c d", "  ", "c d"],
                                              gliner_for=predicate)
        assert asked == ["a b", "c d"]

    def test_a_repeat_cannot_slip_past_it(self):
        model = StubGliner(names=["Maria Lopez"])
        out = _detector(model).find_pii_many(["12", "Maria Lopez", "12", "3.5", "12"],
                                             gliner_for=needs_gliner)
        assert model.texts_seen == ["Maria Lopez"]
        assert out[0] == out[2] == out[4]
        assert not any(f.gliner_ran for f in (out[0], out[2], out[3], out[4]))

    def test_none_is_every_text(self):
        texts = ["Maria Lopez MRN 22618841", "12", "3.5", "", "Ana Wu", "12"]
        names = ["Maria Lopez", "Ana Wu"]
        default = _detector(StubGliner(names=names)).find_pii_many(texts)
        explicit = _detector(StubGliner(names=names)).find_pii_many(texts, gliner_for=None)
        always = _detector(StubGliner(names=names)).find_pii_many(texts,
                                                                 gliner_for=lambda t: True)
        assert default == explicit == always
        assert sum(f.gliner_ran for f in default) == 5       # every non-blank text

    def test_order_is_kept_with_rejections_in_between(self):
        texts = ["Ana Wu", "12", "Maria Lopez", "3.5"]
        out = _detector(StubGliner(names=["Ana Wu", "Maria Lopez"])).find_pii_many(
            texts, gliner_for=needs_gliner)
        assert [f.gliner_ran for f in out] == [True, False, True, False]
        assert [t[s.start:s.end] for t, f in zip(texts, out) for s in f.spans
                if s.source == "gliner"] == ["Ana Wu", "Maria Lopez"]

    @pytest.mark.parametrize("bad", [True, "needs_gliner", 1])
    def test_a_predicate_that_is_not_callable_is_refused(self, bad):
        with pytest.raises(TypeError):
            _detector(StubGliner()).find_pii_many(["Ana Wu"], gliner_for=bad)

    def test_find_pii_is_unchanged(self):
        model = StubGliner()
        f = _detector(model).find_pii("12")
        assert model.texts_seen == ["12"] and f.chunks == 1


# ─────────────────────────────────────────────────────────── needs_gliner ──
class TestNeedsGliner:
    @pytest.mark.parametrize("text", ["ab", "a1b", "AB", "Dr", "José", "李明",
                                      "1234", "4/5/1966", "555-O155", "4/5/66",
                                      "12 34", "123-45-6789", "(919) 555-0155", "LVEF 55%",
                                      "5/08", "4/5", "12/8", "1/2", "4 / 5", "4 /5", "x 3/4"])
    def test_yes(self, text):
        assert needs_gliner(text) is True

    @pytest.mark.parametrize("text", ["", "   ", "a", "1a", "a 1 2", "123", "1.2.3",
                                      "12", "3.5", "x12", "#3", "%%--//", "5.08", "2.13",
                                      "4-5", "5 08", "/5", "4/", "1:2", "4\\5"])
    def test_no(self, text):
        assert needs_gliner(text) is False

    def test_a_slash_between_digits_goes_to_gliner(self):
        """Decision 3 (2026-10-13): GLiNER calls ``5/08`` a date and no
        pattern does, so a short string with a ``/`` between digits -- spaces
        allowed around it -- is read; a plain decimal like ``5.08`` is not."""
        assert (needs_gliner("5/08"), needs_gliner("5.08")) == (True, False)
        assert (needs_gliner("4 / 5"), needs_gliner("4  /  5"), needs_gliner("4/ 5")) == (
            True, True, True)
        assert (needs_gliner("4/x"), needs_gliner("x/5"), needs_gliner("/")) == (
            False, False, False)

    def test_the_boundaries(self):
        assert (needs_gliner("a"), needs_gliner("ab")) == (False, True)
        assert (needs_gliner("123"), needs_gliner("1234")) == (False, True)
        assert (needs_gliner("a123"), needs_gliner("a1234")) == (False, True)

    def test_letters_and_digits_are_counted_apart(self):
        """One letter and three digits is four characters, and still no."""
        assert needs_gliner("a12") is False and needs_gliner("A-12-3") is False


# ───────────────────────────────────────────────────────── the real models ──
#: Numbers as OCR reads them off a page: dates, phones, SSNs, IDs, ZIPs,
#: measurements and OCR letter-for-digit swaps. The lean rule and the
#: every-string rule must flag the same ones, except :data:`LEAN_DIFFERS_ON`.
NUMERIC_TABLE = (
    "4/5/66", "4/5/1966", "04/05/1966", "4-5-66", "1966-04-05", "04/O5/1966",
    "4/5/l966", "05/1966", "1966", "555-O155", "555 123 4567", "(919) 555-0155",
    "919.555.0155", "5551234567", "+1 919 555 0155", "555-0155", "x4567",
    "123 45 6789", "123-45-6789", "l23-45-6789", "123456789", "22618841",
    "MRN22618841", "#22618841", "ID 12345678", "PT001234", "A1234567", "27709",
    "27709-1234", "NC 27701", "12", "3.5", "LVEF 55%", "120/80", "5.08", "2.13",
    "0.75", "98.6 F", "37 C", "1.2 cm", "60 bpm", "BP 120/80", "3 mm", "100%",
    "x2", "1:100", "2.5 mg", "10", "7", "#3", "1/2", "3/4", "No. 5", "2023", "Q4",
    "4B",
)

#: ⚠️ Measured 2026-10-13 (4b-1), contrary to the plan's "0 decisions
#: changed": real GLiNER calls the bare decimals ``5.08`` and ``2.13``
#: "date" (scores 0.51 and 0.57, just over the 0.5 threshold), no pattern
#: matches them, and the lean rule (three digits, no letters) skips them --
#: so with ``gliner_for`` they are not flagged. The planner's table did not
#: hold them. Likely measurements, possibly European dates; whether such
#: shapes should reach GLiNER is the operator's decision. A subset, not an
#: equality: at 0.51 the score can cross the threshold either way.
#: Decided 2026-10-13 (decision 3): accepted for plain decimals; a ``/``
#: between digits goes to GLiNER, so ``5/08`` (also called a date) agrees.
LEAN_DIFFERS_ON = ("5.08", "2.13")
#: Slash shapes outside the 56-string table that must now agree.
SLASH_SHAPES = ("5/08", "4/5", "4 / 5", "12/8")


def test_the_table_has_what_the_plan_names():
    assert len(NUMERIC_TABLE) == 56 == len(set(NUMERIC_TABLE))
    for text in ("4/5/66", "555-O155", "4/5/1966", "555 123 4567", "123 45 6789",
                 "(919) 555-0155", "12", "3.5", "LVEF 55%", "22618841"):
        assert text in NUMERIC_TABLE
    assert 10 <= sum(not needs_gliner(t) for t in NUMERIC_TABLE) < 56


def _ocr_page():
    import cv2

    image = np.full((260, 900, 3), 255, np.uint8)
    for row, line in enumerate(["Patient Maria Lopez", "DOB 04/05/1966",
                                "Call (919) 555-0155", "LVEF 55%"]):
        cv2.putText(image, line, (20, 50 + 60 * row), cv2.FONT_HERSHEY_SIMPLEX, 1.2,
                    (0, 0, 0), 2, cv2.LINE_AA)
    return image


@pytest.fixture(scope="module")
def ocr_then_gliner():
    import importlib.util

    # Not importorskip: importing paddleocr before torch fails on Windows
    # (WinError 127); OCREngine imports them in the right order.
    if importlib.util.find_spec("paddleocr") is None:
        pytest.skip("PaddleOCR is not installed")
    engine = ocr_pii.OCREngine()
    detector = PIIDetector(use_gliner=True, torch_threads=6)
    if detector.model is None:
        pytest.fail("GLiNER did not load")
    return engine, detector


@pytest.mark.models
class TestWithTheRealModels:
    def test_gliner_reads_with_six_threads_after_paddleocr(self, ocr_then_gliner):
        import torch

        engine, detector = ocr_then_gliner
        boxes = engine.extract_text_boxes(_ocr_page())
        assert len(boxes) >= 3
        assert torch.get_num_threads() == 1, "precondition: PaddleOCR leaves torch at 1"

        seen = []
        hooks = [m.register_forward_pre_hook(lambda *_a: seen.append(torch.get_num_threads()))
                 for m in detector.model.modules()]
        try:
            out = detector.find_pii_many([b.text for b in boxes])
        finally:
            for hook in hooks:
                hook.remove()
        assert seen and set(seen) == {6}
        assert all(f.torch_threads == 6 for f in out if f.gliner_ran)
        assert any(f.gliner_ran for f in out)

        engine.extract_text_boxes(_ocr_page())      # OCR again: back to 1 ...
        assert torch.get_num_threads() == 1
        seen.clear()
        hooks = [m.register_forward_pre_hook(lambda *_a: seen.append(torch.get_num_threads()))
                 for m in detector.model.modules()]
        try:
            detector.find_pii("Seen with Thomas Whitfield")
        finally:
            for hook in hooks:
                hook.remove()
        assert seen and set(seen) == {6}              # ... and 6 again for GLiNER

    def test_the_dicom_path_reads_with_six_threads_after_paddleocr(self, ocr_then_gliner):
        """``classify_boxes`` -> ``detect_pii`` -> ``predict_entities``, one
        box at a time, straight after OCR -- the call step 0 found at 1."""
        import torch

        engine, detector = ocr_then_gliner
        boxes = engine.extract_text_boxes(_ocr_page())
        assert len(boxes) >= 3
        assert torch.get_num_threads() == 1, "precondition: PaddleOCR leaves torch at 1"
        seen = []
        hooks = [m.register_forward_pre_hook(lambda *_a: seen.append(torch.get_num_threads()))
                 for m in detector.model.modules()]
        try:
            ocr_pii.PixelRedactor.classify_boxes(boxes, detector)
        finally:
            for hook in hooks:
                hook.remove()
        assert seen and set(seen) == {6}
        assert any(b.pii_type for b in boxes)

    def test_the_lean_rule_changes_no_other_decision_on_the_numeric_table(self, ocr_then_gliner):
        _engine, detector = ocr_then_gliner
        every = detector.find_pii_many(list(NUMERIC_TABLE))
        lean = detector.find_pii_many(list(NUMERIC_TABLE), gliner_for=needs_gliner)
        differ = {t: [s.label for s in a.spans] for t, a, b in zip(NUMERIC_TABLE, every, lean)
                  if bool(a.spans) != bool(b.spans)}
        # Only ever the known ones, and only ever GLiNER's "date" lost.
        assert set(differ) <= set(LEAN_DIFFERS_ON), differ
        assert all(labels == ["date"] for labels in differ.values()), differ
        for text in ("4/5/66", "555-O155", "4/5/1966", "555 123 4567", "123 45 6789",
                     "(919) 555-0155", "12", "3.5", "LVEF 55%", "22618841"):
            assert text not in differ
        skipped = [t for t, f in zip(NUMERIC_TABLE, lean) if f.chunks == 0]
        assert skipped == [t for t in NUMERIC_TABLE if not needs_gliner(t)]
        assert all(f.gliner_ran for f in every)

    def test_a_slash_between_digits_agrees(self, ocr_then_gliner):
        """``5/08`` reaches GLiNER under the lean rule too, so both rules
        decide it the same way, whatever GLiNER decides."""
        _engine, detector = ocr_then_gliner
        every = detector.find_pii_many(list(SLASH_SHAPES))
        lean = detector.find_pii_many(list(SLASH_SHAPES), gliner_for=needs_gliner)
        assert [f.spans for f in lean] == [f.spans for f in every]
        assert all(f.gliner_ran for f in lean)
