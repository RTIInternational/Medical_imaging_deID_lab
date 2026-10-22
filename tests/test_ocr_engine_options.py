"""PDF pipeline, Phase 1a: ``OCREngine`` options, ``TextBox.confidence``, strict.

These are the first tests that build a real :class:`OCREngine`. Every other
test stands in ``conftest.StubOCR`` for the whole class, so nothing checked
what the engine hands PaddleOCR or what it does with PaddleOCR's answer.

The PDF pipeline needs three things DICOM never asked for:

- ``det_limit_side_len`` -- PaddleOCR's default of 960 downscales a 200-DPI
  letter page to ~43% before detection (Phase 0, M1), losing small print.
- ``drop_score`` -- PaddleOCR discards readings below 0.5, which loses faint
  print and handwriting. The PDF pipeline passes 0 and records confidence
  itself, which is what ``TextBox.confidence`` is for.
- ``strict`` -- defect #38: an OCR crash returns ``[]``, which reads as "no
  text on this page". A review pipeline must be able to tell the two apart.

Every option defaults to today's behaviour, because ``DICOMProcessor`` builds
this class and its output must not move.

⚠️ PaddleOCR 2.10 accepts **any** keyword: unknown ones go through
``params.__dict__.update`` and are silently ignored. A misspelt
``det_limit_side_len`` would build an engine that just runs at 960. So the
fake below records every constructor's keywords and the tests compare
**exact** dicts -- ``in`` or ``>=`` would let a typo through. The fake also
refuses unknown keys outright, which the real library does not.
"""
from __future__ import annotations

import itertools
import logging
import sys
import types
import warnings
from types import SimpleNamespace

import numpy as np
import pytest

from deid_lab.redaction import ocr_pii
from deid_lab.redaction.ocr_pii import OCREngine, TextBox

#: What ``OCREngine()`` passes PaddleOCR, byte for byte.
#:
#: ⚠️ ``show_log`` joined in PDF pipeline 4b-S, **on purpose**, so DICOM's
#: engine is no longer built exactly as in Phase 1a: PaddleOCR's default logs
#: every setting at each build -- model folders under the user's home folder
#: among them, i.e. the Windows user name -- and a line per OCR call. The
#: DICOM corpus check in the 4b-S commit shows the OCR results did not move.
DEFAULT_KWARGS = {"use_angle_cls": True, "lang": "en", "use_gpu": False,
                  "show_log": False}

#: The CPU-only retry: the same, without ``use_gpu``.
NO_GPU_KWARGS = {"use_angle_cls": True, "lang": "en", "show_log": False}

#: The keys this package may legitimately pass. Anything else is a typo.
KNOWN_KEYS = {"use_angle_cls", "lang", "use_gpu", "det_limit_side_len",
              "drop_score", "show_log"}

PTS = [[10.0, 20.0], [60.0, 20.0], [60.0, 40.0], [10.0, 40.0]]
PTS2 = [[10.0, 50.0], [50.0, 50.0], [50.0, 62.0], [10.0, 62.0]]

#: Small enough for the enhanced path's crops, big enough to hold PTS / 2.
IMAGE = np.zeros((100, 200), dtype=np.uint8)

#: Enhanced config for these tests. 2x upscale of a 100x200 image is 200x400,
#: so the detection engine's computed limit is 400 + 32.
ENHANCED = {"det_upscale": 2.0}
COMPUTED_SIDE_LEN = 432


class FakePaddle:
    """A ``paddleocr`` module whose ``PaddleOCR`` records how it was built.

    ``instances`` holds every engine that was successfully constructed, in
    order, each with its ``kwargs``. Behaviour switches:

    - ``reject_use_gpu`` -- raise ``ValueError`` mentioning ``use_gpu`` when
      that key is passed, as newer PaddleOCR releases do. Exercises both
      fallback branches (``__init__`` and ``_build``).
    - ``results`` -- override the standard-mode result.
    - ``raises`` -- exception every ``.ocr()`` call raises.
    - ``cls_type_error`` -- ``.ocr(img, cls=True)`` raises ``TypeError``, so
      ``_extract_standard`` takes its retry path.
    - ``det_results`` -- override the detection-only result.
    - ``batch_results`` / ``read`` -- override a batch's whole answer, or how
      each crop of a batch is read.

    Every ``.ocr()`` call is recorded on its engine: the keywords in
    ``calls`` (so ``det`` / ``rec`` / ``cls`` are checked exactly) and the
    image -- or list of images -- in ``images``.
    """

    def __init__(self):
        self.instances: list = []
        self.reject_use_gpu = False
        self.results = None
        self.raises = None
        self.cls_type_error = False
        self.det_results = None
        self.batch_results = None
        #: How the fake reads one crop of a batch: its width as the text.
        self.read = lambda crop: (f"W{crop.shape[1]}", np.float32(0.75))
        fake = self

        class PaddleOCR:
            def __init__(self, **kwargs):
                unknown = set(kwargs) - KNOWN_KEYS
                if unknown:
                    raise TypeError(f"fake PaddleOCR: unknown key(s) {unknown}")
                if fake.reject_use_gpu and "use_gpu" in kwargs:
                    raise ValueError("Unknown argument: use_gpu")
                self.kwargs = dict(kwargs)
                self.calls: list = []
                self.images: list = []
                fake.instances.append(self)

            def ocr(self, img, **kw):
                self.calls.append(kw)
                self.images.append(img)
                if fake.raises is not None:
                    raise fake.raises
                if isinstance(img, list):
                    # A batch: recognition only, as PaddleOCR 2.10 requires.
                    assert kw.get("det") is False, "a list needs det=False"
                    if fake.batch_results is not None:
                        return fake.batch_results
                    return [[fake.read(crop) for crop in img]]
                if kw.get("det") is True and kw.get("rec") is False:
                    if fake.det_results is not None:
                        return fake.det_results
                    return [[PTS]]
                if kw.get("det") is False:
                    return [[("05NOV03", 0.42)]]
                if fake.cls_type_error and "cls" in kw:
                    raise TypeError("ocr() got an unexpected keyword 'cls'")
                if fake.results is not None:
                    return fake.results
                return [[(PTS, ("JOHN", np.float32(0.987))),
                         (PTS2, ("HR 72", 0.5))]]

        self.PaddleOCR = PaddleOCR

    @property
    def kwargs(self) -> list:
        return [inst.kwargs for inst in self.instances]


@pytest.fixture
def paddle(monkeypatch):
    fake = FakePaddle()
    monkeypatch.setitem(sys.modules, "paddleocr",
                        SimpleNamespace(PaddleOCR=fake.PaddleOCR))
    # OCREngine.__init__ imports torch first, inside try/except, for its DLL
    # paths on Windows. A blank module keeps the real one from loading.
    monkeypatch.setitem(sys.modules, "torch", types.ModuleType("torch"))
    return fake


# ───────────────────────────────────────────────────────────────────────────
class TestDefaultsAreToday:
    """``None`` passes nothing: DICOM's engine must be built exactly as before."""

    def test_default_passes_nothing(self, paddle):
        engine = OCREngine()
        assert paddle.kwargs == [DEFAULT_KWARGS]
        assert engine._paddle_extra == {}
        assert engine.strict is False

    def test_explicit_none_passes_nothing(self, paddle):
        OCREngine(det_limit_side_len=None, drop_score=None)
        assert paddle.kwargs == [DEFAULT_KWARGS]

    def test_none_leaves_enhanced_engines_as_today(self, paddle):
        engine = OCREngine(enhanced_small_text=True, enhanced_config=ENHANCED)
        engine.extract_text_boxes(IMAGE)
        assert paddle.kwargs == [
            DEFAULT_KWARGS,
            {**DEFAULT_KWARGS, "det_limit_side_len": COMPUTED_SIDE_LEN},
            {**DEFAULT_KWARGS, "drop_score": 0.0},
        ]

    def test_the_new_arguments_are_keyword_only(self, paddle):
        with pytest.raises(TypeError):
            OCREngine(False, False, None, 2000)


class TestMainEngineGetsTheExtras:
    def test_main_engine_gets_the_limit(self, paddle):
        OCREngine(det_limit_side_len=2200)
        assert paddle.kwargs == [{**DEFAULT_KWARGS, "det_limit_side_len": 2200}]

    def test_main_engine_gets_drop_score(self, paddle):
        OCREngine(drop_score=0.0)
        assert paddle.kwargs == [{**DEFAULT_KWARGS, "drop_score": 0.0}]

    def test_both(self, paddle):
        engine = OCREngine(det_limit_side_len=2200, drop_score=0.25)
        assert paddle.kwargs == [
            {**DEFAULT_KWARGS, "det_limit_side_len": 2200, "drop_score": 0.25}
        ]
        assert engine._paddle_extra == {"det_limit_side_len": 2200,
                                        "drop_score": 0.25}

    def test_extras_survive_the_use_gpu_fallback(self, paddle):
        """The fallback is a second constructor call -- easy to forget."""
        paddle.reject_use_gpu = True
        OCREngine(det_limit_side_len=2200, drop_score=0.0)
        assert paddle.kwargs == [
            {**NO_GPU_KWARGS, "det_limit_side_len": 2200, "drop_score": 0.0}
        ]

    def test_default_fallback_is_unchanged(self, paddle):
        paddle.reject_use_gpu = True
        OCREngine()
        assert paddle.kwargs == [NO_GPU_KWARGS]


class TestEnhancedEnginesGetTheExtras:
    """``_build`` serves ``_det_engine`` and ``_recognizer``.

    The enhanced path's own settings win over the extras: the computed
    ``det_limit_side_len`` because it is what stops PaddleOCR shrinking the
    upscaled image straight back, and the recogniser's ``drop_score=0.0``
    because it exists to keep every reading for the PII detector.
    """

    def test_extras_reach_both_engines_but_the_path_wins(self, paddle):
        engine = OCREngine(enhanced_small_text=True, enhanced_config=ENHANCED,
                           det_limit_side_len=4000, drop_score=0.3)
        engine.extract_text_boxes(IMAGE)
        main, det, rec = paddle.kwargs
        assert main == {**DEFAULT_KWARGS, "det_limit_side_len": 4000,
                        "drop_score": 0.3}
        assert det == {**DEFAULT_KWARGS,
                       "det_limit_side_len": COMPUTED_SIDE_LEN,
                       "drop_score": 0.3}
        assert rec == {**DEFAULT_KWARGS, "det_limit_side_len": 4000,
                       "drop_score": 0.0}

    def test_det_drop_score_wins_over_the_extra(self, paddle):
        engine = OCREngine(
            enhanced_small_text=True,
            enhanced_config={**ENHANCED, "det_drop_score": 0.1},
            drop_score=0.3,
        )
        engine.extract_text_boxes(IMAGE)
        assert paddle.kwargs[1] == {**DEFAULT_KWARGS,
                                    "det_limit_side_len": COMPUTED_SIDE_LEN,
                                    "drop_score": 0.1}

    def test_extras_survive_the_fallback_in_build(self, paddle):
        paddle.reject_use_gpu = True
        engine = OCREngine(enhanced_small_text=True, enhanced_config=ENHANCED,
                           det_limit_side_len=4000, drop_score=0.3)
        engine.extract_text_boxes(IMAGE)
        no_gpu = NO_GPU_KWARGS
        assert paddle.kwargs == [
            {**no_gpu, "det_limit_side_len": 4000, "drop_score": 0.3},
            {**no_gpu, "det_limit_side_len": COMPUTED_SIDE_LEN,
             "drop_score": 0.3},
            {**no_gpu, "det_limit_side_len": 4000, "drop_score": 0.0},
        ]


class TestValidation:
    """Rejected before PaddleOCR is touched -- a bad value builds nothing."""

    @pytest.mark.parametrize("bad", [0, -1, True, False, 1.5, "960", 960.0])
    def test_rejects_a_bad_limit(self, paddle, bad):
        with pytest.raises(ValueError, match="det_limit_side_len"):
            OCREngine(det_limit_side_len=bad)
        assert paddle.instances == []

    @pytest.mark.parametrize("bad", [-0.01, 1.01, True, False, "0.5",
                                     float("nan")])
    def test_rejects_a_bad_drop_score(self, paddle, bad):
        with pytest.raises(ValueError, match="drop_score"):
            OCREngine(drop_score=bad)
        assert paddle.instances == []

    @pytest.mark.parametrize("ok", [0, 1, 0.0, 1.0, 0.5])
    def test_accepts_the_drop_score_bounds(self, paddle, ok):
        engine = OCREngine(drop_score=ok)
        assert engine._paddle_extra == {"drop_score": float(ok)}
        assert type(engine._paddle_extra["drop_score"]) is float

    def test_accepts_a_numpy_int_limit_as_a_python_int(self, paddle):
        engine = OCREngine(det_limit_side_len=np.int64(1700))
        assert type(paddle.kwargs[0]["det_limit_side_len"]) is int
        assert engine._paddle_extra == {"det_limit_side_len": 1700}


# ───────────────────────────────────────────────────────────────────────────
class TestConfidence:
    def test_textbox_confidence_is_the_last_field_and_defaults_to_none(self):
        import dataclasses

        names = [f.name for f in dataclasses.fields(TextBox)]
        assert names[-1] == "confidence"
        # Positional construction of the older fields still lines up.
        box = TextBox(1, 2, 3, 4, "t", "PII", ["t"])
        assert box.candidates == ["t"] and box.confidence is None

    def test_confidence_is_copied_as_a_python_float(self, paddle):
        boxes = OCREngine().extract_text_boxes(IMAGE)
        assert [b.text for b in boxes] == ["JOHN", "HR 72"]
        assert type(boxes[0].confidence) is float      # not np.float32
        assert boxes[0].confidence == pytest.approx(0.987, abs=1e-6)
        assert boxes[1].confidence == 0.5

    def test_confidence_on_the_type_error_retry_path(self, paddle):
        paddle.cls_type_error = True
        engine = OCREngine()
        boxes = engine.extract_text_boxes(IMAGE)
        assert engine.ocr.calls == [{"cls": True}, {}]
        assert [type(b.confidence) for b in boxes] == [float, float]
        assert boxes[0].confidence == pytest.approx(0.987, abs=1e-6)

    @pytest.mark.parametrize("score", ["n/a", None, object(), [0.5]])
    def test_an_unparseable_confidence_keeps_the_box(self, paddle, score):
        """One bad score must not empty the page."""
        paddle.results = [[(PTS, ("JOHN", score)), (PTS2, ("HR 72", 0.5))]]
        boxes = OCREngine().extract_text_boxes(IMAGE)
        assert [b.text for b in boxes] == ["JOHN", "HR 72"]
        assert boxes[0].confidence is None
        assert boxes[1].confidence == 0.5

    def test_the_helper(self):
        assert ocr_pii._as_confidence(np.float32(0.25)) == 0.25
        assert type(ocr_pii._as_confidence(np.float32(0.25))) is float
        assert ocr_pii._as_confidence("x") is None
        assert ocr_pii._as_confidence(None) is None

    def test_enhanced_leaves_confidence_none(self, paddle):
        engine = OCREngine(enhanced_small_text=True, enhanced_config=ENHANCED)
        boxes = engine.extract_text_boxes(IMAGE)
        assert [b.text for b in boxes] == ["05NOV03"]
        assert boxes[0].confidence is None

    def test_box_geometry_is_unchanged(self, paddle):
        box = OCREngine().extract_text_boxes(IMAGE)[0]
        assert (box.x, box.y, box.width, box.height) == (10, 20, 50, 20)
        assert box.candidates == ["JOHN"] and box.pii_type is None


# ───────────────────────────────────────────────────────────────────────────
class TestStrict:
    """``strict=True`` turns all three ``[]``-on-failure exits into a raise."""

    def test_ocr_failed_is_a_runtime_error(self):
        assert issubclass(ocr_pii.OCRFailed, RuntimeError)

    def test_not_exported_from_redaction(self):
        import deid_lab.redaction as redaction

        assert not hasattr(redaction, "OCRFailed")

    def test_strict_raises_when_the_engine_is_missing(self, paddle):
        engine = OCREngine(strict=True)
        engine.ocr = None
        with pytest.raises(ocr_pii.OCRFailed, match="not available"):
            engine.extract_text_boxes(IMAGE)

    def test_strict_raises_on_a_standard_crash(self, paddle, caplog):
        boom = RuntimeError("boom")
        paddle.raises = boom
        engine = OCREngine(strict=True)
        with caplog.at_level(logging.ERROR, logger=ocr_pii.__name__):
            with pytest.raises(ocr_pii.OCRFailed) as info:
                engine.extract_text_boxes(IMAGE)
        assert info.value.__cause__ is boom
        assert any("Error during OCR" in r.getMessage() for r in caplog.records)

    def test_strict_raises_on_an_enhanced_crash(self, paddle, caplog):
        boom = RuntimeError("boom")
        paddle.raises = boom
        engine = OCREngine(enhanced_small_text=True, enhanced_config=ENHANCED,
                           strict=True)
        with caplog.at_level(logging.ERROR, logger=ocr_pii.__name__):
            with pytest.raises(ocr_pii.OCRFailed) as info:
                engine.extract_text_boxes(IMAGE)
        assert info.value.__cause__ is boom
        assert any("Error during enhanced OCR" in r.getMessage()
                   for r in caplog.records)

    def test_strict_blank_page_is_not_a_failure(self, paddle):
        paddle.results = [None]
        assert OCREngine(strict=True).extract_text_boxes(IMAGE) == []

    def test_strict_blank_page_enhanced_is_not_a_failure(self, paddle):
        paddle.det_results = [None]
        engine = OCREngine(enhanced_small_text=True, enhanced_config=ENHANCED,
                           strict=True)
        assert engine.extract_text_boxes(IMAGE) == []

    def test_strict_with_text_returns_it(self, paddle):
        boxes = OCREngine(strict=True).extract_text_boxes(IMAGE)
        assert [b.text for b in boxes] == ["JOHN", "HR 72"]

    def test_strict_is_stored_as_a_bool(self, paddle):
        assert OCREngine(strict=1).strict is True


class TestDefect38IsPinned:
    """Defect #38, deliberately NOT fixed: an OCR crash still returns ``[]``.

    A frame whose OCR crashed keeps its burned-in text, and the file reports
    success; only an ERROR log line says otherwise. The operator decided on
    2026-10-02 to log #38 and fix it later, separately from the PDF work, so
    the non-strict default keeps it exactly.

    ⚠️ This test pins the defect on purpose. **Fixing #38 will make it fail**
    -- that is the signal to update it alongside the fix, not to revert one.
    """

    def test_standard_crash_returns_empty_and_logs(self, paddle, caplog):
        paddle.raises = RuntimeError("boom")
        with caplog.at_level(logging.ERROR, logger=ocr_pii.__name__):
            assert OCREngine().extract_text_boxes(IMAGE) == []
        assert any("Error during OCR" in r.getMessage() for r in caplog.records)

    def test_enhanced_crash_returns_empty_and_logs(self, paddle, caplog):
        paddle.raises = RuntimeError("boom")
        engine = OCREngine(enhanced_small_text=True, enhanced_config=ENHANCED)
        with caplog.at_level(logging.ERROR, logger=ocr_pii.__name__):
            assert engine.extract_text_boxes(IMAGE) == []
        assert any("Error during enhanced OCR" in r.getMessage()
                   for r in caplog.records)

    def test_missing_engine_returns_empty(self, paddle):
        engine = OCREngine()
        engine.ocr = None
        assert engine.extract_text_boxes(IMAGE) == []


# ───────────────────────────────────────────────────────────────────────────
class TestDicomBuildsTheDefaultEngine:
    """``DICOMProcessor`` is the existing caller; its engine must not move."""

    def test_dicom_processor_passes_exactly_the_defaults(self, paddle,
                                                         monkeypatch):
        import deid_lab.processors.dicom as dicom_mod
        from deid_lab.types import Recipe

        class StubDetector:
            def __init__(self, **kwargs):
                self.use_gliner = False
                self.use_builtin_patterns = True
                self.custom_pii_patterns = {}

        monkeypatch.setattr(dicom_mod, "PIIDetector", StubDetector)

        processor = dicom_mod.DICOMProcessor(Recipe(), enable_ocr=True)

        assert isinstance(processor.ocr_engine, OCREngine)
        # Exactly the defaults -- which include show_log=False since 4b-S.
        assert paddle.kwargs == [DEFAULT_KWARGS]
        assert processor.ocr_engine.strict is False
        assert processor.ocr_engine._paddle_extra == {}


# ───────────────────────────────────────────────────────────────────────────
#: paddle's import-time warning, verbatim (paddle/utils/cpp_extension/
#: extension_utils.py). Python prints it with its source file's path -- the
#: venv's, under the user's home folder.
CCACHE_MESSAGE = (
    "No ccache found. Please be aware that recompiling all source files may be "
    "required. You can download and install ccache from: "
    "https://github.com/ccache/ccache/blob/master/doc/INSTALL.md"
)
CCACHE_MODULE = "paddle.utils.cpp_extension.extension_utils"


def _warn_as_paddle(message, category=UserWarning, module=CCACHE_MODULE):
    warnings.warn_explicit(message, category, "extension_utils.py", 715,
                           module=module)


class TestShowLog:
    """PDF pipeline 4b-S: no PaddleOCR this class builds logs its settings.

    PaddleOCR's default ``show_log=True`` prints every setting at each build
    -- four lines of them carry model folders under the user's home folder,
    so the Windows user name -- and a line per OCR call. ``show_log`` is a
    real PaddleOCR 2.10 setting (see ``TestRealPaddle``); a misspelling is
    silently accepted and changes nothing, which is why the expected dicts
    here are exact and the fake refuses unknown keys.
    """

    def test_the_main_engine_is_quiet(self, paddle):
        OCREngine(det_limit_side_len=2200, drop_score=0.0, strict=True)
        assert paddle.kwargs[0]["show_log"] is False

    def test_the_cpu_only_retry_is_quiet(self, paddle):
        paddle.reject_use_gpu = True
        OCREngine(det_limit_side_len=2200)
        assert paddle.kwargs == [{**NO_GPU_KWARGS, "det_limit_side_len": 2200}]

    @pytest.mark.parametrize("reject_use_gpu", [False, True])
    def test_every_enhanced_engine_is_quiet(self, paddle, reject_use_gpu):
        paddle.reject_use_gpu = reject_use_gpu
        engine = OCREngine(enhanced_small_text=True, enhanced_config=ENHANCED,
                           det_limit_side_len=4000, drop_score=0.3)
        engine.extract_text_boxes(IMAGE)
        assert len(paddle.kwargs) == 3
        assert [kw["show_log"] for kw in paddle.kwargs] == [False] * 3

    def test_a_caller_cannot_turn_it_back_on(self, paddle):
        engine = OCREngine()
        engine._build(show_log=True, drop_score=0.0)
        assert paddle.kwargs[-1] == {**DEFAULT_KWARGS, "drop_score": 0.0}

    def test_the_key_is_spelt_as_paddleocr_spells_it(self, monkeypatch):
        """The real library takes any key, so a typo would build -- and
        print everything. A permissive stand-in: the keys are asserted."""
        built = []

        class Permissive:
            def __init__(self, **kwargs):
                built.append(kwargs)

        monkeypatch.setitem(sys.modules, "paddleocr",
                            SimpleNamespace(PaddleOCR=Permissive))
        monkeypatch.setitem(sys.modules, "torch", types.ModuleType("torch"))
        OCREngine()
        assert set(built[0]) <= KNOWN_KEYS
        assert built[0]["show_log"] is False

    def test_it_is_not_an_extra(self, paddle):
        """It is not one of the caller's options: ``_paddle_extra`` stays
        exactly what was asked for."""
        assert OCREngine()._paddle_extra == {}


class TestTheCcacheWarning:
    """Importing paddle warns "No ccache found", and Python prints a warning
    with its source file's path: the venv's, under the user's home folder.
    ``OCREngine`` filters that one message before it imports PaddleOCR."""

    @pytest.fixture
    def importing_warns(self, paddle, monkeypatch):
        """``from paddleocr import PaddleOCR`` warns as paddle's import does."""
        class Module(types.ModuleType):
            def __getattr__(self, name):
                if name != "PaddleOCR":
                    raise AttributeError(name)
                _warn_as_paddle(CCACHE_MESSAGE)
                return paddle.PaddleOCR

        monkeypatch.setitem(sys.modules, "paddleocr", Module("paddleocr"))
        return paddle

    def test_it_is_filtered_before_paddle_is_imported(self, importing_warns):
        with warnings.catch_warnings(record=True) as seen:
            OCREngine()
            _warn_as_paddle("something else paddle says")
        assert [str(w.message) for w in seen] == ["something else paddle says"]
        assert len(importing_warns.instances) == 1

    def test_it_is_that_message_only(self, paddle):
        with warnings.catch_warnings(record=True) as seen:
            OCREngine()
            _warn_as_paddle(CCACHE_MESSAGE)                       # filtered
            _warn_as_paddle("No GPU found.")                      # not ours
            _warn_as_paddle(CCACHE_MESSAGE, category=RuntimeWarning)
            _warn_as_paddle(CCACHE_MESSAGE, module="deid_lab.somewhere")
        assert [(str(w.message), w.category) for w in seen] == [
            ("No GPU found.", UserWarning),
            (CCACHE_MESSAGE, RuntimeWarning),
            (CCACHE_MESSAGE, UserWarning),
        ]

    def test_it_is_installed_once(self, paddle):
        with warnings.catch_warnings():
            before = len(warnings.filters)
            OCREngine()
            OCREngine()
            assert len(warnings.filters) == before + 1


# ───────────────────────────────────────────────────────────────────────────
@pytest.mark.models
class TestRealPaddle:
    """4b-S against the real PaddleOCR 2.10 (``DEID_MODEL_TESTS=1``)."""

    def test_show_log_is_one_of_paddleocrs_own_settings(self):
        """A misspelt setting is accepted silently, so check the name exists."""
        import importlib.util

        if importlib.util.find_spec("paddleocr") is None:
            pytest.skip("PaddleOCR is not installed")
        try:
            import torch  # noqa: F401 -- before paddleocr, on Windows
        except Exception:
            pass
        ocr_pii._quiet_paddle_import()
        from paddleocr.paddleocr import parse_args

        settings = vars(parse_args(mMain=False))
        assert "show_log" in settings
        assert settings["show_log"] is True          # the default 4b-S overrides

    def test_an_engine_prints_nothing_identifying(self, tmp_path):
        """Build, detect, recognise, OCR -- in a fresh process, so paddle's
        import warning is part of what is checked."""
        import importlib.util
        import os
        import pathlib
        import subprocess

        if importlib.util.find_spec("paddleocr") is None:
            pytest.skip("PaddleOCR is not installed")
        script = tmp_path / "quiet.py"
        script.write_text(
            "import cv2, numpy as np\n"
            "from deid_lab.redaction.ocr_pii import OCREngine\n"
            "img = np.full((120, 480, 3), 255, np.uint8)\n"
            "cv2.putText(img, 'QUIET 2026', (10, 80), cv2.FONT_HERSHEY_SIMPLEX, 2, (0, 0, 0), 4)\n"
            "e = OCREngine(det_limit_side_len=512, drop_score=0.0, strict=True)\n"
            "regions = e.detect_text_regions(img)\n"
            "read = e.recognize_crops([img[10:110, 0:470]])\n"
            "boxes = e.extract_text_boxes(img)\n"
            "print('SENTINEL', len(regions), len(read), len(boxes))\n",
            encoding="utf-8")
        package = pathlib.Path(__file__).resolve().parents[1]
        env = {**os.environ, "PYTHONPATH": str(package),
               "PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK": "True"}
        done = subprocess.run([sys.executable, str(script)], capture_output=True,
                              text=True, encoding="utf-8", errors="replace",
                              cwd=str(tmp_path), env=env, timeout=600)
        output = done.stdout + done.stderr
        assert done.returncode == 0, output[-2000:]
        [counts] = [line.split()[1:] for line in done.stdout.splitlines()
                    if line.startswith("SENTINEL")]
        regions, read, boxes = map(int, counts)
        assert regions >= 1 and read == 1 and boxes >= 1      # it did run OCR
        lines = output.splitlines()
        assert [line for line in lines if "ppocr" in line] == []
        home = str(pathlib.Path.home())
        for spelling in {home, home.replace("\\", "/")}:
            assert spelling.lower() not in output.lower()


# ───────────────────────────────────────────────────────────────────────────
#: A tilted quad, as PaddleOCR returns for slightly skewed text: no single
#: corner is both the leftmost and the topmost, so a box from one corner, or
#: with min and max mixed up, comes out wrong.
TILTED = [[12.0, 20.0], [60.0, 24.0], [58.0, 40.0], [10.0, 36.0]]


class TestDetectTextRegions:
    """PDF pipeline 3-1: detection only, for page orientation.

    Orientation needs to know *where* text is before it knows which way up
    the page is, so it detects once and reads only a few boxes. Recognising
    here would cost the time the step exists to save, and the angle
    classifier would turn upside-down crops the right way up -- hiding the
    very thing being measured.
    """

    def test_detection_only_on_the_main_engine(self, paddle):
        engine = OCREngine(det_limit_side_len=1056, drop_score=0.0, strict=True)
        engine.detect_text_regions(IMAGE)
        assert len(paddle.instances) == 1               # nothing new was built
        assert engine.ocr.calls == [{"det": True, "rec": False, "cls": False}]

    def test_a_box_is_the_quad_extremes(self, paddle):
        paddle.det_results = [[TILTED, PTS2]]
        regions = OCREngine().detect_text_regions(IMAGE)
        assert regions == [(10.0, 20.0, 60.0, 40.0), (10.0, 50.0, 50.0, 62.0)]
        assert all(type(v) is float for box in regions for v in box)

    def test_no_text_is_an_empty_list(self, paddle):
        """PaddleOCR says "no boxes" as ``[None]``, not ``[[]]``."""
        paddle.det_results = [None]
        assert OCREngine(strict=True).detect_text_regions(IMAGE) == []
        paddle.det_results = []
        assert OCREngine(strict=True).detect_text_regions(IMAGE) == []

    def test_a_none_answer_is_no_text(self, paddle):
        engine = OCREngine(strict=True)
        engine.ocr.ocr = lambda img, **kw: None
        assert engine.detect_text_regions(IMAGE) == []

    def test_greyscale_is_handed_over_as_three_channels(self, paddle):
        engine = OCREngine()
        engine.detect_text_regions(IMAGE)
        [seen] = engine.ocr.images
        assert seen.shape == IMAGE.shape + (3,)

    def test_colour_is_handed_over_untouched(self, paddle):
        colour = np.zeros((40, 30, 3), dtype=np.uint8)
        engine = OCREngine()
        engine.detect_text_regions(colour)
        assert engine.ocr.images[0] is colour

    def test_strict_raises_with_the_cause(self, paddle, caplog):
        boom = RuntimeError("boom")
        paddle.raises = boom
        with caplog.at_level(logging.ERROR, logger=ocr_pii.__name__):
            with pytest.raises(ocr_pii.OCRFailed) as info:
                OCREngine(strict=True).detect_text_regions(IMAGE)
        assert info.value.__cause__ is boom
        assert any("text detection" in r.getMessage() for r in caplog.records)

    def test_strict_raises_on_a_malformed_answer(self, paddle):
        paddle.det_results = [[[[1.0, 2.0], "nonsense"]]]
        with pytest.raises(ocr_pii.OCRFailed):
            OCREngine(strict=True).detect_text_regions(IMAGE)

    def test_not_strict_returns_empty_and_logs(self, paddle, caplog):
        paddle.raises = RuntimeError("boom")
        with caplog.at_level(logging.ERROR, logger=ocr_pii.__name__):
            assert OCREngine().detect_text_regions(IMAGE) == []
        assert [r.levelno for r in caplog.records
                if "text detection" in r.getMessage()] == [logging.ERROR]

    def test_a_missing_engine(self, paddle):
        engine = OCREngine(strict=True)
        engine.ocr = None
        with pytest.raises(ocr_pii.OCRFailed, match="not available"):
            engine.detect_text_regions(IMAGE)
        engine.strict = False
        assert engine.detect_text_regions(IMAGE) == []

    def test_extract_text_boxes_is_unchanged(self, paddle):
        """The DICOM path still runs detection *and* recognition."""
        engine = OCREngine()
        engine.extract_text_boxes(IMAGE)
        assert engine.ocr.calls == [{"cls": True}]


class TestDetectTextQuads:
    """PDF pipeline 4b-2b: detection with the quadrilaterals kept, so the
    image scan can cut a slanted line out along its slant."""

    def test_detection_only_on_the_main_engine(self, paddle):
        engine = OCREngine(det_limit_side_len=4128, drop_score=0.0, strict=True)
        engine.detect_text_quads(IMAGE)
        assert len(paddle.instances) == 1
        assert engine.ocr.calls == [{"det": True, "rec": False, "cls": False}]

    def test_the_corners_as_paddle_gave_them(self, paddle):
        paddle.det_results = [[TILTED, PTS2]]
        quads = OCREngine().detect_text_quads(IMAGE)
        assert quads == [tuple(map(tuple, TILTED)), tuple(map(tuple, PTS2))]
        assert all(type(v) is float for quad in quads for corner in quad for v in corner)

    def test_its_extremes_are_detect_text_regions(self, paddle):
        paddle.det_results = [[TILTED, PTS2]]
        engine = OCREngine()
        boxes = [(min(x for x, _y in q), min(y for _x, y in q),
                  max(x for x, _y in q), max(y for _x, y in q))
                 for q in engine.detect_text_quads(IMAGE)]
        assert boxes == engine.detect_text_regions(IMAGE)

    def test_no_text_is_an_empty_list(self, paddle):
        paddle.det_results = [None]
        assert OCREngine(strict=True).detect_text_quads(IMAGE) == []

    def test_strict_raises_with_the_cause(self, paddle):
        boom = RuntimeError("boom")
        paddle.raises = boom
        with pytest.raises(ocr_pii.OCRFailed) as info:
            OCREngine(strict=True).detect_text_quads(IMAGE)
        assert info.value.__cause__ is boom

    def test_a_region_without_four_corners_is_a_failure(self, paddle):
        paddle.det_results = [[[[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]]]]
        with pytest.raises(ocr_pii.OCRFailed):
            OCREngine(strict=True).detect_text_quads(IMAGE)
        assert OCREngine().detect_text_quads(IMAGE) == []

    def test_a_missing_engine(self, paddle):
        engine = OCREngine(strict=True)
        engine.ocr = None
        with pytest.raises(ocr_pii.OCRFailed, match="not available"):
            engine.detect_text_quads(IMAGE)


def _crop(h, w, channels=3, value=200):
    shape = (h, w, channels) if channels else (h, w)
    return np.full(shape, value, dtype=np.uint8)


class TestRecognizeCrops:
    """PDF pipeline 3-2: read given crops as they are, in one batch.

    ⚠️ PaddleOCR's full path turns any crop at least 1.5 times taller than
    wide by 90 degrees before reading it. For orientation that is fatal: a
    sideways page's lines become tall crops, get turned upright, and score
    like an upright page (found in Phase 0). Recognition-only on a list does
    not turn -- and must stay that way.
    """

    def test_one_batched_recognition_call(self, paddle):
        engine = OCREngine(strict=True)
        crops = [_crop(20, 100), _crop(30, 60), _crop(12, 200)]
        engine.recognize_crops(crops)
        assert engine.ocr.calls == [{"det": False, "rec": True, "cls": False}]
        [batch] = engine.ocr.images
        assert [c.shape for c in batch] == [c.shape for c in crops]

    def test_one_result_per_crop_in_order(self, paddle):
        crops = [_crop(20, 100), _crop(30, 60), _crop(12, 200)]
        readings = OCREngine().recognize_crops(crops)
        assert readings == [("W100", 0.75), ("W60", 0.75), ("W200", 0.75)]
        assert all(type(conf) is float for _text, conf in readings)

    def test_tall_crops_are_not_turned(self, paddle):
        tall = _crop(120, 10)
        tall[:5] = 0                                  # a mark at the top
        engine = OCREngine()
        assert engine.recognize_crops([tall]) == [("W10", 0.75)]
        [[seen]] = engine.ocr.images
        assert seen.shape == (120, 10, 3)
        assert (seen[:5] == 0).all() and (seen[5:] == 200).all()

    def test_crops_under_four_pixels_are_not_read(self, paddle):
        crops = [_crop(3, 100), _crop(20, 100), _crop(40, 3), _crop(4, 4)]
        engine = OCREngine()
        readings = engine.recognize_crops(crops)
        assert readings == [("", None), ("W100", 0.75), ("", None), ("W4", 0.75)]
        [batch] = engine.ocr.images
        assert [c.shape for c in batch] == [(20, 100, 3), (4, 4, 3)]

    def test_only_tiny_crops_call_nothing(self, paddle):
        engine = OCREngine(strict=True)
        assert engine.recognize_crops([_crop(2, 50), _crop(50, 1)]) == [("", None)] * 2
        assert engine.ocr.calls == []

    def test_no_crops(self, paddle):
        engine = OCREngine(strict=True)
        assert engine.recognize_crops([]) == []
        assert engine.ocr.calls == []

    def test_greyscale_crops_are_handed_over_as_three_channels(self, paddle):
        engine = OCREngine()
        engine.recognize_crops([_crop(20, 50, channels=0), _crop(20, 60)])
        [batch] = engine.ocr.images
        assert [c.shape for c in batch] == [(20, 50, 3), (20, 60, 3)]

    def test_views_are_handed_over_contiguous(self, paddle):
        """np.rot90 returns a view with negative strides."""
        turned = np.rot90(_crop(20, 50))
        engine = OCREngine()
        engine.recognize_crops([turned])
        [[seen]] = engine.ocr.images
        assert seen.flags["C_CONTIGUOUS"] and seen.shape == (50, 20, 3)

    def test_an_unreadable_score_is_none(self, paddle):
        paddle.read = lambda crop: ("TEXT", "n/a")
        assert OCREngine().recognize_crops([_crop(20, 50)]) == [("TEXT", None)]

    def test_strict_raises_with_the_cause(self, paddle, caplog):
        boom = RuntimeError("boom")
        paddle.raises = boom
        with caplog.at_level(logging.ERROR, logger=ocr_pii.__name__):
            with pytest.raises(ocr_pii.OCRFailed) as info:
                OCREngine(strict=True).recognize_crops([_crop(20, 50)])
        assert info.value.__cause__ is boom
        assert any("recognition" in r.getMessage() for r in caplog.records)

    def test_strict_raises_when_a_reading_is_missing(self, paddle):
        paddle.batch_results = [[("ONE", 0.9)]]
        with pytest.raises(ocr_pii.OCRFailed, match="2 crops"):
            OCREngine(strict=True).recognize_crops([_crop(20, 50), _crop(20, 60)])

    def test_strict_raises_on_no_answer(self, paddle):
        paddle.batch_results = []
        with pytest.raises(ocr_pii.OCRFailed):
            OCREngine(strict=True).recognize_crops([_crop(20, 50)])

    def test_not_strict_returns_empty_and_logs(self, paddle, caplog):
        paddle.raises = RuntimeError("boom")
        with caplog.at_level(logging.ERROR, logger=ocr_pii.__name__):
            assert OCREngine().recognize_crops([_crop(20, 50)]) == []
        assert [r.levelno for r in caplog.records
                if "recognition" in r.getMessage()] == [logging.ERROR]

    def test_a_missing_engine(self, paddle):
        engine = OCREngine(strict=True)
        engine.ocr = None
        with pytest.raises(ocr_pii.OCRFailed, match="not available"):
            engine.recognize_crops([_crop(20, 50)])
        engine.strict = False
        assert engine.recognize_crops([_crop(20, 50)]) == []


# ───────────────────────────────────────────────────────────────────────────
class TestRecognitionInCalls:
    """PDF pipeline 4b-M: recognition in calls of at most six crops.

    Measured by the Phase 4b planner (Windows commit charge): 54 crops in one
    call reserved +4.46 GB; the same crops in calls of six, +0.74 GB. One
    reading per crop, in order -- though not always the same text as one
    call gives: PaddleOCR pads each batch to its widest crop, and with the
    real model 50 of 54 crops read the same (4b-M acceptance).
    """

    def test_six_at_a_time(self):
        assert ocr_pii.RECOGNITION_CHUNK == 6

    @pytest.mark.parametrize("count, calls", [(1, [1]), (6, [6]), (7, [6, 1]),
                                              (14, [6, 6, 2]), (54, [6] * 9)])
    def test_calls_of_at_most_six(self, paddle, count, calls):
        engine = OCREngine(strict=True)
        crops = [_crop(20, 10 + i) for i in range(count)]
        readings = engine.recognize_crops(crops)
        assert [len(batch) for batch in engine.ocr.images] == calls
        assert engine.ocr.calls == [{"det": False, "rec": True, "cls": False}] * len(calls)
        assert readings == [(f"W{10 + i}", 0.75) for i in range(count)]

    def test_the_crops_go_in_order(self, paddle):
        engine = OCREngine(strict=True)
        crops = [_crop(20, 10 + i) for i in range(14)]
        engine.recognize_crops(crops)
        seen = [c.shape[1] for batch in engine.ocr.images for c in batch]
        assert seen == list(range(10, 24))

    def test_the_crops_are_not_reordered(self, paddle):
        """Orientation reads its boxes here and scores them in order; the
        image scan sorts by width itself (4b-2b), never this method."""
        engine = OCREngine(strict=True)
        widths = [50, 10, 90, 30, 70, 20, 60, 40]
        readings = engine.recognize_crops([_crop(20, w) for w in widths])
        assert [c.shape[1] for batch in engine.ocr.images for c in batch] == widths
        assert readings == [(f"W{w}", 0.75) for w in widths]

    def test_tiny_crops_are_skipped_before_chunking(self, paddle):
        engine = OCREngine(strict=True)
        crops = [_crop(2, 50) if i % 3 == 0 else _crop(20, 10 + i) for i in range(12)]
        readings = engine.recognize_crops(crops)
        assert [len(batch) for batch in engine.ocr.images] == [6, 2]
        assert readings == [("", None) if i % 3 == 0 else (f"W{10 + i}", 0.75)
                            for i in range(12)]

    def test_the_recogniser_is_cleared_after_every_call(self, paddle):
        """Every call is a new input width, and PaddleOCR keeps a reservation
        per shape: 258 crops of a 370-DPI form took commit from 3.9 to
        8.0 GB; cleared after every call, 1.8 GB."""
        engine = OCREngine(strict=True)
        parts = _give_predictors(engine.ocr)
        engine.recognize_crops([_crop(20, 10 + i) for i in range(14)])
        assert parts["text_recognizer"].calls == TestReleaseWorkspace.BOTH * 3
        assert parts["text_detector"].calls == [] and parts["text_classifier"].calls == []

    def test_the_dicom_path_clears_nothing(self, paddle):
        engine = OCREngine()
        parts = _give_predictors(engine.ocr)
        engine.extract_text_boxes(IMAGE)
        assert all(p.calls == [] for p in parts.values())

    def test_a_short_reply_in_a_later_call_fails(self, paddle, caplog):
        engine = OCREngine(strict=True)
        real = engine.ocr.ocr
        replies = itertools.count()

        def short_second(img, **kw):
            answer = real(img, **kw)
            return [answer[0][:-1]] if next(replies) == 1 else answer

        engine.ocr.ocr = short_second
        crops = [_crop(20, 10 + i) for i in range(10)]
        with pytest.raises(ocr_pii.OCRFailed, match="3 readings for 4 crops"):
            engine.recognize_crops(crops)
        engine.strict = False
        replies = itertools.count()
        with caplog.at_level(logging.ERROR, logger=ocr_pii.__name__):
            assert engine.recognize_crops(crops) == []


class FakePredictor:
    def __init__(self, raises=None):
        self.calls: list = []
        self.raises = raises

    def clear_intermediate_tensor(self):
        self.calls.append("clear_intermediate_tensor")
        if self.raises:
            raise self.raises

    def try_shrink_memory(self):
        self.calls.append("try_shrink_memory")
        if self.raises:
            raise self.raises


def _give_predictors(paddle_engine, raises=None):
    parts = {}
    for part in ("text_detector", "text_recognizer", "text_classifier"):
        parts[part] = FakePredictor(raises)
        setattr(paddle_engine, part, SimpleNamespace(predictor=parts[part]))
    return parts


class TestReleaseWorkspace:
    """PDF pipeline 4b-M: hand back the temporary memory PaddleOCR keeps.

    Detection reserves ~0.62 GB per megapixel and keeps it per engine; the
    planner measured paddle's ``clear_intermediate_tensor()`` returning about
    20% after detection, and clearing after recognition taking a run from
    6.0 to 1.9 GB. ``MemoryPolicy.after_page`` calls this after each page.
    DICOM never calls it.
    """

    BOTH = ["clear_intermediate_tensor", "try_shrink_memory"]

    def test_every_predictor_is_cleared(self, paddle):
        engine = OCREngine(det_limit_side_len=4128, drop_score=0.0, strict=True)
        parts = _give_predictors(engine.ocr)
        engine.release_workspace()
        assert {name: p.calls for name, p in parts.items()} == {
            "text_detector": self.BOTH, "text_recognizer": self.BOTH,
            "text_classifier": self.BOTH}

    def test_the_enhanced_engines_too(self, paddle):
        engine = OCREngine(enhanced_small_text=True, enhanced_config=ENHANCED)
        engine.extract_text_boxes(IMAGE)
        main, det, rec = paddle.instances
        parts = [_give_predictors(e) for e in (main, det, rec)]
        engine.release_workspace()
        assert all(p.calls == self.BOTH for each in parts for p in each.values())

    def test_a_missing_predictor_is_skipped(self, paddle):
        engine = OCREngine()
        engine.ocr.text_detector = SimpleNamespace(predictor=FakePredictor())
        engine.ocr.text_recognizer = SimpleNamespace()          # no predictor
        engine.release_workspace()
        assert engine.ocr.text_detector.predictor.calls == self.BOTH

    def test_it_never_raises(self, paddle):
        engine = OCREngine(strict=True)
        parts = _give_predictors(engine.ocr, raises=RuntimeError("paddle says no"))
        engine.release_workspace()
        # Both calls are still tried on every predictor.
        assert all(p.calls == self.BOTH for p in parts.values())

    def test_no_engine_is_nothing_to_do(self, paddle):
        engine = OCREngine()
        engine.ocr = None
        engine.release_workspace()

    def test_recognition_still_works_after(self, paddle):
        engine = OCREngine(strict=True)
        _give_predictors(engine.ocr)
        engine.release_workspace()
        assert engine.recognize_crops([_crop(20, 50)]) == [("W50", 0.75)]

    def test_dicom_never_calls_it(self):
        """Only the PDF pipeline's memory policy does."""
        import pathlib

        package = pathlib.Path(ocr_pii.__file__).resolve().parents[1]
        callers = sorted(p.relative_to(package).as_posix()
                         for p in package.rglob("*.py")
                         if "release_workspace" in p.read_text(encoding="utf-8"))
        assert callers == ["pdf/memory.py", "redaction/ocr_pii.py"]
