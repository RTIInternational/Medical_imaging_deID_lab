"""DICOM runs choose GLiNER's labels and threshold -- ``gliner_labels``,
``gliner_threshold``.

Until now ``detect_pii`` asked GLiNER for the 27 :data:`GLINER_LABELS` at a
threshold of 0.5, written into the call. Both are now run settings, for the
DICOM path only (operator):

    --gliner-labels / --gliner-threshold -> RunConfig -> BatchPipeline
        -> DICOMProcessor -> PIIDetector -> detect_pii -> predict_entities

A hop that drops a setting is silent -- the run works, with the defaults --
so, as for ``torch_threads``, these tests assert what each layer was
*handed*. Three things matter most and each has its own class:

* **The defaults are today's call, exactly**: ``list(GLINER_LABELS)`` and
  ``0.5`` reach ``predict_entities``, so a run that sets neither is the run it
  was before.
* **The PDF review does not move.** ``find_pii`` / ``find_pii_many`` keep
  asking for the module constants whatever the detector was given, and
  nothing under ``deid_lab/pdf/`` knows these settings exist.
* **A bad value is refused before the models load** (preflight checks 24
  and 25), and again by the detector itself, because without ``--strict`` a
  run starts despite preflight errors.

No model loads here: GLiNER is the stub from ``test_find_pii``.
"""
from __future__ import annotations

import ast
import dataclasses
import inspect
import logging
import math
from pathlib import Path

import pytest
from click.testing import CliRunner

from deid_lab import cli
from deid_lab.findings import ERROR
from deid_lab.pipeline.batch import BatchPipeline
from deid_lab.processors import dicom as dicom_mod
from deid_lab.processors.dicom import DICOMProcessor
from deid_lab.redaction import ocr_pii
from deid_lab.redaction.ocr_pii import (GLINER_LABELS, GLINER_THRESHOLD,
                                        PIIDetector)
from deid_lab.runner import config as config_mod
from deid_lab.runner.config import PIPELINE_FIELDS, RunConfig
from deid_lab.types import Recipe
from test_find_pii import StubGliner, _detector

ROOT = Path(__file__).resolve().parents[1]
RECIPE = ROOT / "recipes" / "example_recipe.dicom"

CUSTOM_LABELS = ("name", "date of birth", "medical record number")


# ────────────────────────────────────────────────────────── the detector ──
class TestTheDefaultIsTodaysCall:
    """Byte-identical with defaults: the same list, the same threshold."""

    def test_a_default_detector_asks_for_the_27_labels_at_one_half(self):
        model = StubGliner(names=["Maria Lopez"])
        assert _detector(model).detect_pii("Maria Lopez") == "name"
        (call,) = model.calls
        assert call["labels"] == list(GLINER_LABELS)
        assert len(call["labels"]) == 27
        assert call["threshold"] == 0.5 == GLINER_THRESHOLD

    def test_the_labels_go_over_as_a_list(self):
        """``list(GLINER_LABELS)`` is what was passed before; a tuple is not."""
        seen = []

        class Recorder(StubGliner):
            def predict_entities(self, text, labels, threshold=0.5, **kw):
                seen.append((type(labels), type(threshold)))
                return super().predict_entities(text, labels, threshold=threshold, **kw)

        _detector(Recorder()).detect_pii("Maria Lopez")
        assert seen == [(list, float)]

    def test_the_detector_says_what_it_will_ask_for(self):
        d = PIIDetector(use_gliner=False)
        assert d.gliner_labels == GLINER_LABELS
        assert isinstance(d.gliner_labels, tuple)
        assert d.gliner_threshold == GLINER_THRESHOLD

    def test_none_means_the_module_constants(self):
        d = PIIDetector(use_gliner=False, gliner_labels=None, gliner_threshold=None)
        assert (d.gliner_labels, d.gliner_threshold) == (GLINER_LABELS, GLINER_THRESHOLD)


class TestCustomValuesReachTheModel:
    def test_custom_labels_are_passed_through(self):
        model = StubGliner(names=["Maria Lopez"])
        d = _detector(model, gliner_labels=CUSTOM_LABELS)
        d.detect_pii("Maria Lopez")
        d.detect_pii("Seen in Durham")
        assert [c["labels"] for c in model.calls] == [list(CUSTOM_LABELS)] * 2

    def test_a_list_is_accepted_and_kept_as_a_tuple(self):
        d = PIIDetector(use_gliner=False, gliner_labels=list(CUSTOM_LABELS))
        assert d.gliner_labels == CUSTOM_LABELS

    def test_the_custom_threshold_is_passed_through(self):
        model = StubGliner(names=["Maria Lopez"])
        _detector(model, gliner_threshold=0.35).detect_pii("Maria Lopez")
        assert model.calls[0]["threshold"] == 0.35

    def test_both_together(self):
        model = StubGliner()
        _detector(model, gliner_labels=("name",), gliner_threshold=0.8).detect_pii("x y")
        assert (model.calls[0]["labels"], model.calls[0]["threshold"]) == (["name"], 0.8)

    def test_a_threshold_of_one_is_allowed(self):
        model = StubGliner()
        _detector(model, gliner_threshold=1).detect_pii("x y")
        assert model.calls[0]["threshold"] == 1.0


class TestTheDetectorRefusesABadValue:
    """Without ``--strict`` a run starts despite a preflight error, so the
    detector is the last stop -- as it is for ``torch_threads``."""

    @pytest.mark.parametrize("bad", [(), [], "name", ("name", ""), ("name", "   "),
                                     ("name", 3), ("name", None), ("name", "name"),
                                     ("name", " Name "), 7])
    def test_bad_labels(self, bad):
        with pytest.raises(ValueError):
            PIIDetector(use_gliner=False, gliner_labels=bad)

    @pytest.mark.parametrize("bad", [0, 0.0, -0.1, 1.5, 1.0001, True, False, "0.5",
                                     math.nan, math.inf])
    def test_a_bad_threshold(self, bad):
        with pytest.raises(ValueError):
            PIIDetector(use_gliner=False, gliner_threshold=bad)


# ──────────────────────────────────────────────── the PDF review is fixed ──
class TestThePdfPathIsUnchanged:
    """Operator: DICOM only. ``find_pii`` keeps the module constants."""

    def test_find_pii_ignores_the_detectors_custom_values(self):
        model = StubGliner(names=["Maria Lopez"])
        d = _detector(model, gliner_labels=CUSTOM_LABELS, gliner_threshold=0.9)
        d.find_pii("Maria Lopez")
        d.find_pii_many(["Ana Wu", "Maria Lopez"])
        assert [c["labels"] for c in model.calls] == [list(GLINER_LABELS)] * 2
        assert {c["threshold"] for c in model.calls} == {GLINER_THRESHOLD}

    def test_one_detector_answers_both_ways(self):
        """The same detector: DICOM's call uses the settings, the PDF's not."""
        model = StubGliner(names=["Maria Lopez"])
        d = _detector(model, gliner_labels=CUSTOM_LABELS, gliner_threshold=0.9)
        d.detect_pii("Maria Lopez")
        d.find_pii("Maria Lopez")
        assert [(c["labels"], c["threshold"]) for c in model.calls] == [
            (list(CUSTOM_LABELS), 0.9), (list(GLINER_LABELS), GLINER_THRESHOLD)]

    def test_nothing_under_pdf_names_the_settings(self):
        hits = [str(p.relative_to(ROOT)) for p in (ROOT / "deid_lab" / "pdf").rglob("*.py")
                if "gliner_labels" in p.read_text(encoding="utf-8")
                or "gliner_threshold" in p.read_text(encoding="utf-8")]
        assert hits == []

    def test_the_pdf_review_has_no_such_option(self):
        names = {p.name for p in cli.cli.commands["pdf-review"].params}
        assert not names & {"gliner_labels", "gliner_threshold"}


# ───────────────────────────────────────────────────────── the processor ──
class RecordingDetector:
    """Stands in for PIIDetector: records its kwargs, loads nothing."""

    built: list = []

    def __init__(self, **kwargs):
        RecordingDetector.built.append(kwargs)
        self.use_gliner = kwargs.get("use_gliner", True)
        self.use_builtin_patterns = kwargs.get("use_builtin_patterns", True)
        self.custom_pii_patterns = {}


class QuietEngine:
    def __init__(self, **_kwargs):
        self.enhanced_small_text = False


@pytest.fixture
def stub_models(monkeypatch):
    RecordingDetector.built = []
    monkeypatch.setattr(dicom_mod, "PIIDetector", RecordingDetector)
    monkeypatch.setattr(dicom_mod, "OCREngine", QuietEngine)
    return RecordingDetector.built


class TestTheProcessorHandsThemToTheDetector:
    def test_the_defaults_are_the_constants(self, stub_models):
        processor = DICOMProcessor(Recipe(), enable_ocr=True)
        (kwargs,) = stub_models
        assert kwargs["gliner_labels"] == GLINER_LABELS
        assert kwargs["gliner_threshold"] == 0.5
        assert (processor.gliner_labels, processor.gliner_threshold) == (GLINER_LABELS, 0.5)

    def test_explicit_values_are_forwarded(self, stub_models):
        DICOMProcessor(Recipe(), enable_ocr=True, gliner_labels=CUSTOM_LABELS,
                       gliner_threshold=0.4)
        assert stub_models[0]["gliner_labels"] == CUSTOM_LABELS
        assert stub_models[0]["gliner_threshold"] == 0.4

    def test_the_real_detector_keeps_them(self, monkeypatch):
        monkeypatch.setattr(dicom_mod, "OCREngine", QuietEngine)
        processor = DICOMProcessor(Recipe(), enable_ocr=True, use_gliner=False,
                                   gliner_labels=CUSTOM_LABELS, gliner_threshold=0.7)
        assert processor.pii_detector.gliner_labels == CUSTOM_LABELS
        assert processor.pii_detector.gliner_threshold == 0.7

    def test_bad_labels_are_refused_when_the_detector_is_built(self, monkeypatch):
        monkeypatch.setattr(dicom_mod, "OCREngine", QuietEngine)
        with pytest.raises(ValueError):
            DICOMProcessor(Recipe(), enable_ocr=True, use_gliner=False, gliner_labels=())


class TestTheyAreLoggedOncePerRun:
    def _lines(self, caplog):
        return [r for r in caplog.records
                if r.name == dicom_mod.__name__ and "GLiNER labels" in r.getMessage()]

    def test_the_defaults(self, stub_models, caplog):
        with caplog.at_level(logging.INFO, logger="deid_lab"):
            BatchPipeline(str(RECIPE), enable_ocr=True)
        (line,) = self._lines(caplog)
        assert line.levelno == logging.INFO
        assert "GLiNER labels: 27, GLiNER threshold: 0.5" in line.getMessage()
        # The same line as the thread count -- one settings line, not two.
        assert "GLiNER torch threads: 6" in line.getMessage()

    def test_custom_values(self, stub_models, caplog):
        with caplog.at_level(logging.INFO, logger="deid_lab"):
            DICOMProcessor(Recipe(), enable_ocr=True, gliner_labels=CUSTOM_LABELS,
                           gliner_threshold=0.35)
        (line,) = self._lines(caplog)
        assert "GLiNER labels: 3, GLiNER threshold: 0.35" in line.getMessage()

    def test_nothing_without_ocr(self, stub_models, caplog):
        with caplog.at_level(logging.INFO, logger="deid_lab"):
            DICOMProcessor(Recipe(), enable_ocr=False)
        assert self._lines(caplog) == []


# ──────────────────────────────────────────────────────────── the pipeline ──
class TestThePipelineForwardsThem:
    def test_the_defaults_are_runconfigs(self):
        params = inspect.signature(BatchPipeline.__init__).parameters
        assert params["gliner_labels"].default == RunConfig.gliner_labels == GLINER_LABELS
        assert params["gliner_threshold"].default == RunConfig.gliner_threshold == 0.5
        processor = inspect.signature(DICOMProcessor.__init__).parameters
        assert processor["gliner_labels"].default == GLINER_LABELS
        assert processor["gliner_threshold"].default == 0.5

    def test_they_reach_the_processor_and_the_detector(self, stub_models):
        pipeline = BatchPipeline(str(RECIPE), enable_ocr=True,
                                 gliner_labels=CUSTOM_LABELS, gliner_threshold=0.6)
        assert pipeline.dicom_processor.gliner_labels == CUSTOM_LABELS
        assert pipeline.dicom_processor.gliner_threshold == 0.6
        assert stub_models[0]["gliner_labels"] == CUSTOM_LABELS
        assert stub_models[0]["gliner_threshold"] == 0.6

    def test_the_defaults_reach_the_detector(self, stub_models):
        BatchPipeline(str(RECIPE), enable_ocr=True)
        assert stub_models[0]["gliner_labels"] == GLINER_LABELS
        assert stub_models[0]["gliner_threshold"] == 0.5

    def test_from_a_config_all_the_way_down(self, stub_models):
        """RunConfig -> BatchPipeline -> DICOMProcessor -> PIIDetector."""
        cfg = _cfg(gliner_labels=list(CUSTOM_LABELS), gliner_threshold=0.45)
        BatchPipeline(**cfg.to_pipeline_kwargs())
        assert stub_models[0]["gliner_labels"] == CUSTOM_LABELS
        assert stub_models[0]["gliner_threshold"] == 0.45


# ───────────────────────────────────────────────────────────── the config ──
def _cfg(**kw):
    kw.setdefault("input_path", "in")
    return RunConfig(recipe_path=str(RECIPE), **kw)


class TestTheConfigCarriesThem:
    def test_the_field_defaults(self):
        fields = {f.name: f for f in dataclasses.fields(RunConfig)}
        assert fields["gliner_labels"].default == GLINER_LABELS
        assert isinstance(fields["gliner_labels"].default, tuple)
        assert fields["gliner_threshold"].default == 0.5
        cfg = RunConfig(recipe_path="r.dicom")
        assert (cfg.gliner_labels, cfg.gliner_threshold) == (GLINER_LABELS, 0.5)

    def test_they_are_pipeline_fields(self):
        assert {"gliner_labels", "gliner_threshold"} <= set(PIPELINE_FIELDS)
        kwargs = _cfg(gliner_labels=CUSTOM_LABELS, gliner_threshold=0.3).to_pipeline_kwargs()
        assert (kwargs["gliner_labels"], kwargs["gliner_threshold"]) == (CUSTOM_LABELS, 0.3)

    def test_a_notebooks_list_becomes_a_tuple(self):
        """A notebook writes a list; the CLI hands over a tuple. One run."""
        assert _cfg(gliner_labels=list(CUSTOM_LABELS)).gliner_labels == CUSTOM_LABELS


class TestPreflightChecksThem:
    def _levels(self, **kw):
        report = _cfg(**kw).validate(check_recipe_conformance=False)
        return {f.check: f.level for f in report.findings if "gliner-" in f.check}

    def test_the_defaults_are_clean(self):
        assert self._levels() == {}

    @pytest.mark.parametrize("labels", [CUSTOM_LABELS, ("name",), list(CUSTOM_LABELS)])
    def test_good_labels_are_clean(self, labels):
        assert self._levels(gliner_labels=labels) == {}

    @pytest.mark.parametrize("bad", [(), [], "name", ("name", ""), ("name", "  "),
                                     ("name", 3), ("name", None), ("name", "name"),
                                     ("name", " Name "), None, 7])
    def test_bad_labels_are_an_error(self, bad):
        assert self._levels(gliner_labels=bad) == {"invalid-gliner-labels": ERROR}

    @pytest.mark.parametrize("t", [0.01, 0.3, 0.5, 0.99, 1, 1.0])
    def test_a_threshold_in_range_is_clean(self, t):
        assert self._levels(gliner_threshold=t) == {}

    @pytest.mark.parametrize("bad", [0, 0.0, -0.1, -1, 1.5, 1.0001, 2, True, False,
                                     "0.5", None, math.nan, math.inf])
    def test_any_other_threshold_is_an_error(self, bad):
        """``True`` is ``1`` to Python and would pass a range check."""
        assert self._levels(gliner_threshold=bad) == {"invalid-gliner-threshold": ERROR}

    @pytest.mark.parametrize("check,kw", [
        ("invalid-gliner-labels", {"gliner_labels": ()}),
        ("invalid-gliner-threshold", {"gliner_threshold": 0}),
    ])
    def test_the_error_names_the_setting_and_a_remedy(self, check, kw):
        report = _cfg(**kw).validate(check_recipe_conformance=False)
        (finding,) = [f for f in report.findings if f.check == check]
        (name,) = kw
        assert name in finding.message
        assert finding.remedy and finding.remedy.endswith(".") and name in finding.remedy

    def test_both_checks_are_registered(self):
        # Rows 24 and 25, straight after row 23 (torch_threads). Row numbers
        # are not tuple positions: row 3 is a comment, rows 10 and 14 share one
        # function, and later rows (26 uid_lookup, 27-29 the header scan)
        # follow these two.
        names = [c.__name__ for c in config_mod._CHECKS]
        i = names.index("_torch_threads_is_a_usable_thread_count")
        assert names[i + 1:i + 3] == ["_gliner_labels_are_a_usable_list",
                                      "_gliner_threshold_is_a_usable_score"]


# ──────────────────────────────────────────────────────── the command line ──
class TestTheOptions:
    def _captured(self, monkeypatch, tmp_path, argv):
        captured = {}
        real = cli.RunConfig

        def spy(**kwargs):
            captured.update(kwargs)
            return real(**kwargs)

        monkeypatch.setattr(cli, "RunConfig", spy)
        monkeypatch.setattr(cli, "DeidRunner", lambda *a, **k: None)
        source = tmp_path / "in"
        source.mkdir(exist_ok=True)
        result = CliRunner().invoke(cli.cli, [
            argv[0], "--recipe", str(RECIPE), "--input", str(source),
            "--output", str(tmp_path / "out"), *argv[1:]])
        assert captured, f"the CLI built no config: {result.output}"
        return captured

    @pytest.mark.parametrize("command", ["scan", "redact"])
    def test_labels_are_split_on_commas_and_stripped(self, command, monkeypatch, tmp_path):
        got = self._captured(monkeypatch, tmp_path,
                             [command, "--gliner-labels", " name, date ,date of birth "])
        assert got["gliner_labels"] == ("name", "date", "date of birth")

    @pytest.mark.parametrize("command", ["scan", "redact"])
    def test_the_threshold_reaches_the_config(self, command, monkeypatch, tmp_path):
        got = self._captured(monkeypatch, tmp_path, [command, "--gliner-threshold", "0.35"])
        assert got["gliner_threshold"] == 0.35

    @pytest.mark.parametrize("command", ["scan", "redact"])
    def test_the_defaults_are_the_fields_own(self, command, monkeypatch, tmp_path):
        got = self._captured(monkeypatch, tmp_path, [command])
        assert got["gliner_labels"] == RunConfig.gliner_labels == GLINER_LABELS
        assert isinstance(got["gliner_labels"], tuple)
        assert got["gliner_threshold"] == RunConfig.gliner_threshold == 0.5

    def test_a_blank_label_is_kept_for_preflight_to_refuse(self, monkeypatch, tmp_path):
        """A stray comma is not silently dropped: preflight names it."""
        got = self._captured(monkeypatch, tmp_path, ["scan", "--gliner-labels", "name,,date"])
        assert got["gliner_labels"] == ("name", "", "date")

    @pytest.mark.parametrize("command", ["scan", "redact"])
    def test_the_help_says_what_they_are_for(self, command):
        params = {p.name: p for p in cli.cli.commands[command].params}
        labels, threshold = params["gliner_labels"], params["gliner_threshold"]
        assert labels.default == GLINER_LABELS and threshold.default == 0.5
        assert "GLiNER" in labels.help and "comma" in labels.help.lower()
        assert "GLiNER" in threshold.help
        assert "DICOM" in labels.help and "DICOM" in threshold.help

    def test_the_help_shows_a_short_default(self):
        result = CliRunner().invoke(cli.cli, ["scan", "--help"], terminal_width=200)
        assert result.exit_code == 0
        assert "--gliner-labels" in result.output and "--gliner-threshold" in result.output
        assert "27 built-in labels" in result.output
        assert "medical record number" not in result.output    # not all 27


# ────────────────────────────────────────────────────── the notebook cell ──
def test_the_notebook_writes_out_all_27_labels():
    """Easy to edit means every label is there to delete or change."""
    import json

    nb = json.loads((ROOT / "examples" / "configure_and_run.ipynb").read_text(encoding="utf-8"))
    source = next("".join(c["source"]) for c in nb["cells"]
                  if c["cell_type"] == "code" and "RunConfig(" in "".join(c["source"]))
    call = next(n for n in ast.walk(ast.parse(source))
                if isinstance(n, ast.Call) and getattr(n.func, "id", None) == "RunConfig")
    kw = {k.arg: k.value for k in call.keywords}
    assert ast.literal_eval(kw["gliner_labels"]) == GLINER_LABELS
    assert ast.literal_eval(kw["gliner_threshold"]) == GLINER_THRESHOLD
