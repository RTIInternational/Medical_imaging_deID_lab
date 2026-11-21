"""DICOM runs set torch's thread count for GLiNER -- ``torch_threads``, default 6.

Step 0 (2026-11-20) measured a full DICOM redact run over the 30-file
corpus: 2,458 s, of which GLiNER was 2,052 s (83.5%) across 1,402
``predict_entities`` calls -- **every one on 1 thread**, because PaddleOCR
leaves torch at one thread after each OCR call. The PDF review fixed this in
4b-1; the DICOM path never did (``detect_pii`` deliberately left threads
alone until the operator decided, 2026-11-20).

The setting has to reach GLiNER through five hops, and a hop that drops it is
silent -- the run still works, at the old speed:

    --torch-threads -> RunConfig -> BatchPipeline -> DICOMProcessor -> PIIDetector

So these tests assert what each layer was *handed*, never how long anything
took. ``test_pii_threads.py`` covers the detector itself (every
``detect_pii`` call sees the count); the real-model test there covers the
DICOM call path after a real PaddleOCR.

The count is logged once per run, at INFO, on the line that already reports
the detector's settings -- not in every audit record.
"""
from __future__ import annotations

import dataclasses
import inspect
import logging
from pathlib import Path

import pytest
from click.testing import CliRunner

from deid_lab import cli
from deid_lab.findings import ERROR
from deid_lab.pipeline.batch import BatchPipeline
from deid_lab.processors import dicom as dicom_mod
from deid_lab.processors.dicom import DICOMProcessor
from deid_lab.runner.config import PIPELINE_FIELDS, RunConfig
from deid_lab.types import Recipe

RECIPE = Path(__file__).resolve().parents[1] / "recipes" / "example_recipe.dicom"


class RecordingDetector:
    """Stands in for PIIDetector: records its kwargs, loads nothing."""

    built: list = []

    def __init__(self, **kwargs):
        RecordingDetector.built.append(kwargs)
        self.use_gliner = kwargs.get("use_gliner", True)
        self.use_builtin_patterns = kwargs.get("use_builtin_patterns", True)
        self.custom_pii_patterns = {}
        self.torch_threads = kwargs.get("torch_threads")


class QuietEngine:
    def __init__(self, **_kwargs):
        self.enhanced_small_text = False


@pytest.fixture
def stub_models(monkeypatch):
    RecordingDetector.built = []
    monkeypatch.setattr(dicom_mod, "PIIDetector", RecordingDetector)
    monkeypatch.setattr(dicom_mod, "OCREngine", QuietEngine)
    return RecordingDetector.built


# ───────────────────────────────────────────────────────── the processor ──
class TestTheProcessorHandsItToTheDetector:
    def test_the_default_is_six(self, stub_models):
        processor = DICOMProcessor(Recipe(), enable_ocr=True)
        assert stub_models == [dict(stub_models[0], torch_threads=6)]
        assert processor.torch_threads == 6

    def test_an_explicit_count_is_forwarded(self, stub_models):
        DICOMProcessor(Recipe(), enable_ocr=True, torch_threads=3)
        assert stub_models[0]["torch_threads"] == 3

    def test_none_is_forwarded_as_none(self, stub_models):
        """A library caller managing torch itself can still opt out."""
        DICOMProcessor(Recipe(), enable_ocr=True, torch_threads=None)
        assert stub_models[0]["torch_threads"] is None

    def test_no_ocr_builds_no_detector(self, stub_models):
        assert DICOMProcessor(Recipe(), enable_ocr=False, torch_threads=4).pii_detector is None
        assert stub_models == []

    def test_the_real_detector_keeps_it(self, monkeypatch):
        monkeypatch.setattr(dicom_mod, "OCREngine", QuietEngine)
        processor = DICOMProcessor(Recipe(), enable_ocr=True, use_gliner=False,
                                   torch_threads=5)
        assert processor.pii_detector.torch_threads == 5

    def test_a_bad_count_is_refused_when_the_detector_is_built(self, monkeypatch):
        monkeypatch.setattr(dicom_mod, "OCREngine", QuietEngine)
        with pytest.raises(ValueError):
            DICOMProcessor(Recipe(), enable_ocr=True, use_gliner=False, torch_threads=0)


# ─────────────────────────────────────────────────────────────── logging ──
class TestTheCountIsLoggedOncePerRun:
    def _thread_lines(self, caplog):
        return [r for r in caplog.records
                if r.name == dicom_mod.__name__ and "torch threads" in r.getMessage()]

    def test_one_line_for_a_pipeline_build(self, stub_models, caplog):
        with caplog.at_level(logging.INFO, logger="deid_lab"):
            BatchPipeline(str(RECIPE), enable_ocr=True, torch_threads=6)
        (line,) = self._thread_lines(caplog)
        assert line.levelno == logging.INFO
        assert "GLiNER torch threads: 6" in line.getMessage()

    def test_it_says_when_the_count_is_left_alone(self, stub_models, caplog):
        with caplog.at_level(logging.INFO, logger="deid_lab"):
            DICOMProcessor(Recipe(), enable_ocr=True, torch_threads=None)
        (line,) = self._thread_lines(caplog)
        assert "GLiNER torch threads: not set" in line.getMessage()

    def test_nothing_without_ocr(self, stub_models, caplog):
        with caplog.at_level(logging.INFO, logger="deid_lab"):
            DICOMProcessor(Recipe(), enable_ocr=False)
        assert self._thread_lines(caplog) == []


# ──────────────────────────────────────────────────────────── the pipeline ──
class TestThePipelineForwardsIt:
    def test_the_default_is_six(self):
        default = inspect.signature(BatchPipeline.__init__).parameters["torch_threads"].default
        assert default == 6

    def test_it_reaches_the_processor(self, stub_models):
        pipeline = BatchPipeline(str(RECIPE), enable_ocr=True, torch_threads=2)
        assert pipeline.dicom_processor.torch_threads == 2
        assert stub_models[0]["torch_threads"] == 2

    def test_the_default_reaches_the_processor(self, stub_models):
        BatchPipeline(str(RECIPE), enable_ocr=True)
        assert stub_models[0]["torch_threads"] == 6


# ───────────────────────────────────────────────────────────── the config ──
def _cfg(**kw):
    kw.setdefault("input_path", "in")
    return RunConfig(recipe_path="r.dicom", **kw)


class TestTheConfigCarriesIt:
    def test_the_field_defaults_to_six(self):
        assert RunConfig(recipe_path="r.dicom").torch_threads == 6
        (f,) = [f for f in dataclasses.fields(RunConfig) if f.name == "torch_threads"]
        assert f.default == 6

    def test_it_is_a_pipeline_field(self):
        assert "torch_threads" in PIPELINE_FIELDS
        assert _cfg(torch_threads=4).to_pipeline_kwargs()["torch_threads"] == 4


class TestPreflightChecksIt:
    def _levels(self, **kw):
        report = _cfg(**kw).validate(check_recipe_conformance=False)
        return {f.check: f.level for f in report.findings if "torch-threads" in f.check}

    @pytest.mark.parametrize("n", [1, 4, 6, 32])
    def test_a_whole_number_of_one_or_more_is_clean(self, n):
        assert self._levels(torch_threads=n) == {}

    @pytest.mark.parametrize("bad", [0, -1, 2.5, 6.0, True, False, "6", None])
    def test_anything_else_is_an_error(self, bad):
        """``None`` too: the CLI cannot express it, and every notebook run
        must be one command. ``True`` is an int to Python and would mean 1."""
        assert self._levels(torch_threads=bad) == {"invalid-torch-threads": ERROR}

    def test_the_error_names_a_remedy(self):
        report = _cfg(torch_threads=0).validate(check_recipe_conformance=False)
        (finding,) = [f for f in report.findings if f.check == "invalid-torch-threads"]
        assert finding.remedy and "torch_threads" in finding.message


# ──────────────────────────────────────────────────────── the command line ──
class TestTheOption:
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
    def test_the_option_reaches_the_config(self, command, monkeypatch, tmp_path):
        got = self._captured(monkeypatch, tmp_path, [command, "--torch-threads", "3"])
        assert got["torch_threads"] == 3

    @pytest.mark.parametrize("command", ["scan", "redact"])
    def test_the_default_is_the_fields_own(self, command, monkeypatch, tmp_path):
        got = self._captured(monkeypatch, tmp_path, [command])
        assert got["torch_threads"] == RunConfig.torch_threads == 6

    @pytest.mark.parametrize("command", ["scan", "redact"])
    def test_the_help_says_what_it_is_for(self, command):
        (param,) = [p for p in cli.cli.commands[command].params if p.name == "torch_threads"]
        assert param.default == 6
        assert "GLiNER" in param.help and "OCR" in param.help
