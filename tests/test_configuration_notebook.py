"""Phase 7i -- the notebook that is the source of truth for configuration.

``test_notebook_thinness.py`` checks that a notebook holds no *logic*. It
parses and never executes, so it cannot tell a thin notebook from a broken
one: a cell importing a name that does not exist passes every check in it.

This file asks the other questions, and they are the ones that decay:

  * **does it still configure everything a run has?** The claim is that this
    one cell is the source of truth. A field added to ``RunConfig`` and not
    added here quietly makes that false -- so the field list is compared, not
    eyeballed.
  * **do its imports resolve, and does the config cell actually build?**
  * **does it reach all four functionalities** -- header review, header
    redaction, pixel review, pixel redaction -- which is what it exists for?
  * **does it look before it runs?** The review must come before the run, in
    cell order, or the gate is decoration.
  * **is the committed copy free of outputs and credentials?** Its outputs are
    PHI by construction and this directory publishes to a public remote.

⚠️ The notebook is never executed here. It needs a batch of DICOMs and two
model loads. What is executed is the imports cell and the configuration cell,
which is where the decay this file guards against would show up.
"""
from __future__ import annotations

import ast
import dataclasses
import importlib
import json
import pathlib

import pytest

import test_notebook_thinness as thinness
from deid_lab.runner.config import RunConfig

NOTEBOOK = (pathlib.Path(__file__).resolve().parents[1]
            / "examples" / "configure_and_run.ipynb")


def cells() -> list[dict]:
    return json.loads(NOTEBOOK.read_text(encoding="utf-8-sig"))["cells"]


def code_cells() -> list[str]:
    return ["".join(c["source"]) for c in cells() if c["cell_type"] == "code"]


def body() -> str:
    return thinness.notebook_code(NOTEBOOK)


def cell_containing(needle: str) -> int:
    """Index of the first code cell holding *needle*. Fails if there is none.

    ⚠️ Pass a *call-shaped* needle -- ``values_by_tag(ROWS`` rather than
    ``values_by_tag``. A bare name matches the imports cell first, which is
    cell 0, so an ordering assertion written that way passes for the wrong
    reason and a gating one fails for the wrong reason. Both happened.
    """
    for i, source in enumerate(code_cells()):
        if needle in source:
            return i
    pytest.fail(f"no code cell contains {needle!r}")


def config_call() -> ast.Call:
    for node in ast.walk(ast.parse(body())):
        if isinstance(node, ast.Call) and getattr(node.func, "id", None) == \
                "RunConfig":
            return node
    pytest.fail("the notebook does not construct a RunConfig")


# ───────────────────────────────────────────────────────────────────────────
class TestItExists:
    def test_the_notebook_is_there(self):
        assert NOTEBOOK.exists(), (
            "examples/configure_and_run.ipynb is the notebook every other "
            "one was retired in favour of"
        )

    def test_it_is_thin_with_no_excuse(self):
        """The retirement list is a retirement list. This may not join it."""
        assert NOTEBOOK.name not in thinness.ALLOWED_FOR_NOW
        assert thinness.unexcused_for(NOTEBOOK) == set()

    def test_it_defines_nothing_at_all(self):
        """One class is allowed for a progress renderer. This needs none.

        ``review_batch`` takes no callback by default and ``format_review``
        prints the summary; ``DeidRunner``'s default observer is already a
        terminal bar. So the notebook can be zero defs and zero classes, which
        is better than the guard requires -- and worth pinning, because the
        first thing anyone adds to a notebook is a helper function.
        """
        tree = ast.parse(body())
        assert not [n for n in ast.walk(tree)
                    if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef,
                                      ast.ClassDef))]


class TestItIsTheSourceOfTruthForConfiguration:
    """The whole claim. A field it does not name is a setting nobody sees."""

    def test_the_config_cell_names_every_run_config_field(self):
        named = {kw.arg for kw in config_call().keywords}
        fields = {f.name for f in dataclasses.fields(RunConfig)}
        missing = sorted(fields - named)
        assert not missing, (
            f"RunConfig has {sorted(missing)} and the notebook does not set "
            f"them. It claims to be the one place a run is configured; add "
            f"them to the configuration cell, with a comment saying what "
            f"they do."
        )

    def test_it_invents_no_field(self):
        named = {kw.arg for kw in config_call().keywords}
        fields = {f.name for f in dataclasses.fields(RunConfig)}
        assert not sorted(named - fields)

    def test_there_is_exactly_one_config_cell(self):
        """Two would make "everything reads that cell" false."""
        calls = [n for n in ast.walk(ast.parse(body()))
                 if isinstance(n, ast.Call)
                 and getattr(n.func, "id", None) == "RunConfig"]
        assert len(calls) == 1


class TestItRuns:
    def test_every_imported_name_resolves(self):
        """The thinness guard parses; nothing until now imported."""
        missing = []
        for node in ast.walk(ast.parse(body())):
            if isinstance(node, ast.ImportFrom) and node.module:
                module = importlib.import_module(node.module)
                missing += [f"{node.module}.{a.name}" for a in node.names
                            if not hasattr(module, a.name)]
            elif isinstance(node, ast.Import):
                for alias in node.names:
                    importlib.import_module(alias.name)
        assert not missing

    def test_the_configuration_cell_builds_a_run_config(self):
        """Executed, not just parsed: the defaults have to still be legal.

        ``__post_init__`` validates ``mode``, normalises ``path_filter`` and
        resolves the three axes, so this also proves the axis values the
        notebook writes are ones the resolver accepts.
        """
        namespace: dict = {}
        exec(code_cells()[cell_containing("import matplotlib")], namespace)
        exec(code_cells()[cell_containing("CFG = RunConfig(")], namespace)

        cfg = namespace["CFG"]
        assert isinstance(cfg, RunConfig)
        # The axes are resolved rather than left as None, whatever was written.
        assert cfg.header_mode is not None
        assert cfg.pixel_mode is not None
        assert cfg.pixel_scope is not None

    def test_the_review_settings_are_beside_the_config(self):
        """A knob in a different cell is a knob someone runs without."""
        source = code_cells()[cell_containing("CFG = RunConfig(")]
        for name in ("REVIEW_DIR", "SAMPLES_PER_GROUP", "FRAMES_PER_FILE",
                     "MAX_GROUPS", "PROPOSE_BOXES", "CLUSTER_GAP"):
            assert name in source


class TestTheFourFunctionalities:
    """Header review, header redaction, pixel review, pixel redaction.

    All four from one pipeline, in one notebook, with cells showing what each
    produced. That was the requirement; this is it as a test.
    """

    @pytest.mark.parametrize("axis", [
        "header_mode", "pixel_mode", "pixel_scope",
    ])
    def test_the_axis_is_set_explicitly(self, axis):
        named = {kw.arg for kw in config_call().keywords}
        assert axis in named

    @pytest.mark.parametrize("value", [
        "HeaderMode.OFF", "HeaderMode.REVIEW", "HeaderMode.REDACT",
        "PixelMode.OFF", "PixelMode.REVIEW", "PixelMode.MARK",
        "PixelMode.REDACT", "PixelScope.PII", "PixelScope.ALL_TEXT",
    ])
    def test_every_mode_is_documented_somewhere(self, value):
        """Naming only the chosen one leaves the other six undiscoverable."""
        whole = "\n".join("".join(c["source"]) for c in cells())
        bare = value.split(".")[1].lower()
        assert value in whole or f'"{bare}"' in whole, (
            f"{value} is never mentioned; an operator cannot choose a mode "
            f"the notebook does not name"
        )

    def test_the_header_review_cell_is_gated_on_the_axis(self):
        source = code_cells()[cell_containing("values_by_tag(ROWS")]
        assert "HeaderMode.OFF" in source, (
            "with header_mode off there is no header work and nothing to "
            "review; the cell must say so rather than printing a survey"
        )

    def test_the_header_values_cell_is_gated_on_review(self):
        source = code_cells()[cell_containing("header_values")]
        assert "HeaderMode.REVIEW" in source


class TestItLooksBeforeItRuns:
    """The gate is cell order. If the run can come first, there is no gate."""

    def test_the_sample_review_precedes_the_run(self):
        assert cell_containing("review_batch(") < cell_containing("RUNNER.run(")

    def test_grouping_precedes_the_sample_review(self):
        assert cell_containing("group_rows(") < cell_containing("review_batch(")

    def test_preflight_precedes_everything_expensive(self):
        """``validate()`` runs before OCR and GLiNER are constructed."""
        assert cell_containing("CFG.validate()") < cell_containing(
            "DeidRunner(CFG)")

    def test_the_review_directory_goes_through_the_guard(self):
        assert cell_containing("refuse_if_in_git_repo(") < cell_containing(
            "review_batch(")


class TestItDoesNotBuildASecondDetector:
    """The sample must be read by the run's own engine, not a copy of it.

    ``DeidRunner`` builds the pipeline, which builds the processor, which
    builds ``OCREngine`` and ``PIIDetector`` from the config. A notebook that
    constructed its own would be carrying the field-to-argument mapping in a
    cell -- a second place to keep in step, and the review would stop
    describing the run the moment they disagreed. It would also load both
    models twice.
    """

    @pytest.mark.parametrize("constructor", ["OCREngine(", "PIIDetector("])
    def test_it_constructs_neither(self, constructor):
        assert constructor not in body()

    def test_it_takes_them_off_the_runner(self):
        assert "RUNNER.pipeline.dicom_processor" in body()
        assert "PROC.ocr_engine" in body()
        assert "PROC.pii_detector" in body()

    def test_it_handles_ocr_being_off(self):
        """``enable_ocr=False`` leaves both as ``None``, and is a real run.

        Box-only redaction from ``bounding_box_rules`` needs no detector.
        """
        assert "PROC.ocr_engine is None" in body()


class TestTheCommittedCopyCarriesNothing:
    """Its outputs are PHI by construction, and this tree publishes."""

    def test_no_cell_has_stored_output(self):
        offenders = [i for i, c in enumerate(cells())
                     if c.get("outputs")]
        assert not offenders, (
            f"cells {offenders} carry stored output. The header review prints "
            f"original tag values and the pixel review displays patient "
            f"banners -- clear all outputs before saving."
        )

    def test_no_cell_has_an_execution_count(self):
        assert all(c.get("execution_count") is None
                   for c in cells() if c["cell_type"] == "code")

    def test_the_credentials_come_from_the_environment(self):
        source = code_cells()[cell_containing("CFG = RunConfig(")]
        for field_name in ("aws_access_key_id", "aws_secret_access_key"):
            line = next(text for text in source.splitlines()
                        if field_name in text)
            assert "os.environ" in line, (
                f"{field_name} must read the environment; a literal is saved "
                f"into the .ipynb"
            )

    def test_it_warns_about_clearing_outputs(self):
        whole = "\n".join("".join(c["source"]) for c in cells())
        assert "Clear all outputs" in whole or "clear all outputs" in whole


class TestItSaysWhatItCannotDo:
    """A clean pixel review is not evidence that PHI is gone."""

    def test_it_says_a_clean_report_is_not_assurance(self):
        whole = "\n".join("".join(c["source"]) for c in cells()).lower()
        assert "nothing was found" in whole and "nothing is there" in whole

    def test_it_explains_the_amber_boxes(self):
        whole = "\n".join("".join(c["source"]) for c in cells()).lower()
        assert "left on image" in whole or "left on the image" in whole
