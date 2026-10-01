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
import re

import pytest

import test_notebook_thinness as thinness
from deid_lab.runner.config import RunConfig
from deid_lab.types import FileAuditLog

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


# ─────────────────────────────────────────────────── defects #30, #33 ──
class TestTheReviewIsTheRunsSelection:
    """The notebook half of #30. The library now applies the selection in
    ``BatchSource.from_config``; these pin that the notebook lets it.

    ⚠️ The dangerous regression is a notebook cell that *re-applies* the
    selection -- the workaround offered before the fix. ``start_index`` and
    ``file_indices`` are positions, so applying them twice selects different
    files. ``test_batch_source.py::TestSelectionIsReadInOnePlace`` fails any
    notebook cell that reads the five settings; this class covers the
    opposite mistake, a cell that opts out of the library's selection.
    """

    def _from_config_call(self) -> ast.Call:
        tree = ast.parse(code_cells()[cell_containing("BatchSource.from_config(")])
        for node in ast.walk(tree):
            if isinstance(node, ast.Call) \
                    and getattr(node.func, "attr", None) == "from_config":
                return node
        pytest.fail("no BatchSource.from_config(...) call")

    def test_the_review_does_not_opt_out_of_the_selection(self):
        call = self._from_config_call()
        opted_out = [kw for kw in call.keywords if kw.arg == "apply_selection"
                     and not (isinstance(kw.value, ast.Constant)
                              and kw.value.value is True)]
        assert not opted_out, (
            "cell 8 passes apply_selection -- the review would then survey the "
            "whole input while the run processes the selection (#30)")

    def test_the_narrowing_is_printed(self):
        """"8 selected of 5,000" -- or a wrong filter reads as a small batch."""
        source = code_cells()[cell_containing("BatchSource.from_config(")]
        read = {n.attr for n in ast.walk(ast.parse(source))
                if isinstance(n, ast.Attribute)}
        assert {"discovered", "discovered_archives"} <= read
        # #35: path_filter narrows at listing, so its part is matched/listed.
        assert {"matched", "listed"} <= read

    def test_the_whole_batch_view_is_documented(self):
        whole = "\n".join("".join(c["source"]) for c in cells()
                          if c["cell_type"] == "markdown")
        assert "apply_selection=False" in whole

    def test_the_file_indices_example_actually_parses(self):
        """The comment said ``e.g. "0,3,7-9"`` and ranges were never
        supported -- ``int("7-9")`` raises. A documented example is a claim
        about the code, so it is run."""
        from deid_lab.runner.discovery import apply_filters_and_selection

        line = next(ln for ln in "".join(cells()[4]["source"]).splitlines()
                    if ln.lstrip().startswith("file_indices="))
        match = re.search(r'e\.g\.\s*"([^"]+)"', line)
        assert match, f"no example on the file_indices line: {line!r}"
        pool = [f"f{i}" for i in range(20)]
        apply_filters_and_selection(pool, (), True, 0, None, match.group(1))

    def test_the_path_filter_comment_says_separators_are_the_same(self):
        """#33: the anchoring advice ("/12/") only works because of it."""
        comment = " ".join(
            ln.strip().lstrip("#").strip()
            for ln in "".join(cells()[4]["source"]).splitlines()
            if "path_filter=" in ln or ln.strip().startswith("# Case-blind")
            or ln.strip().startswith('# so "/12/"'))
        assert "/12/" in comment and "\\" in comment


# ──────────────────────────────────────────────────────── defect #29 ──
def _audit_item_names(tree: ast.AST) -> set[str]:
    """Names bound to a single :class:`FileAuditLog`, one hop deep.

    ``RESULT.audits`` is the root. A comprehension over it produces a *list*
    of audits, so ``skipped = [a for a in RESULT.audits if ...]`` makes
    ``skipped`` another audit list -- and ``for audit in skipped[:20]`` is
    where the attribute is finally read. One hop is enough for this notebook
    and keeps the rule legible; a second hop would need real dataflow.
    """
    def is_audit_list(node: ast.AST, lists: set[str]) -> bool:
        while isinstance(node, (ast.Subscript, ast.Starred)):
            node = node.value
        if isinstance(node, ast.Attribute) and node.attr == "audits":
            return True
        return isinstance(node, ast.Name) and node.id in lists

    lists: set[str] = set()
    for _ in range(2):                      # settle the one hop
        for node in ast.walk(tree):
            if isinstance(node, ast.Assign) and len(node.targets) == 1 \
                    and isinstance(node.targets[0], ast.Name) \
                    and isinstance(node.value, (ast.ListComp, ast.GeneratorExp)):
                if any(is_audit_list(g.iter, lists)
                       for g in node.value.generators):
                    lists.add(node.targets[0].id)

    items: set[str] = set()
    for node in ast.walk(tree):
        gens = []
        if isinstance(node, (ast.For, ast.AsyncFor)):
            gens = [(node.target, node.iter)]
        elif isinstance(node, (ast.ListComp, ast.SetComp, ast.GeneratorExp,
                               ast.DictComp)):
            gens = [(g.target, g.iter) for g in node.generators]
        for target, iterable in gens:
            if isinstance(target, ast.Name) and is_audit_list(iterable, lists):
                items.add(target.id)
    return items


class TestTheReportingCellsSurviveTheDefaults:
    """Defect #29. Both reporting cells broke on the notebook's own defaults.

    Found on 2026-09-30 by running it: the **last cell of the notebook** raised
    ``AttributeError: 'NoneType' object has no attribute 'audit_path'`` after a
    long redaction run, because ``audit`` defaults to ``None`` and
    ``RUNNER.audit_log`` is then ``None`` too. The configuration cell's comment
    said the audit *"defaults beside the output"* -- describing a fallback that
    ``_open_audit`` deliberately **removed**, because writing an audit carrying
    ``detected_pii`` into the output directory ships it to the recipient.

    Reading the cell for that turned up a second one. ``cell 23`` printed
    ``audit.error_message`` on the failure path, and ``FileAuditLog`` has no
    such field -- so the branch that exists to explain a failure raised
    ``AttributeError`` instead. It survived every run and the whole corpus
    validation because it is inside ``if skipped:`` and nothing had failed.

    ⚠️ **That is the shape to watch: a guard on the error path is only
    exercised when there is an error.** Both checks below are static for that
    reason -- waiting for a failing file to prove the failure branch works is
    how this lasted.
    """

    def test_no_cell_dereferences_audit_log_without_checking_it(self):
        for i, source in enumerate(code_cells()):
            tree = ast.parse(source)
            touches = [
                n for n in ast.walk(tree)
                if isinstance(n, ast.Attribute)
                and isinstance(n.value, ast.Attribute)
                and n.value.attr == "audit_log"
            ]
            if not touches:
                continue
            guarded = any(
                isinstance(n, ast.Compare)
                and any(isinstance(c, ast.Constant) and c.value is None
                        for c in n.comparators)
                and isinstance(n.left, ast.Attribute)
                and n.left.attr == "audit_log"
                for n in ast.walk(tree)
            )
            assert guarded, (
                f"code cell {i} reads through .audit_log without comparing it "
                f"to None first. audit_log is None whenever CFG.audit is unset, "
                f"which is the notebook's own default, so this raises "
                f"AttributeError at the end of a completed run."
            )

    def test_every_audit_attribute_the_notebook_reads_exists(self):
        fields = {f.name for f in dataclasses.fields(FileAuditLog)}
        fields |= {n for n in dir(FileAuditLog) if not n.startswith("_")}
        for i, source in enumerate(code_cells()):
            tree = ast.parse(source)
            names = _audit_item_names(tree)
            if not names:
                continue
            for node in ast.walk(tree):
                if isinstance(node, ast.Attribute) \
                        and isinstance(node.value, ast.Name) \
                        and node.value.id in names:
                    assert node.attr in fields, (
                        f"code cell {i} reads {node.value.id}.{node.attr}, and "
                        f"FileAuditLog has no such attribute. The failure path "
                        f"is the one place this is not exercised by a "
                        f"successful run -- it is 'errors', a list."
                    )

    def test_the_audit_field_does_not_promise_a_default_location(self):
        """The comment that caused it. ``_open_audit`` has no fallback.

        ⚠️ The first version of this test asked whether ``"no"`` and
        ``"default"`` appeared in the comment, and a mutation restoring
        *"defaults beside the output"* **survived it** -- ``"no"`` matches
        ``none``, ``nothing`` and ``not``, all of which are in the
        surrounding text. A substring that common is not a check. It now
        forbids the phrase by name and requires the correction by name.
        """
        comment = self._audit_comment().lower()
        for banned in ("defaults beside", "beside the output",
                       "defaults to the output"):
            assert banned not in comment, (
                f"the audit= comment says {banned!r}. _open_audit has no "
                f"fallback -- it returns None when cfg.audit is unset, and "
                f"the audit_dir-or-output_dir default was removed on purpose: "
                f"the file carries detected_pii and the output directory is "
                f"what travels to the recipient."
            )
        assert re.search(r"\bno\s+default\b", comment), (
            "the audit= comment must state that there is no default location, "
            "because leaving it None silently produces no audit log and the "
            "report step then has nothing to read."
        )

    @staticmethod
    def _audit_comment() -> str:
        """The ``audit=`` line and its continuation comments, as flat prose.

        ⚠️ Normalised to one line with the ``#`` markers stripped. A phrase
        wrapped across two comment lines reads as ``NO\\n  # default``, and
        ``#`` is not whitespace -- so ``\\bno\\s+default\\b`` cannot match it.
        Matching raw comment text for a phrase is how this test first passed
        against a notebook that said the opposite.
        """
        lines = "".join(cells()[4]["source"]).splitlines()
        start = next(i for i, ln in enumerate(lines)
                     if ln.lstrip().startswith("audit="))
        out = [lines[start]]
        for ln in lines[start + 1:]:
            if not ln.lstrip().startswith("#"):
                break
            out.append(ln)
        flat = " ".join(ln.lstrip().lstrip("#").strip() for ln in out)
        return re.sub(r"\s+", " ", flat)
