"""PDF pipeline 6-4 -- ``examples/review_pdfs.ipynb``, the PDF review's notebook.

The shape of ``test_configuration_notebook.py``, for the other pipeline.
``test_notebook_thinness.py`` already holds every live notebook to no
logic; this asks what decays:

  * **does its one config cell still name every setting?** A field added to
    ``PdfReviewConfig`` and not here makes "everything a run can be told is
    visible" false -- so the field list is compared, each named exactly
    once, at the dataclass's own default;
  * **do its imports resolve, and does the config cell build?**
  * **does it look before it runs?** preflight, then the plan and the
    census, then the run, in cell order;
  * **is the committed copy free of outputs and credentials?**
  * **does it print nothing identifying?** -- statically here, and by
    executing every cell with the real models
    (:func:`test_every_cell_runs_and_prints_nothing_identifying`, opt-in).
"""
from __future__ import annotations

import ast
import dataclasses
import importlib
import json
import pathlib
import re
import shutil

import pytest

import test_notebook_thinness as thinness
from deid_lab.pdf.config import PdfReviewConfig

NOTEBOOK = (pathlib.Path(__file__).resolve().parents[1]
            / "examples" / "review_pdfs.ipynb")

#: Fields the config cell sets from something other than their default: the
#: two placeholders and the environment.
NOT_AT_DEFAULT = {"review_dir", "input_path", "aws_access_key_id", "aws_secret_access_key"}


def cells() -> list:
    return json.loads(NOTEBOOK.read_text(encoding="utf-8-sig"))["cells"]


def code_cells() -> list:
    return ["".join(c["source"]) for c in cells() if c["cell_type"] == "code"]


def body() -> str:
    return thinness.notebook_code(NOTEBOOK)


def cell_containing(needle: str) -> int:
    """Index of the first code cell holding *needle* -- pass a call-shaped
    needle, as ``test_configuration_notebook`` explains, or the imports cell
    matches first."""
    for i, source in enumerate(code_cells()):
        if needle in source:
            return i
    pytest.fail(f"no code cell contains {needle!r}")


def config_calls() -> list:
    return [n for n in ast.walk(ast.parse(body()))
            if isinstance(n, ast.Call) and getattr(n.func, "id", None) == "PdfReviewConfig"]


def config_call() -> ast.Call:
    calls = config_calls()
    if not calls:
        pytest.fail("the notebook does not construct a PdfReviewConfig")
    return calls[0]


def fields() -> set:
    return {f.name for f in dataclasses.fields(PdfReviewConfig)}


# ───────────────────────────────────────────────────────────────────────────
class TestItExists:
    def test_the_notebook_is_there(self):
        assert NOTEBOOK.exists()

    def test_it_is_thin_with_no_excuse(self):
        assert NOTEBOOK.name not in thinness.ALLOWED_FOR_NOW
        assert thinness.unexcused_for(NOTEBOOK) == set()

    def test_it_defines_nothing_at_all(self):
        """No def, no class: ``TqdmPdfObserver`` is the progress renderer."""
        tree = ast.parse(body())
        assert not [n for n in ast.walk(tree)
                    if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))]

    def test_no_magics(self):
        """``test_dead_exports`` parses every cell as Python."""
        for i, source in enumerate(code_cells()):
            assert not [ln for ln in source.splitlines() if re.match(r"\s*[!%]", ln)], i
            ast.parse(source)


class TestItIsTheSourceOfTruthForConfiguration:
    def test_the_config_cell_names_every_field(self):
        named = {kw.arg for kw in config_call().keywords}
        missing = sorted(fields() - named)
        assert not missing, (
            f"PdfReviewConfig has {missing} and the notebook does not set them; add "
            f"them to the configuration cell, with a comment saying what they do")

    def test_each_field_exactly_once(self):
        named = [kw.arg for kw in config_call().keywords]
        assert len(named) == len(set(named)), sorted(n for n in named if named.count(n) > 1)

    def test_it_invents_no_field(self):
        named = {kw.arg for kw in config_call().keywords}
        assert not sorted(named - fields())

    def test_there_is_exactly_one_config_cell(self):
        assert len(config_calls()) == 1

    def test_every_value_is_the_default(self):
        """The cell shows the defaults; a value restated wrongly would run a
        different review than the command line's with no flags."""
        namespace = self._built()
        cfg = namespace["CFG"]
        for f in dataclasses.fields(PdfReviewConfig):
            if f.name in NOT_AT_DEFAULT:
                continue
            assert getattr(cfg, f.name) == f.default, f.name

    def test_the_placeholders_are_beside_the_config(self):
        source = code_cells()[cell_containing("CFG = PdfReviewConfig(")]
        keywords = {kw.arg: kw.value for kw in config_call().keywords}
        assert getattr(keywords["review_dir"], "id", None) == "REVIEW_DIR"
        assert getattr(keywords["input_path"], "id", None) == "INPUT"
        assert re.search(r"^REVIEW_DIR = ", source, re.MULTILINE)
        assert re.search(r"^INPUT = ", source, re.MULTILINE)

    @staticmethod
    def _built() -> dict:
        namespace: dict = {}
        exec(code_cells()[cell_containing("from deid_lab.pdf.config import")], namespace)
        exec(code_cells()[cell_containing("CFG = PdfReviewConfig(")], namespace)
        return namespace


class TestItRuns:
    def test_every_imported_name_resolves(self):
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

    def test_the_configuration_cell_builds_a_config(self):
        cfg = TestItIsTheSourceOfTruthForConfiguration._built()["CFG"]
        assert isinstance(cfg, PdfReviewConfig)

    def test_the_prediction_is_the_commands(self):
        """"Before scanning" is :func:`deid_lab.pdf.command.predict`, not a
        cell's own reading of the outcome rules."""
        assert "from deid_lab.pdf.command import predict" in code_cells()[0]
        assert cell_containing("predict(CFG, CENSUS") > 0

    def test_the_run_draws_a_bar(self):
        assert "PdfReviewRunner(CFG, observer=TqdmPdfObserver())" in body()


class TestItLooksBeforeItRuns:
    def test_preflight_precedes_the_plan(self):
        assert cell_containing("CFG.validate()") < cell_containing("RUNNER.discover()")

    def test_the_census_is_checked_before_the_run(self):
        assert cell_containing("CFG.validate(census=CENSUS)") < cell_containing("RUNNER.run(")

    def test_the_run_honours_the_preflight(self):
        """``strict`` is the run's setting, and the runner itself refuses
        only three checks: the run cell asks ``run_stoppers`` first."""
        source = code_cells()[cell_containing("RUNNER.run(")]
        assert "CFG.run_stoppers(REPORT)" in source, "the run cell starts without asking"
        assert source.index("CFG.run_stoppers(REPORT)") < source.index("RUNNER.run(")

    def test_the_run_is_given_the_census(self):
        assert "RUNNER.run(PLAN, census=CENSUS)" in body()


class TestItShowsNothingIdentifying:
    """Counts, states, check IDs, the run ID and the run's own file names."""

    @pytest.mark.parametrize("module", ["matplotlib", "PIL", "IPython", "cv2"])
    def test_no_page_image_is_displayed(self, module):
        """Decision 4 (2026-11-06): file names, never the pictures."""
        for node in ast.walk(ast.parse(body())):
            if isinstance(node, ast.Import):
                assert not any(a.name.split(".")[0] == module for a in node.names)
            elif isinstance(node, ast.ImportFrom) and node.module:
                assert node.module.split(".")[0] != module

    def test_no_print_names_the_input_or_the_review_folder(self):
        for node in ast.walk(ast.parse(body())):
            if not (isinstance(node, ast.Call) and getattr(node.func, "id", None) == "print"):
                continue
            used = {n.id for n in ast.walk(node) if isinstance(n, ast.Name)}
            read = {n.attr for n in ast.walk(node) if isinstance(n, ast.Attribute)}
            assert not used & {"INPUT", "REVIEW_DIR", "IMAGES"}, ast.unparse(node)
            assert not read & {"keys", "units", "input_path", "review_dir", "identity"}, \
                ast.unparse(node)
            assert "identity" not in ast.unparse(node)


class TestTheCommittedCopyCarriesNothing:
    def test_no_cell_has_stored_output(self):
        assert not [i for i, c in enumerate(cells()) if c.get("outputs")]

    def test_no_cell_has_an_execution_count(self):
        assert all(c.get("execution_count") is None
                   for c in cells() if c["cell_type"] == "code")

    def test_the_credentials_come_from_the_environment(self):
        source = code_cells()[cell_containing("CFG = PdfReviewConfig(")]
        for field_name in ("aws_access_key_id", "aws_secret_access_key"):
            line = next(text for text in source.splitlines() if field_name in text)
            assert "os.environ" in line, field_name

    def test_it_warns_about_clearing_outputs_first_and_last(self):
        texts = ["".join(c["source"]) for c in cells()]
        assert "Clear all outputs" in texts[1]
        assert "Clear all outputs" in texts[-1]

    def test_it_says_the_review_folder_is_phi(self):
        warning = "".join(cells()[1]["source"])
        assert "PHI" in warning and "REVIEW_DIR" in warning and "git" in warning

    def test_it_says_a_clean_document_is_not_assurance(self):
        whole = "\n".join("".join(c["source"]) for c in cells()).lower()
        assert "nothing was found" in whole and "nothing is there" in whole


# ───────────────────────────────────────────── every cell, the real models ──
#: A small part of the synthetic set: a page image and a text layer with
#: planted PII, annotations, and one that will not open.
FILES = ("s1_baseline.pdf", "s4_text_layer.pdf", "s6_annotations.pdf", "s9_truncated.pdf")


def _planted_texts(entry) -> set:
    """Every ``text`` the generator planted in *entry*, at any depth -- not
    the decoys, which are not PII and may be any common word."""
    found = set()
    if isinstance(entry, dict) and entry.get("kind") == "decoy":
        return found
    if isinstance(entry, dict):
        for key, value in entry.items():
            if key == "text" and isinstance(value, str):
                found.add(value)
            else:
                found |= _planted_texts(value)
    elif isinstance(entry, list):
        for value in entry:
            found |= _planted_texts(value)
    return found


@pytest.mark.models
def test_every_cell_runs_and_prints_nothing_identifying(tmp_path, capfd):
    """Every code cell, in order, in this process, with the real models, on
    a folder whose name reveals a patient -- the config cell's two
    placeholders replaced and page images on. What the cells printed (and
    the bar drew, and anything logged) holds no path, no input file name
    and no planted PII text."""
    import importlib.util

    if importlib.util.find_spec("paddleocr") is None:
        pytest.skip("PaddleOCR is not installed")
    import pdf_synth

    built = tmp_path / "built"
    manifest = pdf_synth.build_corpus(built, seed=0, profile="small")
    source = tmp_path / "Patient_Jane_Doe_batch"
    source.mkdir()
    for name in FILES:
        shutil.copy2(built / name, source / name)
    review = tmp_path / "Review_Jane_Doe"

    sources = code_cells()
    config = cell_containing("CFG = PdfReviewConfig(")
    edited = sources[config]
    for old, new in ((r'REVIEW_DIR = r"C:\path\to\review-folder"', f"REVIEW_DIR = {str(review)!r}"),
                     (r'INPUT = r"C:\path\to\the\pdfs"', f"INPUT = {str(source)!r}"),
                     ("write_page_images=False,", "write_page_images=True,")):
        assert edited.count(old) == 1, old
        edited = edited.replace(old, new)
    sources[config] = edited

    namespace: dict = {}
    capfd.readouterr()
    for index, cell in enumerate(sources):
        exec(compile(cell, f"review_pdfs.ipynb[{index}]", "exec"), namespace)
    out, err = capfd.readouterr()
    printed = out + err

    result = namespace["RESULT"]
    assert result is not None, out
    assert result.documents >= len(FILES) and result.pages_scanned > 0
    assert result.artifacts["page_images"] in out
    assert re.search(r"_page_images/\d+_p\d+\.png", out), "no page image named"
    assert "documents by outcome:" in out and "why not complete:" in out
    assert f"run ID: {result.run_id}" in out

    names = {str(source), source.name, str(review), review.name, str(tmp_path), "Jane"}
    for name in FILES:
        names |= {name, name.rsplit(".", 1)[0]}
    planted = set()
    for doc in manifest["documents"]:
        if doc["file"] in FILES:
            planted |= _planted_texts(doc)
    for needle in names | {t for t in planted if len(t) > 3}:
        assert needle not in printed, needle
