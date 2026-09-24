"""Phase 7a -- a notebook holds configuration, not logic.

The governing principle of this project: **the backend owns all behaviour**.
A notebook is a way to execute the library outside a terminal -- configuration,
invocation and display. Logic found in one is *evidence of a backend defect*,
not code to promote.

This is that principle as a test, so it stops being something to remember.
Each failure names a backend gap rather than a style violation:

``imports:boto3``            the notebook is doing its own S3 work.
                             ``DeidRunner.discover`` and ``probe_s3_keys`` exist.
``imports:concurrent.futures`` its own parallelism, around a library that owns
                             the job loop.
``imports:tempfile``         its own staging, around ``ArchiveHandler``.
``defines-functions``        any ``def`` at all. Configuration needs none.
``defines-classes``          more than one ``class``. One is allowed, for a
                             progress renderer -- ``RunObserver`` is a
                             ``Protocol``, so the class needs no import and no
                             base class, which is exactly why display may stay.
``private-import``           reaching past the public surface. Already **0**
                             across every notebook, cleared in 2i.
``logging-plumbing``         ``setLevel`` / ``addHandler`` / ``.handlers``.
                             ``configure_logging`` is the supported entry.

Why an allow-list rather than a clean sheet
-------------------------------------------
All twelve current notebooks fail this, by **46 violations**. They are being
retired: one new notebook becomes the source of truth for configuring the
pipeline, and the rest are archived. Writing the guard *first* is what makes
that list shrink visibly instead of being re-litigated per notebook.

⚠️ **The allow-list is a retirement list, not a standard.** Nothing may be
added to it. A notebook moved under ``examples/archive/`` leaves this check
entirely, so 7j's archiving empties the list by moving files rather than by
editing this one.

⚠️ Read code cells with ``utf-8-sig``: two of these notebooks carry a BOM, and
``json.loads`` on ``utf-8`` raises rather than failing a check -- an error that
reads as a broken test rather than a broken notebook.
"""
from __future__ import annotations

import ast
import json
import pathlib
import re

import pytest

EXAMPLES = pathlib.Path(__file__).resolve().parents[1] / "examples"

#: Notebooks under these directories are retired and not checked.
ARCHIVE_DIRS = {"archive", "legacy", "retired"}

#: A leading ``!pip`` or ``%matplotlib`` is IPython, not Python. Blanked rather
#: than dropped so reported line numbers still line up with the cell.
_MAGIC = re.compile(r"^\s*[!%]")

_SELF_CONTAINED = ("boto3", "concurrent.futures", "tempfile")
_LOGGING_PLUMBING = {"setLevel", "addHandler", "removeHandler", "handlers"}


def notebook_code(path: pathlib.Path) -> str:
    """Every code cell of *path*, concatenated, with magics blanked."""
    nb = json.loads(path.read_text(encoding="utf-8-sig"))
    source = "\n".join(
        "".join(cell["source"])
        for cell in nb["cells"] if cell["cell_type"] == "code"
    )
    return "\n".join("" if _MAGIC.match(l) else l for l in source.splitlines())


def violations(body: str) -> set[str]:
    """Which checks *body* fails. Empty means thin."""
    try:
        tree = ast.parse(body)
    except SyntaxError:
        return {"unparseable"}

    found: set[str] = set()
    modules: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                modules.add(alias.name)
                modules.add(alias.name.split(".")[0])
        elif isinstance(node, ast.ImportFrom) and node.module:
            modules.add(node.module)
            modules.add(node.module.split(".")[0])
            if node.module.startswith("deid_lab") and any(
                    a.name.startswith("_") for a in node.names):
                found.add("private-import")
        elif isinstance(node, ast.Attribute) and node.attr in _LOGGING_PLUMBING:
            found.add("logging-plumbing")

    found.update(f"imports:{m}" for m in _SELF_CONTAINED if m in modules)

    if any(isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))
           for n in ast.walk(tree)):
        found.add("defines-functions")
    if sum(isinstance(n, ast.ClassDef) for n in ast.walk(tree)) > 1:
        found.add("defines-classes")
    return found


def unexcused(actual: set[str], allowed: set[str]) -> set[str]:
    """What a notebook does that it is not excused for. Non-empty fails.

    Factored out and tested on constructed inputs rather than left inline.
    Today every notebook's violations *equal* its allow-list, so both this
    and :func:`stale` return empty on the real corpus and the direction of
    the subtraction is unobservable -- two mutations that reversed them
    survived. The corpus cannot exercise a ratchet it is already balanced on.
    """
    return actual - allowed


def stale(actual: set[str], allowed: set[str]) -> set[str]:
    """Excuses a notebook no longer needs. Non-empty fails, so ground is kept."""
    return allowed - actual


def unexcused_for(path: pathlib.Path, allowed: set[str] | None = None) -> set[str]:
    """What *path* does that its retirement entry does not cover.

    The composition lives here rather than inline in the test so a synthetic
    notebook can drive it. Inline, swapping :func:`unexcused` for
    :func:`stale` survived a mutation: over the real corpus both are empty,
    so the call site was the one part of the ratchet nothing could observe.
    """
    if allowed is None:
        allowed = ALLOWED_FOR_NOW.get(path.name, set())
    return unexcused(violations(notebook_code(path)), allowed)


def live_notebooks() -> list[pathlib.Path]:
    return sorted(
        p for p in EXAMPLES.rglob("*.ipynb")
        if not ARCHIVE_DIRS & set(p.relative_to(EXAMPLES).parts[:-1])
    )


# ───────────────────────────────────────────────────────────────────────────
# The retirement list. Measured, not guessed. It may only shrink.
# ───────────────────────────────────────────────────────────────────────────
ALLOWED_FOR_NOW: dict[str, set[str]] = {
    "cloud_parallel_example.ipynb": {
        "defines-functions", "imports:boto3", "imports:concurrent.futures",
        "imports:tempfile",
    },
    "count_deid_dicoms.ipynb": {"defines-functions", "imports:boto3"},
    "dicom_header_review.ipynb": {
        "defines-functions", "imports:boto3", "imports:concurrent.futures",
        "imports:tempfile",
    },
    "inspect_cow_files.ipynb": {"imports:boto3"},
    "jupyter_pipeline_debugging.ipynb": {
        "defines-classes", "defines-functions", "logging-plumbing",
    },
    "MDS_PDF_scanning.ipynb": {
        "defines-functions", "imports:boto3", "logging-plumbing",
    },
    "single_frame_manual_redaction.ipynb": {
        "defines-functions", "imports:boto3", "imports:concurrent.futures",
        "logging-plumbing",
    },
    "Testing_agentic_ai_deid_lab_pixel_complete.ipynb": {
        "defines-classes", "defines-functions", "imports:boto3",
        "imports:concurrent.futures", "imports:tempfile",
    },
    "Testing_agentic_ai_deID_lab_redaction_archives.ipynb": {
        "defines-classes", "defines-functions", "imports:boto3",
        "imports:tempfile", "logging-plumbing",
    },
    "Testing_agentic_ai_deID_lab_redaction_direct_dicom.ipynb": {
        "defines-classes", "defines-functions", "imports:boto3",
        "imports:tempfile", "logging-plumbing",
    },
    "Testing_agentic_ai_deID_lab_scanning_archives.ipynb": {
        "defines-classes", "defines-functions", "imports:boto3",
        "imports:tempfile", "logging-plumbing",
    },
    "Testing_agentic_ai_deID_lab_scanning_direct_dicom.ipynb": {
        "defines-classes", "defines-functions", "imports:boto3",
        "imports:tempfile", "logging-plumbing",
    },
}

#: What the list costs today. 7i adds a notebook that must not raise it;
#: 7j archives the twelve and takes it to zero.
TOTAL_ALLOWED = 46


# ───────────────────────────────────────────────────────────────────────────
class TestEveryLiveNotebookIsThin:
    @pytest.mark.parametrize(
        "path", live_notebooks(), ids=lambda p: p.name)
    def test_it_breaks_no_rule_it_is_not_excused_from(self, path):
        broken = unexcused_for(path)
        assert not broken, (
            f"{path.name} fails {sorted(broken)}.\n"
            f"Each of these names a backend gap. Close the gap; do not add "
            f"the notebook to ALLOWED_FOR_NOW, which is a retirement list."
        )


class TestTheRetirementListOnlyShrinks:
    """A stale entry is how an allow-list becomes permanent."""

    @pytest.mark.parametrize("name", sorted(ALLOWED_FOR_NOW))
    def test_every_excused_notebook_still_exists(self, name):
        assert (EXAMPLES / name).exists() or any(
            p.name == name for p in EXAMPLES.rglob("*.ipynb")
        ), f"{name} is gone; delete its ALLOWED_FOR_NOW entry"

    @pytest.mark.parametrize("name", sorted(ALLOWED_FOR_NOW))
    def test_no_excuse_is_stale(self, name):
        matches = [p for p in live_notebooks() if p.name == name]
        if not matches:
            pytest.skip(f"{name} is archived; its entry can go")
        actual = violations(notebook_code(matches[0]))
        gone = stale(actual, ALLOWED_FOR_NOW[name])
        assert not gone, (
            f"{name} no longer does {sorted(gone)} -- remove it from "
            f"ALLOWED_FOR_NOW so the guard keeps the ground it gained"
        )

    def test_the_total_is_pinned(self):
        """One number for the phase. It may fall; it may not rise."""
        assert sum(len(v) for v in ALLOWED_FOR_NOW.values()) == TOTAL_ALLOWED

    def test_nothing_is_excused_that_is_not_a_real_check(self):
        known = {f"imports:{m}" for m in _SELF_CONTAINED} | {
            "defines-functions", "defines-classes", "private-import",
            "logging-plumbing", "unparseable",
        }
        for name, excused in ALLOWED_FOR_NOW.items():
            assert excused <= known, f"{name} excuses an unknown check"


class TestTheRatchetItself:
    """Tested on constructed sets, because the corpus cannot exercise it.

    Every notebook's violations currently *equal* its allow-list, so both
    subtractions are empty over the real files and reversing either one
    changes nothing. Two mutations proved that: the guard could not
    demonstrate it would catch a notebook that gained a violation, which is
    its entire job.
    """

    def test_a_new_violation_is_not_excused_by_an_unrelated_entry(self):
        assert unexcused({"imports:boto3", "defines-functions"},
                         {"defines-functions"}) == {"imports:boto3"}

    def test_an_exact_match_passes(self):
        assert unexcused({"imports:boto3"}, {"imports:boto3"}) == set()

    def test_a_thin_notebook_with_a_generous_list_still_passes(self):
        assert unexcused(set(), {"imports:boto3"}) == set()

    def test_an_unexcused_notebook_fails_on_everything(self):
        assert unexcused({"imports:tempfile"}, set()) == {"imports:tempfile"}

    def test_stale_is_the_other_direction(self):
        assert stale({"imports:boto3"}, {"imports:boto3", "defines-classes"}) \
            == {"defines-classes"}

    def test_stale_is_empty_when_the_notebook_still_does_it(self):
        assert stale({"imports:boto3"}, {"imports:boto3"}) == set()

    def test_the_two_are_not_the_same_function(self):
        """The mutation that survived swapped one for the other."""
        actual, allowed = {"imports:boto3"}, {"defines-functions"}
        assert unexcused(actual, allowed) != stale(actual, allowed)

    def test_a_live_notebook_that_gains_a_violation_fails(self, tmp_path,
                                                          monkeypatch):
        """End to end, through the real check rather than the helper."""
        import test_notebook_thinness as mod

        root = tmp_path / "examples"
        root.mkdir()
        nb = {"cells": [{"cell_type": "code", "source": ["import boto3\n"]}]}
        (root / "new.ipynb").write_text(json.dumps(nb), encoding="utf-8")
        monkeypatch.setattr(mod, "EXAMPLES", root)

        path = mod.live_notebooks()[0]
        assert mod.unexcused_for(path) == {"imports:boto3"}, (
            "a notebook not on the retirement list must fail"
        )

    def test_the_same_notebook_passes_once_it_is_excused(self, tmp_path,
                                                         monkeypatch):
        """The other half, so the check is not just 'always fails'."""
        import test_notebook_thinness as mod

        root = tmp_path / "examples"
        root.mkdir()
        nb = {"cells": [{"cell_type": "code", "source": ["import boto3\n"]}]}
        (root / "new.ipynb").write_text(json.dumps(nb), encoding="utf-8")
        monkeypatch.setattr(mod, "EXAMPLES", root)

        path = mod.live_notebooks()[0]
        assert mod.unexcused_for(path, {"imports:boto3"}) == set()


class TestArchivingRemovesANotebookFromTheGuard:
    """7j archives by moving files, not by editing this one."""

    def test_an_archived_notebook_is_not_collected(self, tmp_path, monkeypatch):
        import test_notebook_thinness as mod

        root = tmp_path / "examples"
        (root / "archive").mkdir(parents=True)
        (root / "live.ipynb").write_text("{\"cells\": []}", encoding="utf-8")
        (root / "archive" / "old.ipynb").write_text("{\"cells\": []}",
                                                    encoding="utf-8")
        monkeypatch.setattr(mod, "EXAMPLES", root)

        assert [p.name for p in mod.live_notebooks()] == ["live.ipynb"]


class TestTheChecksThemselves:
    """The guard is only as good as what it can see."""

    @pytest.mark.parametrize("body,expected", [
        ("import boto3", "imports:boto3"),
        ("from boto3.session import Session", "imports:boto3"),
        ("import concurrent.futures", "imports:concurrent.futures"),
        ("from concurrent.futures import ThreadPoolExecutor",
         "imports:concurrent.futures"),
        ("import tempfile", "imports:tempfile"),
        ("def helper():\n    pass", "defines-functions"),
        ("async def helper():\n    pass", "defines-functions"),
        ("logging.getLogger().setLevel(10)", "logging-plumbing"),
        ("logger.addHandler(h)", "logging-plumbing"),
        ("root.handlers = []", "logging-plumbing"),
        ("from deid_lab.cli import _list_s3_objects", "private-import"),
    ])
    def test_each_check_fires(self, body, expected):
        assert expected in violations(body)

    def test_one_class_is_allowed_and_two_are_not(self):
        """A progress renderer is display, which is the notebook's job."""
        assert "defines-classes" not in violations("class Progress:\n    x = 1")
        assert "defines-classes" in violations(
            "class A:\n    x = 1\nclass B:\n    y = 2")

    @pytest.mark.parametrize("body", [
        "CONFIG = {'a': 1}",
        "from deid_lab.runner.config import RunConfig",
        "cfg = RunConfig(recipe_path='r.dicom')",
        "import deid_lab",
        "print('done')",
    ])
    def test_configuration_is_not_a_violation(self, body):
        assert violations(body) == set()

    def test_a_magic_line_does_not_break_the_parse(self):
        """``!pip install`` is not Python and must not read as unparseable."""
        nb_like = "!pip install pydicom\n%matplotlib inline\nCONFIG = 1"
        blanked = "\n".join(
            "" if _MAGIC.match(l) else l for l in nb_like.splitlines())
        assert violations(blanked) == set()

    def test_unparseable_is_reported_rather_than_raised(self):
        assert violations("def (:") == {"unparseable"}


class TestNotebooksAreReadableAtAll:
    """Two carry a UTF-8 BOM. ``utf-8`` raises on them; ``utf-8-sig`` does not."""

    @pytest.mark.parametrize(
        "path", live_notebooks(), ids=lambda p: p.name)
    def test_the_code_cells_can_be_read(self, path):
        notebook_code(path)
