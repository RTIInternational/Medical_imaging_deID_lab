"""Phase 9c -- nothing ships that nothing calls.

The Phase 4 risk table asked for "a dead-public-function sweep (exported,
tested, zero internal callers -- ``evaluate_and_draw`` is one)" and it was
never written. This is it, as a test rather than a tool, in the shape
``test_notebook_thinness.py`` established: an allow-list that may only shrink,
every entry carrying the reason it is there.

**The dangerous finding is not "uncalled" -- it is "tested but uncalled".** A
symbol nobody references at all is obviously dead. A symbol with twenty
passing tests and no callers looks maintained, and that is how bug #15 hid for
three phases: ``evaluate_and_draw``'s docstring named ``DICOMProcessor`` as its
caller, ``DICOMProcessor`` reimplemented it inline and dropped an argument, and
bug #11's fix landed in the tested copy while production ran the defect.

⚠️ **Three ways this sweep can lie, all of them found by running it.**

1. *Counting words instead of code.* The first version scored
   ``evaluate_and_draw`` as live on one ``__init__`` re-export and two
   docstring mentions. References are counted from the AST now, imports
   excluded, and re-exports counted separately -- putting a name in
   ``__init__.py`` keeps it importable and makes nothing call it.
2. *A source it cannot read.* The first version joined a notebook's cells into
   one string and parsed that. Thirteen cells that each parse cleanly do not
   concatenate into valid Python -- ``configure_and_run.ipynb`` failed at line
   139 -- and the ``except SyntaxError: return []`` turned that into "every
   function this notebook calls is dead". Six live ones were reported.
   **Parse per cell.**

   Two *archived* notebooks additionally carry a **UTF-8 BOM**, which
   ``json.loads`` refuses after a plain ``utf-8`` read, hence ``utf-8-sig``.
   That one is cosmetic here because the archive is exempt; the concatenation
   bug is the one that produced wrong answers, and
   :class:`TestTheSweepCanSeeEverything` guards it.
3. *A heuristic that sounds good.* A "docstring names a caller that does not
   call it" check looked 3-for-3 and produced 53 hits of which roughly 50 were
   noise, because a docstring naming a *callee* or a *type* is
   indistinguishable from one naming a caller. Not kept, and recorded here so
   it is not proposed again.
"""

from __future__ import annotations

import ast
import json
import pathlib

import pytest

PKG_ROOT = pathlib.Path(__file__).resolve().parents[1]
PACKAGE = PKG_ROOT / "deid_lab"

#: Dunders are protocol, not API a caller names.
SKIP = {"__init__", "__post_init__", "__repr__", "__str__", "__eq__", "__hash__"}

#: Notebooks that are retired and may hold IPython magics rather than Python.
#: Nothing live is allowed to be unreadable -- see TestTheSweepCanSeeEverything.
ARCHIVE = "examples/archive/"

#: Public names with no caller that are **correct** to keep, and why.
#:
#: This list may only shrink. Adding to it needs the same justification as any
#: of these: a caller exists, it is simply not one the AST can see.
ALLOWED: dict[str, str] = {
    "convert": (
        "click's ParamType.convert, called by click when parsing an option"
    ),
    "RunObserver": (
        "a typing.Protocol. Structural, not nominal -- a notebook cell "
        "satisfies it by having the methods, with no import and no base "
        "class, which is the entire point. 'No code names it' is the design."
    ),
    "pre_transition_frames": (
        "read as a string key, config.get('pre_transition_frames', ...) in "
        "frames.transitions_and_margin, so no identifier reference exists to "
        "count. It is also a RunConfig field and a --smart-sampling-config key."
    ),
}


#: Where the command line's entry points live (PDF pipeline 6-3). A
#: function in this module decorated ``@cli.command(...)`` is called by
#: click through the group, a caller the AST cannot see -- ``scan`` and
#: ``redact`` sat in :data:`ALLOWED` for that reason, and ``pdf_review``
#: would have joined them. ⚠️ Narrow on purpose: this one module, and this
#: one group's decorator; any other ``.command`` is not an entry point.
ENTRY_MODULE = "cli.py"
ENTRY_GROUP = "cli"


# ─────────────────────────────────────────────────────────────── the sweep ──
def _is_cli_command(node: ast.AST) -> bool:
    """``@cli.command`` or ``@cli.command(...)``, and nothing else."""
    for dec in getattr(node, "decorator_list", []):
        target = dec.func if isinstance(dec, ast.Call) else dec
        if (isinstance(target, ast.Attribute) and target.attr == "command"
                and isinstance(target.value, ast.Name) and target.value.id == ENTRY_GROUP):
            return True
    return False


def _entry_points() -> set[str]:
    """The top-level functions of :data:`ENTRY_MODULE` click registers."""
    path = PACKAGE / ENTRY_MODULE
    if not path.exists():
        return set()
    return {node.name for node in ast.parse(path.read_text(encoding="utf-8")).body
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
            and _is_cli_command(node)}


class _Uses(ast.NodeVisitor):
    """Names loaded in code. Imports are not uses; docstrings are not code."""

    def __init__(self) -> None:
        self.names: list[str] = []

    def visit_Import(self, node):      # noqa: N802
        pass

    def visit_ImportFrom(self, node):  # noqa: N802
        pass

    def visit_Name(self, node):        # noqa: N802
        self.names.append(node.id)

    def visit_Attribute(self, node):   # noqa: N802
        self.names.append(node.attr)
        self.generic_visit(node)

    def visit_keyword(self, node):     # noqa: N802
        if node.arg:
            self.names.append(node.arg)
        self.generic_visit(node)


def _py_files(*roots: pathlib.Path):
    for root in roots:
        if not root.exists():
            continue
        for path in sorted(root.rglob("*.py")):
            if "__pycache__" not in path.parts and ".venv" not in path.parts:
                yield path


def _notebook_cells(root: pathlib.Path):
    """(origin, source) per code cell, plus whatever could not be read.

    Read with ``utf-8-sig``: the live notebook carries a BOM. Parsed per cell
    so one ``!pip install`` costs one cell rather than the file.
    """
    cells, unreadable = [], []
    if not root.exists():
        return cells, unreadable
    for path in sorted(root.rglob("*.ipynb")):
        if ".ipynb_checkpoints" in path.parts:
            continue
        rel = path.relative_to(PKG_ROOT).as_posix()
        try:
            notebook = json.loads(path.read_text(encoding="utf-8-sig"))
        except Exception as exc:  # noqa: BLE001 -- reported, never swallowed
            unreadable.append((rel, str(exc)))
            continue
        for index, cell in enumerate(notebook.get("cells", [])):
            if cell.get("cell_type") == "code":
                cells.append((f"{rel}[{index}]", "".join(cell.get("source", []))))
    return cells, unreadable


def _definitions() -> dict[str, str]:
    """Public name -> ``module:line``, including parameters of public functions."""
    found: dict[str, str] = {}

    def record(name: str, path: str, lineno: int) -> None:
        if not name.startswith("_") and name not in SKIP:
            found.setdefault(name, f"{path}:{lineno}")

    def params(fn: ast.AST, path: str) -> None:
        args = fn.args  # type: ignore[attr-defined]
        for arg in [*args.posonlyargs, *args.args, *args.kwonlyargs]:
            if arg.arg not in ("self", "cls"):
                record(arg.arg, path, arg.lineno)

    for file in _py_files(PACKAGE):
        rel = file.relative_to(PKG_ROOT).as_posix()
        for node in ast.parse(file.read_text(encoding="utf-8")).body:
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                record(node.name, rel, node.lineno)
                params(node, rel)
            elif isinstance(node, ast.ClassDef):
                record(node.name, rel, node.lineno)
                for sub in node.body:
                    if isinstance(sub, (ast.FunctionDef, ast.AsyncFunctionDef)):
                        record(sub.name, rel, sub.lineno)
                        if not sub.name.startswith("_"):
                            params(sub, rel)
            elif isinstance(node, (ast.Assign, ast.AnnAssign)):
                # Annotated constants were invisible to the frozen-API harness
                # until 6d. Same trap, so both forms are collected.
                targets = ([node.target] if isinstance(node, ast.AnnAssign)
                           else node.targets)
                for target in targets:
                    if isinstance(target, ast.Name) and target.id.isupper():
                        record(target.id, rel, target.lineno)
    return found


def _count(sources, skip_init: bool):
    counts: dict[str, int] = {}
    unparsed: list[tuple[str, str]] = []
    for origin, text in sources:
        if skip_init and origin.endswith("__init__.py"):
            continue  # a re-export is not a call
        try:
            tree = ast.parse(text)
        except SyntaxError as exc:
            unparsed.append((origin, f"line {exc.lineno}: {exc.msg}"))
            continue
        visitor = _Uses()
        visitor.visit(tree)
        for name in visitor.names:
            counts[name] = counts.get(name, 0) + 1
    return counts, unparsed


def sweep():
    """(uncalled, tested_but_uncalled, unreadable) -- each name -> where."""
    definitions = _definitions()

    def read(paths):
        return [(p.relative_to(PKG_ROOT).as_posix(), p.read_text(encoding="utf-8"))
                for p in paths]

    notebook_cells, unreadable = _notebook_cells(PKG_ROOT / "examples")
    package, bad_pkg = _count(read(_py_files(PACKAGE)), skip_init=True)
    surface, bad_srf = _count(
        read(_py_files(PKG_ROOT / "tools")) + notebook_cells, skip_init=False)
    tests, bad_tst = _count(read(_py_files(PKG_ROOT / "tests")), skip_init=False)

    uncalled, tested_only = {}, {}
    entry_points = _entry_points()
    for name, where in definitions.items():
        if package.get(name, 0) or surface.get(name, 0) or name in entry_points:
            continue
        (tested_only if tests.get(name, 0) else uncalled)[name] = where
    return uncalled, tested_only, unreadable + bad_pkg + bad_srf + bad_tst


# ──────────────────────────────────────────────────────────────── the tests ──
class TestTheSweepCanSeeEverything:
    """A source it cannot read makes everything that source calls look dead.

    Not hypothetical: the first version of this sweep concatenated a
    notebook's cells and parsed the result, ``configure_and_run.ipynb`` failed
    at line 139, and six live functions were reported as uncalled.
    """

    def test_no_live_source_is_unreadable(self):
        _uncalled, _tested, problems = sweep()
        live = [(where, why) for where, why in problems if ARCHIVE not in where]
        assert not live, (
            f"the sweep could not read {live} -- every symbol these call would "
            "be reported dead"
        )

    def test_every_cell_of_the_live_notebook_parses(self):
        """The property that actually failed, stated directly.

        ⚠️ This is what per-cell parsing buys, and it is not the same as "the
        file is readable": each of these 13 cells is valid Python and their
        concatenation is not, because nothing separates the last line of one
        from the first line of the next. Assert on the cells.
        """
        cells, unreadable = _notebook_cells(PKG_ROOT / "examples")
        assert not [u for u in unreadable if ARCHIVE not in u[0]]

        live = [(o, s) for o, s in cells if "configure_and_run" in o]
        assert len(live) >= 10, f"expected the notebook's code cells, got {len(live)}"
        for origin, source in live:
            try:
                ast.parse(source)
            except SyntaxError as exc:
                pytest.fail(f"{origin} line {exc.lineno}: {exc.msg}")

    def test_the_notebook_contributes_references(self):
        """And that reading it changes the answer.

        ``survey_headers``, ``tags_from_recipe`` and ``values_by_tag`` are
        called from the notebook and from nowhere else. If the sweep stops
        seeing it, they reappear as dead -- which is exactly what happened.
        """
        uncalled, tested, _problems = sweep()
        for name in ("survey_headers", "tags_from_recipe", "values_by_tag"):
            assert name not in uncalled and name not in tested, (
                f"{name} is reported uncalled -- the sweep has lost sight of "
                "the notebook"
            )

    def test_definitions_were_actually_collected(self):
        """Otherwise "nothing is dead" is true of an empty sweep."""
        assert len(_definitions()) > 400


class TestNothingShipsThatNothingCalls:

    def test_no_unexpected_uncalled_symbol(self):
        uncalled, _tested, _problems = sweep()
        surprises = {n: w for n, w in uncalled.items() if n not in ALLOWED}
        assert not surprises, (
            "public and called by nothing at all: "
            + ", ".join(f"{n} ({w})" for n, w in sorted(surprises.items()))
        )

    def test_no_unexpected_tested_but_uncalled_symbol(self):
        """The shape bug #15 hid in: tests pass, production never arrives."""
        _uncalled, tested, _problems = sweep()
        surprises = {n: w for n, w in tested.items() if n not in ALLOWED}
        assert not surprises, (
            "tested and called by nothing -- delete it, or wire it up: "
            + ", ".join(f"{n} ({w})" for n, w in sorted(surprises.items()))
        )


class TestTheListOnlyShrinks:
    """An allow-list nobody prunes becomes a list of everything."""

    def test_every_entry_is_still_a_finding(self):
        uncalled, tested, _problems = sweep()
        found = set(uncalled) | set(tested)
        stale = sorted(set(ALLOWED) - found)
        assert not stale, (
            f"{stale} are no longer uncalled -- they were wired up or removed. "
            "Drop them from ALLOWED; the list may only shrink."
        )

    def test_every_entry_carries_a_reason(self):
        for name, reason in ALLOWED.items():
            assert len(reason) > 25, f"{name}'s reason is not one: {reason!r}"

    @pytest.mark.parametrize("name", sorted(ALLOWED))
    def test_the_entry_names_something_that_exists(self, name):
        """A typo would exempt nothing and look like diligence."""
        assert name in _definitions(), f"{name} is not a public name any more"


class TestTheSweepWouldSeeADeadSymbol:
    """Guard on the guard: a green result must mean something was examined."""

    def test_a_planted_unreadable_notebook_is_reported(self, tmp_path, monkeypatch):
        """Swallowing an unreadable source must stay impossible.

        ⚠️ Nothing live is unreadable today, so replacing the ``except`` that
        records the failure with one that skips it changes no assertion --
        a mutation proved that, and it is the kind of survivor that becomes a
        real hole the moment a live source breaks. Planting one closes it.
        """
        package = tmp_path / "deid_lab"
        package.mkdir()
        (package / "__init__.py").write_text("", encoding="utf-8")
        examples = tmp_path / "examples"
        examples.mkdir()
        (examples / "broken.ipynb").write_text("{not json", encoding="utf-8")

        monkeypatch.setattr(__name__ + ".PKG_ROOT", tmp_path)
        monkeypatch.setattr(__name__ + ".PACKAGE", package)

        _uncalled, _tested, problems = sweep()
        assert any("broken.ipynb" in where for where, _why in problems), (
            "an unreadable notebook was skipped rather than reported"
        )

    def test_a_planted_function_is_found(self, tmp_path, monkeypatch):
        package = tmp_path / "deid_lab"
        package.mkdir()
        (package / "__init__.py").write_text("", encoding="utf-8")
        (package / "mod.py").write_text(
            "def live():\n    return 1\n\n\n"
            "def dead():\n    return 2\n\n\n"
            "def caller():\n    return live()\n",
            encoding="utf-8",
        )
        monkeypatch.setattr(__name__ + ".PKG_ROOT", tmp_path)
        monkeypatch.setattr(__name__ + ".PACKAGE", package)

        uncalled, tested, _problems = sweep()
        assert "dead" in uncalled
        assert "live" not in uncalled and "live" not in tested

    def test_a_cli_command_is_an_entry_point_and_nothing_else_is(self, tmp_path,
                                                                 monkeypatch):
        """6-3: ``@cli.command`` in cli.py is called by click. A function
        without it, with another group's decorator, or in another module is
        still found -- the rule must not become "anything named command"."""
        package = tmp_path / "deid_lab"
        package.mkdir()
        (package / "__init__.py").write_text("", encoding="utf-8")
        (package / "cli.py").write_text(
            "@cli.command()\ndef called():\n    return 1\n\n\n"
            "@cli.command(\"by-name\")\ndef named():\n    return 2\n\n\n"
            "@cli.command\ndef bare():\n    return 3\n\n\n"
            "def undecorated():\n    return 4\n\n\n"
            "@other.command()\ndef elsewhere():\n    return 5\n\n\n"
            "@cli.group()\ndef grouped():\n    return 6\n",
            encoding="utf-8")
        (package / "mod.py").write_text(
            "@cli.command()\ndef not_in_cli():\n    return 7\n", encoding="utf-8")
        monkeypatch.setattr(__name__ + ".PKG_ROOT", tmp_path)
        monkeypatch.setattr(__name__ + ".PACKAGE", package)

        uncalled, tested, _problems = sweep()
        for name in ("called", "named", "bare"):
            assert name not in uncalled and name not in tested, name
        for name in ("undecorated", "elsewhere", "grouped", "not_in_cli"):
            assert name in uncalled, name

    def test_the_real_commands_are_entry_points(self):
        assert {"scan", "redact", "report", "pdf_review"} <= _entry_points()
