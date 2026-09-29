"""Phase 9d -- the README is a claim about the code, so it is checked.

``README.md`` was last touched on 2026-03-13, before Phase 0. It carries an
option reference, an output layout, an audit-log format, an architecture list
and a Python API example, and it is the **public repository's front page** --
the one document a reader outside this project sees. Every one of those five
sections had drifted.

Three of the five can be checked mechanically, and those three are checked
here. The prose cannot be, and is not pretended to be.

**The one that earns its place** is the report-column check. ``run_id`` was
added as the CSV's first column two commits before Phase 7 ended; nothing
noticed the documentation still described the old schema. A test comparing the
two would have failed that day.

⚠️ The direction that catches drift is *code → docs*. "Every option the README
names exists" passes forever while options are added; "every option that exists
is named" is the one that fails when someone adds an option and forgets.
"""

from __future__ import annotations

import ast
import pathlib
import re

import pytest

from deid_lab.audit.logger import REPORT_COLUMNS
from deid_lab.processors.detections import DETECTION_FIELDNAMES

PKG_ROOT = pathlib.Path(__file__).resolve().parents[1]
README = PKG_ROOT / "README.md"
CLI = PKG_ROOT / "deid_lab" / "cli.py"

#: Flags belonging to other tools that the README legitimately shows -- pip and
#: conda invocations in the installation section. Not deid-lab options, so the
#: "does this exist in cli.py" direction must not trip over them.
FOREIGN_FLAGS = {
    "--upgrade", "--use-local", "--repository", "--types", "--user",
    "--no-deps", "--editable", "--channel", "--name", "--file",
}


def readme() -> str:
    return README.read_text(encoding="utf-8")


def cli_options() -> set[str]:
    """Every long option ``cli.py`` declares, from the AST.

    ⚠️ Read from ``@click.option`` decorator arguments rather than by grepping
    the file, so a ``--flag`` appearing in a help string is not mistaken for a
    declaration.
    """
    tree = ast.parse(CLI.read_text(encoding="utf-8"))
    found: set[str] = set()
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        target = node.func
        name = getattr(target, "attr", None) or getattr(target, "id", None)
        if name != "option":
            continue
        for arg in node.args:
            if isinstance(arg, ast.Constant) and isinstance(arg.value, str):
                for part in arg.value.split("/"):
                    part = part.strip()
                    if part.startswith("--"):
                        found.add(part)
    return found


def readme_flags() -> set[str]:
    return set(re.findall(r"(?<![\w-])(--[a-z][a-z0-9-]+)", readme()))


def cli_commands() -> set[str]:
    """Command names registered on the group, excluding hidden ones."""
    tree = ast.parse(CLI.read_text(encoding="utf-8"))
    found: set[str] = set()
    for node in ast.walk(tree):
        if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            continue
        for dec in node.decorator_list:
            call = dec if isinstance(dec, ast.Call) else None
            target = call.func if call else dec
            if getattr(target, "attr", None) != "command":
                continue
            hidden = any(
                kw.arg == "hidden" and getattr(kw.value, "value", False)
                for kw in (call.keywords if call else [])
            )
            if not hidden:
                found.add(node.name)
    return found


# ──────────────────────────────────────────────────────────── the options ──
class TestEveryOptionIsDocumented:
    """Code → docs. The direction that fails when an option is added."""

    def test_the_extractor_found_the_options(self):
        """Otherwise "all documented" is true of an empty set."""
        options = cli_options()
        assert len(options) > 30, f"only found {len(options)}: {sorted(options)}"
        assert "--recipe" in options and "--frame-sampling" in options

    def test_no_cli_option_is_missing_from_the_readme(self):
        missing = sorted(cli_options() - readme_flags())
        assert not missing, (
            f"{len(missing)} options exist and the README never mentions them: "
            + ", ".join(missing)
        )

    def test_the_readme_invents_no_options(self):
        """Docs → code, for typos and for options that were removed."""
        invented = sorted(readme_flags() - cli_options() - FOREIGN_FLAGS)
        assert not invented, (
            "the README documents options that do not exist: " + ", ".join(invented)
        )

    def test_every_command_is_documented(self):
        commands = cli_commands()
        assert commands, "no commands found"
        for command in sorted(commands):
            assert f"deid-lab {command}" in readme(), (
                f"`deid-lab {command}` is not shown anywhere in the README"
            )


# ─────────────────────────────────────────────────────── the report schema ──
class TestTheReportSchemaIsDocumented:
    """``run_id`` was added as the first column and the docs did not follow.

    The README lists the columns in a fenced block tagged ``report-columns``,
    one per line, so this can compare them **in order** -- a CSV's column order
    is part of its contract for anything reading it positionally.
    """

    @staticmethod
    def documented() -> list[str]:
        match = re.search(
            r"```report-columns\n(.*?)```", readme(), re.S)
        assert match, "no ```report-columns block in README.md"
        return [line.split()[0] for line in match.group(1).splitlines()
                if line.strip() and not line.lstrip().startswith("#")]

    def test_the_block_exists_and_is_not_empty(self):
        assert len(self.documented()) > 5

    def test_the_columns_match_in_order(self):
        assert self.documented() == list(REPORT_COLUMNS)


class TestTheDetectionSchemaIsDocumented:
    """The other CSV, and the one that carries the burned-in text itself.

    Documented in the README from 9e onward because ``PII_MARKING_FEATURE.md``
    -- where this table used to live -- is being purged from public history.
    The file it is purged for is the reason the warning beside this block
    exists: its worked example printed real-looking names and dates of birth.
    """

    @staticmethod
    def documented() -> list[str]:
        match = re.search(r"```detections-columns\n(.*?)```", readme(), re.S)
        assert match, "no ```detections-columns block in README.md"
        return [line.split()[0] for line in match.group(1).splitlines()
                if line.strip() and not line.lstrip().startswith("#")]

    def test_the_block_exists_and_is_not_empty(self):
        assert len(self.documented()) > 5

    def test_the_columns_match_in_order(self):
        assert self.documented() == list(DETECTION_FIELDNAMES)


# ────────────────────────────────────────────────────── the python examples ──
class TestThePythonExamplesResolve:
    """Every name a ``python`` block uses must exist, with that spelling.

    ⚠️ Written after both errors in the block it checks. The first draft of
    9d's example passed ``recipe=`` (the field is ``recipe_path``) and printed
    ``result.processed`` / ``result.total`` (they are ``succeeded`` and
    ``failed``). Neither is visible by reading; both fail here.

    This resolves names, it does not execute -- running the example would need
    a recipe, a corpus and several minutes of model loading. Attributes are
    checked against the real classes; local variables are tracked so a
    ``cfg`` assigned in the block is not reported as unknown.
    """

    #: Blocks that deliberately show something not importable here -- shell
    #: sessions, or snippets for a reader's own code.
    SKIP_MARKERS = ("/path/to/your", "...")

    @staticmethod
    def blocks() -> list[str]:
        return [
            b for b in re.findall(r"```python\n(.*?)```", readme(), re.S)
            if "import" in b
        ]

    def test_there_are_examples_to_check(self):
        assert len(self.blocks()) >= 2, "no python examples found in the README"

    def test_every_example_parses(self):
        for i, block in enumerate(self.blocks()):
            try:
                ast.parse(block)
            except SyntaxError as exc:
                pytest.fail(f"README python block {i}: line {exc.lineno}: {exc.msg}")

    def test_every_imported_name_exists(self):
        import importlib

        for block in self.blocks():
            for node in ast.walk(ast.parse(block)):
                if not isinstance(node, ast.ImportFrom) or not node.module:
                    continue
                if not node.module.startswith("deid_lab"):
                    continue
                module = importlib.import_module(node.module)
                for alias in node.names:
                    assert hasattr(module, alias.name), (
                        f"README imports {alias.name} from {node.module}, "
                        "which does not export it"
                    )

    def test_every_keyword_argument_is_a_real_parameter(self):
        """The ``recipe=`` / ``recipe_path`` class of error."""
        import dataclasses
        import importlib
        import inspect

        for block in self.blocks():
            tree = ast.parse(block)
            imported: dict[str, object] = {}
            for node in ast.walk(tree):
                if isinstance(node, ast.ImportFrom) and node.module and \
                        node.module.startswith("deid_lab"):
                    module = importlib.import_module(node.module)
                    for alias in node.names:
                        imported[alias.asname or alias.name] = getattr(
                            module, alias.name, None)

            for node in ast.walk(tree):
                if not isinstance(node, ast.Call):
                    continue
                target = imported.get(getattr(node.func, "id", ""))
                if target is None or not inspect.isclass(target):
                    continue
                if dataclasses.is_dataclass(target):
                    valid = {f.name for f in dataclasses.fields(target)}
                else:
                    valid = set(inspect.signature(target).parameters)
                for kw in node.keywords:
                    if kw.arg is None:
                        continue
                    assert kw.arg in valid, (
                        f"README passes {kw.arg}= to {target.__name__}, which "
                        f"has no such parameter"
                    )

    def test_every_attribute_on_a_known_object_exists(self):
        """The ``result.processed`` class of error.

        Only attributes on names whose type the block makes obvious -- a
        module-level import, or a variable assigned from one of its calls.
        """
        import importlib
        import inspect

        for block in self.blocks():
            tree = ast.parse(block)
            known: dict[str, object] = {}
            for node in ast.walk(tree):
                if isinstance(node, ast.ImportFrom) and node.module and \
                        node.module.startswith("deid_lab"):
                    module = importlib.import_module(node.module)
                    for alias in node.names:
                        known[alias.asname or alias.name] = getattr(
                            module, alias.name, None)

            # A variable assigned from Klass(...) is an instance of Klass.
            types_of: dict[str, object] = {}
            for node in ast.walk(tree):
                if not isinstance(node, ast.Assign) or len(node.targets) != 1:
                    continue
                name = getattr(node.targets[0], "id", None)
                call = node.value if isinstance(node.value, ast.Call) else None
                if not name or call is None:
                    continue
                target = known.get(getattr(call.func, "id", ""))
                if target is not None and inspect.isclass(target):
                    types_of[name] = target

            for node in ast.walk(tree):
                if not isinstance(node, ast.Attribute):
                    continue
                owner = getattr(node.value, "id", None)
                cls = types_of.get(owner)
                if cls is None:
                    continue
                assert hasattr(cls, node.attr), (
                    f"README uses {owner}.{node.attr}; {cls.__name__} has no "
                    "such attribute"
                )


# ───────────────────────────────────────────────────────── the architecture ──
class TestTheArchitectureListIsReal:
    """Every module path the README names must exist.

    The list predated ``runner/``, ``triage/``, ``ids.py``, ``fill.py``,
    ``logging_config.py`` and ``run_stamp.py`` -- six of them.
    """

    @staticmethod
    def paths() -> list[str]:
        match = re.search(r"```architecture\n(.*?)```", readme(), re.S)
        assert match, "no ```architecture block in README.md"
        return [
            line.split()[0]
            for line in match.group(1).splitlines()
            if line.strip() and not line.lstrip().startswith("#")
        ]

    def test_the_block_lists_modules(self):
        assert len(self.paths()) > 10

    @pytest.mark.parametrize("_i", [0])
    def test_every_listed_path_exists(self, _i):
        missing = [p for p in self.paths() if not (PKG_ROOT / p).exists()]
        assert not missing, f"the README names modules that do not exist: {missing}"

    def test_every_package_directory_is_listed(self):
        """And the reverse: a new subpackage has to be added to the list."""
        listed = {p.split("/")[1] for p in self.paths()
                  if p.startswith("deid_lab/") and "/" in p[len("deid_lab/"):]}
        actual = {
            d.name
            for d in (PKG_ROOT / "deid_lab").iterdir()
            if d.is_dir() and not d.name.startswith("_") and d.name != "tests"
        }
        assert actual <= listed, f"subpackages missing from the README: {actual - listed}"
