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
    # pip's offline install of the PDF review's wheels (6-5)
    "--no-index", "--find-links",
    # moving an installed environment to another commit (code_version)
    "--force-reinstall",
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


def pdf_review_options() -> set[str]:
    """Every long option of ``deid-lab pdf-review`` (6-3; ``tools/pdf_review.py``
    until then), both halves of each switch, read from the click command."""
    from deid_lab import cli

    return {opt for param in cli.cli.commands["pdf-review"].params
            for opt in (*param.opts, *param.secondary_opts) if opt.startswith("--")}


def readme_flags() -> set[str]:
    return set(re.findall(r"(?<![\w-])(--[a-z][a-z0-9-]+)", readme()))


def cli_commands() -> set[str]:
    """Command names registered on the group, excluding hidden ones.

    ⚠️ Click's registered names, asked of the group -- not the Python
    function's name, which is what this read from the AST until 6-3:
    ``def pdf_review`` is ``deid-lab pdf-review``, and the README shows the
    second. ``test_surface_equivalence`` asks the group the same way.
    """
    from deid_lab import cli

    return {name for name, command in cli.cli.commands.items() if not command.hidden}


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
        invented = sorted(readme_flags() - cli_options() - FOREIGN_FLAGS
                          - pdf_review_options())
        assert not invented, (
            "the README documents options that do not exist: " + ", ".join(invented)
        )

    def test_the_pdf_review_section_shows_real_options(self):
        """The PDF review's own command line: what the README shows of it
        exists, and its run and dry-run flags are shown."""
        options = pdf_review_options()
        assert {"--run", "--review-dir", "--write-page-images"} <= options
        text = readme()
        start = text.index("### PDF review")
        section = text[start:text.index("\n## ", start)]
        shown = set(re.findall(r"(?<![\w-])(--[a-z][a-z0-9-]+)", section))
        assert {"--run", "--review-dir"} <= shown
        assert not shown - options, f"not options of deid-lab pdf-review: {shown - options}"
        assert "tools/pdf_review.py" not in section, "the tool is retired (6-3)"

    def test_every_command_is_documented(self):
        commands = cli_commands()
        assert commands, "no commands found"
        assert "pdf-review" in commands and "pdf_review" not in commands, (
            "commands are click's registered names")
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


class TestThePdfLedgersAreDocumented:
    """PDF pipeline 5-10: the README's documents.csv and pages.csv blocks are
    the ledgers' columns, in order -- what a reviewer reads, positionally or
    by name."""

    @staticmethod
    def documented(tag: str) -> list[str]:
        match = re.search(rf"```{tag}\n(.*?)```", readme(), re.S)
        assert match, f"no ```{tag} block in README.md"
        return [line.split()[0] for line in match.group(1).splitlines()
                if line.strip() and not line.lstrip().startswith("#")]

    def test_documents_csv(self):
        from deid_lab.pdf.ledgers import DOCUMENT_COLUMNS

        assert self.documented("documents-columns") == list(DOCUMENT_COLUMNS)

    def test_pages_csv(self):
        from deid_lab.pdf.ledgers import PAGE_COLUMNS

        assert self.documented("pages-columns") == list(PAGE_COLUMNS)

    def test_the_formula_guard_is_documented(self):
        from deid_lab.pdf.ledgers import FORMULA_STARTS

        section = readme()[readme().index("### PDF review"):]
        assert "Formula guard" in section
        for start in ("=", "+", "-", "@"):
            assert f"`{start}`" in section
        assert set(FORMULA_STARTS) == {"=", "+", "-", "@", "\t", "\r"}


class TestThePdfInstallNotesAreTheProjects:
    """PDF pipeline 6-5: the secure environment installs from what the README
    says (since 7-6, from this repository at a pinned commit) -- so each PDF
    runtime requirement is
    named with ``pyproject.toml``'s own pin, and a pin changed there fails
    here until the README follows.

    ``dependencies`` is read with a regex rather than ``tomllib``, which is
    3.11+ -- and 3.10 is a supported interpreter (``test_ci_gates.py`` does the
    same, for the same reason)."""

    PACKAGES = ("pypdfium2", "pypdf", "cryptography")

    @classmethod
    def requirements(cls) -> list[str]:
        text = (PKG_ROOT / "pyproject.toml").read_text(encoding="utf-8")
        block = re.search(r"^dependencies\s*=\s*\[(.*?)^\]", text, re.M | re.S)
        assert block, "dependencies not found in pyproject.toml"
        declared = re.findall(r'^\s*"([^"]+)"\s*,?\s*$', block.group(1), re.M)
        return [req for req in declared
                if re.split(r"[<>=!~ ;\[]", req, maxsplit=1)[0] in cls.PACKAGES]

    def test_the_three_are_runtime_requirements(self):
        assert len(self.requirements()) == len(self.PACKAGES)

    def test_each_is_named_with_its_pin(self):
        start = readme().index("#### Installing the PDF review in the secure environment")
        section = readme()[readme().index("### Install Dependencies"):]
        section = section[:section.index("\n## ")]
        assert start > 0
        for requirement in self.requirements():
            assert f"`{requirement}`" in section, requirement

    def secure_section(self) -> str:
        section = readme()[readme().index(
            "#### Installing the PDF review in the secure environment"):]
        return section[:section.index("\n## ")]

    def test_the_install_is_from_this_repository_at_a_pinned_commit(self):
        """Phase 7-6: a URL without ``@<commit>`` installs whatever main is
        that day; the validated commit is the point."""
        section = self.secure_section()
        installs = re.findall(r'pip install "([^"\n]*git\+https://[^"\n]*)"', section)
        assert installs, "no pip install from git in the section"
        for requirement in installs:
            assert requirement == ("deid-lab @ git+https://github.com/RTIInternational/"
                                   "Medical_imaging_deID_lab.git@<commit>"), requirement
        assert "--no-index" not in section, "the offline-wheel route is retired"

    def test_it_goes_beside_an_existing_copy(self):
        section = self.secure_section()
        assert "python -m venv" in section and "beside" in section

    def test_the_first_runs_are_a_dry_run_then_a_limited_one(self):
        from deid_lab.cli import cli

        section = self.secure_section()
        command = cli.commands["pdf-review"]
        options = {opt for p in command.params for opt in getattr(p, "opts", [])}
        dry = section.index("dry run")
        limited = section.index("--max-files")
        assert dry < limited < section.index("--write-page-images")
        for flag in ("--max-files", "--max-pages-per-document", "--write-page-images", "--run"):
            assert flag in options, flag
            assert f"{flag}" in section, flag

    def test_what_holds_phi_and_what_may_leave_are_said(self):
        section = self.secure_section()
        assert "PHI" in section and "--review-dir" in section
        assert "counts" in section and "check IDs" in section

    def test_the_paddle_line_and_the_312_warning_are_explained(self):
        section = self.secure_section()
        assert "paddle" in section and "path" in section
        assert "SyntaxWarning" in section and "3.12" in section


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


# ───────────────────────────────────────────────────────────── the notebook ──
EXAMPLES = PKG_ROOT / "examples"


def shipped_notebooks() -> set[str]:
    """Supported notebooks: ``examples/*.ipynb``, excluding ``archive/``.

    Not a recursive glob. ``examples/archive/`` holds the twelve notebooks 7j
    retired, and they are unsupported by design -- sweeping them in would
    demand the README document what it exists to say is gone.
    """
    return {
        f"examples/{p.name}"
        for p in EXAMPLES.glob("*.ipynb")
        if not p.name.startswith(".")
    }


class TestTheNotebookIsFindable:
    """The README must name the notebook that configures a run.

    ⚠️ **This is the gap the other four checks in this file could not see.**
    9d guarded the option reference, the two CSV schemas, the architecture list
    and the Python examples -- every section that *was* there. It could not
    notice a section that was **absent**: the README never named
    ``examples/configure_and_run.ipynb`` at all, though CLAUDE.md calls it the
    source of truth for how a run is configured and 7j retired the twelve
    notebooks that used to be the answer.

    A reader arriving at the public front page had the CLI and a Python
    snippet, and no way to learn the notebook existed. Found on 2026-09-30 by
    grepping the README for it, after the whole plan was complete and
    published.

    The direction is the same as everywhere else in this file: *code → docs*.
    "The README names a notebook that exists" would pass if the notebook were
    renamed and the README left behind. **"Every notebook that ships is named"**
    is the one that fails.
    """

    def test_there_are_exactly_the_two_supported_notebooks(self):
        """7i's premise, one notebook per pipeline: ``configure_and_run`` for
        DICOM, ``review_pdfs`` for the PDF review (6-4). A third would mean
        the consolidation had come undone."""
        assert shipped_notebooks() == {"examples/configure_and_run.ipynb",
                                       "examples/review_pdfs.ipynb"}, (
            "examples/ should hold one notebook per pipeline; the rest live in "
            f"examples/archive/. Found: {sorted(shipped_notebooks())}"
        )

    def test_every_shipped_notebook_is_named_in_the_readme(self):
        text = readme()
        missing = [n for n in shipped_notebooks() if n not in text]
        assert not missing, (
            f"the README does not name these notebooks: {missing}. It is the "
            "public repository's front page and the notebook is how a run is "
            "configured, so a reader who never opens the CLI reference has to "
            "be able to find it."
        )

    def test_the_named_notebook_exists(self):
        """The reverse direction, so a rename cannot leave a dead reference."""
        named = set(re.findall(r"examples/[\w./-]+\.ipynb", readme()))
        assert named, "the README names no notebook at all"
        missing = [n for n in named if not (PKG_ROOT / n).exists()]
        assert not missing, f"the README names notebooks that do not exist: {missing}"

    def test_the_readme_says_the_archive_is_unsupported(self):
        """Naming the archive without that word invites someone to open one."""
        text = readme().lower()
        assert "examples/archive/" in text, "the README does not mention the archive"
        window = text[text.index("examples/archive/"):][:400]
        assert "retired" in window or "unsupported" in window, (
            "the README mentions examples/archive/ but does not say it is "
            "retired or unsupported"
        )

    def test_the_phi_warning_survives(self):
        """The notebook's outputs are PHI, and the README now says so.

        Documenting the notebook without this is worse than not documenting
        it: it tells a reader to run a thing whose outputs print original tag
        values and render burned-in patient banners.
        """
        text = readme()
        start = text.find("### The notebook")
        assert start != -1, "the README has no notebook section"
        section = text[start:start + 2000]
        for phrase in ("PHI", "Clear all outputs", "REVIEW_DIR"):
            assert phrase in section, (
                f"the notebook section does not mention {phrase!r}"
            )

    def test_the_pdf_notebook_carries_the_same_warning(self):
        """6-4: the PDF review's notebook is named with the warning DICOM's
        has -- its review folder is PHI just the same."""
        text = readme()
        start = text.find("#### The PDF review notebook")
        assert start != -1, "the README has no section on the PDF review notebook"
        section = text[start:text.find("\n#", start + 1)]
        for phrase in ("examples/review_pdfs.ipynb", "PHI", "Clear all outputs",
                       "REVIEW_DIR"):
            assert phrase in section, (
                f"the PDF notebook section does not mention {phrase!r}"
            )
