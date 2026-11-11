"""PDF pipeline 6-3 -- every PDF review setting is reachable from a terminal.

The shape of ``test_cli_gap_register.py``, for ``deid-lab pdf-review`` and
:class:`~deid_lab.pdf.config.PdfReviewConfig`. The DICOM side was short
of its acceptance criterion by nine options for four phases before that
file was written; this one is written with the command, so a field added
to the dataclass later must get an option -- or a reason here -- before
the suite passes.

What it holds the command to (decided 2026-11-06):

  * one option per field, named as the field (``--input`` is the one
    spelling DICOM gives a different name, :data:`ALIASES`), and no option
    that is neither a field nor one of the command's own three;
  * every default **equal to** the field's -- and **read from** it:
    ``default=defaults.<field>`` in ``cli.py``, checked in the AST, so a
    default restated as a literal fails even when it is right today;
  * every boolean a ``--x/--no-x`` pair, so a default of True can be
    turned off.
"""
from __future__ import annotations

import ast
import dataclasses
import pathlib

import click
import pytest

from deid_lab import cli
from deid_lab.pdf.config import PdfReviewConfig

CLI = pathlib.Path(__file__).resolve().parents[1] / "deid_lab" / "cli.py"

#: Fields reachable under a different option name, and why.
ALIASES = {
    "input_path": ("--input", "DICOM's spelling of the input (decided 2026-11-06)"),
}

#: The command's own options -- what to do, not how a run reads -- and why
#: each is not a setting.
COMMAND_OPTIONS = {
    "run": "chooses the review over the dry run; a run is the same run either way",
    "count_attachments": "a dry run's extra count; it changes nothing a run finds",
    "ledgers_dry_run": "a dry run's proof that the review folder takes the ledgers",
}

#: Required, with no default: there is no default place to put PHI.
REQUIRED = {"review_dir"}


def params() -> dict:
    return {p.name: p for p in cli.cli.commands["pdf-review"].params}


def fields() -> dict:
    return {f.name: f for f in dataclasses.fields(PdfReviewConfig)}


def option_calls() -> dict:
    """``{param name: the click.option(...) call}`` inside
    ``_pdf_review_options``, from cli.py's AST -- and the name the function
    binds to ``PdfReviewConfig``."""
    tree = ast.parse(CLI.read_text(encoding="utf-8"))
    [fn] = [n for n in tree.body
            if isinstance(n, ast.FunctionDef) and n.name == "_pdf_review_options"]
    calls = {}
    for node in ast.walk(fn):
        if not (isinstance(node, ast.Call) and getattr(node.func, "attr", None) == "option"):
            continue
        texts = [a.value for a in node.args if isinstance(a, ast.Constant)]
        named = [t for t in texts if not t.startswith("-")]
        name = named[0] if named else texts[0].split("/")[0].lstrip("-").replace("-", "_")
        calls[name] = node
    return calls


def defaults_alias() -> str:
    tree = ast.parse(CLI.read_text(encoding="utf-8"))
    [fn] = [n for n in tree.body
            if isinstance(n, ast.FunctionDef) and n.name == "_pdf_review_options"]
    for node in ast.walk(fn):
        if (isinstance(node, ast.Assign) and isinstance(node.value, ast.Name)
                and node.value.id == "PdfReviewConfig"):
            return node.targets[0].id
    pytest.fail("_pdf_review_options binds no name to PdfReviewConfig")


# ───────────────────────────────────────────────────────────────────────────
class TestEveryFieldHasAnOption:
    def test_the_command_exists_by_its_registered_name(self):
        assert "pdf-review" in cli.cli.commands
        assert not cli.cli.commands["pdf-review"].hidden

    @pytest.mark.parametrize("name", sorted(f.name for f in dataclasses.fields(PdfReviewConfig)))
    def test_the_field_has_an_option(self, name):
        assert name in params(), (
            f"PdfReviewConfig.{name} has no option on deid-lab pdf-review. Declare one "
            f"(its default read from the dataclass), or record an alias here, with a reason")

    def test_each_option_is_spelled_as_its_field(self):
        for name, param in params().items():
            if name in COMMAND_OPTIONS:
                continue
            expected = ALIASES.get(name, (f"--{name.replace('_', '-')}",))[0]
            assert param.opts[0] == expected, (name, param.opts)

    def test_no_option_is_neither_a_field_nor_the_commands(self):
        stray = sorted(set(params()) - set(fields()) - set(COMMAND_OPTIONS))
        assert not stray, f"options that set nothing: {stray}"

    def test_the_lists_are_lists_of_exceptions(self):
        for name, (spelling, reason) in ALIASES.items():
            assert name in fields() and len(reason) > 25
            assert spelling in params()[name].opts
        for name, reason in COMMAND_OPTIONS.items():
            assert name not in fields() and len(reason) > 25


class TestEveryDefaultIsTheFields:
    @pytest.mark.parametrize("name", sorted(f.name for f in dataclasses.fields(PdfReviewConfig)
                                            if f.name not in REQUIRED))
    def test_the_default_equals_the_fields(self, name):
        assert params()[name].default == fields()[name].default, (
            f"--{name.replace('_', '-')} defaults to {params()[name].default!r}, "
            f"PdfReviewConfig.{name} to {fields()[name].default!r}")

    @pytest.mark.parametrize("name", sorted(f.name for f in dataclasses.fields(PdfReviewConfig)
                                            if f.name not in REQUIRED))
    def test_the_default_is_read_from_the_dataclass(self, name):
        """``default=defaults.<field>``, never a literal: a literal equal to
        the default today is a second place to change tomorrow."""
        alias = defaults_alias()
        call = option_calls()[name]
        default = next((kw.value for kw in call.keywords if kw.arg == "default"), None)
        assert (isinstance(default, ast.Attribute) and default.attr == name
                and getattr(default.value, "id", None) == alias), (
            f"--{name.replace('_', '-')}'s default is {ast.unparse(default) if default else None}, "
            f"not {alias}.{name}")

    def test_the_review_folder_is_required(self):
        assert params()["review_dir"].required
        assert fields()["review_dir"].default is dataclasses.MISSING

    def test_the_commands_own_options_are_off_flags(self):
        for name in COMMAND_OPTIONS:
            assert params()[name].is_flag and params()[name].default is False, name


class TestTheBooleansAreSwitchPairs:
    @pytest.mark.parametrize("name", sorted(f.name for f in dataclasses.fields(PdfReviewConfig)
                                            if isinstance(f.default, bool)))
    def test_it_has_an_off_switch(self, name):
        param = params()[name]
        assert isinstance(param, click.Option) and param.secondary_opts, (
            f"--{name.replace('_', '-')} has no --no- switch: a default of True "
            f"could never be turned off")

    def test_the_booleans_were_found(self):
        assert len([f for f in fields().values() if isinstance(f.default, bool)]) >= 12


class TestNothingInItPrintsAPath:
    """No ``click.Path``: its usage error prints the path it could not find."""

    def test_no_option_is_a_click_path(self):
        for name, param in params().items():
            assert not isinstance(param.type, click.Path), name
