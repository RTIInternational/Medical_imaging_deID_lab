"""Phase 7b -- every pipeline setting is reachable from a terminal.

The project's acceptance criterion is that **every notebook run is expressible
as a single ``deid-lab`` command**. It was false by a measured margin for four
phases: ``RunConfig`` could express all 27 pipeline settings and
``_run_pipeline`` forwarded them whole, but the CLI declared options for 18.
The same nine stayed terminal-inaccessible -- including cohort-filter mode and
the ultrasound-safe ``use_builtin_patterns=False``.

7b declares them. Each default is the field's own, so nothing changes about
how a run behaves; what changes is whether a run can be *asked for*.

This file is the guard. The same shape as ``TestCarrierFidelity`` in
``test_run_config.py``, which pins ``PIPELINE_FIELDS`` against the pipeline's
real signature: a field added later must either get an option or be written
down here as a deliberate alias, and a mismatch is a test failure rather than
a gap nobody notices for four phases.
"""
from __future__ import annotations

import dataclasses

import click
import pytest

from deid_lab import cli
from deid_lab.runner.config import PIPELINE_FIELDS, RunConfig
from deid_lab.types import FillColor

#: The nine 7b declared. Listed by name so the fix is legible as a set rather
#: than inferred from a diff.
THE_NINE = frozenset({
    "replace_header_ids", "replace_path_ids", "smart_frame_sampling",
    "smart_sampling_config", "enhanced_small_text", "ocr_enhanced_config",
    "use_gliner", "use_builtin_patterns", "fill_color",
})

#: Fields reachable under a *different* name. Deliberate, and small on purpose:
#: an entry here is a licence for a field to have no matching option, so each
#: one has to be justified rather than assumed.
ALIASES = {
    "recipe_path": "--recipe",
    "pii_output_file": "--pii-output",
    "strict_recipe": "--strict",
    # Not an option at all: the subcommand *is* the mode, and mark_pii_mode is
    # derived from it (RunConfig.mark_pii_mode is a property).
    "mode": "the subcommand",
    "mark_pii_mode": "derived from the subcommand",
}


def params_of(command_name: str) -> dict[str, click.Parameter]:
    return {p.name: p for p in cli.cli.commands[command_name].params}


@pytest.fixture(scope="module")
def scan_params():
    return params_of("scan")


@pytest.fixture(scope="module")
def field_defaults():
    out = {}
    for f in dataclasses.fields(RunConfig):
        if f.default is not dataclasses.MISSING:
            out[f.name] = f.default
    return out


# ───────────────────────────────────────────────────────────────────────────
class TestTheGapRegisterIsClosed:
    @pytest.mark.parametrize("name", sorted(THE_NINE))
    def test_each_of_the_nine_has_an_option(self, name, scan_params):
        assert name in scan_params, (
            f"{name} was one of the nine 7b declared and has lost its option"
        )

    @pytest.mark.parametrize("name", sorted(THE_NINE))
    def test_each_is_on_redact_too(self, name):
        assert name in params_of("redact"), (
            "the nine are in _shared_options, so both commands carry them"
        )

    def test_every_pipeline_setting_is_reachable(self, scan_params):
        """The criterion itself, as one assertion."""
        unreachable = [
            f for f in PIPELINE_FIELDS
            if f not in scan_params and f not in ALIASES
        ]
        assert not unreachable, (
            f"{len(unreachable)} pipeline setting(s) cannot be given from a "
            f"terminal: {unreachable}. Declare an option, or record a "
            f"deliberate alias in ALIASES with a reason."
        )

    def test_the_aliases_all_resolve_to_something_real(self, scan_params):
        """An alias entry must name an option that exists, or say it is not one."""
        for field, spelling in ALIASES.items():
            if not spelling.startswith("--"):
                continue
            declared = {
                opt for p in scan_params.values()
                for opt in (p.opts + p.secondary_opts)
            }
            assert spelling in declared, (
                f"ALIASES says {field} is reachable as {spelling}, and it is not"
            )

    def test_no_alias_is_redundant(self, scan_params):
        """A field that gained its own option should leave ALIASES."""
        redundant = [f for f in ALIASES if f in scan_params]
        assert not redundant, (
            f"{redundant} now have options of their own; drop their ALIASES "
            f"entries so the list stays a list of exceptions"
        )


class TestDeclaringThemChangedNoDefault:
    """7b is additive. A run with no new flags must behave exactly as before.

    This is the whole safety argument for the sub-step, so it is asserted per
    option rather than summarised.
    """

    @pytest.mark.parametrize("name", sorted(THE_NINE - {"fill_color"}))
    def test_the_option_default_is_the_field_default(self, name, scan_params,
                                                     field_defaults):
        assert scan_params[name].default == field_defaults[name], (
            f"--{name.replace('_', '-')} defaults differently from "
            f"RunConfig.{name}, so declaring it changed behaviour"
        )

    def test_fill_color_defaults_to_the_same_colour(self, scan_params,
                                                    field_defaults):
        """The option is a string Choice; the field is an enum."""
        assert FillColor(scan_params["fill_color"].default) == \
            field_defaults["fill_color"]

    def test_the_booleans_are_all_switch_pairs(self, scan_params):
        """``--x/--no-x``, so a default of True can be turned off.

        A plain ``is_flag`` option defaulting to True can never be unset,
        which would leave the setting just as unreachable as before.
        """
        for name in sorted(THE_NINE):
            param = scan_params[name]
            if not isinstance(param.default, bool):
                continue
            assert param.secondary_opts, (
                f"--{name.replace('_', '-')} has no off switch"
            )


class TestTheJsonOptions:
    """``smart_sampling_config`` and ``ocr_enhanced_config`` take inline JSON.

    A file path would make the command not self-contained, which is the one
    thing the acceptance criterion is about.
    """

    def _convert(self, value):
        return cli.JSON_OBJECT.convert(value, None, None)

    def test_an_object_parses(self):
        assert self._convert('{"pre_transition_frames": 2}') == \
            {"pre_transition_frames": 2}

    def test_an_empty_object_parses(self):
        assert self._convert("{}") == {}

    def test_none_passes_through(self):
        assert self._convert(None) is None

    def test_a_dict_passes_through(self):
        """Click can re-convert a default; that must not be an error."""
        assert self._convert({"a": 1}) == {"a": 1}

    @pytest.mark.parametrize("bad", ["not json", "{", "{'single': 1}"])
    def test_malformed_json_is_a_usage_error(self, bad):
        with pytest.raises(click.UsageError, match="not valid JSON"):
            self._convert(bad)

    @pytest.mark.parametrize("bad", ["[1, 2]", '"a string"', "3"])
    def test_valid_json_that_is_not_an_object_is_refused(self, bad):
        """A list parses as JSON and would reach the pipeline as the wrong type."""
        with pytest.raises(click.UsageError, match="expected a JSON object"):
            self._convert(bad)


class TestTheHelpSaysWhatSixDChanged:
    """``use_builtin_patterns`` keeps its name; the help carries the meaning.

    6d removed the built-in/custom distinction -- there is one dictionary, and
    the built-ins seed it. Renaming the option would have made the guard above
    an alias lookup rather than a name comparison, so the name matches the
    field and the explanation lives where an operator reads it.
    """

    def test_the_help_says_there_is_one_dictionary(self, scan_params):
        assert "ONE dictionary" in scan_params["use_builtin_patterns"].help

    def test_the_help_names_the_case_for_turning_it_off(self, scan_params):
        assert "ultrasound" in scan_params["use_builtin_patterns"].help


class TestTheOptionsActuallyReachRunConfig:
    """Declared is not the same as wired. The nine used to be neither."""

    def _invoke(self, tmp_path, monkeypatch, extra):
        from click.testing import CliRunner

        recipe = tmp_path / "r.dicom"
        recipe.write_text("FORMAT dicom\n\n%header\n\nBLANK InstitutionName\n",
                          encoding="utf-8")
        (tmp_path / "in").mkdir()

        captured = {}
        real = cli.RunConfig

        def spy(**kwargs):
            captured.update(kwargs)
            return real(**kwargs)

        monkeypatch.setattr(cli, "RunConfig", spy)
        monkeypatch.setattr(cli, "DeidRunner", lambda *a, **k: None)

        CliRunner().invoke(cli.cli, [
            "scan", "--recipe", str(recipe), "--input", str(tmp_path / "in"),
            *extra,
        ])
        return captured

    @pytest.mark.parametrize("flag,field,expected", [
        ("--no-replace-header-ids", "replace_header_ids", False),
        ("--replace-path-ids", "replace_path_ids", True),
        ("--smart-frame-sampling", "smart_frame_sampling", True),
        ("--enhanced-small-text", "enhanced_small_text", True),
        ("--no-gliner", "use_gliner", False),
        ("--no-builtin-patterns", "use_builtin_patterns", False),
    ])
    def test_a_switch_reaches_the_config(self, tmp_path, monkeypatch,
                                         flag, field, expected):
        captured = self._invoke(tmp_path, monkeypatch, [flag])
        assert captured.get(field) == expected

    def test_a_json_option_reaches_the_config(self, tmp_path, monkeypatch):
        captured = self._invoke(
            tmp_path, monkeypatch,
            ["--smart-sampling-config", '{"pre_transition_frames": 3}'])
        assert captured.get("smart_sampling_config") == \
            {"pre_transition_frames": 3}

    def test_fill_color_arrives_as_the_enum(self, tmp_path, monkeypatch):
        """The pipeline resolves a ``FillColor``, not the string 'black'."""
        captured = self._invoke(tmp_path, monkeypatch, ["--fill-color", "black"])
        assert captured.get("fill_color") is FillColor.BLACK

    def test_nothing_given_leaves_every_default(self, tmp_path, monkeypatch,
                                                field_defaults):
        captured = self._invoke(tmp_path, monkeypatch, [])
        for name in sorted(THE_NINE):
            assert captured.get(name) == field_defaults[name], name
