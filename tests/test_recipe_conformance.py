"""The recipe conformance check, and the committed recipes it guards.

A recipe action naming a keyword pydicom does not recognise is a silent
no-op: ``_apply_header_actions`` guards every action with ``hasattr``, so the
tag is skipped with no warning and the run reports success.  Twenty-nine such
actions were found in the production recipe -- thirteen of them carrying real
identifiers -- and nothing anywhere said so.

Three kinds of test live here:

``TestTheChecksThemselves`` feeds :func:`check_recipe` deliberately broken
recipes, one failure mode at a time.  Phase 0b's version of this file asserted
only that the *committed* recipes were clean, which meant every check was
green without any of them having been shown to fire.

``TestCommittedRecipes`` is that guard, now expressed through the module
rather than reimplementing it.

``TestRegressionAgainstTheFixedRecipe`` runs the check over the recipes as
they were before ``01b72a4`` corrected them, which is the closest thing to a
retrospective test available.
"""
from __future__ import annotations

import subprocess
from pathlib import Path

import pytest

from deid_lab.recipe.conformance import (
    CHECKS,
    ERROR,
    WARN,
    ConformanceReport,
    RecipeConformanceError,
    check_recipe,
)
from deid_lab.recipe.parser import RecipeParser
from deid_lab.recipe.replacements import (
    REPLACEMENTS,
    implemented_values,
    resolve,
    set_year,
)
from deid_lab.types import ActionType

RECIPE_DIR = Path(__file__).parent.parent / "recipes"


def recipe_paths():
    return sorted(RECIPE_DIR.glob("*.dicom"))


def write(tmp_path, body, name="r.dicom"):
    path = tmp_path / name
    path.write_text(body, encoding="utf-8")
    return path


def checks_named(report, check):
    return [f for f in report.findings if f.check == check]


# ───────────────────────────────────────────────────────────────────────────
class TestTheChecksThemselves:
    """Each check, shown firing on a recipe built to trip exactly it."""

    def test_a_clean_recipe_reports_nothing(self, tmp_path):
        path = write(tmp_path, (
            "FORMAT dicom\n\n"
            "%header\n\n"
            "BLANK PatientBirthDate\n"
            "REPLACE StudyDate func:set_year\n"
            "REMOVE contains:0050,xxxx\n"
        ))
        report = check_recipe(path)

        assert report.ok, report.summary()
        assert "passed" in report.summary()

    def test_an_unresolvable_keyword_is_an_error(self, tmp_path):
        path = write(tmp_path,
                     "FORMAT dicom\n\n%header\n\nBLANK IssuerofPatientID\n")
        report = check_recipe(path)

        found = checks_named(report, "unresolvable-tag")
        assert len(found) == 1
        assert found[0].level == ERROR
        assert "IssuerofPatientID" in found[0].message

    def test_the_correctly_spelled_keyword_passes(self, tmp_path):
        """The pair matters: a check that flags both spellings is useless."""
        path = write(tmp_path,
                     "FORMAT dicom\n\n%header\n\nBLANK IssuerOfPatientID\n")

        assert check_recipe(path).ok

    @pytest.mark.parametrize("keyword", [
        "IssuerofPatientID",                    # case error (20 of these)
        "ObservationDate(Trial)",               # retired trial attribute (8)
        "FillerOrderNumber/ImagingServiceRequest",  # stray slash (1)
    ])
    def test_every_correction_class_from_01b72a4_is_caught(self, tmp_path, keyword):
        """One of each class the recipe fix had to correct.

        The commit describes 31 corrections in three classes.  The broken
        production recipe was never committed -- it arrived already corrected
        -- so this reproduces the classes rather than the file.
        """
        path = write(tmp_path, f"FORMAT dicom\n\n%header\n\nBLANK {keyword}\n")

        assert checks_named(check_recipe(path), "unresolvable-tag")

    def test_a_malformed_remove_pattern_is_an_error(self, tmp_path):
        path = write(tmp_path,
                     "FORMAT dicom\n\n%header\n\nREMOVE contains:^(50[0-9\n")
        report = check_recipe(path)

        assert checks_named(report, "bad-remove-pattern")
        assert report.errors

    def test_a_remove_pattern_matching_nothing_is_an_error(self, tmp_path):
        """Bug #10: matching is fullmatch, so a prefix pattern is dead."""
        path = write(tmp_path,
                     "FORMAT dicom\n\n%header\n\nREMOVE contains:^200d\n")
        report = check_recipe(path)

        found = checks_named(report, "dead-remove-pattern")
        assert len(found) == 1 and found[0].level == ERROR
        assert "fullmatch" in found[0].message

    def test_a_live_remove_pattern_is_not_flagged(self, tmp_path):
        path = write(tmp_path,
                     "FORMAT dicom\n\n%header\n\nREMOVE contains:^200d.{4}$\n")

        assert not checks_named(check_recipe(path), "dead-remove-pattern")

    def test_an_unimplemented_replace_is_an_error(self, tmp_path):
        path = write(tmp_path,
                     "FORMAT dicom\n\n%header\n\nREPLACE StudyDate func:shift_days\n")
        report = check_recipe(path)

        found = checks_named(report, "unimplemented-replace")
        assert len(found) == 1 and found[0].level == ERROR
        assert "func:set_year" in found[0].remedy, "says what *is* implemented"

    def test_a_literal_replace_value_is_an_error(self, tmp_path):
        """Literals stay unimplemented by design -- they merge patients."""
        path = write(tmp_path,
                     "FORMAT dicom\n\n%header\n\nREPLACE PatientID ANON001\n")

        assert checks_named(check_recipe(path), "unimplemented-replace")

    def test_a_bad_filter_marker_is_an_error(self, tmp_path):
        path = write(tmp_path, (
            "FORMAT dicom\n\n"
            "%filter whitelst\n"
            "LABEL typo\n"
            "  contains Modality CT\n"
        ))
        report = check_recipe(path)

        found = checks_named(report, "bad-filter-marker")
        assert len(found) == 1 and found[0].level == ERROR
        assert found[0].line == 3, "the marker's own line"

    def test_a_predicateless_rule_is_an_error(self, tmp_path):
        """RuleEngine returns True for a rule with no predicates."""
        path = write(tmp_path, (
            "FORMAT dicom\n\n"
            "%filter blacklist\n"
            "LABEL nothing here\n"
            "  wat Modality CT\n"
        ))
        report = check_recipe(path)

        found = checks_named(report, "universal-rule")
        assert len(found) == 1 and found[0].level == ERROR
        assert "every file" in found[0].message

    # ── the three failure modes Phase 4c added ────────────────────────────

    def test_a_standalone_or_line_is_reported(self, tmp_path):
        """``elif stripped.startswith("||"): pass`` -- accepted, discarded."""
        path = write(tmp_path, (
            "FORMAT dicom\n\n"
            "%filter blacklist\n"
            "LABEL Burned In Annotation\n"
            "  contains ImageType SAVE\n"
            "  || contains BurnedInAnnotation YES\n"
        ))
        report = check_recipe(path)

        found = checks_named(report, "discarded-continuation")
        assert len(found) == 1
        assert found[0].level == WARN, "inert until Phase 6 applies filters"
        assert found[0].line == 6
        assert "BurnedInAnnotation" in found[0].message

    def test_an_orphan_plus_continuation_is_reported(self, tmp_path):
        """LABEL EPIQ_7G's defect: ``+`` with nothing to continue.

        Both lines are dropped, not just the first: the second ``+`` still
        finds ``predicates`` empty because the first was discarded rather
        than appended.  That is why the real rule lost *both* its predicates
        and became a universal match.
        """
        path = write(tmp_path, (
            "FORMAT dicom\n\n"
            "%filter blacklist\n"
            "LABEL EPIQ_7G\n"
            "  + contains Modality US\n"
            "  + contains ImageType SAVE\n"
        ))
        report = check_recipe(path)

        found = checks_named(report, "orphan-continuation")
        assert [f.line for f in found] == [5, 6]
        # And the rule it broke is reported as universal by the other check.
        assert checks_named(report, "universal-rule")

    def test_a_plus_with_something_to_continue_is_fine(self, tmp_path):
        path = write(tmp_path, (
            "FORMAT dicom\n\n"
            "%filter blacklist\n"
            "LABEL ok\n"
            "  contains Modality US\n"
            "  + contains ImageType SAVE\n"
        ))

        assert not checks_named(check_recipe(path), "orphan-continuation")

    def test_a_plus_does_not_carry_across_a_label(self, tmp_path):
        """Each LABEL starts a fresh predicate list, so the state must reset."""
        path = write(tmp_path, (
            "FORMAT dicom\n\n"
            "%filter blacklist\n"
            "LABEL first\n"
            "  contains Modality US\n"
            "LABEL second\n"
            "  + contains ImageType SAVE\n"
        ))
        report = check_recipe(path)

        found = checks_named(report, "orphan-continuation")
        assert len(found) == 1 and found[0].line == 7

    def test_a_value_that_swallowed_an_or_is_reported(self, tmp_path):
        """``contains X a || contains Y b`` becomes one literal value."""
        path = write(tmp_path, (
            "FORMAT dicom\n\n"
            "%filter blacklist\n"
            "LABEL Dose Report\n"
            "  contains Modality CT\n"
            "  + contains ImageType SCREEN SAVE || contains SeriesDescription Dose\n"
        ))
        report = check_recipe(path)

        found = checks_named(report, "or-swallowed-into-value")
        assert len(found) == 1 and found[0].level == WARN
        assert "cannot match" in found[0].message

    def test_a_dropped_or_alternative_is_reported(self, tmp_path):
        """``missing X || empty X`` keeps only the ``missing`` half."""
        path = write(tmp_path, (
            "FORMAT dicom\n\n"
            "%filter blacklist\n"
            "LABEL Missing ImageType\n"
            "  missing ImageType || empty ImageType\n"
        ))
        report = check_recipe(path)

        found = checks_named(report, "dropped-or-alternative")
        assert len(found) == 1 and found[0].line == 5
        assert "present but empty" in found[0].message

    # ── the report object ─────────────────────────────────────────────────

    def test_strict_raises_on_errors(self, tmp_path):
        path = write(tmp_path,
                     "FORMAT dicom\n\n%header\n\nBLANK IssuerofPatientID\n")

        with pytest.raises(RecipeConformanceError) as exc:
            check_recipe(path, strict=True)

        assert "IssuerofPatientID" in str(exc.value)
        assert exc.value.report.errors

    def test_strict_does_not_raise_on_warnings_alone(self, tmp_path):
        """Warnings are latent, so strict mode must not refuse the run.

        Otherwise the production recipe -- fourteen warnings, zero errors --
        could not be used with strict mode at all.
        """
        path = write(tmp_path, (
            "FORMAT dicom\n\n"
            "%filter blacklist\n"
            "LABEL x\n"
            "  contains Modality CT\n"
            "  || contains ImageType SAVE\n"
        ))
        report = check_recipe(path, strict=True)

        assert report.warnings and not report.errors

    def test_reporting_is_the_default(self, tmp_path):
        path = write(tmp_path,
                     "FORMAT dicom\n\n%header\n\nBLANK IssuerofPatientID\n")

        report = check_recipe(path)          # no raise

        assert report.errors and not report.ok

    def test_a_missing_recipe_raises_rather_than_reporting(self, tmp_path):
        """Not the recipe's fault, so not a conformance finding."""
        with pytest.raises(FileNotFoundError):
            check_recipe(tmp_path / "nope.dicom")

    def test_the_summary_names_the_file_and_counts_both_levels(self, tmp_path):
        path = write(tmp_path, (
            "FORMAT dicom\n\n"
            "%filter blacklist\n"
            "LABEL x\n"
            "  contains Modality CT\n"
            "  || contains ImageType SAVE\n"
            "%header\n\n"
            "BLANK IssuerofPatientID\n"
        ), name="mine.dicom")

        summary = check_recipe(path).summary()

        assert summary.startswith("mine.dicom: 1 error(s), 1 warning(s)")

    def test_an_empty_report_is_not_falsy(self, tmp_path):
        """``if report:`` must not read as "there are findings"."""
        report = ConformanceReport(source="x.dicom", findings=())

        assert report, "a report is always truthy; ask .ok or .errors"
        assert report.ok
        assert report.recipe_path == "x.dicom", "reads as a recipe path too"

    def test_every_check_is_registered(self):
        """A check function defined but left out of CHECKS never runs."""
        import deid_lab.recipe.conformance as mod

        defined = {
            name for name in dir(mod)
            if name.startswith("_check_") and callable(getattr(mod, name))
        }
        registered = {c.__name__ for c in CHECKS}

        assert defined == registered, (
            f"not registered in CHECKS: {sorted(defined - registered)}"
        )


# ───────────────────────────────────────────────────────────────────────────
class TestReplacementRegistry:
    """The ``func:`` dispatch table the check and the processor share."""

    def test_the_registered_function_resolves(self):
        assert resolve("func:set_year") is set_year

    @pytest.mark.parametrize("value", [
        None, "", "set_year", "func:", "func:nope", "20200101", "ANON",
        "FUNC:set_year", " func:set_year",
    ])
    def test_everything_else_resolves_to_none(self, value):
        """Lookup is by exact value, prefix included.

        ``set_year`` without the prefix must not resolve: accepting a bare
        name makes ``func:`` decorative, and a typo'd prefix would then work
        by accident. The case and whitespace variants are here because the
        recipe format has no normalisation step -- what the parser captured is
        what the registry sees.
        """
        assert resolve(value) is None

    def test_implemented_values_carry_the_prefix(self):
        """What the conformance check compares recipe values against."""
        assert implemented_values() == {"func:set_year"}

    def test_the_registry_and_implemented_values_cannot_drift(self):
        """Registering a function is all it should take to support it."""
        assert implemented_values() == {
            f"func:{name}" for name in REPLACEMENTS
        }

    def test_a_newly_registered_function_is_accepted_by_the_check(
            self, tmp_path, monkeypatch):
        """The point of the registry: one edit, both consumers agree.

        Before it, ``IMPLEMENTED_FUNCS`` in the test file and a hard-coded
        ``if`` in the processor had to be kept in step by hand.
        """
        monkeypatch.setitem(REPLACEMENTS, "blank_it", lambda v: "")
        path = write(tmp_path,
                     "FORMAT dicom\n\n%header\n\nREPLACE StudyDate func:blank_it\n")

        assert check_recipe(path).ok

    def test_set_year_keeps_any_four_digit_year(self):
        """Bug #3: restricting to 19xx/20xx discarded the real year."""
        assert set_year("20231115") == "20230101"
        assert set_year("18991231") == "18990101"
        assert set_year("1976-06-16") == "19760101"
        assert set_year("NOT A DATE") == "00000101"


# ───────────────────────────────────────────────────────────────────────────
class TestCliPreflight:
    """Recipe findings reach the CLI through ``RunConfig.validate``.

    Phase 4d folded the conformance check into ``validate()``, so there is one
    report over the whole configuration and one ``--strict`` gate over it.
    These tests are about the recipe half of that report arriving.
    """

    def _run(self, tmp_path, recipe_body, *extra):
        from click.testing import CliRunner

        from deid_lab import cli

        recipe = write(tmp_path, recipe_body, name="cli.dicom")
        (tmp_path / "in").mkdir()
        return CliRunner().invoke(cli.cli, [
            "scan", "--input", str(tmp_path / "in"),
            "--recipe", str(recipe), "--no-ocr", *extra,
        ])

    # Both name PatientID and PatientName, so validate()'s row 5 stays quiet
    # and the only difference between them is the misspelled keyword.
    _PATIENT = "BLANK PatientID\nBLANK PatientName\n"
    BAD = f"FORMAT dicom\n\n%header\n\n{_PATIENT}BLANK IssuerofPatientID\n"
    GOOD = f"FORMAT dicom\n\n%header\n\n{_PATIENT}BLANK IssuerOfPatientID\n"

    def test_findings_are_reported_and_the_run_continues(self, tmp_path):
        result = self._run(tmp_path, self.BAD)

        assert result.exit_code == 0
        assert "1 error(s)" in result.output
        assert "IssuerofPatientID" in result.output

    def test_strict_refuses_to_run(self, tmp_path):
        result = self._run(tmp_path, self.BAD, "--strict")

        assert result.exit_code != 0
        assert "--no-strict" in result.output, "says how to proceed"
        assert "Traceback" not in result.output, "a message, not a crash"

    def test_a_clean_recipe_reports_no_errors(self, tmp_path):
        result = self._run(tmp_path, self.GOOD)

        assert result.exit_code == 0
        assert "1 error(s)" not in result.output
        assert "IssuerofPatientID" not in result.output

    def test_strict_accepts_a_clean_recipe(self, tmp_path):
        result = self._run(tmp_path, self.GOOD, "--strict")

        assert result.exit_code == 0

    def test_the_check_runs_before_the_pipeline_is_built(self, tmp_path,
                                                         monkeypatch):
        """Ordering is the point: a no-op recipe must not cost a model load.

        ``BatchPipeline.__init__`` is where OCR and GLiNER are constructed, so
        it stands in for "the expensive part" -- if it is reached before the
        error is raised, the ordering is wrong.

        Phase 4f moved the construction from ``cli.py`` into
        ``DeidRunner.__init__``, so the spy moved with it. The guarantee is
        unchanged: preflight runs before the runner exists.
        """
        import deid_lab.runner.runner as runner_mod

        built = []
        real = runner_mod.BatchPipeline

        def spy(*args, **kwargs):
            built.append(kwargs)
            return real(*args, **kwargs)

        monkeypatch.setattr(runner_mod, "BatchPipeline", spy)
        result = self._run(tmp_path, self.BAD, "--strict")

        assert result.exit_code != 0
        assert built == [], "the pipeline was constructed anyway"


# ───────────────────────────────────────────────────────────────────────────
class TestCommittedRecipes:
    """Every shipped recipe must be free of *errors*."""

    def test_recipe_directory_is_not_empty(self):
        assert recipe_paths(), f"no recipes found in {RECIPE_DIR}"

    @pytest.mark.parametrize("path", recipe_paths(), ids=lambda p: p.name)
    def test_no_error_level_findings(self, path):
        report = check_recipe(path)

        assert not report.errors, report.summary()

    @pytest.mark.parametrize("path", recipe_paths(), ids=lambda p: p.name)
    def test_warning_counts_are_pinned(self, path):
        """Warnings are tolerated but not allowed to grow silently.

        All of them are parser limitations around ``||``, and every one is a
        filter rule that does less than it says.  Phase 6 either implements OR
        or rewrites these rules; until then the count must not drift, because
        a new one would mean a new rule was written against semantics the
        parser does not have.
        """
        expected = {
            "production_header_deid.dicom": 14,
            "example_recipe.dicom": 1,
        }
        report = check_recipe(path)

        assert len(report.warnings) == expected[path.name], report.summary()

    def test_the_production_recipes_warnings_are_all_about_or(self):
        report = check_recipe(RECIPE_DIR / "production_header_deid.dicom")

        assert {f.check for f in report.warnings} == {
            "discarded-continuation",
            "or-swallowed-into-value",
            "dropped-or-alternative",
        }

    def test_burned_in_annotation_loses_seven_alternatives(self):
        """The most consequential instance, named so it cannot be lost.

        ``contains BurnedInAnnotation YES`` is among the discarded lines --
        the tag whose entire purpose is to declare that an image has text
        burned into it.  Phase 6 must not enable filters before fixing this.
        """
        report = check_recipe(RECIPE_DIR / "production_header_deid.dicom")
        discarded = checks_named(report, "discarded-continuation")

        assert len(discarded) == 7
        assert any("BurnedInAnnotation" in f.message for f in discarded)


class TestProductionRecipeSpecifics:
    """Assertions specific to the production header recipe."""

    PATH = RECIPE_DIR / "production_header_deid.dicom"

    @pytest.fixture
    def recipe(self):
        if not self.PATH.exists():
            pytest.skip(f"{self.PATH.name} not present")
        return RecipeParser().parse(str(self.PATH))

    def test_high_value_identifiers_are_covered(self, recipe):
        """The thirteen tags that were silently surviving before the fix."""
        required = {
            "IssuerOfPatientID", "PhysiciansOfRecord",
            "NameOfPhysiciansReadingStudy", "CountryOfResidence",
            "RegionOfResidence", "BranchOfService", "CommentsOnRadiationDose",
            "ReasonForTheRequestedProcedure",
            "NamesOfIntendedRecipientsOfResults", "AddressTrial",
            "TelephoneNumberTrial", "CurrentObserverTrial",
            "FillerOrderNumberImagingServiceRequest",
        }
        named = {a.tag_name for a in recipe.header_actions}
        missing = sorted(required - named)
        assert not missing, f"no longer covered: {missing}"

    def test_patient_id_and_name_are_deliberately_absent(self, recipe):
        """This recipe relies on the lookup table for the primary identifiers.

        Pinned because it is load-bearing: it is what lets an in-place
        re-processing run preserve the blinded PatientID.  Adding
        ``BLANK PatientID`` here would silently destroy linkage.
        """
        named = {a.tag_name for a in recipe.header_actions}
        assert "PatientID" not in named
        assert "PatientName" not in named

    def test_every_replace_is_set_year(self, recipe):
        replaces = [a for a in recipe.header_actions
                    if a.action_type == ActionType.REPLACE]
        assert len(replaces) == 98
        assert {a.value for a in replaces} == {"func:set_year"}
        assert {a.value for a in replaces} <= implemented_values()


# ───────────────────────────────────────────────────────────────────────────
class TestRegressionAgainstTheFixedRecipe:
    """Would the check have caught what 01b72a4 corrected?

    The plan's exit criterion reads "conformance check finds the 21 recipe
    typos", which cannot be satisfied as written: the count was corrected to
    31 in Rev. 6 by normalising against pydicom's dictionary, and the
    committed recipes have been clean since. The production recipe was added
    to git *already corrected*, so only the example recipe has a pre-fix
    version to check.
    """

    def _pre_fix(self, tmp_path, name):
        repo = Path(__file__).resolve().parents[2]
        try:
            blob = subprocess.run(
                ["git", "show", f"01b72a4^:deid_lab/recipes/{name}"],
                cwd=repo, capture_output=True, text=True, timeout=30,
            )
        except (OSError, subprocess.SubprocessError) as exc:
            pytest.skip(f"git unavailable: {exc}")
        if blob.returncode != 0:
            pytest.skip(f"01b72a4^ not reachable: {blob.stderr.strip()[:80]}")
        return write(tmp_path, blob.stdout, name=name)

    @pytest.mark.slow
    def test_the_pre_fix_example_recipe_is_caught(self, tmp_path):
        path = self._pre_fix(tmp_path, "example_recipe.dicom")

        report = check_recipe(path)
        unresolvable = checks_named(report, "unresolvable-tag")

        assert {f.message.split()[1] for f in unresolvable} == {
            "IssuerofPatientID", "NameofPhysiciansReadingStudy",
        }

    @pytest.mark.slow
    def test_todays_example_recipe_is_clean_of_them(self, tmp_path):
        """The other half of the pair: the fix is what made it pass."""
        report = check_recipe(RECIPE_DIR / "example_recipe.dicom")

        assert not checks_named(report, "unresolvable-tag")
