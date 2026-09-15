"""Conformance checks over the recipes shipped in this repo.

A recipe action naming a keyword pydicom does not recognise is a silent
no-op: ``_apply_header_actions`` guards every action with ``hasattr``, so the
tag is skipped with no warning and the run reports success.  Twenty-nine such
actions were found in the production recipe -- thirteen of them carrying real
identifiers.

These tests are the miniature form of the recipe conformance check planned for
Phase 4.  They guard the committed recipes; the Phase 4 version will run
against whatever recipe a user supplies, before models load.
"""
from __future__ import annotations

import re
from pathlib import Path

import pytest
from pydicom.datadict import RepeatersDictionary, tag_for_keyword

from deid_lab.recipe.parser import RecipeParser
from deid_lab.recipe.tag_patterns import compile_tag_pattern
from deid_lab.types import ActionType

RECIPE_DIR = Path(__file__).parent.parent / "recipes"

# Keywords that legitimately cannot be resolved by ``hasattr``, with the
# reason each is tolerated.
KNOWN_UNRESOLVABLE = {
    # Repeating-group tag (60xx,4000).  pydicom cannot resolve a repeating
    # group by keyword, so the BLANK is a no-op -- but the pattern
    # ^60.{2}[34]000$ in the same recipe removes it anyway.
    "OverlayComments",
}

# Replacement methods the processor actually implements.
IMPLEMENTED_FUNCS = {"func:set_year"}


def recipe_paths():
    return sorted(RECIPE_DIR.glob("*.dicom"))


def test_recipe_directory_is_not_empty():
    assert recipe_paths(), f"no recipes found in {RECIPE_DIR}"


@pytest.mark.parametrize("path", recipe_paths(), ids=lambda p: p.name)
class TestRecipeConformance:
    """Every shipped recipe must be free of silent no-ops."""

    def test_every_header_action_names_a_real_tag(self, path):
        recipe = RecipeParser().parse(str(path))
        unresolvable = [
            f"{a.action_type.value.upper()} {a.tag_name}"
            for a in recipe.header_actions
            if tag_for_keyword(a.tag_name) is None
            and a.tag_name not in KNOWN_UNRESOLVABLE
        ]
        assert not unresolvable, (
            f"{path.name}: {len(unresolvable)} action(s) name a keyword pydicom "
            f"cannot resolve, so they are silent no-ops:\n  "
            + "\n  ".join(unresolvable)
        )

    def test_tolerated_exceptions_are_still_genuinely_unresolvable(self, path):
        """Guard the allow-list itself.

        If pydicom later resolves one of these, the entry should be removed
        rather than left masking a real problem.
        """
        recipe = RecipeParser().parse(str(path))
        names = {a.tag_name for a in recipe.header_actions}
        for tolerated in KNOWN_UNRESOLVABLE & names:
            assert tag_for_keyword(tolerated) is None, (
                f"{tolerated} now resolves; drop it from KNOWN_UNRESOLVABLE"
            )
            # ...and it must be a repeating-group tag, not simply a typo
            assert any(
                entry[4] == tolerated for entry in RepeatersDictionary.values()
            ), f"{tolerated} is not a repeating-group tag -- likely a typo"

    def test_every_remove_pattern_compiles(self, path):
        """A malformed pattern is swallowed at runtime and protects nothing."""
        recipe = RecipeParser().parse(str(path))
        broken = []
        for removal in recipe.regex_removals:
            try:
                compile_tag_pattern(removal.pattern)
            except re.error as exc:
                broken.append(f"{removal.pattern!r}: {exc}")
        assert not broken, f"{path.name}: malformed REMOVE pattern(s):\n  " + "\n  ".join(broken)

    def test_no_remove_pattern_is_dead_under_full_matching(self, path):
        """A pattern that cannot match an 8-character id removes nothing.

        Matching is ``fullmatch`` (bug #10), so a pattern that was written
        against the old prefix-anchored behaviour -- ``^200d`` naming a whole
        group, say -- now silently protects nothing.  A committed recipe must
        not contain one.  Probed rather than reasoned about: every pattern has
        to match at least one id out of a broad sample.
        """
        recipe = RecipeParser().parse(str(path))
        sample = [
            f"{group:04x}{elem:04x}"
            for group in (0x0008, 0x0009, 0x0010, 0x200d, 0x5000, 0x5002,
                          0x6000, 0x6002, 0x7fe0)
            for elem in (0x0000, 0x0010, 0x1001, 0x3000, 0x4000, 0x0100)
        ]
        dead = [
            removal.pattern
            for removal in recipe.regex_removals
            if not any(compile_tag_pattern(removal.pattern).fullmatch(t) for t in sample)
        ]
        assert not dead, (
            f"{path.name}: REMOVE pattern(s) match nothing under fullmatch -- "
            f"rewrite as a gggg,eeee tag spec:\n  " + "\n  ".join(dead)
        )

    def test_every_filter_marker_names_a_valid_list(self, path):
        """A malformed ``%filter`` marker silently drops its section's rules.

        The parser warns and skips rather than raising, so the header actions
        in the same file still apply -- which means a typo'd list name would
        otherwise cost a whole section of rules with nothing failing.
        """
        from deid_lab.types import FilterType

        valid = {f.value for f in FilterType}
        bad = []
        for lineno, line in enumerate(
            path.read_text(encoding="utf-8").splitlines(), start=1
        ):
            stripped = line.strip()
            if not stripped.startswith("%filter"):
                continue
            parts = stripped.split()
            if len(parts) < 2 or parts[1].lower() not in valid:
                bad.append(f"line {lineno}: {stripped!r}")

        assert not bad, (
            f"{path.name}: %filter marker(s) naming no valid list "
            f"({', '.join(sorted(valid))}):\n  " + "\n  ".join(bad)
        )

    def test_every_replace_uses_an_implemented_function(self, path):
        """Only ``func:set_year`` is implemented; any other value is a no-op.

        ``_apply_header_actions`` has no ``else`` branch under REPLACE, so a
        literal value parses, is carried in the Recipe, and does nothing.
        """
        recipe = RecipeParser().parse(str(path))
        unimplemented = sorted({
            f"REPLACE {a.tag_name} {a.value}"
            for a in recipe.header_actions
            if a.action_type == ActionType.REPLACE
            and a.value not in IMPLEMENTED_FUNCS
        })
        assert not unimplemented, (
            f"{path.name}: REPLACE value(s) with no implementation -- these do "
            f"nothing:\n  " + "\n  ".join(unimplemented)
        )

    def test_no_filter_rule_matches_every_file(self, path):
        """A LABEL with no predicates matches everything.

        ``RuleEngine.evaluate_dataset`` ends ``return len(rule.predicates) == 0``,
        so a rule whose predicates all failed to parse becomes a universal
        match.  Harmless today because filters are not applied -- a hazard the
        moment they are (Phase 6).
        """
        recipe = RecipeParser().parse(str(path))
        universal = [r.label for r in recipe.rules if not r.predicates]
        assert not universal, (
            f"{path.name}: {len(universal)} rule(s) have no predicates and "
            f"would match every file:\n  " + "\n  ".join(universal)
        )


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
