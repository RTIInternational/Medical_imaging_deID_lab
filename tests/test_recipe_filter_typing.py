"""Each %filter section's rules carry that section's own list type (bug #14).

The parser used to keep the list type on the instance as
``current_filter_type``, assigned while ``_split_sections`` scanned the file.
But sections are not parsed until that scan has finished, so by then the
attribute held whatever the *last* ``%filter`` line said, and every rule in
the file inherited it.

Both shipped recipes declare whitelist, graylist and blacklist. Before the
fix, every rule in them came out blacklist -- 5 of 5 in the example and 118
of 118 in production, where the correct split is 2 / 109 / 7. Nothing
consumed ``recipe.rules`` yet, so the misclassification was inert; Phase 6
turns it into redaction behaviour, which is why it had to be fixed first.
"""
from __future__ import annotations

from pathlib import Path

import pytest

from deid_lab.recipe.parser import RecipeParser

RECIPES = Path(__file__).parent.parent / "recipes"


def parse(tmp_path, text: str):
    path = tmp_path / "r.dicom"
    path.write_text(text, encoding="utf-8")
    return RecipeParser().parse(str(path))


def typed(recipe):
    """Map label -> filter type value."""
    return {r.label: r.filter_type.value for r in recipe.rules}


class TestEachSectionKeepsItsOwnType:
    def test_three_sections_three_types(self, tmp_path):
        recipe = parse(tmp_path, """
%filter whitelist
LABEL Clean
contains Modality CT

%filter graylist
LABEL Suspect
contains Modality US

%filter blacklist
LABEL Dirty
contains BurnedInAnnotation YES

%header
BLANK PatientName
""")

        assert typed(recipe) == {
            "Clean": "whitelist",
            "Suspect": "graylist",
            "Dirty": "blacklist",
        }

    def test_the_last_section_does_not_win(self, tmp_path):
        """The exact shape of bug #14: blacklist last, so everything was black."""
        recipe = parse(tmp_path, """
%filter whitelist
LABEL First
contains Modality CT

%filter blacklist
LABEL Last
contains Modality US
""")

        assert typed(recipe)["First"] == "whitelist", "not overwritten by 'Last'"

    def test_the_first_section_does_not_win_either(self, tmp_path):
        """Order-independence, so this cannot pass by luck."""
        recipe = parse(tmp_path, """
%filter blacklist
LABEL First
contains Modality CT

%filter whitelist
LABEL Last
contains Modality US
""")

        assert typed(recipe) == {"First": "blacklist", "Last": "whitelist"}

    def test_several_rules_in_one_section_share_its_type(self, tmp_path):
        recipe = parse(tmp_path, """
%filter graylist
LABEL A
contains Modality CT
LABEL B
contains Modality US
LABEL C
contains Modality MR
""")

        assert set(typed(recipe).values()) == {"graylist"}
        assert len(recipe.rules) == 3, "no rule lost at a section boundary"

    def test_repeated_sections_of_the_same_type_are_fine(self, tmp_path):
        recipe = parse(tmp_path, """
%filter whitelist
LABEL A
contains Modality CT

%filter graylist
LABEL B
contains Modality US

%filter whitelist
LABEL C
contains Modality MR
""")

        assert typed(recipe) == {"A": "whitelist", "B": "graylist", "C": "whitelist"}

    def test_case_is_ignored_in_the_list_name(self, tmp_path):
        recipe = parse(tmp_path, """
%filter WhiteList
LABEL A
contains Modality CT
""")

        assert typed(recipe) == {"A": "whitelist"}


class TestMalformedFilterMarkers:
    """A bad marker skips its own rules; it must not borrow a neighbour's type."""

    def test_an_unknown_list_name_is_warned_and_skipped(self, tmp_path, caplog):
        import logging

        with caplog.at_level(logging.WARNING, logger="deid_lab.recipe.parser"):
            recipe = parse(tmp_path, """
%filter blacklist
LABEL Real
contains Modality CT

%filter chartreuse
LABEL Bogus
contains Modality US
""")

        assert typed(recipe) == {"Real": "blacklist"}, "Bogus skipped, not blacklisted"
        assert "chartreuse" in caplog.text
        assert "whitelist, graylist, blacklist" in caplog.text, "names the valid ones"

    def test_a_bare_filter_marker_is_warned_and_skipped(self, tmp_path, caplog):
        """A marker with no name used to inherit the previous section's type."""
        import logging

        with caplog.at_level(logging.WARNING, logger="deid_lab.recipe.parser"):
            recipe = parse(tmp_path, """
%filter blacklist
LABEL Real
contains Modality CT

%filter
LABEL Nameless
contains Modality US
""")

        assert typed(recipe) == {"Real": "blacklist"}
        assert "names no list" in caplog.text

    def test_header_actions_still_apply_despite_a_bad_marker(self, tmp_path):
        """The header path is what protects PHI; a filter typo must not stop it."""
        recipe = parse(tmp_path, """
%filter nonsense
LABEL Ignored
contains Modality CT

%header
BLANK PatientName
BLANK InstitutionName
""")

        assert recipe.rules == []
        assert len(recipe.header_actions) == 2, "header section unaffected"


class TestShippedRecipes:
    @pytest.mark.parametrize(
        "name,expected",
        [
            ("example_recipe.dicom", {"whitelist": 2, "graylist": 1, "blacklist": 2}),
            ("production_header_deid.dicom",
             {"whitelist": 2, "graylist": 109, "blacklist": 7}),
        ],
    )
    def test_the_real_split(self, name, expected):
        """Regression values, measured. All were 'blacklist' before the fix."""
        from collections import Counter

        path = RECIPES / name
        if not path.exists():
            pytest.skip(f"{name} not present")

        recipe = RecipeParser().parse(str(path))
        counts = dict(Counter(r.filter_type.value for r in recipe.rules))

        assert counts == expected
        assert sum(counts.values()) == sum(expected.values()), "no rules lost"

    def test_the_parser_holds_no_state_between_files(self):
        """One RecipeParser reused across recipes must not carry types over."""
        parser = RecipeParser()
        first = parser.parse(str(RECIPES / "example_recipe.dicom"))
        second = parser.parse(str(RECIPES / "example_recipe.dicom"))

        assert typed(first) == typed(second)
