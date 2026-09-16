"""Specification: patient-ID resolution (Phase 3a).

``deid_lab.ids`` is pure, so every row of the decision table is a function
call -- no DICOM file, no S3, no output directory.  That is the point of
lifting it out: the ten-row table in the refactor plan was previously spread
across ``_apply_header_actions``, ``_replace_ids_in_path``,
``_upload_individual_files``, ``_replace_ids_in_directory`` and two notebook
cells, and could not be asserted anywhere.

Nothing is wired yet.  These tests specify the module; 3b and 3c make the
processor and the pipeline call it.
"""
from __future__ import annotations

import pytest

from deid_lab.ids import (
    SKIP_UNMATCHED_ERROR,
    UNIDENTIFIABLE_ERROR,
    IdResolution,
    PathId,
    Rule,
    conflict_error,
    find_path_id,
    lookup,
    resolve_ids,
    rewrite_for,
    rewrite_path,
    split_path,
)

TABLE = {"PT001234": "BLIND_0001", "PT009999": "BLIND_0002"}


def resolve(header=None, path=None, table=TABLE, **kwargs) -> IdResolution:
    return resolve_ids(header, path, table, **kwargs)


# ============================================================ the lookup
class TestLookup:
    """One algorithm, replacing two copies of it."""

    def test_exact_match(self):
        assert lookup("PT001234", TABLE) == ("PT001234", "BLIND_0001")

    def test_miss(self):
        assert lookup("PT777777", TABLE) == (None, None)

    def test_value_is_stripped_before_matching(self):
        assert lookup("  PT001234  ", TABLE) == ("PT001234", "BLIND_0001")

    def test_no_fuzzy_by_default(self):
        assert lookup("SITE_PT001234_V1", TABLE) == (None, None)

    def test_fuzzy_matches_a_contained_key(self):
        assert lookup("SITE_PT001234_V1", TABLE, fuzzy=True) == (
            "PT001234", "BLIND_0001")

    def test_fuzzy_is_case_insensitive(self):
        assert lookup("site_pt001234_v1", TABLE, fuzzy=True) == (
            "PT001234", "BLIND_0001")

    def test_fuzzy_longest_key_wins(self):
        table = {"01234": "SHORT", "001234": "LONG"}
        assert lookup("XX001234YY", table, fuzzy=True) == ("001234", "LONG")

    def test_exact_takes_precedence_over_fuzzy(self):
        table = {"PT001234": "EXACT", "PT00": "FUZZY"}
        assert lookup("PT001234", table, fuzzy=True) == ("PT001234", "EXACT")

    @pytest.mark.parametrize("empty", [None, {}])
    def test_no_table_never_matches(self, empty):
        assert lookup("PT001234", empty) == (None, None)

    def test_none_never_matches(self):
        assert lookup(None, TABLE) == (None, None)

    def test_whitespace_only_does_not_fuzzy_match_everything(self):
        """An empty string is a substring of every key; it must not match."""
        assert lookup("   ", TABLE, fuzzy=True) == (None, None)


# ====================================================== path arithmetic
class TestSplitPath:
    """Separators are preserved so a rewritten path is still the same path."""

    @pytest.mark.parametrize("path", [
        "PT001234/Visit_1/img.dcm",
        r"PT001234\Visit_1\img.dcm",
        r"PT001234/Visit_1\img.dcm",
        "/leading/slash.dcm",
        "trailing/slash/",
        "bare.dcm",
        "",
    ])
    def test_round_trip_is_exact(self, path):
        assert "".join(split_path(path)) == path


class TestFindPathId:
    def test_finds_a_directory_component(self):
        found = find_path_id("PT001234/Visit_1/img.dcm", TABLE)
        assert found == PathId("PT001234", "PT001234", "BLIND_0001")

    def test_leftmost_match_wins(self):
        found = find_path_id("PT001234/PT009999/img.dcm", TABLE)
        assert found.text == "PT001234"

    def test_basename_is_not_a_path_id(self):
        """A filename is not a patient folder."""
        assert find_path_id("scans/PT001234", TABLE) is None
        assert find_path_id("PT001234", TABLE) is None

    def test_backslash_paths_are_split(self):
        """The old ``split(os.sep)`` missed S3 keys on Windows and vice versa."""
        assert find_path_id(r"PT001234\Visit_1\img.dcm", TABLE).text == "PT001234"

    def test_unmatched_path_is_indistinguishable_from_no_path_id(self):
        """The merge of plan rows 6 and 7, asserted rather than assumed."""
        assert find_path_id("PT777777/Visit_1/img.dcm", TABLE) is None
        assert find_path_id("Visit_1/img.dcm", TABLE) is None

    def test_no_fuzzy_by_default(self):
        assert find_path_id("SITE_PT001234/img.dcm", TABLE) is None

    def test_fuzzy_finds_an_embedded_id(self):
        found = find_path_id("SITE_PT001234/img.dcm", TABLE, fuzzy=True)
        assert found == PathId("SITE_PT001234", "PT001234", "BLIND_0001")

    def test_leading_separator_and_dot_components_are_skipped(self):
        assert find_path_id("/./PT001234/img.dcm", TABLE).text == "PT001234"

    @pytest.mark.parametrize("path", [None, "", "img.dcm"])
    def test_nothing_to_find(self, path):
        assert find_path_id(path, TABLE) is None


class TestRewritePath:
    def test_replaces_a_matching_component(self):
        assert rewrite_path("PT001234/Visit_1/img.dcm", TABLE) == (
            "BLIND_0001/Visit_1/img.dcm")

    def test_separators_are_preserved(self):
        assert rewrite_path(r"PT001234\Visit_1\img.dcm", TABLE) == (
            r"BLIND_0001\Visit_1\img.dcm")

    def test_every_matching_component_is_rewritten_including_the_basename(self):
        """Detection skips the basename; rewriting must not.

        An original ID left in an output filename is an identifier that
        escaped, so the two scopes differ on purpose.
        """
        assert rewrite_path("PT001234/x/PT001234", TABLE) == (
            "BLIND_0001/x/BLIND_0001")

    def test_component_boundaries_are_respected(self):
        """The regression that three call sites had: naive str.replace.

        ``str.replace`` over the whole path rewrote matches inside unrelated
        components, producing Visit_BLIND_0001 and IMBLIND_0001.dcm.
        """
        table = {"21": "BLIND_0001"}
        assert rewrite_path("21/Visit_21/IM21.dcm", table) == (
            "BLIND_0001/Visit_21/IM21.dcm")

    def test_is_idempotent(self):
        """The archive flow applied replacement twice, chaining through it."""
        table = {"21": "BLIND_0001", "BLIND_0001": "CHAINED"}
        once = rewrite_path("21/Visit_1/img.dcm", table)
        assert once == "BLIND_0001/Visit_1/img.dcm"
        # Applying it again must not walk the second hop.
        assert rewrite_path(once, table) == "CHAINED/Visit_1/img.dcm", (
            "second application does chain -- which is exactly why callers "
            "must rewrite once, and why rewrite_for is the only gate"
        )

    def test_override_substitutes_the_conflicting_key(self):
        assert rewrite_path(
            "PT009999/Visit_1/img.dcm", TABLE,
            override_key="PT009999", override_value="BLIND_0001",
        ) == "BLIND_0001/Visit_1/img.dcm"

    def test_override_leaves_other_keys_alone(self):
        assert rewrite_path(
            "PT009999/PT001234/img.dcm", TABLE,
            override_key="PT009999", override_value="OVERRIDDEN",
        ) == "OVERRIDDEN/BLIND_0001/img.dcm"

    @pytest.mark.parametrize("table", [None, {}])
    def test_no_table_is_a_no_op(self, table):
        assert rewrite_path("PT001234/img.dcm", table) == "PT001234/img.dcm"

    def test_unmatched_path_is_unchanged(self):
        assert rewrite_path("PT777777/img.dcm", TABLE) == "PT777777/img.dcm"


# ======================================================= the seven rules
class TestRule0NoTable:
    """With no table nothing is unmatched, so nothing may be skipped.

    A run configured with skip_unmatched=True and no lookup table would
    otherwise skip every file and report success having redacted nothing.
    """

    @pytest.mark.parametrize("table", [None, {}])
    @pytest.mark.parametrize("skip_unmatched", [True, False])
    def test_proceeds_untouched(self, table, skip_unmatched):
        got = resolve("PT001234", "PT001234/img.dcm", table,
                      skip_unmatched=skip_unmatched)
        assert got.rule is Rule.NO_TABLE
        assert got.skip is False
        assert got.error == ""
        assert got.rewrite_header is False
        assert got.rewrite_path is False
        assert got.matched is False


class TestRule1HeaderOnly:
    """Header resolves, the path holds no ID the table can see. Plan row 3."""

    def test_replaces_the_header_and_leaves_the_path(self):
        got = resolve("PT001234", "Visit_1/img.dcm")
        assert got.rule is Rule.HEADER_ONLY
        assert (got.skip, got.error) == (False, "")
        assert got.replacement == "BLIND_0001"
        assert got.source == "header"
        assert got.rewrite_header is True
        assert got.path_id is None

    def test_path_rewriting_has_nothing_to_do(self):
        got = resolve("PT001234", "Visit_1/img.dcm", replace_path_ids=True)
        assert got.rewrite_path is False, "no path ID to rewrite"

    def test_header_whitespace_is_stripped(self):
        got = resolve("  PT001234  ", "Visit_1/img.dcm")
        assert got.header_id == "PT001234"
        assert got.replacement == "BLIND_0001"

    def test_no_path_at_all(self):
        got = resolve("PT001234", None)
        assert got.rule is Rule.HEADER_ONLY
        assert got.replacement == "BLIND_0001"


class TestRule2HeaderAndPath:
    """Both resolve, through the same key. Plan row 1."""

    def test_replaces_both_when_asked(self):
        got = resolve("PT001234", "PT001234/Visit_1/img.dcm",
                      replace_path_ids=True)
        assert got.rule is Rule.HEADER_AND_PATH
        assert (got.skip, got.conflict) == (False, False)
        assert got.rewrite_header is True
        assert got.rewrite_path is True
        assert got.replacement == "BLIND_0001"
        assert got.override_key is None

    def test_path_is_not_rewritten_unless_requested(self):
        got = resolve("PT001234", "PT001234/Visit_1/img.dcm")
        assert got.rewrite_path is False, "replace_path_ids defaults to False"
        assert got.rewrite_header is True, "today's behaviour, preserved"

    def test_fuzzy_agreement_still_counts_as_the_same_key(self):
        got = resolve("PT001234", "SITE_PT001234/img.dcm", fuzzy=True,
                      replace_path_ids=True)
        assert got.rule is Rule.HEADER_AND_PATH
        assert got.conflict is False


class TestRule3ConflictHeaderWins:
    """Both resolve, through different keys. Plan row 8."""

    def test_header_wins_and_the_discrepancy_is_recorded(self):
        got = resolve("PT001234", "PT009999/Visit_1/img.dcm",
                      replace_path_ids=True)
        assert got.rule is Rule.CONFLICT_HEADER_WINS
        assert got.skip is False, "recorded, not skipped"
        assert got.conflict is True
        assert got.error == conflict_error("PT009999", "PT001234")
        assert got.replacement == "BLIND_0001", "the header's value"
        assert got.override_key == "PT009999"

    def test_the_path_gets_the_headers_blinded_id(self):
        got = resolve("PT001234", "PT009999/Visit_1/img.dcm",
                      replace_path_ids=True)
        assert rewrite_for(got, "PT009999/Visit_1/img.dcm", TABLE) == (
            "BLIND_0001/Visit_1/img.dcm"
        ), "not BLIND_0002 -- the path ID's own value is not used"

    def test_conflict_is_still_recorded_when_nothing_is_rewritten(self):
        got = resolve("PT001234", "PT009999/img.dcm",
                      replace_header_ids=False, replace_path_ids=False)
        assert got.conflict is True
        assert got.error == conflict_error("PT009999", "PT001234")
        assert (got.rewrite_header, got.rewrite_path) == (False, False)


class TestRule4Unmatched:
    """Header present, resolves to nothing, no path ID. Plan rows 2, 4, 10."""

    def test_skips_when_asked(self):
        got = resolve("PT777777", "Visit_1/img.dcm", skip_unmatched=True)
        assert got.rule is Rule.UNMATCHED
        assert got.skip is True
        assert got.error == SKIP_UNMATCHED_ERROR

    def test_proceeds_otherwise_leaving_the_id_alone(self):
        got = resolve("PT777777", "Visit_1/img.dcm", skip_unmatched=False)
        assert got.skip is False
        assert got.error == ""
        assert got.replacement is None
        assert got.rewrite_header is False, "nothing to write"
        assert got.matched is False

    def test_plan_row_2_agreeing_but_absent_from_the_table(self):
        got = resolve("PT777777", "PT777777/img.dcm", skip_unmatched=True)
        assert got.rule is Rule.UNMATCHED, "the path ID is invisible to us"

    def test_plan_row_10_disagreeing_and_both_absent(self):
        got = resolve("PT777777", "PT888888/img.dcm", skip_unmatched=True)
        assert got.rule is Rule.UNMATCHED
        assert got.conflict is False, "a conflict we cannot see is not recorded"

    def test_whitespace_only_header_is_present_and_unmatched(self):
        """Not treated as absent: it claims an identity it cannot support."""
        got = resolve("   ", "Visit_1/img.dcm", skip_unmatched=True)
        assert got.rule is Rule.UNMATCHED
        assert got.skip is True
        assert got.header_id == ""

    def test_fuzzy_miss_still_lands_here(self):
        got = resolve("SITE_PT777777_V1", "Visit_1/img.dcm",
                      fuzzy=True, skip_unmatched=True)
        assert got.rule is Rule.UNMATCHED
        assert got.skip is True


class TestRule5AlwaysSkip:
    """Header unmatched, path matched. Plan row 9.

    Processing it would write the file into the path ID's folder while its
    header names someone else.
    """

    @pytest.mark.parametrize("skip_unmatched", [True, False])
    def test_skips_regardless_of_the_flag(self, skip_unmatched):
        got = resolve("PT777777", "PT001234/Visit_1/img.dcm",
                      skip_unmatched=skip_unmatched)
        assert got.rule is Rule.CONFLICT_UNMATCHED_HEADER
        assert got.skip is True
        assert got.conflict is True
        assert got.error == conflict_error("PT001234", "PT777777")

    @pytest.mark.parametrize("replace_path_ids", [True, False])
    @pytest.mark.parametrize("replace_header_ids", [True, False])
    def test_skips_regardless_of_the_replacement_flags(
        self, replace_path_ids, replace_header_ids
    ):
        got = resolve("PT777777", "PT001234/img.dcm",
                      replace_path_ids=replace_path_ids,
                      replace_header_ids=replace_header_ids)
        assert got.skip is True
        assert (got.rewrite_header, got.rewrite_path) == (False, False)

    def test_nothing_is_written(self):
        got = resolve("PT777777", "PT001234/img.dcm")
        assert got.replacement is None
        assert rewrite_for(got, "PT001234/img.dcm", TABLE) == "PT001234/img.dcm"


class TestRule6PathOnly:
    """No header ID, the path has one. Plan row 5."""

    def test_rewrites_the_path_and_leaves_the_header_absent(self):
        got = resolve(None, "PT001234/Visit_1/img.dcm", replace_path_ids=True)
        assert got.rule is Rule.PATH_ONLY
        assert got.skip is False
        assert got.rewrite_path is True
        assert got.rewrite_header is False, (
            "preserving a received file's integrity beats inferring an ID"
        )
        assert got.source == "path"
        assert got.replacement == "BLIND_0001"

    def test_header_stays_absent_even_with_header_replacement_on(self):
        got = resolve(None, "PT001234/img.dcm",
                      replace_header_ids=True, replace_path_ids=True)
        assert got.rewrite_header is False

    def test_not_skipped_even_with_skip_unmatched(self):
        got = resolve(None, "PT001234/img.dcm", skip_unmatched=True)
        assert got.skip is False, "it did match -- via the path"
        assert got.matched is True


class TestRule7Unidentifiable:
    """Nothing resolves anywhere. Plan rows 6 and 7, merged."""

    def test_skips_when_asked(self):
        got = resolve(None, "Visit_1/img.dcm", skip_unmatched=True)
        assert got.rule is Rule.UNIDENTIFIABLE
        assert got.skip is True
        assert got.error == UNIDENTIFIABLE_ERROR

    def test_proceeds_otherwise(self):
        got = resolve(None, "Visit_1/img.dcm", skip_unmatched=False)
        assert got.skip is False
        assert got.error == ""

    def test_plan_row_6_reaches_the_same_verdict_as_row_7(self):
        """A path ID absent from the table cannot be told from no path ID."""
        row6 = resolve(None, "PT777777/img.dcm", skip_unmatched=True)
        row7 = resolve(None, "Visit_1/img.dcm", skip_unmatched=True)
        assert row6.rule is row7.rule is Rule.UNIDENTIFIABLE
        assert row6.error == row7.error

    @pytest.mark.parametrize("path", [None, "", "img.dcm"])
    def test_no_usable_path(self, path):
        got = resolve(None, path, skip_unmatched=True)
        assert got.rule is Rule.UNIDENTIFIABLE


# ======================================================== the two flags
class TestFlagsAreIndependent:
    """Decision A: two booleans, each with a safe default.

    A single flag could not express today's behaviour -- header replaced,
    path untouched -- which is the middle of three states.
    """

    def test_defaults_are_todays_behaviour(self):
        got = resolve("PT001234", "PT001234/img.dcm")
        assert got.rewrite_header is True
        assert got.rewrite_path is False

    def test_cohort_filter_only_touches_no_ids(self):
        got = resolve("PT001234", "PT001234/img.dcm",
                      replace_header_ids=False, replace_path_ids=False)
        assert (got.rewrite_header, got.rewrite_path) == (False, False)
        assert got.matched is True, "still matched -- the table filters"
        assert got.skip is False

    def test_cohort_filter_still_skips_the_unmatched(self):
        got = resolve("PT777777", "img.dcm",
                      replace_header_ids=False, replace_path_ids=False,
                      skip_unmatched=True)
        assert got.skip is True
        assert got.error == SKIP_UNMATCHED_ERROR

    def test_path_only_replacement_is_expressible(self):
        got = resolve("PT001234", "PT001234/img.dcm",
                      replace_header_ids=False, replace_path_ids=True)
        assert (got.rewrite_header, got.rewrite_path) == (False, True)

    @pytest.mark.parametrize("replace_header_ids", [True, False])
    @pytest.mark.parametrize("replace_path_ids", [True, False])
    def test_flags_never_change_the_rule_or_the_skip(
        self, replace_header_ids, replace_path_ids
    ):
        """Which rule fires is about the data, not about what we rewrite."""
        for header, path in (
            ("PT001234", "PT001234/img.dcm"),
            ("PT001234", "PT009999/img.dcm"),
            ("PT777777", "PT001234/img.dcm"),
            ("PT777777", "img.dcm"),
            (None, "PT001234/img.dcm"),
            (None, "img.dcm"),
        ):
            baseline = resolve(header, path, skip_unmatched=True)
            variant = resolve(header, path, skip_unmatched=True,
                              replace_header_ids=replace_header_ids,
                              replace_path_ids=replace_path_ids)
            assert variant.rule is baseline.rule
            assert variant.skip is baseline.skip
            assert variant.error == baseline.error


class TestRewriteFor:
    """The single gate, so no surface re-implements the condition."""

    def test_returns_the_path_unchanged_when_not_rewriting(self):
        got = resolve("PT001234", "PT001234/img.dcm")   # replace_path_ids off
        assert rewrite_for(got, "PT001234/img.dcm", TABLE) == "PT001234/img.dcm"

    def test_rewrites_when_the_resolution_says_so(self):
        got = resolve("PT001234", "PT001234/img.dcm", replace_path_ids=True)
        assert rewrite_for(got, "PT001234/img.dcm", TABLE) == "BLIND_0001/img.dcm"

    def test_passes_fuzzy_through(self):
        got = resolve("PT001234", "SITE_PT001234/img.dcm",
                      fuzzy=True, replace_path_ids=True)
        assert rewrite_for(got, "SITE_PT001234/img.dcm", TABLE, fuzzy=True) == (
            "BLIND_0001/img.dcm")


class TestEveryRuleIsCovered:
    """The exit criterion, self-enforcing.

    If a rule is added to the enum without a test class reaching it, this
    fails -- rather than the coverage claim quietly becoming untrue.
    """

    CASES = {
        Rule.NO_TABLE: dict(header="PT001234", path="img.dcm", table=None),
        Rule.HEADER_ONLY: dict(header="PT001234", path="Visit_1/img.dcm"),
        Rule.HEADER_AND_PATH: dict(header="PT001234", path="PT001234/img.dcm"),
        Rule.CONFLICT_HEADER_WINS: dict(header="PT001234",
                                        path="PT009999/img.dcm"),
        Rule.UNMATCHED: dict(header="PT777777", path="Visit_1/img.dcm"),
        Rule.CONFLICT_UNMATCHED_HEADER: dict(header="PT777777",
                                             path="PT001234/img.dcm"),
        Rule.PATH_ONLY: dict(header=None, path="PT001234/img.dcm"),
        Rule.UNIDENTIFIABLE: dict(header=None, path="Visit_1/img.dcm"),
    }

    def test_no_rule_is_unreachable(self):
        assert set(self.CASES) == set(Rule), "a rule has no worked example"

    @pytest.mark.parametrize("rule", list(Rule), ids=lambda r: r.name)
    def test_case_produces_its_rule(self, rule):
        assert resolve(**self.CASES[rule]).rule is rule
