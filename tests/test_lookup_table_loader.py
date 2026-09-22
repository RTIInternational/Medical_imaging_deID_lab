"""``ids.load_lookup_table`` -- the one CSV/TSV parser (Phase 5b).

``DICOMProcessor`` and ``BatchPipeline`` held 81%-identical copies of this,
and ``RunConfig.validate`` reached the second by building a
``BatchPipeline.__new__`` shell and calling its bound method unbound. 5b
merged them.

**None of the parser's format tolerance had a test.** Six mutations survived
the 835-test suite on the first pass -- stripping either column, the UTF-8 BOM,
the sniffer's delimiter set, the tab fallback, and disabling sniffing
altogether. Every one of those exists for a reason (a hand-edited table, an
Excel export, a TSV) and none of them was exercised: every lookup table in the
suite was a clean comma-separated UTF-8 file. This module covers the surface
that tolerance is for.

The mapping is ``{original: replacement}`` taken **by column position**, not
by name. Callers own the logging and the decision about what an unusable table
means -- see ``require_usable_table``.
"""
from __future__ import annotations

import pytest

from deid_lab.ids import load_lookup_table


def write(tmp_path, text, *, name="table.csv", encoding="utf-8"):
    path = tmp_path / name
    path.write_text(text, encoding=encoding)
    return str(path)


# ───────────────────────────────────────────────────────────────────────────
# Delimiters
# ───────────────────────────────────────────────────────────────────────────
class TestDelimiters:
    @pytest.mark.parametrize(
        "label,sep",
        [("comma", ","), ("tab", "\t"), ("semicolon", ";"), ("pipe", "|")],
    )
    def test_each_supported_delimiter_is_detected(self, tmp_path, label, sep):
        """All four come from the sniffer's ``delimiters`` set.

        Semicolon and pipe depend on it *entirely*: the fallback below only
        knows tab and comma, so narrowing the sniffer to ``","`` reads a
        semicolon file as one column and the table silently loads empty.
        """
        path = write(
            tmp_path,
            f"patient_id{sep}blinded_id\nPT01{sep}B1\nPT02{sep}B2\n",
            name=f"{label}.csv",
        )

        mapping, fieldnames = load_lookup_table(path)

        assert mapping == {"PT01": "B1", "PT02": "B2"}
        assert fieldnames == ["patient_id", "blinded_id"]

    def test_a_ragged_tsv_falls_back_to_tab_when_sniffing_fails(self, tmp_path):
        """The only case that reaches the fallback branch.

        ``csv.Sniffer`` raises on inconsistent column counts, and then
        ``"\\t" if "\\t" in sample else ","`` is what saves the file. Any
        *well-formed* TSV sniffs correctly, so the fallback looks dead until
        you feed it a hand-edited table -- which is exactly where ragged rows
        come from.
        """
        path = write(tmp_path, "patient_id\tblinded_id\nPT01\tB1\tEXTRA\nPT02\n")

        mapping, fieldnames = load_lookup_table(path)

        assert fieldnames == ["patient_id", "blinded_id"]
        assert mapping["PT01"] == "B1"

    def test_commas_inside_a_tab_separated_file_are_not_delimiters(self, tmp_path):
        path = write(tmp_path, "id\tblinded\nP,01\tB,1\nP,02\tB,2\n")

        mapping, _ = load_lookup_table(path)

        assert mapping == {"P,01": "B,1", "P,02": "B,2"}


# ───────────────────────────────────────────────────────────────────────────
# Encoding and whitespace
# ───────────────────────────────────────────────────────────────────────────
class TestEncodingAndWhitespace:
    def test_a_utf8_bom_does_not_become_part_of_the_first_column_name(
        self, tmp_path
    ):
        """Excel writes one. ``utf-8-sig`` is what strips it.

        Read as plain ``utf-8`` the first field name becomes
        ``"\\ufeffpatient_id"``, which still has two columns and still loads --
        so nothing fails, the names are just wrong. That is why a mutation
        swapping the encoding survived 835 tests.
        """
        path = write(
            tmp_path,
            "patient_id,blinded_id\nPT01,B1\n",
            encoding="utf-8-sig",
        )

        mapping, fieldnames = load_lookup_table(path)

        assert fieldnames[0] == "patient_id", "the BOM leaked into the name"
        assert mapping == {"PT01": "B1"}

    def test_surrounding_whitespace_is_stripped_from_both_columns(self, tmp_path):
        """A table aligned by hand still has to match a header exactly.

        An unstripped key never matches any ``PatientID``, so the file loads,
        reports its entry count, and blinds nothing -- silent, and the run
        reports success.
        """
        path = write(tmp_path, "id,blinded\n  PT01  ,  B1  \n")

        mapping, _ = load_lookup_table(path)

        assert mapping == {"PT01": "B1"}

    def test_a_non_ascii_identifier_survives(self, tmp_path):
        path = write(tmp_path, "id,blinded\nPÄT01,BLÎND1\n")

        mapping, _ = load_lookup_table(path)

        assert mapping == {"PÄT01": "BLÎND1"}


# ───────────────────────────────────────────────────────────────────────────
# Column handling
# ───────────────────────────────────────────────────────────────────────────
class TestColumns:
    def test_columns_are_taken_by_position_not_by_name(self, tmp_path):
        path = write(tmp_path, "whatever,something_else\nPT01,B1\n")

        mapping, fieldnames = load_lookup_table(path)

        assert mapping == {"PT01": "B1"}
        assert fieldnames == ["whatever", "something_else"]

    def test_columns_beyond_the_second_are_ignored(self, tmp_path):
        path = write(tmp_path, "id,blinded,site,notes\nPT01,B1,RTI,hello\n")

        mapping, fieldnames = load_lookup_table(path)

        assert mapping == {"PT01": "B1"}
        assert len(fieldnames) == 4

    def test_a_single_column_file_yields_no_mapping(self, tmp_path):
        """Returned, not raised -- the caller decides what it means.

        ``DICOMProcessor`` and ``BatchPipeline`` warn and carry on with an
        empty table; ``require_usable_table`` is then what turns that into a
        hard failure at the constructor. Splitting it this way is what let the
        two callers keep their different log wording.
        """
        path = write(tmp_path, "patient_id\nPT01\nPT02\n")

        mapping, fieldnames = load_lookup_table(path)

        assert mapping == {}
        assert len(fieldnames) < 2

    def test_a_header_only_file_yields_no_mapping(self, tmp_path):
        path = write(tmp_path, "patient_id,blinded_id\n")

        mapping, fieldnames = load_lookup_table(path)

        assert mapping == {}
        assert fieldnames == ["patient_id", "blinded_id"]

    def test_an_empty_file_yields_no_mapping_and_no_fieldnames(self, tmp_path):
        path = write(tmp_path, "")

        mapping, fieldnames = load_lookup_table(path)

        assert mapping == {}
        assert fieldnames == []


# ───────────────────────────────────────────────────────────────────────────
# Rows
# ───────────────────────────────────────────────────────────────────────────
class TestRows:
    def test_a_row_with_a_blank_first_column_is_skipped(self, tmp_path):
        """Otherwise ``""`` becomes a key, and a file with no PatientID
        resolves against it."""
        path = write(tmp_path, "id,blinded\nPT01,B1\n,B2\n   ,B3\n")

        mapping, _ = load_lookup_table(path)

        assert mapping == {"PT01": "B1"}

    def test_a_blank_replacement_is_kept(self, tmp_path):
        """An entry that maps to nothing is still cohort membership.

        The table is a filter as well as a rewrite source, so dropping these
        would quietly narrow the cohort.
        """
        path = write(tmp_path, "id,blinded\nPT01,\n")

        mapping, _ = load_lookup_table(path)

        assert mapping == {"PT01": ""}

    def test_a_repeated_key_keeps_the_last_row(self, tmp_path):
        path = write(tmp_path, "id,blinded\nPT01,FIRST\nPT01,SECOND\n")

        mapping, _ = load_lookup_table(path)

        assert mapping == {"PT01": "SECOND"}

    def test_identity_rows_load_like_any_other(self, tmp_path):
        """The remedy for the in-place re-run problem is an ordinary table.

        ``validate()``'s ``in-place-blinding-not-repeatable`` check tells an
        operator to add ``BLIND_0001,BLIND_0001`` rows. Nothing special
        happens to them here, and that is the point.
        """
        path = write(tmp_path, "id,blinded\nBLIND_0001,BLIND_0001\n")

        mapping, _ = load_lookup_table(path)

        assert mapping == {"BLIND_0001": "BLIND_0001"}


# ───────────────────────────────────────────────────────────────────────────
# Failure
# ───────────────────────────────────────────────────────────────────────────
class TestFailure:
    def test_a_missing_file_raises(self, tmp_path):
        """Load-bearing: a *missing* table must fail the run.

        Silently behaving like "no table supplied" is how a typo'd path turns
        a cohort-restricted run into an unrestricted one.
        """
        with pytest.raises(FileNotFoundError):
            load_lookup_table(str(tmp_path / "nope.csv"))

    def test_a_directory_raises_rather_than_loading_empty(self, tmp_path):
        with pytest.raises(OSError):
            load_lookup_table(str(tmp_path))


# ───────────────────────────────────────────────────────────────────────────
# Both callers, one file
# ───────────────────────────────────────────────────────────────────────────
class TestBothCallersAgree:
    def test_processor_and_pipeline_build_the_same_table(self, tmp_path):
        """They log differently on purpose; they must not *parse* differently.

        Before 5b nothing checked that, and the two copies had already drifted
        in their messages. A drift in the parsing would have placed output
        under one blinded ID while the header carried another.
        """
        from conftest import build_processor
        from deid_lab.pipeline.batch import BatchPipeline

        path = write(tmp_path, "id\tblinded\n  PT01 \tB1\nPT02\tB2\n")
        recipe = tmp_path / "r.dicom"
        recipe.write_text(
            "FORMAT dicom\n\n%header\n\nBLANK InstitutionName\n",
            encoding="utf-8",
        )

        processor = build_processor(enable_ocr=False, lookup_table=path)
        pipeline = BatchPipeline(
            recipe_path=str(recipe), enable_ocr=False, lookup_table=path
        )

        assert processor.lookup_table_dict == {"PT01": "B1", "PT02": "B2"}
        assert pipeline.lookup_table_dict == processor.lookup_table_dict
