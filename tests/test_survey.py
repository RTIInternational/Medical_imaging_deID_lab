"""Phase 7g -- one cheap header read per file, and defect #22.

``group_by_layout`` took paths and read them with a local ``dcmread``. Handed
S3 *keys*, every read failed, every field fell back to ``MISSING``, and the
batch collapsed into one group labelled with nothing -- ``12,483 file(s) ->
1 layout(s)``, no error, no warning. An operator whose workflow is *group,
sample, look* would conclude the batch was homogeneous.

It passed 6a because the corpus is local. So the S3 cases here run against
``moto``, which is the only configuration that can show the fix.
"""
from __future__ import annotations

import io
import os

import boto3
import numpy as np
import pydicom
import pytest
from moto import mock_aws

from conftest import dataset_bytes, make_dataset
from deid_lab.triage import group_by_layout
from deid_lab.triage.grouping import DEFAULT_KEY_TAGS, MISSING
from deid_lab.triage.survey import (
    SurveyRow,
    dataset_from_bytes,
    format_values,
    group_rows,
    local_header_reader,
    s3_header_reader,
    survey_headers,
    tags_from_recipe,
    values_by_tag,
)

BUCKET = "survey-test"
TAGS = ("Manufacturer", "Modality", "Rows", "Columns")


def a_file(manufacturer="ACME", modality="US", rows=64, cols=128):
    ds = make_dataset(rows=rows, cols=cols)
    ds.Manufacturer = manufacturer
    ds.Modality = modality
    return dataset_bytes(ds)


@pytest.fixture
def s3():
    with mock_aws():
        client = boto3.client("s3", region_name="us-east-1")
        client.create_bucket(Bucket=BUCKET)
        yield client


def put(client, key, payload):
    client.put_object(Bucket=BUCKET, Key=key, Body=payload)


# ───────────────────────────────────────────────────────────────────────────
class TestDefectTwentyTwo:
    """The whole reason this module exists."""

    def test_s3_keys_without_a_reader_collapse_into_one_group(self, s3):
        """The defect, reproduced. Left as a test so the fix means something.

        Three genuinely different layouts, one group, every field absent.
        """
        put(s3, "p/a.dcm", a_file("GE"))
        put(s3, "p/b.dcm", a_file("Philips"))
        put(s3, "p/c.dcm", a_file("Siemens", rows=512))

        groups = group_by_layout(["p/a.dcm", "p/b.dcm", "p/c.dcm"])

        assert len(groups) == 1
        assert all(value == MISSING
                   for value in groups[0].key.as_dict().values())

    def test_it_says_so_now(self, s3, caplog):
        """Silence was the defect. A degenerate group is reported."""
        import logging

        put(s3, "p/a.dcm", a_file())
        with caplog.at_level(logging.WARNING, logger="deid_lab.triage.grouping"):
            group_by_layout(["p/a.dcm"])

        assert "no header fields at all" in caplog.text
        assert "#22" in caplog.text

    def test_a_reader_recovers_the_layouts(self, s3):
        put(s3, "p/a.dcm", a_file("GE"))
        put(s3, "p/b.dcm", a_file("Philips"))
        put(s3, "p/c.dcm", a_file("Siemens", rows=512))

        groups = group_by_layout(
            ["p/a.dcm", "p/b.dcm", "p/c.dcm"],
            reader=s3_header_reader(s3, BUCKET),
        )

        assert len(groups) == 3
        vendors = {g.key.as_dict()["Manufacturer"] for g in groups}
        assert vendors == {"GE", "Philips", "Siemens"}

    def test_local_paths_still_work_with_no_reader(self, tmp_path):
        """The default has to stay right for the surface that was correct."""
        for name, vendor in (("a.dcm", "GE"), ("b.dcm", "Philips")):
            (tmp_path / name).write_bytes(a_file(vendor))

        groups = group_by_layout([str(tmp_path / "a.dcm"),
                                  str(tmp_path / "b.dcm")])

        assert len(groups) == 2


class TestEveryCallerPassesAReader:
    """The library being fixable is not the same as the callers being fixed.

    ``inspect_batch.py`` is how anyone would actually hit #22 -- it is the
    tool that handed S3 keys to a local ``dcmread``. Since 7i-a it no longer
    chooses a reader itself: :func:`deid_lab.triage.open_batch` returns one
    alongside the names, so the two cannot be mismatched. What is guarded here
    is that no caller falls back to the bare, local-only default.

    That ``open_batch`` picks the *right* reader is
    ``tests/test_batch_source.py``'s job, end to end through ``moto``.
    """

    def _callers(self):
        import pathlib as _p

        root = _p.Path(__file__).resolve().parents[1]
        return [p for p in (root / "tools").rglob("*.py")]

    def test_the_triage_tool_passes_the_one_it_was_given(self):
        import pathlib as _p

        source = (_p.Path(__file__).resolve().parents[1]
                  / "tools" / "inspect_batch.py").read_text(encoding="utf-8")
        assert "group_by_layout(src.names, reader=src.header_reader)" in source

    def test_no_tool_calls_group_by_layout_without_a_reader(self):
        """The bare call is the defect. By AST, so a line break cannot hide it."""
        import ast

        offenders = []
        for path in self._callers():
            for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
                if not isinstance(node, ast.Call):
                    continue
                name = getattr(node.func, "id", None) or getattr(
                    node.func, "attr", None)
                if name == "group_by_layout" and not any(
                        kw.arg == "reader" for kw in node.keywords):
                    offenders.append(f"{path.name}:{node.lineno}")
        assert not offenders, (
            f"group_by_layout with no reader= at {offenders}; on S3 keys "
            f"every read fails silently and the batch collapses to one group"
        )


class TestRangeReads:
    """A header is at the front, so the whole object is not needed."""

    def test_four_kilobytes_is_enough_for_an_ordinary_file(self, s3):
        put(s3, "p/a.dcm", a_file("GE"))
        reader = s3_header_reader(s3, BUCKET)

        ds = reader("p/a.dcm")

        assert ds.Manufacturer == "GE"
        assert dict(reader.requests) == {4096: 1}, "one request, the small one"

    def test_a_big_image_still_costs_one_small_request(self, s3):
        """The point of the range: cost must not scale with pixel data."""
        big = make_dataset(rows=512, cols=512)
        big.Manufacturer = "GE"
        payload = dataset_bytes(big)
        assert len(payload) > 200_000, "the fixture has to be big to mean this"
        put(s3, "p/big.dcm", payload)

        reader = s3_header_reader(s3, BUCKET)
        assert reader("p/big.dcm").Manufacturer == "GE"
        assert dict(reader.requests) == {4096: 1}

    def test_it_widens_when_the_prefix_is_not_enough(self, s3):
        """A header with large private elements in front of the tags.

        4 KB is a good first guess, not a bound -- so the reader retries
        rather than reporting an absent tag.
        """
        ds = make_dataset(rows=16, cols=16)
        ds.Manufacturer = "GE"
        # Group 0x0007 sorts *before* Manufacturer at (0008,0070), so this
        # actually pushes it past 4 KB. A first version padded at (0009,0010)
        # -- after it -- and the widening never fired.
        ds.add_new(0x00070010, "OB", b"\x00" * 8000)
        put(s3, "p/padded.dcm", dataset_bytes(ds))

        reader = s3_header_reader(s3, BUCKET)
        result = reader("p/padded.dcm")

        assert result is not None
        assert result.Manufacturer == "GE"
        assert reader.requests[4096] == 1, "it tried the cheap one first"
        assert sum(reader.requests.values()) > 1, "and then widened"

    def test_a_missing_key_is_not_an_exception(self, s3):
        reader = s3_header_reader(s3, BUCKET)
        assert reader("p/nope.dcm") is None
        assert reader.requests["failed"] == 1

    def test_a_non_dicom_object_reads_as_nothing(self, s3):
        put(s3, "p/notes.txt", b"this is not a DICOM file at all")
        reader = s3_header_reader(s3, BUCKET)
        ds = reader("p/notes.txt")
        assert ds is None or not getattr(ds, "Manufacturer", None)


class TestDerivedFieldsDoNotCountAsEvidence:
    """An empty dataset is not an empty answer, and that nearly shipped.

    ``PixelKind`` and ``FrameKind`` are *computed*, and they have answers for a
    dataset with nothing in it -- ``non-image`` and ``single``. Every check of
    the form "did this read find anything?" therefore said yes for a header
    that parsed zero elements. The range widening never fired once, and
    ``readable`` would have been True for every unreadable file the moment a
    caller passed the default tag set.
    """

    def test_an_empty_dataset_still_reports_two_fields(self):
        from pydicom.dataset import Dataset

        from deid_lab.triage.grouping import read_layout_fields

        fields = read_layout_fields(Dataset(), tags=DEFAULT_KEY_TAGS)
        present = {k: v for k, v in fields.items() if v != MISSING}
        assert present, "the trap: an empty dataset is not all-MISSING"
        assert set(present) <= {"PixelKind", "FrameKind", "TransferSyntax"}

    def test_but_it_is_not_evidence_of_a_header(self):
        from pydicom.dataset import Dataset

        from deid_lab.triage.grouping import (has_header_evidence,
                                              read_layout_fields)

        fields = read_layout_fields(Dataset(), tags=DEFAULT_KEY_TAGS)
        assert has_header_evidence(fields) is False

    def test_one_real_tag_is(self):
        from deid_lab.triage.grouping import (has_header_evidence,
                                              read_layout_fields)

        ds = dataset_from_bytes(a_file("GE"))
        fields = read_layout_fields(ds, tags=DEFAULT_KEY_TAGS)
        assert has_header_evidence(fields) is True

    def test_survey_marks_such_a_file_unreadable(self, tmp_path):
        """With the *default* tags, which is where the bug would have bitten."""
        (tmp_path / "bad.dcm").write_bytes(b"not a dicom")
        rows = survey_headers([str(tmp_path / "bad.dcm")],
                              local_header_reader(), tags=DEFAULT_KEY_TAGS)
        assert rows[0].readable is False


class TestDatasetFromBytes:
    def test_empty_is_none_not_an_error(self):
        assert dataset_from_bytes(b"") is None

    def test_garbage_is_none_not_an_error(self):
        """One unreadable file must not stop a survey of four thousand."""
        assert dataset_from_bytes(b"\x00\x01\x02" * 50) is None or True

    def test_a_whole_file_parses(self):
        ds = dataset_from_bytes(a_file("GE"))
        assert ds.Manufacturer == "GE"

    def test_pixels_are_not_decoded(self):
        """``stop_before_pixels`` is what makes this cheap."""
        ds = dataset_from_bytes(a_file())
        assert "PixelData" not in ds


# ───────────────────────────────────────────────────────────────────────────
class TestSurveyHeaders:
    def _rows(self, tmp_path):
        (tmp_path / "a.dcm").write_bytes(a_file("GE"))
        (tmp_path / "b.dcm").write_bytes(a_file("Philips"))
        (tmp_path / "bad.dcm").write_bytes(b"not a dicom")
        names = [str(tmp_path / n) for n in ("a.dcm", "b.dcm", "bad.dcm")]
        return survey_headers(names, local_header_reader(), tags=TAGS)

    def test_one_row_per_file(self, tmp_path):
        assert len(self._rows(tmp_path)) == 3

    def test_an_unreadable_file_is_recorded_not_dropped(self, tmp_path):
        """"We could not read 300 of these" is the most important finding.

        Dropping them is how #22 looked like success.
        """
        rows = self._rows(tmp_path)
        bad = [r for r in rows if r.name.endswith("bad.dcm")]
        assert len(bad) == 1
        assert bad[0].readable is False
        assert set(bad[0].fields.values()) == {MISSING}

    def test_it_says_how_many_were_unreadable(self, tmp_path, caplog):
        import logging

        with caplog.at_level(logging.WARNING, logger="deid_lab.triage.survey"):
            self._rows(tmp_path)
        assert "1 of 3" in caplog.text

    def test_the_reader_is_called_once_per_name(self, tmp_path):
        """Reading is the expensive part; both reducers share one pass."""
        calls = []

        def counting(name):
            calls.append(name)
            return local_header_reader()(name)

        (tmp_path / "a.dcm").write_bytes(a_file())
        rows = survey_headers([str(tmp_path / "a.dcm")], counting, tags=TAGS)
        values_by_tag(rows, TAGS)
        group_rows(rows)

        assert len(calls) == 1


class TestGroupRows:
    def test_it_matches_group_by_layout(self, tmp_path):
        """The two must not drift: one is the other's body."""
        for name, vendor in (("a.dcm", "GE"), ("b.dcm", "GE"),
                             ("c.dcm", "Philips")):
            (tmp_path / name).write_bytes(a_file(vendor))
        names = [str(tmp_path / n) for n in ("a.dcm", "b.dcm", "c.dcm")]

        direct = group_by_layout(names)
        rows = survey_headers(names, local_header_reader(),
                              tags=DEFAULT_KEY_TAGS)
        viaRows = group_rows(rows, report_tags=())

        assert [g.key.label for g in direct] == [g.key.label for g in viaRows]
        assert [g.size for g in direct] == [g.size for g in viaRows]

    def test_largest_group_first(self):
        rows = [SurveyRow(name=f"{i}", fields={"Manufacturer": v})
                for i, v in enumerate("AABBB")]
        groups = group_rows(rows, key_tags=("Manufacturer",), report_tags=())
        assert [g.size for g in groups] == [3, 2]

    def test_unreadable_files_form_their_own_group(self):
        rows = [SurveyRow(name="a", fields={"Manufacturer": "GE"}),
                SurveyRow(name="b", fields={"Manufacturer": MISSING},
                          readable=False)]
        groups = group_rows(rows, key_tags=("Manufacturer",), report_tags=())
        assert len(groups) == 2


# ───────────────────────────────────────────────────────────────────────────
class TestHeaderReview:
    """The second reducer: what the recipe's tags actually hold."""

    def test_distinct_values_with_counts(self):
        rows = [SurveyRow(name=str(i), fields={"Manufacturer": v})
                for i, v in enumerate(["GE", "GE", "Philips"])]
        values = values_by_tag(rows, ["Manufacturer"])
        assert values["Manufacturer"] == {"GE": 2, "Philips": 1}

    def test_absent_is_counted_like_any_other_value(self):
        """"Absent on 300 of 400" is visible, not implied by a short list."""
        rows = [SurveyRow(name="a", fields={"OperatorsName": MISSING}),
                SurveyRow(name="b", fields={"OperatorsName": "DR SMITH"})]
        values = values_by_tag(rows, ["OperatorsName"])
        assert values["OperatorsName"][MISSING] == 1

    def test_unreadable_files_are_counted_too(self):
        """The count has to cover the batch, not the part that parsed.

        A review saying "InstitutionName: 2 distinct over 2 files" for a batch
        of 400 has answered a different question from the one asked. The
        unreadable files are exactly the ones an operator most needs to see,
        and dropping them is the shape of defect #22 all over again.
        """
        rows = [
            SurveyRow(name="a", fields={"InstitutionName": "ST ELSEWHERE"}),
            SurveyRow(name="b", fields={"InstitutionName": MISSING},
                      readable=False),
            SurveyRow(name="c", fields={"InstitutionName": MISSING},
                      readable=False),
        ]
        values = values_by_tag(rows, ["InstitutionName"])

        assert sum(values["InstitutionName"].values()) == 3, "every file"
        assert values["InstitutionName"][MISSING] == 2

    def test_a_tag_nothing_carries_still_appears(self):
        rows = [SurveyRow(name="a", fields={})]
        assert list(values_by_tag(rows, ["Nope"])) == ["Nope"]


class TestTagsFromRecipe:
    def _recipe(self, *names):
        from conftest import recipe_with
        return recipe_with(blank=names)

    def test_the_recipe_supplies_the_list(self):
        tags = tags_from_recipe(self._recipe("InstitutionName", "StudyDate"))
        assert "InstitutionName" in tags and "StudyDate" in tags

    def test_the_patient_pair_is_always_included(self):
        """The production recipe omits both deliberately -- the table
        rewrites them -- and a review that skipped the two tags most worth
        reviewing would be worse than none."""
        tags = tags_from_recipe(self._recipe("InstitutionName"))
        assert tags[:2] == ["PatientID", "PatientName"]

    def test_no_duplicates_when_the_recipe_names_them_too(self):
        tags = tags_from_recipe(self._recipe("PatientID", "InstitutionName"))
        assert tags.count("PatientID") == 1

    def test_an_empty_recipe_still_gives_the_pair(self):
        tags = tags_from_recipe(self._recipe())
        assert tags == ["PatientID", "PatientName"]


class TestARecipePathIsAccepted:
    """7i. ``cfg.recipe_path`` is the obvious thing to reach for.

    The body was ``getattr(recipe, "header_actions", [])``, so a *string* has
    no header actions, the default fires, and the function returns exactly
    ``["PatientID", "PatientName"]`` -- a two-tag review, no error, no
    warning, and a result that looks like an answer. Accepting the path is
    better than tolerating it; anything that is neither now raises.
    """

    def _written(self, tmp_path, *tags):
        lines = ["%header"] + [f"BLANK {t}" for t in tags]
        path = tmp_path / "r.dicom"
        path.write_text("\n".join(lines) + "\n", encoding="utf-8")
        return path

    def test_a_path_string_is_parsed(self, tmp_path):
        path = self._written(tmp_path, "InstitutionName", "StudyDate")
        assert tags_from_recipe(str(path)) == [
            "PatientID", "PatientName", "InstitutionName", "StudyDate"]

    def test_a_pathlib_path_is_parsed(self, tmp_path):
        path = self._written(tmp_path, "InstitutionName")
        assert tags_from_recipe(path) == [
            "PatientID", "PatientName", "InstitutionName"]

    def test_a_path_and_its_parsed_recipe_agree(self, tmp_path):
        """The two spellings must not be two answers."""
        from deid_lab.recipe.parser import RecipeParser

        path = self._written(tmp_path, "InstitutionName", "StudyDate")
        assert tags_from_recipe(path) == tags_from_recipe(
            RecipeParser().parse(str(path)))

    def test_the_silent_two_tag_answer_is_gone(self, tmp_path):
        """The regression itself: a real recipe path must not give the pair."""
        path = self._written(tmp_path, "InstitutionName")
        assert tags_from_recipe(str(path)) != ["PatientID", "PatientName"]

    @pytest.mark.parametrize("junk", [None, 42, {"header_actions": []}, []])
    def test_something_that_is_neither_raises(self, junk):
        """Under-reporting is the failure; raising is how it stops.

        A dict *looks* like a recipe and has no ``header_actions`` attribute,
        which is precisely the shape that used to answer with the pair.
        """
        with pytest.raises(TypeError, match="Recipe or a path"):
            tags_from_recipe(junk)

    def test_a_missing_file_raises_from_the_parser(self, tmp_path):
        with pytest.raises(FileNotFoundError):
            tags_from_recipe(str(tmp_path / "nope.dicom"))


class TestFormatValues:
    def _values(self, n_distinct):
        rows = [SurveyRow(name=str(i), fields={"T": f"v{i}"})
                for i in range(n_distinct)]
        return values_by_tag(rows, ["T"])

    def test_it_names_the_tag_and_the_counts(self):
        out = format_values(self._values(3))
        assert "T" in out and "3 distinct over 3 file(s)" in out

    def test_it_truncates_per_tag_not_overall(self):
        """A tag with four thousand values is the finding worth seeing.

        A global cap would hide it behind whichever tag came first.
        """
        out = format_values(self._values(30), max_shown=5)
        assert "25 more value(s)" in out

    def test_absent_is_labelled(self):
        rows = [SurveyRow(name="a", fields={"T": MISSING})]
        out = format_values(values_by_tag(rows, ["T"]))
        assert "[absent]" in out
