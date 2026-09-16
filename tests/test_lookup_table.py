"""PatientID lookup replacement and skip_unmatched.

Characterisation from Phase 0a, re-specified in Phase 3b where the decision
moved into :mod:`deid_lab.ids`.  The rules themselves are specified there,
against the pure resolver; what these tests cover is the processor *applying*
them -- the header actually rewritten, the file actually not written, OCR
actually not run.

The skip still happens at the *top* of ``_apply_header_actions``, before the
BLANK / REPLACE / REMOVE loops and long before pixel redaction.  A skipped
file therefore gets nothing done to it at all and produces no output -- which
is what makes a mis-set lookup table look like a successful run that redacted
nothing.
"""
from __future__ import annotations

import pytest

from conftest import (
    StubOCR,
    StubPII,
    build_processor,
    dataset_bytes,
    make_dataset,
    recipe_with,
)

from deid_lab.ids import (
    NO_TABLE_ERROR,
    SKIP_UNMATCHED_ERROR,
    UNIDENTIFIABLE_ERROR,
    conflict_error,
)


class TestExactMatch:
    def test_replaces_both_patient_id_and_name(self):
        processor = build_processor(
            enable_ocr=False,
            lookup_table_dict={"PT001234": "BLIND_0001"},
        )
        ds = make_dataset(patient_id="PT001234", patient_name="DOE^JANE")

        audit, out_bytes = processor.process_bytes(dataset_bytes(ds), "unit.dcm")

        assert audit.success is True
        assert audit.tags_replaced["PatientID"] == "BLIND_0001"
        assert audit.tags_replaced["PatientName"] == "BLIND_0001"

        import io
        import pydicom

        result = pydicom.dcmread(io.BytesIO(out_bytes), force=True)
        assert result.PatientID == "BLIND_0001"
        assert str(result.PatientName) == "BLIND_0001"

    def test_patient_id_is_stripped_before_lookup(self):
        """Surrounding whitespace in the DICOM value does not defeat the match."""
        processor = build_processor(
            enable_ocr=False,
            lookup_table_dict={"PT001234": "BLIND_0001"},
        )
        ds = make_dataset(patient_id="  PT001234  ")

        audit, _ = processor.process_bytes(dataset_bytes(ds), "unit.dcm")

        assert audit.tags_replaced["PatientID"] == "BLIND_0001"


class TestSkipUnmatched:
    """The trap: an unmatched ID aborts the file before anything happens."""

    def test_unmatched_id_skips_the_file_entirely(self):
        ocr = StubOCR()
        processor = build_processor(
            recipe_with(blank=["InstitutionName"], set_year=["StudyDate"]),
            ocr=ocr,
            pii=StubPII(),
            enable_ocr=True,
            lookup_table_dict={"PT999999": "BLIND_0001"},
            skip_unmatched=True,
        )
        ds = make_dataset(
            patient_id="PT001234",  # not in the table
            dates={"StudyDate": "20231115"},
            extra={"InstitutionName": "General Hospital"},
        )

        audit, out_bytes = processor.process_bytes(dataset_bytes(ds), "unit.dcm")

        # 1. Reported as a failure, with the documented message
        assert audit.success is False
        assert audit.errors == ["Skipped: PatientID not found in lookup table"]

        # 2. No output produced at all
        assert out_bytes is None

        # 3. Header actions never ran -- the return is above those loops
        assert audit.tags_blanked == []
        assert audit.tags_replaced == {}
        assert audit.tags_removed == []

        # 4. And OCR was never invoked, so no pixel redaction happened either.
        #    This is the failure mode: with skip_unmatched on and a lookup
        #    table that does not match, a whole run completes having redacted
        #    nothing.
        assert ocr.call_count == 0
        assert audit.pixel_regions_redacted == []
        assert audit.detected_pii == []

    def test_unmatched_id_without_skip_flag_processes_normally(self):
        """skip_unmatched=False: the ID is left alone, everything else runs."""
        ocr = StubOCR()
        processor = build_processor(
            recipe_with(blank=["InstitutionName"]),
            ocr=ocr,
            pii=StubPII(),
            enable_ocr=True,
            lookup_table_dict={"PT999999": "BLIND_0001"},
            skip_unmatched=False,
        )
        ds = make_dataset(
            patient_id="PT001234",
            extra={"InstitutionName": "General Hospital"},
        )

        audit, out_bytes = processor.process_bytes(dataset_bytes(ds), "unit.dcm")

        assert audit.success is True
        assert out_bytes is not None
        assert "PatientID" not in audit.tags_replaced, "left as-is, not replaced"
        assert audit.tags_blanked == ["InstitutionName"], "header actions still ran"
        assert ocr.call_count == 1, "pixel redaction still ran"

        import io
        import pydicom

        result = pydicom.dcmread(io.BytesIO(out_bytes), force=True)
        assert result.PatientID == "PT001234"

    def test_missing_patient_id_is_skipped_as_unidentifiable(self):
        """Phase 3, rule 7. This reverses the behaviour Phase 0a pinned.

        A file with no PatientID used to pass through with a warning, because
        ``skip_unmatched`` fired only on the *unmatched* branch and a missing
        ID fell into a different one.  It is now skipped, with its own
        message: a file nothing can identify cannot be checked against the
        cohort, and processing it anyway was the quiet option.
        """
        ocr = StubOCR()
        processor = build_processor(
            ocr=ocr,
            pii=StubPII(),
            enable_ocr=True,
            lookup_table_dict={"PT999999": "BLIND_0001"},
            skip_unmatched=True,
        )
        ds = make_dataset(patient_id=None, patient_name=None)

        audit, out_bytes = processor.process_bytes(dataset_bytes(ds), "unit.dcm")

        assert audit.success is False
        assert audit.errors == [UNIDENTIFIABLE_ERROR]
        assert audit.errors != [SKIP_UNMATCHED_ERROR], (
            "distinct from an unmatched ID, so a report can separate them"
        )
        assert out_bytes is None
        assert ocr.call_count == 0

    def test_missing_patient_id_passes_through_without_the_flag(self):
        """Rule 7 with ``skip_unmatched=False``: processed, nothing recorded."""
        ocr = StubOCR()
        processor = build_processor(
            ocr=ocr,
            pii=StubPII(),
            enable_ocr=True,
            lookup_table_dict={"PT999999": "BLIND_0001"},
            skip_unmatched=False,
        )
        ds = make_dataset(patient_id=None, patient_name=None)

        audit, out_bytes = processor.process_bytes(dataset_bytes(ds), "unit.dcm")

        assert audit.success is True
        assert audit.errors == []
        assert out_bytes is not None
        assert ocr.call_count == 1

    def test_no_lookup_table_means_no_replacement_and_no_skip(self):
        """With no table and the flag off, the whole block is bypassed."""
        ocr = StubOCR()
        processor = build_processor(
            ocr=ocr, pii=StubPII(), enable_ocr=True, skip_unmatched=False,
        )
        ds = make_dataset(patient_id="PT001234")

        audit, out_bytes = processor.process_bytes(dataset_bytes(ds), "unit.dcm")

        assert audit.success is True
        assert audit.errors == []
        assert audit.tags_replaced == {}
        assert ocr.call_count == 1

    def test_no_lookup_table_with_the_flag_set_skips_everything(self):
        """Rule 0. Asking to filter by a table you did not supply filters all.

        The alternative -- processing everything because the table is absent
        -- exports de-identified files from outside the intended cohort, and
        does it quietly.  So the combination fails loudly instead, with a
        message naming the configuration rather than the file.
        """
        ocr = StubOCR()
        processor = build_processor(
            ocr=ocr, pii=StubPII(), enable_ocr=True, skip_unmatched=True,
        )
        ds = make_dataset(patient_id="PT001234")

        audit, out_bytes = processor.process_bytes(dataset_bytes(ds), "unit.dcm")

        assert audit.success is False
        assert audit.errors == [NO_TABLE_ERROR]
        assert out_bytes is None
        assert ocr.call_count == 0

    def test_the_no_table_skip_does_not_depend_on_the_header(self):
        """Nothing can be checked, so it applies to every file in the run."""
        processor = build_processor(enable_ocr=False, skip_unmatched=True)

        for patient_id in (None, "", "PT001234"):
            ds = make_dataset(patient_id=patient_id, patient_name=None)
            audit, out_bytes = processor.process_bytes(
                dataset_bytes(ds), "unit.dcm")
            assert audit.errors == [NO_TABLE_ERROR], f"patient_id={patient_id!r}"
            assert out_bytes is None


class TestFuzzyLookup:
    def test_matches_a_key_contained_in_the_patient_id(self):
        processor = build_processor(
            enable_ocr=False,
            lookup_table_dict={"001234": "BLIND_0001"},
            fuzzy_lookup=True,
        )
        ds = make_dataset(patient_id="SITE_001234_V1")

        audit, _ = processor.process_bytes(dataset_bytes(ds), "unit.dcm")

        assert audit.tags_replaced["PatientID"] == "BLIND_0001"
        assert audit.tags_replaced["PatientName"] == "BLIND_0001"

    def test_longest_key_wins(self):
        """Where several keys are substrings, the most specific one is used."""
        processor = build_processor(
            enable_ocr=False,
            lookup_table_dict={"01234": "SHORT_KEY", "001234": "LONG_KEY"},
            fuzzy_lookup=True,
        )
        ds = make_dataset(patient_id="XX001234YY")

        audit, _ = processor.process_bytes(dataset_bytes(ds), "unit.dcm")

        assert audit.tags_replaced["PatientID"] == "LONG_KEY"

    def test_match_is_case_insensitive(self):
        processor = build_processor(
            enable_ocr=False,
            lookup_table_dict={"abc123": "BLIND_0001"},
            fuzzy_lookup=True,
        )
        ds = make_dataset(patient_id="SITE_ABC123_V1")

        audit, _ = processor.process_bytes(dataset_bytes(ds), "unit.dcm")

        assert audit.tags_replaced["PatientID"] == "BLIND_0001"

    def test_fuzzy_miss_still_honours_skip_unmatched(self):
        ocr = StubOCR()
        processor = build_processor(
            ocr=ocr,
            pii=StubPII(),
            enable_ocr=True,
            lookup_table_dict={"999999": "BLIND_0001"},
            fuzzy_lookup=True,
            skip_unmatched=True,
        )
        ds = make_dataset(patient_id="SITE_001234_V1")

        audit, out_bytes = processor.process_bytes(dataset_bytes(ds), "unit.dcm")

        assert audit.success is False
        assert audit.errors == ["Skipped: PatientID not found in lookup table"]
        assert out_bytes is None
        assert ocr.call_count == 0

    def test_exact_match_takes_precedence_over_fuzzy(self):
        processor = build_processor(
            enable_ocr=False,
            lookup_table_dict={"PT001234": "EXACT", "PT00": "FUZZY"},
            fuzzy_lookup=True,
        )
        ds = make_dataset(patient_id="PT001234")

        audit, _ = processor.process_bytes(dataset_bytes(ds), "unit.dcm")

        assert audit.tags_replaced["PatientID"] == "EXACT"


class TestCohortFilterMode:
    """``replace_header_ids=False``: the table filters, the IDs stay put.

    Impossible before Phase 3 -- supplying a table forced header replacement,
    because the only gate was ``if self.lookup_table_dict:``.
    """

    def test_a_match_is_not_rewritten(self):
        processor = build_processor(
            enable_ocr=False,
            lookup_table_dict={"PT001234": "BLIND_0001"},
            replace_header_ids=False,
        )
        ds = make_dataset(patient_id="PT001234", patient_name="DOE^JANE")

        audit, out_bytes = processor.process_bytes(dataset_bytes(ds), "unit.dcm")

        assert audit.success is True
        assert audit.tags_replaced == {}, "matched, but nothing rewritten"

        import io

        import pydicom

        result = pydicom.dcmread(io.BytesIO(out_bytes), force=True)
        assert result.PatientID == "PT001234"
        assert str(result.PatientName) == "DOE^JANE"

    def test_the_unmatched_are_still_skipped(self):
        """Filtering is the point: the flag governs rewriting, not matching."""
        ocr = StubOCR()
        processor = build_processor(
            ocr=ocr, pii=StubPII(), enable_ocr=True,
            lookup_table_dict={"PT999999": "BLIND_0001"},
            replace_header_ids=False,
            skip_unmatched=True,
        )
        ds = make_dataset(patient_id="PT001234")

        audit, out_bytes = processor.process_bytes(dataset_bytes(ds), "unit.dcm")

        assert audit.success is False
        assert audit.errors == [SKIP_UNMATCHED_ERROR]
        assert out_bytes is None
        assert ocr.call_count == 0

    def test_default_still_replaces(self):
        """The flag defaults to today's behaviour, so nothing migrates."""
        processor = build_processor(
            enable_ocr=False, lookup_table_dict={"PT001234": "BLIND_0001"},
        )
        ds = make_dataset(patient_id="PT001234")

        audit, _ = processor.process_bytes(dataset_bytes(ds), "unit.dcm")

        assert audit.tags_replaced["PatientID"] == "BLIND_0001"


class TestPathIsPartOfTheDecision:
    """The processor resolves against the path as well as the header.

    Before Phase 3 these two facts lived in different modules that never
    spoke: ``_apply_header_actions`` saw the header and not the path,
    ``_replace_ids_in_path`` the path and not the header.  So a header/path
    disagreement could not be detected at all.
    """

    TABLE = {"PT001234": "BLIND_0001", "PT009999": "BLIND_0002"}

    def test_the_path_supplies_the_id_when_the_header_has_none(self):
        """Rule 6. The path resolves, and the header is left empty."""
        processor = build_processor(
            enable_ocr=False, lookup_table_dict=self.TABLE, skip_unmatched=True,
        )
        ds = make_dataset(patient_id=None, patient_name=None)

        audit, out_bytes = processor.process_bytes(
            dataset_bytes(ds), "unit.dcm",
            source_path="PT001234/Visit_1/unit.dcm",
        )

        assert audit.success is True, "identified via the path, so not skipped"
        assert audit.tags_replaced == {}, "the header stays absent"
        assert out_bytes is not None

    def test_an_unmatched_header_over_a_matched_path_always_skips(self):
        """Rule 5, the linkage-corruption guard.

        Processing it would write the file into the path ID's folder while
        its header names someone else.
        """
        ocr = StubOCR()
        processor = build_processor(
            ocr=ocr, pii=StubPII(), enable_ocr=True,
            lookup_table_dict=self.TABLE,
            skip_unmatched=False,          # deliberately off
        )
        ds = make_dataset(patient_id="PT777777")

        audit, out_bytes = processor.process_bytes(
            dataset_bytes(ds), "unit.dcm",
            source_path="PT001234/Visit_1/unit.dcm",
        )

        assert audit.success is False, "skips whatever skip_unmatched says"
        assert audit.errors == [conflict_error("PT001234", "PT777777")]
        assert out_bytes is None
        assert ocr.call_count == 0

    def test_a_conflict_is_recorded_and_the_header_wins(self):
        """Rule 3. Processed, with the discrepancy in the audit."""
        processor = build_processor(
            enable_ocr=False, lookup_table_dict=self.TABLE,
        )
        ds = make_dataset(patient_id="PT001234")

        audit, out_bytes = processor.process_bytes(
            dataset_bytes(ds), "unit.dcm",
            source_path="PT009999/Visit_1/unit.dcm",
        )

        assert audit.success is True, "recorded, not skipped"
        assert audit.errors == [conflict_error("PT009999", "PT001234")]
        assert audit.tags_replaced["PatientID"] == "BLIND_0001", (
            "the header's value, not the path's BLIND_0002"
        )

    def test_a_label_is_not_treated_as_a_path(self):
        """``process_bytes`` needs ``source_path`` explicitly.

        ``file_label`` is documented as whatever the caller found readable,
        and for loose S3 files it is the whole ``s3://bucket/key`` URI.  If it
        were used as a path, the bucket and every prefix component would be in
        scope for ID detection -- see the hazard pinned below.
        """
        processor = build_processor(
            enable_ocr=False, lookup_table_dict=self.TABLE, skip_unmatched=True,
        )
        ds = make_dataset(patient_id=None, patient_name=None)

        audit, _ = processor.process_bytes(
            dataset_bytes(ds), "PT001234/Visit_1/unit.dcm",
        )

        assert audit.errors == [UNIDENTIFIABLE_ERROR], (
            "the label names a matching folder, but a label is not a path"
        )

    def test_a_bucket_name_cannot_hijack_the_resolution(self):
        """The reason the label default was removed.

        With fuzzy matching on -- which the pixel-complete notebook sets --
        a bucket whose name merely *contains* a cohort ID resolved as that
        patient, disagreed with the header, and skipped the file as an ID
        conflict.  Rule 5 skips regardless of ``skip_unmatched``, so the file
        was never de-identified and the run reported it as a failure nobody
        could explain.
        """
        processor = build_processor(
            enable_ocr=False,
            lookup_table_dict={"001234": "BLIND_0001"},
            fuzzy_lookup=True,
            skip_unmatched=False,
        )
        ds = make_dataset(patient_id="PT999")

        audit, out_bytes = processor.process_bytes(
            dataset_bytes(ds),
            "s3://imaging-001234-prod/deID/input/PT999/Visit_1/img.dcm",
        )

        assert audit.success is True, "not skipped by a bucket name"
        assert out_bytes is not None

    def test_an_explicit_source_path_still_resolves(self):
        """Opting in is what the S3 surfaces do with the prefix-relative path."""
        processor = build_processor(
            enable_ocr=False, lookup_table_dict=self.TABLE, skip_unmatched=True,
        )
        ds = make_dataset(patient_id=None, patient_name=None)

        audit, out_bytes = processor.process_bytes(
            dataset_bytes(ds), "s3://bucket/deID/in/PT001234/Visit_1/unit.dcm",
            source_path="PT001234/Visit_1/unit.dcm",
        )

        assert audit.success is True
        assert out_bytes is not None


class TestUnusableLookupTable:
    """A table that was asked for and cannot be used stops the run.

    A *missing* file already raised out of the loader.  A file that exists,
    parses, and yields zero entries used to be indistinguishable from passing
    no table at all: with ``skip_unmatched=False`` every ID passed through
    unblinded while the run reported success, and the log said
    ``Loaded 0 entries`` with a tick.
    """

    @staticmethod
    def write(tmp_path, name, content):
        path = tmp_path / name
        path.write_text(content, encoding="utf-8")
        return str(path)

    def test_missing_file_raises(self, tmp_path):
        with pytest.raises(FileNotFoundError):
            build_processor(
                enable_ocr=False,
                lookup_table=str(tmp_path / "does_not_exist.csv"),
            )

    @pytest.mark.parametrize("name,content", [
        ("header_only.csv", "patient_id,blinded_id\n"),
        ("single_column.csv", "patient_id\nPT001234\n"),
        ("zero_bytes.csv", ""),
        ("blank_ids.csv", "patient_id,blinded_id\n,BLIND_0001\n"),
    ], ids=["header row only", "single column", "zero bytes", "no usable rows"])
    def test_a_table_with_no_entries_raises(self, tmp_path, name, content):
        with pytest.raises(ValueError, match="no usable entries"):
            build_processor(
                enable_ocr=False,
                lookup_table=self.write(tmp_path, name, content),
            )

    def test_the_message_names_the_file_and_the_way_out(self, tmp_path):
        path = self.write(tmp_path, "empty.csv", "patient_id,blinded_id\n")
        with pytest.raises(ValueError) as excinfo:
            build_processor(enable_ocr=False, lookup_table=path)

        message = str(excinfo.value)
        assert path in message, "which file"
        assert "first column" in message, "what it should have contained"
        assert "Pass no lookup table" in message, "how to run without one"

    def test_a_usable_table_still_loads(self, tmp_path):
        path = self.write(
            tmp_path, "good.csv", "patient_id,blinded_id\nPT001234,BLIND_0001\n")
        processor = build_processor(enable_ocr=False, lookup_table=path)

        assert processor.lookup_table_dict == {"PT001234": "BLIND_0001"}

        ds = make_dataset(patient_id="PT001234")
        audit, _ = processor.process_bytes(dataset_bytes(ds), "unit.dcm")
        assert audit.tags_replaced["PatientID"] == "BLIND_0001"

    def test_tab_separated_still_loads(self, tmp_path):
        path = self.write(
            tmp_path, "good.tsv", "patient_id\tblinded_id\nPT001234\tBLIND_0001\n")
        processor = build_processor(enable_ocr=False, lookup_table=path)
        assert processor.lookup_table_dict == {"PT001234": "BLIND_0001"}

    def test_rule_0_is_now_only_reachable_without_a_table(self, tmp_path):
        """Which is what makes NO_TABLE_ERROR's wording true.

        It says "no lookup table was supplied".  Before this check it also
        fired for a table that was supplied and turned out empty, sending
        whoever read the report looking for the wrong problem.
        """
        with pytest.raises(ValueError):
            build_processor(
                enable_ocr=False, skip_unmatched=True,
                lookup_table=self.write(tmp_path, "e.csv", "a,b\n"),
            )

        # No table at all: rule 0, and the message is accurate.
        processor = build_processor(enable_ocr=False, skip_unmatched=True)
        ds = make_dataset(patient_id="PT001234")
        audit, _ = processor.process_bytes(dataset_bytes(ds), "unit.dcm")
        assert audit.errors == [NO_TABLE_ERROR]
