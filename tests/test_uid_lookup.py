"""UID masking from lookup tables, one table per UID tag (``uid_lookup``).

Until this, nothing remapped ``StudyInstanceUID``, ``SeriesInstanceUID`` or
``SOPInstanceUID``. The operator's pre-AI pipeline had a UID lookup table, and
the approved design is:

* one two-column table (original UID, masked UID) per UID tag, CSV or TSV,
  read by the same parser as the patient-ID table;
* only tags given a table are touched -- with none, output is byte-identical;
* a value with no row is **blanked**, counted, and the rest of the file is
  processed as normal ("it shouldn't occur, but if it does it shouldn't stop
  the processing of the file");
* ``SOPInstanceUID`` carries ``MediaStorageSOPInstanceUID`` with it;
* top-level elements only;
* it runs before the recipe, so a recipe that blanks the tag still wins;
* ``header_mode`` governs it: redact acts, review records, off does nothing.

No UID is ever written to the audit -- counts and tag keywords only.
"""
from __future__ import annotations

import dataclasses
import inspect
import io
import json

import pydicom
import pytest
from click.testing import CliRunner
from pydicom.dataset import Dataset

from conftest import build_processor, dataset_bytes, make_dataset, recipe_with
from deid_lab import cli
from deid_lab.audit.logger import AuditLogger, ReportGenerator
from deid_lab.findings import ERROR
from deid_lab.observer import NullObserver
from deid_lab.pipeline.batch import BatchPipeline
from deid_lab.processors.dicom import DICOMProcessor
from deid_lab.runner import RunConfig
from deid_lab.runner.config import PIPELINE_FIELDS
from deid_lab.runner.runner import DeidRunner
from deid_lab.types import FileAuditLog, HeaderMode, Recipe
from deid_lab.uid_lookup import (NO_UID_LOOKUP, is_valid_uid, load_uid_tables,
                                 normalise_uid_tag)

STUDY = "1.2.826.0.1.3680043.2.1125.1.11111111111111111111111111"
SERIES = "1.2.826.0.1.3680043.2.1125.1.22222222222222222222222222"
SOP = "1.2.826.0.1.3680043.2.1125.1.33333333333333333333333333"
MASKED_STUDY = "2.25.1001"
MASKED_SERIES = "2.25.2002"
MASKED_SOP = "2.25.3003"


def uid_dataset(**kw):
    """A synthetic DICOM with known, fixed UIDs and an identifying tag."""
    ds = make_dataset(rows=32, cols=64, **kw)
    ds.StudyInstanceUID = STUDY
    ds.SeriesInstanceUID = SERIES
    ds.SOPInstanceUID = SOP
    ds.file_meta.MediaStorageSOPInstanceUID = SOP
    ds.InstitutionName = "SOMEWHERE GENERAL"
    return ds


def table(tmp_path, name, rows, *, delimiter=",", header=("original", "masked")):
    path = tmp_path / name
    lines = [delimiter.join(header)] + [delimiter.join(r) for r in rows]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return str(path)


def run_bytes(processor, ds):
    audit, out = processor.process_bytes(dataset_bytes(ds), "x.dcm")
    assert audit.success, audit.errors
    return audit, pydicom.dcmread(io.BytesIO(out))      # no force: must be Part 10


# ───────────────────────────────────────────────────────────── no tables ──
class TestNoTablesChangesNothing:
    def test_output_is_byte_identical_with_tables_absent_or_empty(self):
        ds = uid_dataset()
        data = dataset_bytes(ds)
        outputs = []
        for kwargs in ({}, {"uid_lookup": {}}, {"uid_lookup_tables": {}},
                       {"uid_lookup": NO_UID_LOOKUP}):
            audit, out = build_processor(enable_ocr=False, **kwargs) \
                .process_bytes(data, "x.dcm")
            assert audit.success, audit.errors
            assert audit.uids_masked == {} and audit.uids_blanked == {}
            assert audit.uid_lookup_review == {}
            outputs.append(out)
        assert len(set(outputs)) == 1

    def test_every_uid_is_left_as_it_was(self):
        _audit, out = run_bytes(build_processor(enable_ocr=False), uid_dataset())
        assert (out.StudyInstanceUID, out.SeriesInstanceUID,
                out.SOPInstanceUID) == (STUDY, SERIES, SOP)
        assert out.file_meta.MediaStorageSOPInstanceUID == SOP

    def test_a_table_for_one_tag_leaves_the_others_alone(self, tmp_path):
        path = table(tmp_path, "s.csv", [(STUDY, MASKED_STUDY)])
        _audit, out = run_bytes(
            build_processor(enable_ocr=False,
                            uid_lookup={"StudyInstanceUID": path}),
            uid_dataset())
        assert out.SeriesInstanceUID == SERIES and out.SOPInstanceUID == SOP


# ──────────────────────────────────────────────────────────────── masking ──
class TestMasking:
    @pytest.mark.parametrize("delimiter,suffix", [(",", "csv"), ("\t", "tsv")])
    def test_a_value_in_the_table_is_replaced(self, tmp_path, delimiter, suffix):
        study = table(tmp_path, f"s.{suffix}", [(STUDY, MASKED_STUDY)],
                      delimiter=delimiter)
        series = table(tmp_path, f"r.{suffix}", [(SERIES, MASKED_SERIES)],
                       delimiter=delimiter)
        audit, out = run_bytes(build_processor(
            enable_ocr=False,
            uid_lookup={"StudyInstanceUID": study, "SeriesInstanceUID": series}),
            uid_dataset())
        assert out.StudyInstanceUID == MASKED_STUDY
        assert out.SeriesInstanceUID == MASKED_SERIES
        assert audit.uids_masked == {"StudyInstanceUID": 1, "SeriesInstanceUID": 1}
        assert audit.uids_blanked == {}

    @pytest.mark.parametrize("tag", ["0020000D", "(0020,000D)", "0020,000d",
                                     "StudyInstanceUID"])
    def test_the_tag_may_be_given_as_hex(self, tmp_path, tag):
        path = table(tmp_path, "s.csv", [(STUDY, MASKED_STUDY)])
        processor = build_processor(enable_ocr=False, uid_lookup={tag: path})
        assert set(processor.uid_lookup_tables) == {"StudyInstanceUID"}
        _audit, out = run_bytes(processor, uid_dataset())
        assert out.StudyInstanceUID == MASKED_STUDY

    def test_sop_instance_uid_carries_the_file_meta_with_it(self, tmp_path):
        path = table(tmp_path, "i.csv", [(SOP, MASKED_SOP)])
        audit, out = run_bytes(
            build_processor(enable_ocr=False, uid_lookup={"SOPInstanceUID": path}),
            uid_dataset())
        assert out.SOPInstanceUID == MASKED_SOP
        assert out.file_meta.MediaStorageSOPInstanceUID == MASKED_SOP
        assert audit.uids_masked == {"SOPInstanceUID": 1}

    def test_the_process_file_path_masks_too(self, tmp_path):
        path = table(tmp_path, "i.csv", [(SOP, MASKED_SOP)])
        source = tmp_path / "in.dcm"
        uid_dataset().save_as(str(source), enforce_file_format=True)
        processor = build_processor(enable_ocr=False,
                                    uid_lookup={"SOPInstanceUID": path})
        audit = processor.process_file(str(source), str(tmp_path / "out.dcm"))
        assert audit.success, audit.errors
        out = pydicom.dcmread(str(tmp_path / "out.dcm"))
        assert out.SOPInstanceUID == MASKED_SOP
        assert out.file_meta.MediaStorageSOPInstanceUID == MASKED_SOP

    def test_a_multi_valued_element_maps_every_value(self, tmp_path):
        path = table(tmp_path, "f.csv", [("1.2.3", "2.25.1"), ("1.2.4", "2.25.2")])
        ds = uid_dataset()
        ds.FailedSOPInstanceUIDList = ["1.2.3", "1.2.4"]
        audit, out = run_bytes(build_processor(
            enable_ocr=False, uid_lookup={"FailedSOPInstanceUIDList": path}), ds)
        assert list(out.FailedSOPInstanceUIDList) == ["2.25.1", "2.25.2"]
        assert audit.uids_masked == {"FailedSOPInstanceUIDList": 1}


# ────────────────────────────────────────────────────────────── unmatched ──
class TestAValueWithNoRowIsBlanked:
    def test_blanked_counted_and_the_rest_of_the_file_processed(self, tmp_path):
        """Pixels redacted, the recipe applied, other UIDs masked -- the file
        is not skipped for this."""
        study = table(tmp_path, "s.csv", [("9.9.9", "2.25.9")])
        series = table(tmp_path, "r.csv", [(SERIES, MASKED_SERIES)])
        processor = build_processor(
            recipe_with(blank=["InstitutionName"]),
            uid_lookup={"StudyInstanceUID": study, "SeriesInstanceUID": series})
        audit, out = run_bytes(processor, uid_dataset())

        assert out.StudyInstanceUID == ""
        assert "StudyInstanceUID" in out                  # blanked, not removed
        assert audit.uids_blanked == {"StudyInstanceUID": 1}
        assert audit.uids_masked == {"SeriesInstanceUID": 1}
        assert out.SeriesInstanceUID == MASKED_SERIES
        assert out.InstitutionName == ""
        assert audit.tags_blanked == ["InstitutionName"]
        assert audit.pixel_regions_redacted, "the pixels were not processed"
        assert audit.errors == []

    def test_no_uid_is_written_to_the_audit(self, tmp_path):
        study = table(tmp_path, "s.csv", [(STUDY, MASKED_STUDY)])
        sop = table(tmp_path, "i.csv", [("9.9.9", "2.25.9")])
        audit, _out = run_bytes(build_processor(
            enable_ocr=False,
            uid_lookup={"StudyInstanceUID": study, "SOPInstanceUID": sop}),
            uid_dataset())
        record = json.dumps(AuditLogger._audit_to_dict(audit))
        for uid in (STUDY, SOP, MASKED_STUDY):
            assert uid not in record

    @pytest.mark.parametrize("entry", ["bytes", "file"])
    def test_a_blanked_sop_instance_uid_blanks_the_file_meta_and_still_writes(
            self, tmp_path, entry):
        """pydicom refuses an empty (0002,0003) when it enforces the file
        format; the file must still be written, and read back, as Part 10."""
        path = table(tmp_path, "i.csv", [("9.9.9", "2.25.9")])
        processor = build_processor(enable_ocr=False,
                                    uid_lookup={"SOPInstanceUID": path})
        ds = uid_dataset()
        if entry == "bytes":
            audit, data = processor.process_bytes(dataset_bytes(ds), "x.dcm")
        else:
            source = tmp_path / "in.dcm"
            ds.save_as(str(source), enforce_file_format=True)
            audit = processor.process_file(str(source), str(tmp_path / "o.dcm"))
            data = (tmp_path / "o.dcm").read_bytes() if audit.success else None
        assert audit.success, audit.errors
        assert audit.uids_blanked == {"SOPInstanceUID": 1}
        assert data[128:132] == b"DICM"
        out = pydicom.dcmread(io.BytesIO(data))
        assert out.SOPInstanceUID == ""
        assert out.file_meta.MediaStorageSOPInstanceUID == ""
        assert out.file_meta.TransferSyntaxUID == ds.file_meta.TransferSyntaxUID
        assert out.file_meta.MediaStorageSOPClassUID == ds.SOPClassUID
        assert out.StudyInstanceUID == STUDY
        assert (out.Rows, out.Columns) == (32, 64)
        assert out.PixelData == ds.PixelData

    @pytest.mark.parametrize("row,expected", [
        ((SOP, MASKED_SOP), MASKED_SOP), (("9.9.9", "2.25.9"), "")])
    def test_the_file_meta_follows_at_the_header_step(self, tmp_path, row,
                                                      expected):
        """Not left to the writer. pydicom's save re-syncs a *differing*
        instance UID, which hides this in the output bytes -- but until then
        the dataset would hold the original UID in its file meta for every
        step between header work and the save."""
        path = table(tmp_path, "i.csv", [row])
        processor = build_processor(enable_ocr=False,
                                    uid_lookup={"SOPInstanceUID": path})
        ds = uid_dataset()
        audit = FileAuditLog(file_path="x", file_type="dicom", input_hash="h")
        assert processor._apply_header_actions(ds, audit) is True
        assert (ds.SOPInstanceUID or "") == expected
        assert ds.file_meta.MediaStorageSOPInstanceUID == expected

    def test_a_dataset_with_no_file_meta_is_handled(self, tmp_path):
        path = table(tmp_path, "i.csv", [(SOP, MASKED_SOP)])
        unmatched = table(tmp_path, "s.csv", [("9.9.9", "2.25.9")])
        processor = build_processor(
            enable_ocr=False,
            uid_lookup={"SOPInstanceUID": path, "StudyInstanceUID": unmatched})
        ds = Dataset()
        ds.SOPInstanceUID = SOP
        ds.StudyInstanceUID = STUDY
        audit = FileAuditLog(file_path="x", file_type="dicom", input_hash="h")
        assert processor._apply_header_actions(ds, audit) is True
        assert ds.SOPInstanceUID == MASKED_SOP
        assert "StudyInstanceUID" in ds and not ds.StudyInstanceUID
        assert audit.uids_blanked == {"StudyInstanceUID": 1}
        assert not hasattr(ds, "file_meta")


# ───────────────────────────────────────────────────────────────── order ──
class TestItRunsBeforeTheRecipe:
    def test_a_recipe_blank_of_the_same_tag_still_wins(self, tmp_path):
        """Masked first, then blanked by the recipe -- so the audit says
        masked, not 'no row'. Masking after the recipe would find an empty
        value and record nothing, or a blank."""
        path = table(tmp_path, "s.csv", [(STUDY, MASKED_STUDY)])
        processor = build_processor(recipe_with(blank=["StudyInstanceUID"]),
                                    enable_ocr=False,
                                    uid_lookup={"StudyInstanceUID": path})
        audit, out = run_bytes(processor, uid_dataset())
        assert out.StudyInstanceUID == ""
        assert audit.uids_masked == {"StudyInstanceUID": 1}
        assert audit.uids_blanked == {}
        assert audit.tags_blanked == ["StudyInstanceUID"]

    def test_a_file_skipped_by_id_resolution_is_not_masked(self, tmp_path):
        ids = table(tmp_path, "ids.csv", [("SOMEONE_ELSE", "BLIND_1")])
        path = table(tmp_path, "s.csv", [(STUDY, MASKED_STUDY)])
        processor = build_processor(enable_ocr=False, lookup_table=ids,
                                    skip_unmatched=True,
                                    uid_lookup={"StudyInstanceUID": path})
        audit, out = processor.process_bytes(dataset_bytes(uid_dataset()), "x")
        assert out is None and not audit.success
        assert audit.uids_masked == {}


# ──────────────────────────────────────────────────────────── header_mode ──
class TestHeaderMode:
    def _tables(self, tmp_path):
        return {
            "StudyInstanceUID": table(tmp_path, "s.csv", [(STUDY, MASKED_STUDY)]),
            "SeriesInstanceUID": table(tmp_path, "r.csv", [("9.9", "2.25.9")]),
            "SOPInstanceUID": table(tmp_path, "i.csv", [(SOP, MASKED_SOP)]),
        }

    def test_review_changes_nothing_and_records_what_would_happen(self, tmp_path):
        ds = uid_dataset()
        del ds.SOPInstanceUID
        processor = build_processor(enable_ocr=False,
                                    header_mode=HeaderMode.REVIEW,
                                    uid_lookup=self._tables(tmp_path))
        audit, out = processor.process_bytes(dataset_bytes(ds), "x.dcm")
        assert audit.success, audit.errors
        out = pydicom.dcmread(io.BytesIO(out))
        assert (out.StudyInstanceUID, out.SeriesInstanceUID) == (STUDY, SERIES)
        assert out.file_meta.MediaStorageSOPInstanceUID == SOP
        assert audit.uid_lookup_review == {"StudyInstanceUID": "mask",
                                           "SeriesInstanceUID": "blank",
                                           "SOPInstanceUID": "absent"}
        assert audit.uids_masked == {} and audit.uids_blanked == {}

    def test_off_does_nothing_and_records_nothing(self, tmp_path):
        processor = build_processor(enable_ocr=False, header_mode=HeaderMode.OFF,
                                    uid_lookup=self._tables(tmp_path))
        audit, out = run_bytes(processor, uid_dataset())
        assert (out.StudyInstanceUID, out.SeriesInstanceUID,
                out.SOPInstanceUID) == (STUDY, SERIES, SOP)
        assert audit.uids_masked == {} and audit.uids_blanked == {}
        assert audit.uid_lookup_review == {}

    def test_redact_records_no_review(self, tmp_path):
        audit, _out = run_bytes(
            build_processor(enable_ocr=False, uid_lookup=self._tables(tmp_path)),
            uid_dataset())
        assert audit.uid_lookup_review == {}
        assert audit.uids_masked == {"StudyInstanceUID": 1, "SOPInstanceUID": 1}
        assert audit.uids_blanked == {"SeriesInstanceUID": 1}


# ───────────────────────────────────────────────────────── the loader ──
class TestTheTablesAreRefusedWhenTheyAreLoaded:
    """The processor refuses what preflight reports, so a run that ignores
    preflight still cannot mask from a table that is wrong."""

    @pytest.mark.parametrize("tag", ["SOPClassUID", "TransferSyntaxUID",
                                     "MediaStorageSOPInstanceUID", "PatientID",
                                     "NotATag"])
    def test_a_tag_that_cannot_carry_a_table(self, tmp_path, tag):
        path = table(tmp_path, "t.csv", [(STUDY, MASKED_STUDY)])
        with pytest.raises(ValueError):
            DICOMProcessor(Recipe(), enable_ocr=False, uid_lookup={tag: path})

    def test_a_missing_file(self, tmp_path):
        with pytest.raises((ValueError, OSError)):
            DICOMProcessor(Recipe(), enable_ocr=False,
                           uid_lookup={"StudyInstanceUID": str(tmp_path / "x.csv")})

    def test_an_invalid_masked_uid(self, tmp_path):
        path = table(tmp_path, "t.csv", [(STUDY, "2.25.01")])
        with pytest.raises(ValueError):
            load_uid_tables({"StudyInstanceUID": path})

    def test_the_tables_are_parsed_by_the_patient_id_parser(self, tmp_path):
        """Header row required, columns by position, BOM and spaces tolerated,
        delimiter sniffed."""
        path = tmp_path / "t.txt"
        path.write_text("﻿anything ; whatever\n 1.2.3 ; 2.25.7 \n",
                        encoding="utf-8")
        assert load_uid_tables({"StudyInstanceUID": str(path)}) == \
            {"StudyInstanceUID": {"1.2.3": "2.25.7"}}


# ───────────────────────────────────────────────────── the plumbing ──
class TestTheSettingReachesTheProcessor:
    def test_it_is_a_pipeline_field(self):
        assert "uid_lookup" in PIPELINE_FIELDS

    def test_the_defaults_are_empty_and_not_shared(self):
        a, b = RunConfig(recipe_path="r"), RunConfig(recipe_path="r")
        assert a.uid_lookup == {} and a.uid_lookup is not b.uid_lookup
        for fn in (BatchPipeline.__init__, DICOMProcessor.__init__):
            default = inspect.signature(fn).parameters["uid_lookup"].default
            assert default == {}
            with pytest.raises(TypeError):
                default["StudyInstanceUID"] = "x"         # immutable

    def test_run_config_normalises_hex_keys_into_a_copy(self):
        given = {"0020000E": "series.csv"}
        cfg = RunConfig(recipe_path="r", uid_lookup=given)
        assert cfg.uid_lookup == {"SeriesInstanceUID": "series.csv"}
        assert given == {"0020000E": "series.csv"}
        assert cfg.to_pipeline_kwargs()["uid_lookup"] == cfg.uid_lookup

    def test_the_same_tag_twice_is_refused(self):
        with pytest.raises(ValueError):
            RunConfig(recipe_path="r", uid_lookup={
                "StudyInstanceUID": "a.csv", "0020000D": "b.csv"})

    def test_the_pipeline_loads_once_and_hands_over_the_tables(self, tmp_path):
        recipe = tmp_path / "r.dicom"
        recipe.write_text("FORMAT dicom\n\n%header\n\nBLANK InstitutionName\n",
                          encoding="utf-8")
        path = table(tmp_path, "s.csv", [(STUDY, MASKED_STUDY)])
        pipeline = BatchPipeline(str(recipe), enable_ocr=False,
                                 uid_lookup={"0020000D": path})
        assert pipeline.dicom_processor.uid_lookup_tables == \
            {"StudyInstanceUID": {STUDY: MASKED_STUDY}}

    def test_a_run_through_the_api_masks(self, tmp_path):
        recipe = tmp_path / "r.dicom"
        recipe.write_text("FORMAT dicom\n\n%header\n\nBLANK InstitutionName\n",
                          encoding="utf-8")
        source, output = tmp_path / "in", tmp_path / "out"
        source.mkdir()
        uid_dataset().save_as(str(source / "a.dcm"), enforce_file_format=True)
        cfg = RunConfig(recipe_path=str(recipe), input_path=str(source),
                        output=str(output), enable_ocr=False,
                        uid_lookup={"SOPInstanceUID": table(
                            tmp_path, "i.csv", [(SOP, MASKED_SOP)])})
        result = DeidRunner(cfg, observer=NullObserver()).run()
        (audit,) = result.audits
        assert audit.success, audit.errors
        (written,) = list(output.rglob("*.dcm"))
        out = pydicom.dcmread(str(written))
        assert out.SOPInstanceUID == MASKED_SOP
        assert out.file_meta.MediaStorageSOPInstanceUID == MASKED_SOP


# ────────────────────────────────────────────────────────── the audit ──
class TestTheAudit:
    def test_the_fields_are_serialised(self):
        audit = FileAuditLog(file_path="p", file_type="dicom", input_hash="h",
                             uids_masked={"StudyInstanceUID": 1},
                             uids_blanked={"SOPInstanceUID": 1},
                             uid_lookup_review={"SeriesInstanceUID": "blank"})
        row = AuditLogger._audit_to_dict(audit)
        assert row["uids_masked"] == {"StudyInstanceUID": 1}
        assert row["uids_blanked"] == {"SOPInstanceUID": 1}
        assert row["uid_lookup_review"] == {"SeriesInstanceUID": "blank"}

    def test_the_summary_totals_them_per_tag(self, tmp_path):
        logger = AuditLogger(str(tmp_path))
        for masked, blanked in (({"StudyInstanceUID": 1}, {}),
                                ({"StudyInstanceUID": 1},
                                 {"SOPInstanceUID": 1})):
            logger.log_file(FileAuditLog(file_path="p", file_type="dicom",
                                         input_hash="h", uids_masked=masked,
                                         uids_blanked=blanked))
        summary = ReportGenerator(str(tmp_path)).generate_summary()
        assert summary["uids_masked"] == {"StudyInstanceUID": 2}
        assert summary["uids_blanked"] == {"SOPInstanceUID": 1}


# ────────────────────────────────────────────────────────── preflight ──
def _findings(tmp_path, uid_lookup, **kw):
    report = RunConfig(recipe_path=str(tmp_path / "r.dicom"), input_path="in",
                       uid_lookup=uid_lookup, **kw) \
        .validate(check_recipe_conformance=False)
    return {f.check: f for f in report.findings if "uid" in f.check}


class TestPreflight:
    def test_usable_tables_are_clean(self, tmp_path):
        assert _findings(tmp_path, {
            "StudyInstanceUID": table(tmp_path, "s.csv", [(STUDY, MASKED_STUDY)]),
            "(0008,0018)": table(tmp_path, "i.tsv", [(SOP, MASKED_SOP)],
                                 delimiter="\t"),
            "FailedSOPInstanceUIDList": table(tmp_path, "f.csv", [("1.2", "0.0")]),
        }) == {}

    def test_no_tables_is_clean(self, tmp_path):
        assert _findings(tmp_path, {}) == {}

    @pytest.mark.parametrize("tag,check", [
        ("PatientID", "invalid-uid-lookup-tag"),         # not VR UI
        ("NotAKeyword", "invalid-uid-lookup-tag"),
        ("FFFF0000", "invalid-uid-lookup-tag"),
        ("MediaStorageSOPInstanceUID", "invalid-uid-lookup-tag"),
        ("SOPClassUID", "uid-lookup-type-uid"),
        ("MediaStorageSOPClassUID", "uid-lookup-type-uid"),
        ("TransferSyntaxUID", "uid-lookup-type-uid"),
        ("ImplementationClassUID", "uid-lookup-type-uid"),
        ("00020010", "uid-lookup-type-uid"),             # TransferSyntaxUID, hex
        ("ReferencedSOPClassUID", "uid-lookup-type-uid"),
        ("CodingSchemeUID", "uid-lookup-type-uid"),
    ])
    def test_a_tag_that_cannot_carry_a_table_is_refused(self, tmp_path, tag, check):
        found = _findings(tmp_path, {tag: table(tmp_path, "t.csv",
                                                [(STUDY, MASKED_STUDY)])})
        assert set(found) == {check}
        assert found[check].level == ERROR and found[check].remedy

    def test_the_file_meta_instance_uid_says_it_follows(self, tmp_path):
        found = _findings(tmp_path, {"MediaStorageSOPInstanceUID": table(
            tmp_path, "t.csv", [(SOP, MASKED_SOP)])})
        assert "SOPInstanceUID" in found["invalid-uid-lookup-tag"].remedy

    def test_a_missing_table(self, tmp_path):
        found = _findings(tmp_path,
                          {"StudyInstanceUID": str(tmp_path / "gone.csv")})
        assert set(found) == {"uid-lookup-unreadable"}
        assert found["uid-lookup-unreadable"].level == ERROR

    def test_a_table_with_no_rows(self, tmp_path):
        path = tmp_path / "empty.csv"
        path.write_text("original,masked\n", encoding="utf-8")
        assert set(_findings(tmp_path, {"StudyInstanceUID": str(path)})) == \
            {"uid-lookup-unreadable"}

    @pytest.mark.parametrize("masked", [
        "1." + "2" * 63,            # 65 characters
        "1.02.3",                   # leading zero
        "01.2",
        "1..2",                     # empty component
        "1.2.",
        "1.2a",
        "",
        "1.2 3",
    ])
    def test_an_invalid_masked_uid_is_refused(self, tmp_path, masked):
        found = _findings(tmp_path, {"StudyInstanceUID": table(
            tmp_path, "t.csv", [(STUDY, masked)])})
        assert set(found) == {"invalid-masked-uid"}
        assert masked == "" or masked not in found["invalid-masked-uid"].message

    @pytest.mark.parametrize("masked", ["1." + "2" * 62, "0", "1.0.2", "2.25.10"])
    def test_a_valid_masked_uid_is_accepted(self, masked):
        assert len(masked) <= 64 and is_valid_uid(masked)

    def test_a_conflicting_duplicate_is_refused(self, tmp_path):
        found = _findings(tmp_path, {"StudyInstanceUID": table(
            tmp_path, "t.csv", [(STUDY, "2.25.1"), (STUDY, "2.25.2")])})
        assert set(found) == {"uid-lookup-conflict"}
        assert STUDY not in found["uid-lookup-conflict"].message

    def test_an_agreeing_duplicate_is_fine(self, tmp_path):
        assert _findings(tmp_path, {"StudyInstanceUID": table(
            tmp_path, "t.csv", [(STUDY, "2.25.1"), (STUDY, "2.25.1")])}) == {}


class TestNormalisation:
    @pytest.mark.parametrize("given,expected", [
        ("StudyInstanceUID", "StudyInstanceUID"),
        ("0020000D", "StudyInstanceUID"),
        ("0020000d", "StudyInstanceUID"),
        ("(0020,000D)", "StudyInstanceUID"),
        (" (0008, 0018) ", "SOPInstanceUID"),
        ("0x0020000E", "SeriesInstanceUID"),
        ("NotAKeyword", "NotAKeyword"),
    ])
    def test_tags(self, given, expected):
        assert normalise_uid_tag(given) == expected


# ───────────────────────────────────────────────────── the command line ──
class TestTheOption:
    def _captured(self, monkeypatch, tmp_path, extra):
        captured = {}
        real = cli.RunConfig

        def spy(**kwargs):
            captured.update(kwargs)
            return real(**kwargs)

        monkeypatch.setattr(cli, "RunConfig", spy)
        monkeypatch.setattr(cli, "DeidRunner", lambda *a, **k: None)
        recipe = tmp_path / "r.dicom"
        recipe.write_text("FORMAT dicom\n\n%header\n\nBLANK InstitutionName\n",
                          encoding="utf-8")
        (tmp_path / "in").mkdir(exist_ok=True)
        result = CliRunner().invoke(cli.cli, [
            extra[0], "--recipe", str(recipe), "--input", str(tmp_path / "in"),
            "--output", str(tmp_path / "out"), *extra[1:]])
        return captured, result

    @pytest.mark.parametrize("command", ["scan", "redact"])
    def test_repeatable_and_normalised_to_keywords(self, command, monkeypatch,
                                                   tmp_path):
        study = table(tmp_path, "s.csv", [(STUDY, MASKED_STUDY)])
        series = table(tmp_path, "r.tsv", [(SERIES, MASKED_SERIES)],
                       delimiter="\t")
        captured, result = self._captured(monkeypatch, tmp_path, [
            command, "--uid-lookup", f"StudyInstanceUID={study}",
            "--uid-lookup", f"(0020,000E)={series}"])
        assert captured, result.output
        assert captured["uid_lookup"] == {"StudyInstanceUID": study,
                                          "SeriesInstanceUID": series}

    @pytest.mark.parametrize("command", ["scan", "redact"])
    def test_the_default_is_no_tables(self, command, monkeypatch, tmp_path):
        captured, result = self._captured(monkeypatch, tmp_path, [command])
        assert captured["uid_lookup"] == {}, result.output

    @pytest.mark.parametrize("bad", ["StudyInstanceUID", "=x.csv",
                                     "StudyInstanceUID="])
    def test_a_malformed_value_is_a_usage_error(self, bad, monkeypatch, tmp_path):
        captured, result = self._captured(monkeypatch, tmp_path,
                                          ["redact", "--uid-lookup", bad])
        assert result.exit_code == 2 and not captured
        assert "TAG=FILE" in result.output

    def test_a_missing_file_is_a_usage_error(self, monkeypatch, tmp_path):
        captured, result = self._captured(monkeypatch, tmp_path, [
            "redact", "--uid-lookup", "StudyInstanceUID=nowhere.csv"])
        assert result.exit_code == 2 and not captured

    def test_the_same_tag_twice_is_a_usage_error(self, monkeypatch, tmp_path):
        path = table(tmp_path, "s.csv", [(STUDY, MASKED_STUDY)])
        captured, result = self._captured(monkeypatch, tmp_path, [
            "redact", "--uid-lookup", f"StudyInstanceUID={path}",
            "--uid-lookup", f"0020000D={path}"])
        assert result.exit_code == 2 and not captured

    def test_the_help_says_what_happens_to_an_unmatched_uid(self):
        (param,) = [p for p in cli.cli.commands["redact"].params
                    if p.name == "uid_lookup"]
        assert param.multiple
        assert "blank" in param.help.lower()

    def test_an_end_to_end_redact(self, tmp_path):
        recipe = tmp_path / "r.dicom"
        recipe.write_text("FORMAT dicom\n\n%header\n\nBLANK InstitutionName\n",
                          encoding="utf-8")
        source, output = tmp_path / "in", tmp_path / "out"
        source.mkdir()
        uid_dataset().save_as(str(source / "a.dcm"), enforce_file_format=True)
        study = table(tmp_path, "s.csv", [(STUDY, MASKED_STUDY)])
        result = CliRunner().invoke(cli.cli, [
            "redact", "--recipe", str(recipe), "--input", str(source),
            "--output", str(output), "--no-ocr",
            "--uid-lookup", f"0020000D={study}"])
        assert result.exit_code == 0, result.output
        (written,) = list(output.rglob("*.dcm"))
        assert pydicom.dcmread(str(written)).StudyInstanceUID == MASKED_STUDY


def test_the_audit_fields_have_defaults():
    names = {f.name for f in dataclasses.fields(FileAuditLog)}
    assert {"uids_masked", "uids_blanked", "uid_lookup_review"} <= names
