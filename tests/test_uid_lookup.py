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
from deid_lab.findings import ERROR, INFO, WARN
from deid_lab.observer import NullObserver
from deid_lab.pipeline.batch import BatchPipeline
from deid_lab.processors.dicom import DICOMProcessor
from deid_lab.runner import RunConfig
from deid_lab.runner.config import PIPELINE_FIELDS
from deid_lab.runner.runner import DeidRunner
from deid_lab.types import FileAuditLog, HeaderMode, Recipe
from deid_lab.uid_lookup import (NO_UID_LOOKUP, UID_SECRET_ENV,
                                 UID_SECRET_MIN_LENGTH, generated_uid,
                                 is_valid_uid, load_uid_tables,
                                 normalise_uid_tag, read_uid_secret)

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
        series = table(tmp_path, "r.csv", [("9.9.9", "2.25.9")])
        sop = table(tmp_path, "i.csv", [("9.9.9", "2.25.9")])
        audit, out = run_bytes(build_processor(
            enable_ocr=False,
            uid_lookup={"StudyInstanceUID": study, "SeriesInstanceUID": series,
                        "SOPInstanceUID": sop}),
            uid_dataset())
        record = json.dumps(AuditLogger._audit_to_dict(audit))
        for uid in (STUDY, SERIES, SOP, MASKED_STUDY, str(out.SOPInstanceUID)):
            assert uid not in record

    def test_the_file_meta_follows_at_the_header_step(self, tmp_path):
        """Not left to the writer. pydicom's save re-syncs a *differing*
        instance UID, which hides this in the output bytes -- but until then
        the dataset would hold the original UID in its file meta for every
        step between header work and the save."""
        path = table(tmp_path, "i.csv", [(SOP, MASKED_SOP)])
        processor = build_processor(enable_ocr=False,
                                    uid_lookup={"SOPInstanceUID": path})
        ds = uid_dataset()
        audit = FileAuditLog(file_path="x", file_type="dicom", input_hash="h")
        assert processor._apply_header_actions(ds, audit) is True
        assert ds.SOPInstanceUID == MASKED_SOP
        assert ds.file_meta.MediaStorageSOPInstanceUID == MASKED_SOP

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


# ─────────────────────────────────────────── unmatched SOPInstanceUID ──
class TestAnUnmatchedSopInstanceUidGetsANewUid:
    """Operator, 2026-12-02: not blanked -- a freshly generated UID, copied to
    MediaStorageSOPInstanceUID, and the audit says it was not in the table and
    a new UID was generated. Everything else unmatched is still blanked."""

    NO_ROW = [("9.9.9", "2.25.9")]

    def _processor(self, tmp_path, **kw):
        path = table(tmp_path, "i.csv", self.NO_ROW)
        return build_processor(enable_ocr=False,
                               uid_lookup={"SOPInstanceUID": path}, **kw)

    @pytest.mark.parametrize("entry", ["bytes", "file"])
    def test_written_by_the_normal_save_and_conformant(self, tmp_path, entry,
                                                       monkeypatch):
        """(a) Every save is pydicom's enforce_file_format=True, and the file
        it writes can be written that way again."""
        saves = []
        real = pydicom.dataset.Dataset.save_as

        def spy(self, *args, **kwargs):
            saves.append(kwargs.get("enforce_file_format"))
            return real(self, *args, **kwargs)

        processor = self._processor(tmp_path)
        ds = uid_dataset()
        source = tmp_path / "in.dcm"
        ds.save_as(str(source), enforce_file_format=True)
        monkeypatch.setattr(pydicom.dataset.Dataset, "save_as", spy)
        if entry == "bytes":
            audit, data = processor.process_bytes(dataset_bytes(ds), "x.dcm")
        else:
            audit = processor.process_file(str(source), str(tmp_path / "o.dcm"))
            data = (tmp_path / "o.dcm").read_bytes()
        monkeypatch.undo()

        assert audit.success, audit.errors
        assert saves and all(flag is True for flag in saves)
        out = pydicom.dcmread(io.BytesIO(data))           # no force: Part 10
        new_uid = out.SOPInstanceUID
        assert new_uid and is_valid_uid(new_uid)
        assert out.file_meta.MediaStorageSOPInstanceUID == new_uid
        out.save_as(io.BytesIO(), enforce_file_format=True)   # conformant
        assert out.PixelData == ds.PixelData and out.StudyInstanceUID == STUDY

    def test_the_new_uid_differs_from_the_original_and_per_file(self, tmp_path):
        """(b) And differs between files: one unmatched original does not map
        to one new UID across a run."""
        processor = self._processor(tmp_path)
        _a, first = run_bytes(processor, uid_dataset())
        _b, second = run_bytes(processor, uid_dataset())
        assert first.SOPInstanceUID not in (SOP, "")
        assert second.SOPInstanceUID not in (SOP, "", first.SOPInstanceUID)

    def test_counted_as_generated_not_blanked_or_masked(self, tmp_path):
        """(c)"""
        audit, _out = run_bytes(self._processor(tmp_path), uid_dataset())
        assert audit.uids_generated == {"SOPInstanceUID": 1}
        assert audit.uids_blanked == {} and audit.uids_masked == {}
        row = AuditLogger._audit_to_dict(audit)
        assert row["uids_generated"] == {"SOPInstanceUID": 1}

    def test_the_log_says_a_new_uid_was_generated(self, tmp_path, caplog):
        with caplog.at_level("WARNING", logger="deid_lab"):
            run_bytes(self._processor(tmp_path), uid_dataset())
        (line,) = [r.getMessage() for r in caplog.records
                   if "SOPInstanceUID" in r.getMessage()]
        assert "no row" in line and "new UID was generated" in line
        assert SOP not in line

    def test_study_and_series_are_still_blanked(self, tmp_path):
        """(d)"""
        processor = build_processor(enable_ocr=False, uid_lookup={
            "StudyInstanceUID": table(tmp_path, "s.csv", self.NO_ROW),
            "SeriesInstanceUID": table(tmp_path, "r.csv", self.NO_ROW),
            "SOPInstanceUID": table(tmp_path, "i.csv", self.NO_ROW)})
        audit, out = run_bytes(processor, uid_dataset())
        assert (out.StudyInstanceUID, out.SeriesInstanceUID) == ("", "")
        assert audit.uids_blanked == {"StudyInstanceUID": 1,
                                      "SeriesInstanceUID": 1}
        assert audit.uids_generated == {"SOPInstanceUID": 1}

    def test_review_reports_generate_and_writes_nothing(self, tmp_path):
        """(e)"""
        processor = self._processor(tmp_path, header_mode=HeaderMode.REVIEW)
        ds = uid_dataset()
        audit, data = processor.process_bytes(dataset_bytes(ds), "x.dcm")
        assert audit.success, audit.errors
        out = pydicom.dcmread(io.BytesIO(data))
        assert out.SOPInstanceUID == SOP
        assert out.file_meta.MediaStorageSOPInstanceUID == SOP
        assert audit.uid_lookup_review == {"SOPInstanceUID": "generate"}
        assert audit.uids_generated == {} and audit.uids_blanked == {}

    def test_the_file_meta_follows_at_the_header_step(self, tmp_path):
        ds = uid_dataset()
        audit = FileAuditLog(file_path="x", file_type="dicom", input_hash="h")
        assert self._processor(tmp_path)._apply_header_actions(ds, audit)
        assert ds.SOPInstanceUID not in (SOP, "")
        assert ds.file_meta.MediaStorageSOPInstanceUID == ds.SOPInstanceUID

    def test_a_dataset_with_no_file_meta_is_handled(self, tmp_path):
        ds = Dataset()
        ds.SOPInstanceUID = SOP
        audit = FileAuditLog(file_path="x", file_type="dicom", input_hash="h")
        assert self._processor(tmp_path)._apply_header_actions(ds, audit)
        assert ds.SOPInstanceUID not in (SOP, "") and \
            is_valid_uid(ds.SOPInstanceUID)
        assert not hasattr(ds, "file_meta")

    def test_a_multi_valued_element_keeps_the_blank_rule(self, tmp_path):
        """Generation is for SOPInstanceUID alone; a VM>1 element with a value
        missing from its table is still blanked whole."""
        path = table(tmp_path, "f.csv", [("1.2.3", "2.25.1")])
        ds = uid_dataset()
        ds.FailedSOPInstanceUIDList = ["1.2.3", "1.2.4"]
        audit, out = run_bytes(build_processor(
            enable_ocr=False, uid_lookup={"FailedSOPInstanceUIDList": path}), ds)
        assert not out.FailedSOPInstanceUIDList
        assert audit.uids_blanked == {"FailedSOPInstanceUIDList": 1}
        assert audit.uids_generated == {}


# ─────────────────────────────────────────────────────────── compression ──
class TestCompressionKeepsTheSopInstanceUidTheLookupWrote:
    """pydicom's ``compress()`` gives every file a fresh SOPInstanceUID by
    default. Before 2026-12-07 that silently replaced a masked one while the
    audit still said ``masked``. Now a SOPInstanceUID the lookup wrote is
    kept; every other compressed file still gets a fresh UID."""

    @staticmethod
    def _sop_table(tmp_path, rows=((SOP, MASKED_SOP),)):
        return {"SOPInstanceUID": table(tmp_path, "i.csv", list(rows))}

    @pytest.mark.parametrize("entry", ["bytes", "file"])
    def test_a_masked_uid_survives_compression(self, tmp_path, entry):
        processor = build_processor(enable_ocr=False, compression="rle",
                                    uid_lookup=self._sop_table(tmp_path))
        ds = uid_dataset()
        if entry == "bytes":
            audit, data = processor.process_bytes(dataset_bytes(ds), "x.dcm")
        else:
            source = tmp_path / "in.dcm"
            ds.save_as(str(source), enforce_file_format=True)
            audit = processor.process_file(str(source), str(tmp_path / "o.dcm"))
            data = (tmp_path / "o.dcm").read_bytes()
        assert audit.success, audit.errors
        out = pydicom.dcmread(io.BytesIO(data))            # no force: Part 10
        assert out.file_meta.TransferSyntaxUID == pydicom.uid.RLELossless
        assert out.SOPInstanceUID == MASKED_SOP
        assert out.file_meta.MediaStorageSOPInstanceUID == MASKED_SOP
        assert audit.uids_masked == {"SOPInstanceUID": 1}

    def test_a_generated_uid_survives_compression(self, tmp_path, monkeypatch):
        """The lookup's own generated UID, not a second one from compress()."""
        monkeypatch.setattr("deid_lab.uid_lookup.generate_uid",
                            lambda *a, **kw: "2.25.777")
        processor = build_processor(
            enable_ocr=False, compression="rle",
            uid_lookup=self._sop_table(tmp_path, [("9.9.9", "2.25.9")]))
        audit, out = run_bytes(processor, uid_dataset())
        assert out.file_meta.TransferSyntaxUID == pydicom.uid.RLELossless
        assert out.SOPInstanceUID == "2.25.777"
        assert out.file_meta.MediaStorageSOPInstanceUID == "2.25.777"
        assert audit.uids_generated == {"SOPInstanceUID": 1}

    def test_a_masked_uid_makes_compressed_output_reproducible(self, tmp_path):
        payload = dataset_bytes(uid_dataset())
        outputs = [build_processor(enable_ocr=False, compression="rle",
                                   uid_lookup=self._sop_table(tmp_path))
                   .process_bytes(payload, "x.dcm")[1] for _ in range(2)]
        assert outputs[0] == outputs[1]

    def test_a_table_for_another_tag_leaves_compress_its_fresh_uid(self, tmp_path):
        processor = build_processor(enable_ocr=False, compression="rle", uid_lookup={
            "StudyInstanceUID": table(tmp_path, "s.csv", [(STUDY, MASKED_STUDY)])})
        _audit, out = run_bytes(processor, uid_dataset())
        assert out.StudyInstanceUID == MASKED_STUDY
        assert out.SOPInstanceUID not in (SOP, MASKED_SOP, "")
        assert out.file_meta.MediaStorageSOPInstanceUID == out.SOPInstanceUID

    def test_review_writes_no_uid_so_compress_still_replaces_it(self, tmp_path):
        processor = build_processor(enable_ocr=False, compression="rle",
                                    header_mode=HeaderMode.REVIEW,
                                    uid_lookup=self._sop_table(tmp_path))
        audit, out = run_bytes(processor, uid_dataset())
        assert audit.uid_lookup_review == {"SOPInstanceUID": "mask"}
        assert out.SOPInstanceUID not in (SOP, MASKED_SOP, "")

    def test_a_recipe_blank_after_masking_is_filled_by_compress(self, tmp_path):
        """The recipe wins over the lookup; an empty SOPInstanceUID is then
        left to compress() to fill, as before, rather than kept empty."""
        processor = build_processor(recipe_with(blank=["SOPInstanceUID"]),
                                    enable_ocr=False, compression="rle",
                                    uid_lookup=self._sop_table(tmp_path))
        audit, out = run_bytes(processor, uid_dataset())
        assert audit.uids_masked == {"SOPInstanceUID": 1}
        assert out.SOPInstanceUID not in (SOP, MASKED_SOP, "")
        assert out.file_meta.MediaStorageSOPInstanceUID == out.SOPInstanceUID


# ────────────────────────────────────────────────────── DEID_UID_SECRET ──
SECRET = "k" * 40              # a test key, long enough to raise no warning
OTHER_SECRET = "q" * 40
UNMATCHED = "1.2.826.0.1.3680043.2.1125.1.44444444444444444444444444"


class TestASecretMakesTheGeneratedUidRepeatable:
    """Operator, 2026-12-07: with ``DEID_UID_SECRET`` set, an unmatched
    SOPInstanceUID gets a UID derived from the original and the key, so the
    same original gets the same new UID in every file and every run. Unset,
    it stays random. The key reaches no config, audit or log."""

    NO_ROW = [("9.9.9", "2.25.9")]

    def _processor(self, tmp_path, **kw):
        path = table(tmp_path, "i.csv", self.NO_ROW)
        return build_processor(enable_ocr=False,
                               uid_lookup={"SOPInstanceUID": path}, **kw)

    # -- the derivation -------------------------------------------------------
    def test_the_same_original_and_key_give_the_same_valid_uid(self):
        first = generated_uid(SOP, SECRET.encode())
        assert first == generated_uid(SOP, SECRET.encode())
        assert is_valid_uid(first) and first != SOP
        assert first.startswith(pydicom.uid.PYDICOM_ROOT_UID)

    def test_another_key_or_original_gives_another_uid(self):
        base = generated_uid(SOP, SECRET.encode())
        assert generated_uid(SOP, OTHER_SECRET.encode()) != base
        assert generated_uid(UNMATCHED, SECRET.encode()) != base

    def test_it_is_keyed_not_a_plain_hash_of_the_original(self):
        """Without the key, a guessed original cannot be checked against the
        new UID: a key-less derivation would give the same UID as this."""
        assert generated_uid(SOP, SECRET.encode()) != \
            pydicom.uid.generate_uid(entropy_srcs=[SOP])

    def test_no_key_is_random(self):
        assert generated_uid(SOP, None) != generated_uid(SOP, None)

    @pytest.mark.parametrize("value,expected", [
        (None, None), ("", None), (SECRET, SECRET.encode())])
    def test_the_variable_is_read(self, monkeypatch, value, expected):
        if value is not None:
            monkeypatch.setenv(UID_SECRET_ENV, value)
        assert read_uid_secret() == expected

    # -- the processor --------------------------------------------------------
    def test_the_same_uid_across_files_and_processors(self, tmp_path,
                                                      monkeypatch):
        monkeypatch.setenv(UID_SECRET_ENV, SECRET)
        uids = set()
        for _run in range(2):
            processor = self._processor(tmp_path)
            for _file in range(2):
                audit, out = run_bytes(processor, uid_dataset())
                assert out.file_meta.MediaStorageSOPInstanceUID == \
                    out.SOPInstanceUID
                uids.add(out.SOPInstanceUID)
        assert uids == {generated_uid(SOP, SECRET.encode())}
        assert audit.uids_generated == {"SOPInstanceUID": 1}
        assert audit.uids_generated_from_secret is True
        row = AuditLogger._audit_to_dict(audit)
        assert row["uids_generated_from_secret"] is True

    def test_another_key_gives_another_uid(self, tmp_path, monkeypatch):
        monkeypatch.setenv(UID_SECRET_ENV, SECRET)
        _a, first = run_bytes(self._processor(tmp_path), uid_dataset())
        monkeypatch.setenv(UID_SECRET_ENV, OTHER_SECRET)
        _b, second = run_bytes(self._processor(tmp_path), uid_dataset())
        assert first.SOPInstanceUID != second.SOPInstanceUID

    def test_unset_stays_random_and_the_audit_says_so(self, tmp_path):
        processor = self._processor(tmp_path)
        audit, first = run_bytes(processor, uid_dataset())
        _b, second = run_bytes(processor, uid_dataset())
        assert first.SOPInstanceUID != second.SOPInstanceUID
        assert audit.uids_generated == {"SOPInstanceUID": 1}
        assert audit.uids_generated_from_secret is False

    def test_the_key_is_read_once_when_the_processor_is_built(
            self, tmp_path, monkeypatch):
        """One run, one key: changing the variable mid-run changes nothing."""
        monkeypatch.setenv(UID_SECRET_ENV, SECRET)
        processor = self._processor(tmp_path)
        monkeypatch.setenv(UID_SECRET_ENV, OTHER_SECRET)
        _a, out = run_bytes(processor, uid_dataset())
        assert out.SOPInstanceUID == generated_uid(SOP, SECRET.encode())

    def test_a_matched_uid_is_masked_as_before(self, tmp_path, monkeypatch):
        monkeypatch.setenv(UID_SECRET_ENV, SECRET)
        processor = build_processor(enable_ocr=False, uid_lookup={
            "SOPInstanceUID": table(tmp_path, "i.csv", [(SOP, MASKED_SOP)])})
        audit, out = run_bytes(processor, uid_dataset())
        assert out.SOPInstanceUID == MASKED_SOP
        assert audit.uids_generated == {}
        assert audit.uids_generated_from_secret is False

    def test_review_writes_nothing(self, tmp_path, monkeypatch):
        monkeypatch.setenv(UID_SECRET_ENV, SECRET)
        processor = self._processor(tmp_path, header_mode=HeaderMode.REVIEW)
        audit, out = run_bytes(processor, uid_dataset())
        assert out.SOPInstanceUID == SOP
        assert audit.uid_lookup_review == {"SOPInstanceUID": "generate"}
        assert audit.uids_generated_from_secret is False

    def test_compressed_output_is_reproducible(self, tmp_path, monkeypatch):
        """With the 37a1e9b fix, the generated UID is kept through
        compress(), so two runs write the same bytes."""
        monkeypatch.setenv(UID_SECRET_ENV, SECRET)
        payload = dataset_bytes(uid_dataset())
        outputs = [self._processor(tmp_path, compression="rle")
                   .process_bytes(payload, "x.dcm")[1] for _ in range(2)]
        assert outputs[0] == outputs[1]
        out = pydicom.dcmread(io.BytesIO(outputs[0]))
        assert out.file_meta.TransferSyntaxUID == pydicom.uid.RLELossless
        assert out.SOPInstanceUID == generated_uid(SOP, SECRET.encode())

    def test_the_key_reaches_no_audit_log_or_preflight(self, tmp_path,
                                                       monkeypatch, caplog):
        monkeypatch.setenv(UID_SECRET_ENV, SECRET)
        with caplog.at_level("DEBUG"):
            processor = self._processor(tmp_path, compression="rle")
            audit, _out = run_bytes(processor, uid_dataset())
            AuditLogger(str(tmp_path / "audit")).log_file(audit)
            report = RunConfig(
                recipe_path=str(tmp_path / "r.dicom"), input_path="in",
                compression="rle",
                uid_lookup={"SOPInstanceUID": table(tmp_path, "j.csv",
                                                    self.NO_ROW)},
            ).validate(check_recipe_conformance=False)
        written = "".join(p.read_text(encoding="utf-8")
                          for p in (tmp_path / "audit").rglob("*") if p.is_file())
        assert written and SECRET not in written
        assert SECRET not in caplog.text
        assert all(SECRET not in f.message and SECRET not in (f.remedy or "")
                   for f in report.findings)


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
                             uids_blanked={"SeriesInstanceUID": 1},
                             uids_generated={"SOPInstanceUID": 1},
                             uid_lookup_review={"SeriesInstanceUID": "blank"})
        row = AuditLogger._audit_to_dict(audit)
        assert row["uids_masked"] == {"StudyInstanceUID": 1}
        assert row["uids_blanked"] == {"SeriesInstanceUID": 1}
        assert row["uids_generated"] == {"SOPInstanceUID": 1}
        assert row["uid_lookup_review"] == {"SeriesInstanceUID": "blank"}

    def test_the_summary_totals_them_per_tag(self, tmp_path):
        logger = AuditLogger(str(tmp_path))
        for masked, blanked, generated in (
                ({"StudyInstanceUID": 1}, {}, {"SOPInstanceUID": 1}),
                ({"StudyInstanceUID": 1}, {"SeriesInstanceUID": 1},
                 {"SOPInstanceUID": 1})):
            logger.log_file(FileAuditLog(file_path="p", file_type="dicom",
                                         input_hash="h", uids_masked=masked,
                                         uids_blanked=blanked,
                                         uids_generated=generated))
        summary = ReportGenerator(str(tmp_path)).generate_summary()
        assert summary["uids_masked"] == {"StudyInstanceUID": 2}
        assert summary["uids_blanked"] == {"SeriesInstanceUID": 1}
        assert summary["uids_generated"] == {"SOPInstanceUID": 2}


# ────────────────────────────────────────────────────────── preflight ──
def _findings(tmp_path, uid_lookup, **kw):
    report = RunConfig(recipe_path=str(tmp_path / "r.dicom"), input_path="in",
                       uid_lookup=uid_lookup, **kw) \
        .validate(check_recipe_conformance=False)
    return {f.check: f for f in report.findings if "uid" in f.check}


class TestPreflight:
    def test_usable_tables_are_clean(self, tmp_path, monkeypatch):
        # With a key: unset, the SOPInstanceUID table adds row 30's note.
        monkeypatch.setenv(UID_SECRET_ENV, SECRET)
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


class TestPreflightOnTheUidSecret:
    """Row 30: only a SOPInstanceUID table under header_mode=redact
    generates a UID, so only then does the key matter."""

    @staticmethod
    def _sop(tmp_path):
        return {"SOPInstanceUID": table(tmp_path, "i.csv", [(SOP, MASKED_SOP)])}

    def test_unset_is_a_note(self, tmp_path):
        found = _findings(tmp_path, self._sop(tmp_path))
        assert set(found) == {"generated-uids-are-random"}
        assert found["generated-uids-are-random"].level == INFO
        assert UID_SECRET_ENV in found["generated-uids-are-random"].remedy

    def test_a_short_key_is_a_warning(self, tmp_path, monkeypatch):
        monkeypatch.setenv(UID_SECRET_ENV, "x" * (UID_SECRET_MIN_LENGTH - 1))
        found = _findings(tmp_path, self._sop(tmp_path))
        assert set(found) == {"uid-secret-is-short"}
        assert found["uid-secret-is-short"].level == WARN

    def test_a_long_key_is_clean(self, tmp_path, monkeypatch):
        monkeypatch.setenv(UID_SECRET_ENV, "x" * UID_SECRET_MIN_LENGTH)
        assert _findings(tmp_path, self._sop(tmp_path)) == {}

    def test_hex_spelling_counts(self, tmp_path):
        found = _findings(tmp_path, {"00080018": table(
            tmp_path, "i.csv", [(SOP, MASKED_SOP)])})
        assert set(found) == {"generated-uids-are-random"}

    def test_not_without_a_sop_instance_uid_table(self, tmp_path):
        assert _findings(tmp_path, {"StudyInstanceUID": table(
            tmp_path, "s.csv", [(STUDY, MASKED_STUDY)])}) == {}

    @pytest.mark.parametrize("mode", ["review", "off"])
    def test_not_when_nothing_is_generated(self, tmp_path, mode):
        assert _findings(tmp_path, self._sop(tmp_path), header_mode=mode) == {}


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
    assert {"uids_masked", "uids_blanked", "uids_generated",
            "uid_lookup_review"} <= names
