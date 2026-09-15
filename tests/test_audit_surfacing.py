"""Audit fields must survive the round-trip to disk and into the report.

Written after Phase 2b/2d added two capabilities that were not reachable from
the surfaces that use them:

  * ``fill_color`` was a DICOMProcessor kwarg only, and the notebook builds a
    ``BatchPipeline`` -- so the black/white choice bug #11 delivered could not
    actually be chosen.
  * ``transitions_dropped`` was written to the audit object and never
    serialised, so the coverage gap it records died when the audit was
    written to disk.

Both are the same class of mistake: a field added to a dataclass is not the
same as a field a user can set or read. These tests pin the whole path.
"""
from __future__ import annotations

import csv
import inspect
import json

import pytest

from deid_lab.audit.logger import AuditLogger, ReportGenerator
from deid_lab.pipeline.batch import BatchPipeline
from deid_lab.processors.dicom import DICOMProcessor
from deid_lab.types import FileAuditLog, FillColor


def audit_with(**overrides) -> FileAuditLog:
    audit = FileAuditLog(
        file_path=overrides.pop("file_path", "case.dcm"),
        file_type="dicom",
        input_hash="abc123",
    )
    for key, value in overrides.items():
        setattr(audit, key, value)
    return audit


class TestFillColorIsReachable:
    """A backend capability the execution surface cannot set is unfinished."""

    def test_batch_pipeline_accepts_fill_color(self):
        params = inspect.signature(BatchPipeline.__init__).parameters
        assert "fill_color" in params, (
            "the notebook builds a BatchPipeline, not a DICOMProcessor"
        )
        assert params["fill_color"].default is FillColor.WHITE, (
            "WHITE preserves the pre-2b output"
        )

    def test_dicom_processor_default_matches(self):
        params = inspect.signature(DICOMProcessor.__init__).parameters
        assert params["fill_color"].default is FillColor.WHITE

    @pytest.mark.parametrize("value,expected", [
        ("white", FillColor.WHITE),
        ("black", FillColor.BLACK),
        (FillColor.BLACK, FillColor.BLACK),
    ])
    def test_a_plain_string_is_accepted(self, value, expected):
        """The notebook config holds strings, not enum members."""
        assert FillColor(value) is expected

    def test_an_unknown_colour_is_rejected_loudly(self):
        with pytest.raises(ValueError):
            FillColor("chartreuse")


class TestTransitionsDroppedSurvivesToDisk:
    """Bug #13's record is only useful if it leaves memory."""

    DROP = {"frame": 8, "frames_since_kept": 3, "covered_by_frame": 5}

    def test_it_is_serialised(self):
        payload = AuditLogger._audit_to_dict(
            audit_with(transitions_dropped=[self.DROP])
        )

        assert payload["transitions_dropped"] == [self.DROP]

    def test_it_round_trips_through_the_jsonl(self, tmp_path):
        AuditLogger(str(tmp_path)).log_file(
            audit_with(transitions_dropped=[self.DROP])
        )

        lines = (tmp_path / "audit.jsonl").read_text(encoding="utf-8").splitlines()
        assert json.loads(lines[0])["transitions_dropped"] == [self.DROP]

    def test_the_report_carries_a_count_column(self, tmp_path):
        logger = AuditLogger(str(tmp_path))
        logger.log_file(audit_with(file_path="dropped.dcm",
                                   transitions_dropped=[self.DROP]))
        logger.log_file(audit_with(file_path="clean.dcm"))
        report = tmp_path / "report.csv"

        ReportGenerator(str(tmp_path)).generate_csv_report(str(report))

        with report.open(newline="", encoding="utf-8") as handle:
            rows = {r["file_path"]: r for r in csv.DictReader(handle)}
        assert rows["dropped.dcm"]["transitions_dropped_count"] == "1"
        assert rows["clean.dcm"]["transitions_dropped_count"] == "0"

    def test_the_summary_totals_it(self, tmp_path):
        logger = AuditLogger(str(tmp_path))
        logger.log_file(audit_with(file_path="a.dcm",
                                   transitions_dropped=[self.DROP, self.DROP]))
        logger.log_file(audit_with(file_path="b.dcm",
                                   transitions_dropped=[self.DROP]))
        logger.log_file(audit_with(file_path="c.dcm"))

        summary = ReportGenerator(str(tmp_path)).generate_summary()

        assert summary["total_transitions_dropped"] == 3
        assert summary["files_with_transitions_dropped"] == 2, "files, not drops"

    def test_absent_field_in_an_older_audit_line_does_not_break_the_report(
        self, tmp_path
    ):
        """Audit lines written before the field existed must still report."""
        (tmp_path / "audit.jsonl").write_text(
            json.dumps({"file_path": "legacy.dcm", "file_type": "dicom",
                        "success": True}) + "\n",
            encoding="utf-8",
        )
        report = tmp_path / "report.csv"

        ReportGenerator(str(tmp_path)).generate_csv_report(str(report))

        with report.open(newline="", encoding="utf-8") as handle:
            row = next(csv.DictReader(handle))
        assert row["transitions_dropped_count"] == "0"


class TestAuditDictCoversEveryField:
    """A field added to FileAuditLog but not to _audit_to_dict is lost silently.

    transitions_dropped was exactly that for one commit. This asserts the two
    stay in step rather than relying on whoever adds the next field noticing.
    """

    def test_no_field_is_left_out_of_the_serialiser(self):
        import dataclasses

        fields = {f.name for f in dataclasses.fields(FileAuditLog)}
        serialised = set(AuditLogger._audit_to_dict(audit_with()))

        assert fields - serialised == set(), (
            "FileAuditLog fields missing from AuditLogger._audit_to_dict -- "
            "they will not reach the audit file"
        )
