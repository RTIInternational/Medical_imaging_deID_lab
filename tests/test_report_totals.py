"""``deid-lab report`` totals the header scan and prints the UID totals.

Each file's audit has recorded what the GLiNER header scan found
(``header_gliner``) since 2026-12-02, but ``generate_summary`` ignored it and
the command printed three lines, so seeing what the scan did meant opening
the JSONL. The UID totals were in the summary and printed nowhere
(operator, 2026-12-08). Tags, labels and counts only -- the audit holds no
header text and no UID, and neither does anything printed here.
"""
from __future__ import annotations

from click.testing import CliRunner

from deid_lab import cli
from deid_lab.audit.logger import (AuditLogger, ReportGenerator, code_lines,
                                   empty_header_gliner_totals,
                                   summary_detail_lines)
from deid_lab.types import FileAuditLog


def scan(mode="redact", scanned=4, findings=(), truncated=(), skipped=None):
    """A ``header_gliner`` audit record, shaped as ``scan_dataset`` writes it."""
    findings = [{"tag": tag, "keyword": keyword, "label": label, "count": n}
                for tag, keyword, label, n in findings]
    with_findings = sum(f["count"] for f in findings)
    return {
        "mode": mode,
        "values_scanned": scanned,
        "values_with_findings": with_findings,
        "values_rewritten": with_findings if mode == "redact" else 0,
        "findings": findings,
        "truncated": [{"tag": tag, "keyword": keyword, "vr": vr,
                       "max_length": limit, "count": n}
                      for tag, keyword, vr, limit, n in truncated],
        "skipped": dict(skipped or {}),
    }


DESC = ("(0008,1030)", "StudyDescription")
COMMENTS = ("(0020,4000)", "ImageComments")


def write_run(audit_dir, *records, **audit_fields):
    """One run: one AuditLogger, one file record per header_gliner record."""
    logger = AuditLogger(str(audit_dir))
    for i, record in enumerate(records):
        logger.log_file(FileAuditLog(file_path=f"f{i}.dcm", file_type="dicom",
                                     input_hash="h", success=True,
                                     header_gliner=record, **audit_fields))


def summary_of(audit_dir):
    return ReportGenerator(str(audit_dir)).generate_summary()


class TestTheSummaryTotalsTheHeaderScan:
    def test_totals_over_files_and_runs(self, tmp_path):
        write_run(tmp_path,
                  scan(findings=[(*DESC, "name", 2), (*COMMENTS, "date", 1)]),
                  scan(scanned=3),
                  {})                                       # scan off
        write_run(tmp_path,
                  scan(findings=[(*DESC, "name", 1)],
                       truncated=[(*DESC, "LO", 64, 1)],
                       skipped={"un_not_text": 2}))
        totals = summary_of(tmp_path)["header_gliner"]
        assert totals == {
            "files_scanned": 3,
            "files_by_mode": {"redact": 3},
            "files_with_findings": 2,
            "values_scanned": 11,
            "values_with_findings": 4,
            "values_rewritten": 4,
            "findings_by_label": {"name": 3, "date": 1},
            "findings_by_tag": {"StudyDescription": 3, "ImageComments": 1},
            "values_truncated": 1,
            "values_skipped": {"un_not_text": 2},
        }

    def test_a_finding_with_no_keyword_is_counted_by_its_tag(self, tmp_path):
        write_run(tmp_path, scan(findings=[("(60XX,0022)", "", "name", 1)]))
        assert summary_of(tmp_path)["header_gliner"]["findings_by_tag"] == \
            {"(60XX,0022)": 1}

    def test_review_and_redact_are_counted_apart(self, tmp_path):
        write_run(tmp_path, scan(mode="review", findings=[(*DESC, "name", 1)]),
                  scan(mode="redact", findings=[(*DESC, "name", 1)]))
        totals = summary_of(tmp_path)["header_gliner"]
        assert totals["files_by_mode"] == {"review": 1, "redact": 1}
        assert totals["values_with_findings"] == 2
        assert totals["values_rewritten"] == 1

    def test_records_without_the_scan_count_as_not_scanned(self, tmp_path):
        """An empty record is the scan off; a record with no key at all is an
        audit written before the scan existed."""
        write_run(tmp_path, {}, {})
        (tmp_path / "audit.jsonl").write_text(
            '{"file_path": "old.dcm", "file_type": "dicom", "success": true}\n',
            encoding="utf-8")
        summary = summary_of(tmp_path)
        assert summary["total_files"] == 3
        assert summary["header_gliner"] == empty_header_gliner_totals()

    def test_an_empty_directory_gives_zeros(self, tmp_path):
        assert summary_of(tmp_path)["header_gliner"] == \
            empty_header_gliner_totals()

    def test_the_other_totals_are_unchanged(self, tmp_path):
        write_run(tmp_path, scan(findings=[(*DESC, "name", 1)]),
                  uids_masked={"StudyInstanceUID": 1})
        summary = summary_of(tmp_path)
        assert summary["total_files"] == summary["successful_files"] == 1
        assert summary["uids_masked"] == {"StudyInstanceUID": 1}
        # header_gliner is this file's; commits is test_code_version's.
        assert set(summary) - {"header_gliner", "commits"} == {
            "runs", "total_files", "successful_files", "failed_files",
            "total_processing_time_sec", "avg_processing_time_sec",
            "total_tags_blanked", "total_tags_replaced", "total_tags_removed",
            "total_pixel_regions_redacted", "total_transitions_dropped",
            "files_with_transitions_dropped", "id_rules",
            "files_with_id_conflict", "uids_masked", "uids_blanked",
            "uids_generated", "file_types"}


class TestThePrintedLines:
    def test_nothing_when_neither_feature_ran(self, tmp_path):
        write_run(tmp_path, {})
        summary = summary_of(tmp_path)
        # Only the Code line, which every report with records has.
        assert summary_detail_lines(summary) == code_lines(summary)
        assert len(code_lines(summary)) == 1

    def test_the_uid_totals_per_tag(self, tmp_path):
        write_run(tmp_path, {}, uids_masked={"StudyInstanceUID": 1},
                  uids_blanked={"SeriesInstanceUID": 1},
                  uids_generated={"SOPInstanceUID": 1})
        summary = summary_of(tmp_path)
        lines = summary_detail_lines(summary)[len(code_lines(summary)):]
        assert lines[0] == "UID lookup (values per tag)"
        assert [line.split() for line in lines[1:]] == [
            ["SOPInstanceUID", "masked", "0", "blanked", "0", "generated", "1"],
            ["SeriesInstanceUID", "masked", "0", "blanked", "1", "generated", "0"],
            ["StudyInstanceUID", "masked", "1", "blanked", "0", "generated", "0"],
        ]

    def test_the_header_scan_block(self, tmp_path):
        write_run(tmp_path,
                  scan(findings=[(*DESC, "name", 2), (*COMMENTS, "date", 1)],
                       skipped={"un_too_large": 1}),
                  scan(mode="review", scanned=2))
        text = "\n".join(summary_detail_lines(summary_of(tmp_path)))
        assert "Header scan (GLiNER)" in text
        assert "files scanned        2 (redact 1, review 1)" in text
        assert "files with findings  1" in text
        assert "6 scanned, 3 with findings, 3 rewritten" in text
        assert "findings by label    name 2, date 1" in text
        assert "findings by tag      StudyDescription 2, ImageComments 1" in text
        assert "values truncated     0" in text
        assert "values skipped       un_too_large 1" in text
        assert "UID lookup" not in text

    def test_no_label_lines_when_nothing_was_found(self, tmp_path):
        write_run(tmp_path, scan())
        text = "\n".join(summary_detail_lines(summary_of(tmp_path)))
        assert "files with findings  0" in text
        assert "findings by" not in text and "values skipped" not in text


class TestTheReportCommand:
    def run_report(self, tmp_path):
        result = CliRunner().invoke(cli.cli, [
            "report", "--audit-dir", str(tmp_path / "audit"),
            "--output", str(tmp_path / "report.csv")])
        assert result.exit_code == 0, result.output
        return result.output

    def test_it_prints_both_blocks(self, tmp_path):
        (tmp_path / "audit").mkdir()
        write_run(tmp_path / "audit", scan(findings=[(*DESC, "name", 1)]),
                  uids_generated={"SOPInstanceUID": 1})
        out = self.run_report(tmp_path)
        assert "Failed: 0" in out
        assert "UID lookup (values per tag)" in out
        assert "Header scan (GLiNER)" in out
        assert "findings by tag      StudyDescription 1" in out
        assert out.index("Failed: 0") < out.index("UID lookup") \
            < out.index("Header scan") < out.index("Report saved to")

    def test_it_prints_neither_when_neither_ran(self, tmp_path):
        (tmp_path / "audit").mkdir()
        write_run(tmp_path / "audit", {})
        out = self.run_report(tmp_path)
        assert "Header scan" not in out and "UID lookup" not in out
        assert "Report saved to" in out
