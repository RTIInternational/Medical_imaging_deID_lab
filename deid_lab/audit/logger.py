"""Audit logging and reporting.

⚠️ **One run, one pair of files, named after the run.** Until the run stamp,
``AuditLogger`` wrote ``audit.jsonl`` and ``job.json`` by those exact names:
the first appended, so several runs into one directory interleaved into one
file, and the second opened with mode ``w``, so **a second run silently
overwrote the first's job record** while its per-file records piled up
underneath. A directory holding two runs described one of them.

Files are now ``<run_id>_audit.jsonl`` and ``<run_id>_job.json``, and
:class:`ReportGenerator` merges every one it finds -- including the unstamped
names written before this, which exist on the secure machine and must stay
readable.
"""
from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Iterator, List, Tuple
import csv

from deid_lab.code_version import code_version
from deid_lab.types import FileAuditLog, JobMetadata
from deid_lab.utils.run_stamp import new_run_id, run_id_of, stamped

logger = logging.getLogger(__name__)

#: What an audit file is called, before the run id is put on the front. The
#: reader globs ``*`` + this, which is what also finds the unstamped legacy
#: name -- so the two halves cannot disagree about the suffix.
AUDIT_NAME = "audit.jsonl"
JOB_NAME = "job.json"

#: Columns of the CSV :meth:`ReportGenerator.generate_report` writes, in order.
#:
#: Hoisted out of the method in 9d so the contract has an address. ``README.md``
#: documents these and ``tests/test_docs_match_the_code.py`` compares the two,
#: which is the check that would have caught ``run_id`` being added without the
#: documentation following it.
REPORT_COLUMNS = (
    # Which run produced this row. Empty for a record from an unstamped file
    # written before runs were named.
    "run_id",
    "file_path",
    "file_type",
    "success",
    "processing_time_sec",
    "tags_blanked_count",
    "tags_replaced_count",
    "tags_removed_count",
    "pixel_regions_redacted_count",
    # Non-zero means smart sampling discarded a layout transition, so some
    # frames were never OCR'd and carry an earlier layout's boxes. A coverage
    # gap, not a statistic.
    "transitions_dropped_count",
    # Which ids.Rule decided this file, and whether its header and folder named
    # different patients. Counting the three skip reasons from the errors
    # column would otherwise mean matching on message text.
    "id_rule",
    "id_conflict",
    "errors",
)


class AuditLogger:
    """Log file de-identification events in JSONL format.

    One instance is **one run**: the run id is settled at construction and
    every file this writes carries it. ⚠️ Do not mint a stamp per write --
    ``log_file`` is called once per DICOM, and a stamp computed there would
    put every record in its own file.
    """

    def __init__(self, audit_dir: str, *, run_id: str = None):
        """
        Initialize audit logger.

        Args:
            audit_dir: Directory to store audit logs
            run_id: Identifier for this run, from
                :func:`deid_lab.utils.run_stamp.new_run_id`. Generated if not
                given. Passed in by callers that already have one -- the
                runner puts the same value in ``JobMetadata.job_id``, so the
                name of the file and the record inside it cannot disagree.
        """
        self.audit_dir = Path(audit_dir)
        self.run_id = run_id or new_run_id()
        self.audit_dir.mkdir(parents=True, exist_ok=True)

    @property
    def audit_path(self) -> Path:
        """Where per-file records go. Appended to, once per file."""
        return self.audit_dir / stamped(self.run_id, AUDIT_NAME)

    @property
    def job_path(self) -> Path:
        """Where the job record goes. Rewritten, once per run."""
        return self.audit_dir / stamped(self.run_id, JOB_NAME)

    def log_file(self, audit: FileAuditLog):
        """
        Log a file de-identification event.

        Args:
            audit: FileAuditLog object
        """
        try:
            with open(self.audit_path, "a", encoding="utf-8") as f:
                line = json.dumps(self._audit_to_dict(audit))
                f.write(line + "\n")
        except Exception as e:
            logger.error(f"Error writing audit log: {e}")

    def log_job(self, job: JobMetadata):
        """
        Log job metadata.

        Args:
            job: JobMetadata object
        """
        try:
            with open(self.job_path, "w", encoding="utf-8") as f:
                json.dump(self._job_to_dict(job), f, indent=2)
        except Exception as e:
            logger.error(f"Error writing job log: {e}")

    @staticmethod
    def _audit_to_dict(audit: FileAuditLog) -> dict:
        """Convert FileAuditLog to dictionary."""
        return {
            "file_path": audit.file_path,
            "file_type": audit.file_type,
            "input_hash": audit.input_hash,
            "output_hash": audit.output_hash,
            "applied_rules": audit.applied_rules,
            "tags_blanked": audit.tags_blanked,
            "tags_replaced": audit.tags_replaced,
            "tags_removed": audit.tags_removed,
            "pixel_regions_redacted": audit.pixel_regions_redacted,
            "tag_based_boxes_drawn": audit.tag_based_boxes_drawn,
            "detected_pii": audit.detected_pii,
            "detected_text": audit.detected_text,
            "transitions_dropped": audit.transitions_dropped,
            # Counts per tag keyword; never a UID.
            "uids_masked": audit.uids_masked,
            "uids_blanked": audit.uids_blanked,
            # Not in the table, so a new UID was generated (SOPInstanceUID).
            "uids_generated": audit.uids_generated,
            # True: derived from DEID_UID_SECRET, repeatable; never the key.
            "uids_generated_from_secret": audit.uids_generated_from_secret,
            "uid_lookup_review": audit.uid_lookup_review,
            # ⚠️ PHI when non-empty: original header values, recorded only
            # under header_mode=review. Empty on every ordinary run.
            "header_values": audit.header_values,
            # Tags, labels and counts of the GLiNER header scan; never text.
            "header_gliner": audit.header_gliner,
            "tag_based_boxes_skipped": audit.tag_based_boxes_skipped,
            "id_resolution": audit.id_resolution,
            "processing_time_sec": audit.processing_time_sec,
            "errors": audit.errors,
            "success": audit.success,
            # The commit of deid_lab that wrote this record (None when it
            # could not be found). On every line, not only in the job record:
            # the job record is written when a run ends, so a run killed
            # mid-batch leaves none.
            "deid_lab_commit": code_version()["commit"],
        }

    @staticmethod
    def _job_to_dict(job: JobMetadata) -> dict:
        """Convert JobMetadata to dictionary."""
        return {
            "job_id": job.job_id,
            "created_at": job.created_at.isoformat(),
            "recipe_path": job.recipe_path,
            "input_dir": job.input_dir,
            "output_dir": job.output_dir,
            "status": job.status,
            "total_files": job.total_files,
            "processed_files": job.processed_files,
            "failed_files": job.failed_files,
            "errors": job.errors,
            # {"commit", "source", "modified"}; never the repository URL.
            "code_version": code_version(),
        }


def audit_files(audit_dir) -> List[Path]:
    """Every audit file in *audit_dir*, oldest run first.

    Finds both ``<run_id>_audit.jsonl`` and the unstamped ``audit.jsonl`` that
    predates the run stamp, because audit directories written by earlier
    versions exist and ``deid-lab report`` must still read them. That
    compatibility is the reason this globs a suffix rather than matching the
    stamp pattern.

    ⚠️ **Unstamped files sort first, not last.** A plain name sorts after a
    digit in ASCII, so a naive ``sorted()`` would put the *oldest* file at the
    end. They carry no time, so they cannot be ordered against the others --
    placing them before everything stamped is the one ordering that is not
    actively misleading.
    """
    directory = Path(audit_dir)
    # ⚠️ Redundant today and kept on purpose: measured, ``Path.glob`` returns
    # an empty list for a missing directory *and* for a path that is a plain
    # file, so a mutation removing this survives the whole suite. It stays
    # because that tolerance is a CPython implementation detail -- the glob
    # internals were rewritten in 3.13 -- and "no audit directory" is a state
    # worth answering deliberately rather than by accident.
    if not directory.is_dir():
        return []
    found = list(directory.glob(f"*{AUDIT_NAME}"))
    return sorted(found, key=lambda p: (run_id_of(p) is not None, p.name))


def empty_header_gliner_totals() -> dict:
    """The ``header_gliner`` entry of a summary with no file scanned."""
    return {
        "files_scanned": 0,
        # By the scan's mode: "redact" rewrites, "review" only records.
        "files_by_mode": {},
        "files_with_findings": 0,
        "values_scanned": 0,
        "values_with_findings": 0,
        "values_rewritten": 0,
        "findings_by_label": {},
        # By tag keyword, or "(gggg,eeee)" for a tag with none.
        "findings_by_tag": {},
        "values_truncated": 0,
        "values_skipped": {},
    }


def _count(counts: dict, key, n) -> None:
    counts[key] = counts.get(key, 0) + n


def add_header_gliner(totals: dict, record) -> None:
    """Add one file's ``header_gliner`` audit record to *totals*.

    An empty or missing record -- the scan off, or an audit written before it
    existed -- counts as not scanned. Tags, labels and counts only: the
    record holds no header text, and nothing here reads any.
    """
    if not isinstance(record, dict) or not record:
        return
    totals["files_scanned"] += 1
    _count(totals["files_by_mode"], record.get("mode") or "unknown", 1)
    if record.get("values_with_findings"):
        totals["files_with_findings"] += 1
    for key in ("values_scanned", "values_with_findings", "values_rewritten"):
        totals[key] += int(record.get(key) or 0)
    for finding in record.get("findings") or ():
        n = int(finding.get("count") or 0)
        _count(totals["findings_by_label"], finding.get("label") or "?", n)
        _count(totals["findings_by_tag"],
               finding.get("keyword") or finding.get("tag") or "?", n)
    for cut in record.get("truncated") or ():
        totals["values_truncated"] += int(cut.get("count") or 0)
    for reason, n in (record.get("skipped") or {}).items():
        _count(totals["values_skipped"], reason, int(n or 0))


def _by_count(counts: dict) -> str:
    """``"name 2, date 1"``: largest first, then by name."""
    return ", ".join(f"{key} {n:,}" for key, n in
                     sorted(counts.items(), key=lambda kv: (-kv[1], kv[0])))


#: The ``commits`` key for records written before the commit was recorded.
UNRECORDED = "unrecorded"


def code_lines(summary: dict) -> List[str]:
    """Which commit of deid_lab wrote the records *summary* covers.

    One line when it was one commit; one line per commit, and a warning, when
    the directory mixes runs of different code -- their totals are not one
    result. Records written before the commit was recorded count as
    ``unrecorded``. Nothing when there are no records.
    """
    commits = summary.get("commits") or {}
    if not commits:
        return []

    def label(commit: str) -> str:
        return commit if commit == UNRECORDED else commit[:7]

    if len(commits) == 1:
        (commit, n), = commits.items()
        return [f"Code: commit {label(commit)} ({n:,} files)"]
    ordered = sorted(commits.items(), key=lambda kv: (kv[0] == UNRECORDED, -kv[1], kv[0]))
    width = max(len(label(commit)) for commit in commits)
    lines = [f"Code: {len(commits)} commits -- these results come from different code"]
    lines += [f"  {label(commit):<{width}}  {n:,} files" for commit, n in ordered]
    return lines


def summary_detail_lines(summary: dict) -> List[str]:
    """The code, UID-lookup and header-scan lines of *summary*, printable.

    What ``deid-lab report`` and the notebook's report cell print below the
    file counts: first which commit wrote the records (:func:`code_lines`),
    then each block only when its feature did something: UID
    totals when any UID was masked, blanked or generated; the header scan
    when any file was scanned. Tag keywords, labels and counts -- never a UID
    or a header value.
    """
    lines: List[str] = code_lines(summary)
    uid_tags = sorted(set(summary.get("uids_masked") or {})
                      | set(summary.get("uids_blanked") or {})
                      | set(summary.get("uids_generated") or {}))
    if uid_tags:
        lines.append("UID lookup (values per tag)")
        width = max(len(tag) for tag in uid_tags)
        for tag in uid_tags:
            lines.append(
                f"  {tag:<{width}}  "
                f"masked {(summary.get('uids_masked') or {}).get(tag, 0):,}  "
                f"blanked {(summary.get('uids_blanked') or {}).get(tag, 0):,}  "
                f"generated {(summary.get('uids_generated') or {}).get(tag, 0):,}")

    scan = summary.get("header_gliner") or {}
    if scan.get("files_scanned"):
        modes = ", ".join(f"{mode} {n:,}" for mode, n in
                          sorted(scan.get("files_by_mode", {}).items()))
        lines.append("Header scan (GLiNER)")
        lines.append(f"  files scanned        {scan['files_scanned']:,} ({modes})")
        lines.append(f"  files with findings  {scan.get('files_with_findings', 0):,}")
        lines.append(f"  values               {scan.get('values_scanned', 0):,} scanned, "
                     f"{scan.get('values_with_findings', 0):,} with findings, "
                     f"{scan.get('values_rewritten', 0):,} rewritten")
        if scan.get("findings_by_label"):
            lines.append(f"  findings by label    {_by_count(scan['findings_by_label'])}")
            lines.append(f"  findings by tag      {_by_count(scan['findings_by_tag'])}")
        lines.append(f"  values truncated     {scan.get('values_truncated', 0):,}")
        if scan.get("values_skipped"):
            lines.append(f"  values skipped       {_by_count(scan['values_skipped'])}")
    return lines


class ReportGenerator:
    """Generate audit reports from logs.

    Reads **every** run in the directory and merges them. Each row and each
    count therefore covers all of them, which is why the CSV carries a
    ``run_id`` column and the summary carries ``runs``: without those, two
    runs of four thousand files read as one run of eight thousand.
    """

    def __init__(self, audit_dir: str):
        """
        Initialize report generator.

        Args:
            audit_dir: Directory containing audit logs
        """
        self.audit_dir = Path(audit_dir)

    def audit_files(self) -> List[Path]:
        """The audit files this will read, oldest run first."""
        return audit_files(self.audit_dir)

    def entries(self) -> Iterator[Tuple[str, dict]]:
        """``(run_id, record)`` for every audit line in the directory.

        ``run_id`` is ``""`` for a record from an unstamped legacy file --
        empty rather than absent, so a caller writing a CSV column does not
        have to special-case it, and so "written before runs were named" is
        visibly different from any real run id.

        ⚠️ Each file is read inside its own ``try``. One truncated file in a
        directory of forty must cost its own records and no others; wrapping
        the whole walk would throw away thirty-nine good runs because of one
        bad line.
        """
        for path in self.audit_files():
            run_id = run_id_of(path) or ""
            try:
                with open(path, "r", encoding="utf-8") as handle:
                    for line in handle:
                        if line.strip():
                            yield run_id, json.loads(line)
            except Exception as exc:                        # noqa: BLE001
                logger.error("Error reading %s: %s", path, exc)

    def generate_csv_report(self, output_path: str):
        """
        Generate CSV report from audit logs.

        Args:
            output_path: Path to write CSV report
        """
        found = self.audit_files()
        if not found:
            logger.warning("No audit log found in %s", self.audit_dir)
            return

        try:
            rows = list(self.entries())

            if not rows:
                logger.warning("No audit entries to report")
                return

            # Write CSV
            with open(output_path, "w", newline="", encoding="utf-8") as f:
                writer = csv.DictWriter(f, fieldnames=list(REPORT_COLUMNS))
                writer.writeheader()

                for run_id, row in rows:
                    writer.writerow({
                        "run_id": run_id,
                        "file_path": row.get("file_path", ""),
                        "file_type": row.get("file_type", ""),
                        "success": row.get("success", False),
                        "processing_time_sec": row.get("processing_time_sec", 0),
                        "tags_blanked_count": len(row.get("tags_blanked", [])),
                        "tags_replaced_count": len(row.get("tags_replaced", {})),
                        "tags_removed_count": len(row.get("tags_removed", [])),
                        "pixel_regions_redacted_count": len(row.get("pixel_regions_redacted", [])),
                        "transitions_dropped_count": len(row.get("transitions_dropped", [])),
                        "id_rule": row.get("id_resolution", {}).get("rule", ""),
                        "id_conflict": row.get("id_resolution", {}).get(
                            "conflict", ""),
                        "errors": "; ".join(row.get("errors", [])),
                    })

            logger.info(f"Report written to {output_path}")

        except Exception as e:
            logger.error(f"Error generating report: {e}")

    def generate_summary(self) -> dict:
        """Generate summary statistics from audit logs.

        Totals cover **every run** in the directory. ``runs`` says how many
        contributed, so "8000 files" and "two runs of 4000" stay
        distinguishable -- a merged total with no run count is a number that
        looks like one job and is not.
        """
        summary = {
            "runs": 0,
            "total_files": 0,
            "successful_files": 0,
            "failed_files": 0,
            "total_processing_time_sec": 0.0,
            "avg_processing_time_sec": 0.0,
            "total_tags_blanked": 0,
            "total_tags_replaced": 0,
            "total_tags_removed": 0,
            "total_pixel_regions_redacted": 0,
            "total_transitions_dropped": 0,
            "files_with_transitions_dropped": 0,
            # How the run's patient IDs resolved, by ids.Rule name. This is
            # what turns "12 files failed" into "12 skipped as unidentifiable",
            # without a report having to parse error strings.
            "id_rules": {},
            "files_with_id_conflict": 0,
            # UID masking totals by tag keyword. A non-zero uids_blanked or
            # uids_generated means some file carried a UID its tag's table had
            # no row for: blanked, or -- SOPInstanceUID -- replaced by a newly
            # generated UID.
            "uids_masked": {},
            "uids_blanked": {},
            "uids_generated": {},
            # What the GLiNER header scan did, over every file it ran on:
            # tags, labels and counts. See empty_header_gliner_totals.
            "header_gliner": empty_header_gliner_totals(),
            "file_types": {},
            # Files per deid_lab commit; UNRECORDED for records written
            # before the commit was recorded, or when it could not be found.
            "commits": {},
        }

        summary["runs"] = len(self.audit_files())
        if not summary["runs"]:
            return summary

        try:
            for _run_id, data in self.entries():
                summary["total_files"] += 1

                if data.get("success", False):
                    summary["successful_files"] += 1
                else:
                    summary["failed_files"] += 1

                summary["total_processing_time_sec"] += data.get(
                    "processing_time_sec", 0
                )
                summary["total_tags_blanked"] += len(data.get("tags_blanked", []))
                summary["total_tags_replaced"] += len(
                    data.get("tags_replaced", {})
                )
                summary["total_tags_removed"] += len(data.get("tags_removed", []))
                summary["total_pixel_regions_redacted"] += len(
                    data.get("pixel_regions_redacted", [])
                )

                dropped = data.get("transitions_dropped", [])
                if dropped:
                    summary["total_transitions_dropped"] += len(dropped)
                    summary["files_with_transitions_dropped"] += 1

                resolution = data.get("id_resolution") or {}
                rule = resolution.get("rule")
                if rule:
                    summary["id_rules"][rule] = (
                        summary["id_rules"].get(rule, 0) + 1
                    )
                if resolution.get("conflict"):
                    summary["files_with_id_conflict"] += 1

                for key in ("uids_masked", "uids_blanked", "uids_generated"):
                    for tag, count in (data.get(key) or {}).items():
                        summary[key][tag] = summary[key].get(tag, 0) + count

                add_header_gliner(summary["header_gliner"],
                                  data.get("header_gliner"))

                file_type = data.get("file_type", "unknown")
                summary["file_types"][file_type] = (
                    summary["file_types"].get(file_type, 0) + 1
                )
                _count(summary["commits"],
                       data.get("deid_lab_commit") or UNRECORDED, 1)

            if summary["total_files"] > 0:
                summary["avg_processing_time_sec"] = (
                    summary["total_processing_time_sec"] / summary["total_files"]
                )

        except Exception as e:
            logger.error(f"Error generating summary: {e}")

        return summary
