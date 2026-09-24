"""Audit logging and reporting."""
from __future__ import annotations

import json
import logging
from pathlib import Path
import csv

from deid_lab.types import FileAuditLog, JobMetadata

logger = logging.getLogger(__name__)


class AuditLogger:
    """Log file de-identification events in JSONL format."""

    def __init__(self, audit_dir: str):
        """
        Initialize audit logger.

        Args:
            audit_dir: Directory to store audit logs
        """
        self.audit_dir = Path(audit_dir)
        self.audit_dir.mkdir(parents=True, exist_ok=True)

    def log_file(self, audit: FileAuditLog):
        """
        Log a file de-identification event.

        Args:
            audit: FileAuditLog object
        """
        audit_file = self.audit_dir / "audit.jsonl"

        try:
            with open(audit_file, "a", encoding="utf-8") as f:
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
        job_file = self.audit_dir / "job.json"

        try:
            with open(job_file, "w", encoding="utf-8") as f:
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
            # ⚠️ PHI when non-empty: original header values, recorded only
            # under header_mode=review. Empty on every ordinary run.
            "header_values": audit.header_values,
            "tag_based_boxes_skipped": audit.tag_based_boxes_skipped,
            "id_resolution": audit.id_resolution,
            "processing_time_sec": audit.processing_time_sec,
            "errors": audit.errors,
            "success": audit.success,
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
        }


class ReportGenerator:
    """Generate audit reports from logs."""

    def __init__(self, audit_dir: str):
        """
        Initialize report generator.

        Args:
            audit_dir: Directory containing audit logs
        """
        self.audit_dir = Path(audit_dir)

    def generate_csv_report(self, output_path: str):
        """
        Generate CSV report from audit logs.

        Args:
            output_path: Path to write CSV report
        """
        audit_file = self.audit_dir / "audit.jsonl"

        if not audit_file.exists():
            logger.warning(f"No audit log found at {audit_file}")
            return

        try:
            rows = []
            with open(audit_file, "r", encoding="utf-8") as f:
                for line in f:
                    if line.strip():
                        data = json.loads(line)
                        rows.append(data)

            if not rows:
                logger.warning("No audit entries to report")
                return

            # Write CSV
            with open(output_path, "w", newline="", encoding="utf-8") as f:
                fieldnames = [
                    "file_path",
                    "file_type",
                    "success",
                    "processing_time_sec",
                    "tags_blanked_count",
                    "tags_replaced_count",
                    "tags_removed_count",
                    "pixel_regions_redacted_count",
                    # Non-zero means smart sampling discarded a layout
                    # transition, so some frames were never OCR'd and carry an
                    # earlier layout's boxes.  A coverage gap, not a statistic.
                    "transitions_dropped_count",
                    # Which ids.Rule decided this file, and whether its header
                    # and folder named different patients. Counting the three
                    # skip reasons from the errors column would otherwise mean
                    # matching on message text.
                    "id_rule",
                    "id_conflict",
                    "errors",
                ]
                writer = csv.DictWriter(f, fieldnames=fieldnames)
                writer.writeheader()

                for row in rows:
                    writer.writerow({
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
        """Generate summary statistics from audit logs."""
        audit_file = self.audit_dir / "audit.jsonl"

        summary = {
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
            "file_types": {},
        }

        if not audit_file.exists():
            return summary

        try:
            with open(audit_file, "r", encoding="utf-8") as f:
                for line in f:
                    if line.strip():
                        data = json.loads(line)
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

                        file_type = data.get("file_type", "unknown")
                        summary["file_types"][file_type] = (
                            summary["file_types"].get(file_type, 0) + 1
                        )

            if summary["total_files"] > 0:
                summary["avg_processing_time_sec"] = (
                    summary["total_processing_time_sec"] / summary["total_files"]
                )

        except Exception as e:
            logger.error(f"Error generating summary: {e}")

        return summary
