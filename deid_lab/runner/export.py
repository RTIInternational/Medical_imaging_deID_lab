"""Writing detected text and PII out as CSV.

Lifted out of ``cli.py`` in Phase 4f unchanged. Phase 5f replaced its copies
of the ten-column schema and the row builder with the shared ones in
``processors/detections.py`` -- the third of three writers to hold byte-
identical copies of both.

The three writers themselves stay separate, deliberately: they differ in where
the records come from (one audit, a JSONL file, a list of audits) and in
whether they append or truncate. Measured pairwise they are 10%, 5% and 41%
alike as functions. Merging them would mean a mode flag, and the one that
appends writes its header conditionally -- collapse that and a run either
interleaves headers into its data or truncates every earlier file.
"""
from __future__ import annotations

import csv
import logging
import os

from deid_lab.processors.detections import DETECTION_FIELDNAMES, detection_rows

logger = logging.getLogger(__name__)


def export_csv(audits, output_file: str, detect_all_text: bool):
    """Write detected text / PII from audit objects to CSV."""
    rows: list[dict] = []
    for audit in audits:
        filepath = getattr(audit, "file_path", "")
        rows.extend(detection_rows(
            filename=os.path.basename(filepath),
            filepath=filepath,
            detected_text=getattr(audit, "detected_text", None),
            detected_pii=getattr(audit, "detected_pii", None),
            include_all_text=detect_all_text,
        ))

    os.makedirs(os.path.dirname(output_file) or ".", exist_ok=True)
    with open(output_file, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=DETECTION_FIELDNAMES)
        writer.writeheader()
        writer.writerows(rows)
    return len(rows)
