"""Writing detected text and PII out as CSV.

Lifted out of ``cli.py`` in Phase 4f, unchanged. Phase 5 merges this with the
two other detection-CSV writers in ``batch.py`` -- all three share one
identical 10-column schema -- so it is moved here rather than improved.
"""
from __future__ import annotations

import csv
import logging
import os

logger = logging.getLogger(__name__)


def export_csv(audits, output_file: str, detect_all_text: bool):
    """Write detected text / PII from audit objects to CSV."""
    fieldnames = [
        "filename", "filepath", "frame", "is_pii",
        "pii_type", "detected_text", "x", "y", "width", "height",
    ]
    rows: list[dict] = []
    for a in audits:
        fp = getattr(a, "file_path", "")
        fn = os.path.basename(fp)
        # detected_text contains all OCR text when detect_all_text=True
        dt = getattr(a, "detected_text", None)
        dp = getattr(a, "detected_pii", None)
        if detect_all_text and dt:
            for entry in dt:
                rows.append({
                    "filename": fn, "filepath": fp,
                    "frame": entry.get("frame", 0),
                    "is_pii": entry.get("is_pii", False),
                    "pii_type": entry.get("pii_type", ""),
                    "detected_text": entry.get("text", ""),
                    "x": entry.get("x", ""), "y": entry.get("y", ""),
                    "width": entry.get("width", ""), "height": entry.get("height", ""),
                })
        elif dp:
            for pii in dp:
                rows.append({
                    "filename": fn, "filepath": fp,
                    "frame": pii.get("frame", 0),
                    "is_pii": True,
                    "pii_type": pii.get("pii_type", "unknown"),
                    "detected_text": pii.get("text", ""),
                    "x": pii.get("x", ""), "y": pii.get("y", ""),
                    "width": pii.get("width", ""), "height": pii.get("height", ""),
                })

    os.makedirs(os.path.dirname(output_file) or ".", exist_ok=True)
    with open(output_file, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    return len(rows)
