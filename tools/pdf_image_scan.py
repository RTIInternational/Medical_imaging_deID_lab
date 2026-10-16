"""The PDF review's image scan over a folder of PDFs, in counts only.

    python tools/pdf_image_scan.py <folder> [--documents 1,3] [--pages 1,2] [--dpi 200]

Renders the pages of every ``*.pdf`` directly inside ``<folder>`` (not its
subfolders), decides each page's orientation
(:func:`deid_lab.pdf.orient.orient_page`) and reads it
(:func:`deid_lab.pdf.image_scan.read_page`) under the memory policy
(:class:`deid_lab.pdf.memory.MemoryPolicy`), with one OCR engine for
everything. ``--documents`` picks documents by their position in name order
(1 first) -- for running a long folder in parts -- and ``--pages`` the same
pages of each.

Prints **counts only**: documents opened and failed (by kind); pages by
state (``text``, ``ink_no_text``, ``no_text``, ``error``) and page errors by
kind (``ocr_failed`` when OCR raised; the run goes on); detection whole or
tiled; rotations read; readings, boxes, merges, boxes merged from more than
one rotation, low-confidence boxes and empty readings; seconds -- in all, and
per page for orientation and OCR (mean and max). Never a file name and never
detected text: both are PHI.

This is the caller the dead-exports rule needs for the image scan until the
PDF runner exists (Phase 5).
"""
from __future__ import annotations

import argparse
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Dict, List, Optional, Sequence

from deid_lab.pdf.document import PdfDocumentHandle, PdfOpenError
from deid_lab.pdf.image_scan import ReadingFailed, read_page
from deid_lab.pdf.memory import MemoryPolicy
from deid_lab.pdf.ocr_engines import OcrEngineCache
from deid_lab.pdf.orient import orient_page
from deid_lab.pdf.render import PageError, iter_page_images
from deid_lab.redaction.ocr_pii import OCRFailed

SECTIONS = ("documents", "errors", "pages", "page_errors", "states", "detection",
            "rotations", "reading")
#: Printed even when zero.
STATES = ("text", "ink_no_text", "no_text", "error")
READING = ("readings", "boxes", "merged", "boxes_from_two_or_more_rotations",
           "low_confidence_boxes", "empty_readings")


def _pdfs(folder: Path) -> List[Path]:
    return sorted(p for p in folder.iterdir() if p.is_file() and p.suffix.lower() == ".pdf")


def _mean_max(values: List[float]) -> Dict[str, Optional[float]]:
    return {"mean": round(sum(values) / len(values), 2) if values else None,
            "max": round(max(values), 2) if values else None}


def _count_reading(counts: Dict[str, Counter], reading) -> None:
    counts["states"][reading.state] += 1
    tally = counts["reading"]
    tally["readings"] += reading.readings
    tally["boxes"] += len(reading.boxes)
    tally["merged"] += reading.merged
    tally["boxes_from_two_or_more_rotations"] += sum(len(b.rotations_read) > 1
                                                     for b in reading.boxes)
    tally["low_confidence_boxes"] += reading.low_confidence
    tally["empty_readings"] += reading.empty_readings
    for rotation in reading.rotations_scanned:
        counts["rotations"][str(rotation)] += 1


def survey(folder: Path, *, documents: Optional[Sequence[int]] = None,
           pages: Optional[Sequence[int]] = None, dpi: int = 200,
           engines: Optional[OcrEngineCache] = None,
           policy: Optional[MemoryPolicy] = None) -> Dict[str, object]:
    """Read the chosen pages of the chosen PDFs in *folder*. No names kept."""
    engines = engines if engines is not None else OcrEngineCache()
    policy = policy if policy is not None else MemoryPolicy()
    engines.for_limit(policy.engine_limit)           # the one engine, before any page
    counts: Dict[str, Counter] = {name: Counter() for name in SECTIONS}
    counts["states"].update({state: 0 for state in STATES})
    counts["reading"].update({key: 0 for key in READING})
    orient_seconds: List[float] = []
    ocr_seconds: List[float] = []
    started = time.perf_counter()
    for position, path in enumerate(_pdfs(folder), start=1):
        if documents is not None and position not in documents:
            continue
        counts["documents"]["found"] += 1
        try:
            handle = PdfDocumentHandle.open(path)
        except PdfOpenError as exc:
            counts["documents"]["failed"] += 1
            counts["errors"][exc.kind.value] += 1
            continue
        with handle:
            counts["documents"]["opened"] += 1
            wanted = None if pages is None else [p for p in pages if p <= handle.page_count]
            for page in iter_page_images(handle, dpi=dpi, pages=wanted):
                if isinstance(page, PageError):
                    counts["page_errors"][page.kind.value] += 1
                    counts["states"]["error"] += 1
                    continue
                counts["pages"]["rendered"] += 1
                counts["detection"][policy.plan(*page.pixels.shape[:2]).mode] += 1
                try:
                    orientation = orient_page(page, engines, limit=policy.engine_limit)
                    orient_seconds.append(orientation.orientation_seconds)
                    reading = read_page(page, engines, orientation, policy=policy)
                except ReadingFailed as exc:
                    counts["page_errors"]["ocr_failed"] += 1
                    _count_reading(counts, exc.partial)
                    continue
                except OCRFailed:                       # orientation's engine call
                    counts["page_errors"]["ocr_failed"] += 1
                    counts["states"]["error"] += 1
                    policy.after_page(engines)
                    continue
                ocr_seconds.append(reading.ocr_seconds)
                _count_reading(counts, reading)
    summary: Dict[str, object] = {name: dict(counts[name]) for name in SECTIONS}
    summary["engines"] = {"built": engines.engines_built, "limits": list(engines.limits),
                          "start_seconds": round(engines.start_seconds, 1)}
    summary["orientation_seconds_per_page"] = _mean_max(orient_seconds)
    summary["ocr_seconds_per_page"] = _mean_max(ocr_seconds)
    summary["seconds"] = round(time.perf_counter() - started, 1)
    return summary


def format_summary(summary: Dict[str, object]) -> str:
    lines = []
    for section in SECTIONS:
        values = summary[section]
        lines.append(f"{section}:" + ("" if values else " none"))
        for key, value in sorted(values.items()):
            lines.append(f"  {key:<34}{value:>8,}")
    engines = summary["engines"]
    lines.append(f"engines: {engines['built']} built, limits {engines['limits']}, "
                 f"{engines['start_seconds']} s to build")
    for key in ("orientation_seconds_per_page", "ocr_seconds_per_page"):
        lines.append(f"{key}: mean {summary[key]['mean']}, max {summary[key]['max']}")
    lines.append(f"seconds: {summary['seconds']}")
    return "\n".join(lines)


def _numbers(text: str) -> List[int]:
    try:
        return [int(part) for part in text.split(",") if part.strip()]
    except ValueError:
        raise argparse.ArgumentTypeError("whole numbers separated by commas") from None


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("folder", type=Path)
    parser.add_argument("--documents", type=_numbers, default=None,
                        help="only these documents, by position in name order, e.g. 1,3")
    parser.add_argument("--pages", type=_numbers, default=None,
                        help="only these pages of each document, e.g. 1,2")
    parser.add_argument("--dpi", type=int, default=200)
    args = parser.parse_args(argv)
    if not args.folder.is_dir():
        print("the input is not a folder", file=sys.stderr)
        return 2
    summary = survey(args.folder, documents=args.documents, pages=args.pages, dpi=args.dpi,
                     engines=OcrEngineCache(), policy=MemoryPolicy())
    print(format_summary(summary))
    return 0


if __name__ == "__main__":
    sys.exit(main())
