"""The PDF review's image scan over a folder of PDFs, in counts only.

    python tools/pdf_image_scan.py <folder> [--documents 1,3] [--pages 1,2] [--dpi 200]
                                   [--detect [--no-gliner] [--all-text] [--batch-size 16]]
                                   [--out <dir> [--page-images]]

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

``--detect`` (4b-3) runs scan 1 itself,
:func:`deid_lab.pdf.image_scan.scan_image`, with a
:class:`~deid_lab.redaction.ocr_pii.PIIDetector` built with
``torch_threads=6`` (the PDF pipeline's thread fix; ``--no-gliner`` for the
patterns alone; ``--all-text`` for ``detect_all_text``) and prints, as well:
pages by ``image_state`` and clean pages, findings by label, boxes and pages
flagged -- and so flags per box and per page, the image scan's false-alarm
measure (approved as a count, 2026-10-13) -- GLiNER texts skipped by the
lean rule and failed, the torch thread count GLiNER read with, scan errors
by kind, and seconds per page (orientation + OCR + PII) by how many boxes the
page has.

``--out`` writes the counts as ``pdf_image_scan_summary.json`` and, with
``--detect``, the rows as ``image_scan.csv`` (one per finding,
:data:`~deid_lab.pdf.image_scan.IMAGE_SCAN_COLUMNS`) and the page rows as
``image_pages.csv`` (:data:`~deid_lab.pdf.image_scan.IMAGE_PAGE_COLUMNS`),
each after a ``document`` column holding the file name, into ``<dir>`` --
which must be outside every git checkout. Those files hold PHI, which is why
they exist only on request and only there.

``--page-images`` (5-9; only with ``--detect`` and ``--out``) also writes a
review image of every page orientation flagged or with a finding
(:func:`deid_lab.pdf.page_images.write_page_image`) into
``<dir>/<run_id>_page_images/``, each named ``<position>_p<page>.png`` --
the document's position in name order (as ``--documents`` counts), never
its file name -- and prints how many: pages, boxes, boxes found only at
another rotation than the first, pages downscaled, and pages that could not
be rendered again. The page is rendered a second time, at the scan's DPI,
for its image.

This is the caller the dead-exports rule needs for the image scan until the
PDF runner exists (Phase 5).
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Dict, List, Optional, Sequence

from deid_lab.pdf.document import PdfDocumentHandle, PdfOpenError
from deid_lab.pdf.image_scan import (IMAGE_PAGE_COLUMNS, IMAGE_SCAN_COLUMNS, ReadingFailed,
                                     read_page, scan_image)
from deid_lab.pdf.memory import MemoryPolicy
from deid_lab.pdf.ocr_engines import OcrEngineCache
from deid_lab.pdf.orient import orient_page
from deid_lab.pdf.page_images import write_page_image
from deid_lab.pdf.render import PageError, iter_page_images
from deid_lab.redaction.ocr_pii import OCRFailed
from deid_lab.utils.output_guard import OutputInsideRepositoryError, refuse_if_in_git_repo
from deid_lab.utils.run_stamp import new_run_id

SECTIONS = ("documents", "errors", "pages", "page_errors", "states", "detection",
            "rotations", "reading")
DETECT_SECTIONS = ("documents", "errors", "image_states", "scan", "labels", "scan_errors",
                   "seconds_by_boxes")
#: Printed even when zero.
STATES = ("text", "ink_no_text", "no_text", "error")
IMAGE_STATES = ("text", "ink_no_text", "no_text", "error", "not_scanned")
READING = ("readings", "boxes", "merged", "boxes_from_two_or_more_rotations",
           "low_confidence_boxes", "empty_readings")
#: The PDF pipeline's torch thread count (operator, 2026-10-13).
TORCH_THREADS = 6
#: Pages by how many boxes they have: few, a typewritten page's worth, a dense form's.
BOX_BUCKETS = ((0, 40, "under_40_boxes"), (40, 150, "40_to_149_boxes"),
               (150, None, "150_boxes_or_more"))
#: ``--page-images``: what is counted (printed even when zero).
PAGE_IMAGE_COUNTS = ("pages", "boxes", "other_rotation_boxes", "downscaled", "page_errors")


def _pdfs(folder: Path) -> List[Path]:
    return sorted(p for p in folder.iterdir() if p.is_file() and p.suffix.lower() == ".pdf")


def _chosen(folder: Path, documents: Optional[Sequence[int]]):
    """(position in name order, path) of each chosen PDF."""
    for position, path in enumerate(_pdfs(folder), start=1):
        if documents is None or position in documents:
            yield position, path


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
    for _position, path in _chosen(folder, documents):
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


# ─────────────────────────────────────────────────────────────── --detect ──
def _detector(use_gliner: bool):
    from deid_lab.redaction.ocr_pii import PIIDetector

    return PIIDetector(use_gliner=use_gliner, torch_threads=TORCH_THREADS)


def _bucket(boxes) -> str:
    for low, high, name in BOX_BUCKETS:
        if boxes >= low and (high is None or boxes < high):
            return name
    return BOX_BUCKETS[-1][2]                        # pragma: no cover


def _page_seconds(row) -> Optional[float]:
    parts = [row[key] for key in IMAGE_PAGE_COLUMNS if key.endswith("_seconds")]
    if any(part == "" for part in parts):
        return None
    return float(sum(parts))


def _first_rotation(page_row) -> Optional[int]:
    rotations = str(page_row["scan_rotations"] or "")
    return int(rotations.split(";")[0]) if rotations else None


def _write_page_images(handle, position: int, result, dpi: int, review_dir: Path,
                       run_id: str, tally: Counter) -> None:
    """A review image of every page of *result* that orientation flagged or
    with a finding: the page rendered again at *dpi* (as scan_image did, so
    the rows' pixel boxes fit it), named by *position* -- never the file."""
    wanted = {}
    for page_row in result.pages:
        first = _first_rotation(page_row)
        if first is not None and (page_row["flagged"] is True or page_row["findings"]):
            wanted[page_row["page_number"]] = (page_row, first)
    if not wanted:
        return
    for page in iter_page_images(handle, dpi=dpi, pages=sorted(wanted)):
        if isinstance(page, PageError):
            tally["page_errors"] += 1
            continue
        page_row, first = wanted[page.page_number]
        if page.dpi_used != page_row["dpi_used"]:      # not the render the rows fit
            tally["page_errors"] += 1
            continue
        written = write_page_image(
            page.pixels, [r for r in result.rows if r["page_number"] == page.page_number],
            review_dir=review_dir, run_id=run_id, doc_index=position,
            page_number=page.page_number, flagged=page_row["flagged"] is True,
            first_rotation=first)
        if written is None:
            continue
        tally["pages"] += 1
        tally["boxes"] += written.boxes
        tally["other_rotation_boxes"] += written.other_rotation_boxes
        tally["downscaled"] += written.downscaled


def survey_detect(folder: Path, detector, *, documents: Optional[Sequence[int]] = None,
                  pages: Optional[Sequence[int]] = None, dpi: int = 200,
                  detect_all_text: bool = False, batch_size: int = 16,
                  engines: Optional[OcrEngineCache] = None,
                  policy: Optional[MemoryPolicy] = None,
                  rows: Optional[Dict[str, list]] = None,
                  page_images_to: Optional[Path] = None,
                  run_id: Optional[str] = None) -> Dict[str, object]:
    """Scan 1 over the chosen PDFs in *folder*: counts, and with *rows* the
    finding rows (``rows["image_scan"]``) and page rows (``rows["image_pages"]``)
    each with its document's file name. No names in the counts.

    With *page_images_to* (a review folder) and *run_id*, a review image of
    every page flagged or with a finding
    (:func:`deid_lab.pdf.page_images.write_page_image`), counted under
    ``page_images``."""
    engines = engines if engines is not None else OcrEngineCache()
    policy = policy if policy is not None else MemoryPolicy()
    engines.for_limit(policy.engine_limit)
    images = Counter({key: 0 for key in PAGE_IMAGE_COUNTS})
    counts: Dict[str, Counter] = {name: Counter() for name in DETECT_SECTIONS}
    counts["image_states"].update({state: 0 for state in IMAGE_STATES})
    scan_keys = ("pages_scanned", "pages_clean", "pages_flagged", "boxes", "boxes_flagged",
                 "findings", "gliner_skipped", "gliner_failed")
    counts["scan"].update({key: 0 for key in scan_keys})
    seconds: Dict[str, List[float]] = {name: [] for _l, _h, name in BOX_BUCKETS}
    threads = Counter()
    started = time.perf_counter()
    for position, path in _chosen(folder, documents):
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
            result = scan_image(handle, detector, engines, pages=wanted, dpi=dpi,
                                detect_all_text=detect_all_text, memory_policy=policy,
                                batch_size=batch_size)
            if page_images_to is not None:
                _write_page_images(handle, position, result, dpi, page_images_to, run_id,
                                   images)
        tally = counts["scan"]
        for page in result.pages:
            counts["image_states"][page["image_state"]] += 1
            if page["image_state"] == "not_scanned":
                continue
            tally["pages_scanned"] += 1
            tally["pages_clean"] += page["clean"] is True
            tally["pages_flagged"] += bool(page["findings"])
            if page["torch_threads"] != "":
                threads[str(page["torch_threads"])] += 1
            total = _page_seconds(page)
            if total is not None:
                seconds[_bucket(page["boxes"] or 0)].append(total)
        for key in ("boxes", "boxes_flagged", "findings", "gliner_skipped", "gliner_failed"):
            tally[key] += result.read_counts[key]
        for row in result.rows:
            if row["label"] is not None:
                counts["labels"][row["label"]] += 1
        for error in result.errors:
            counts["scan_errors"][error.kind] += 1
        if rows is not None:
            rows["image_scan"].extend({"document": path.name, **row} for row in result.rows)
            rows["image_pages"].extend({"document": path.name, **row} for row in result.pages)
    summary: Dict[str, object] = {name: dict(counts[name]) for name in DETECT_SECTIONS
                                  if name != "seconds_by_boxes"}
    tally = summary["scan"]
    summary["flags_per_box"] = (round(tally["boxes_flagged"] / tally["boxes"], 4)
                                if tally["boxes"] else None)
    summary["flags_per_page"] = (round(tally["pages_flagged"] / tally["pages_scanned"], 4)
                                 if tally["pages_scanned"] else None)
    summary["seconds_by_boxes"] = {name: {"pages": len(values), **_mean_max(values)}
                                   for name, values in seconds.items()}
    summary["torch_threads"] = dict(threads)
    if page_images_to is not None:
        summary["page_images"] = dict(images)
    summary["engines"] = {"built": engines.engines_built, "limits": list(engines.limits),
                          "start_seconds": round(engines.start_seconds, 1)}
    summary["seconds"] = round(time.perf_counter() - started, 1)
    return summary


def format_summary(summary: Dict[str, object]) -> str:
    lines = []
    sections = DETECT_SECTIONS if "scan" in summary else SECTIONS
    for section in sections:
        values = summary[section]
        lines.append(f"{section}:" + ("" if values else " none"))
        for key, value in sorted(values.items()):
            if isinstance(value, dict):
                lines.append(f"  {key:<34}{value['pages']:>6,} pages, mean {value['mean']} s, "
                             f"max {value['max']} s")
            else:
                lines.append(f"  {key:<34}{value:>8,}")
    if "scan" in summary:
        lines.append(f"flags per box: {summary['flags_per_box']}; "
                     f"flags per page: {summary['flags_per_page']}")
        lines.append(f"torch threads (pages): {summary['torch_threads']}")
        if "page_images" in summary:
            lines.append("page_images:")
            for key, value in summary["page_images"].items():
                lines.append(f"  {key:<34}{value:>8,}")
    else:
        for key in ("orientation_seconds_per_page", "ocr_seconds_per_page"):
            lines.append(f"{key}: mean {summary[key]['mean']}, max {summary[key]['max']}")
    engines = summary["engines"]
    lines.append(f"engines: {engines['built']} built, limits {engines['limits']}, "
                 f"{engines['start_seconds']} s to build")
    lines.append(f"seconds: {summary['seconds']}")
    return "\n".join(lines)


def _numbers(text: str) -> List[int]:
    try:
        return [int(part) for part in text.split(",") if part.strip()]
    except ValueError:
        raise argparse.ArgumentTypeError("whole numbers separated by commas") from None


def _write_csv(path: Path, columns, rows) -> None:
    with open(path, "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(columns))
        writer.writeheader()
        writer.writerows(rows)


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("folder", type=Path)
    parser.add_argument("--documents", type=_numbers, default=None,
                        help="only these documents, by position in name order, e.g. 1,3")
    parser.add_argument("--pages", type=_numbers, default=None,
                        help="only these pages of each document, e.g. 1,2")
    parser.add_argument("--dpi", type=int, default=200)
    parser.add_argument("--detect", action="store_true",
                        help="run scan 1: check what OCR read for PII")
    parser.add_argument("--no-gliner", action="store_true",
                        help="with --detect: the regex patterns alone, no GLiNER")
    parser.add_argument("--all-text", action="store_true",
                        help="with --detect: a row for every box, found or not")
    parser.add_argument("--batch-size", type=int, default=16,
                        help="with --detect: GLiNER batch size")
    parser.add_argument("--out", type=Path, default=None,
                        help="write the counts as JSON (and with --detect the rows as CSV) "
                             "here (outside any repository)")
    parser.add_argument("--page-images", action="store_true",
                        help="with --detect and --out: a review image of every page "
                             "flagged or with a finding, in <out>/<run_id>_page_images/")
    args = parser.parse_args(argv)

    if args.page_images and (not args.detect or args.out is None):
        print("--page-images needs --detect and --out", file=sys.stderr)
        return 2
    out = None
    if args.out is not None:
        try:
            out = refuse_if_in_git_repo(args.out, what="PDF image scan output")
        except OutputInsideRepositoryError as exc:
            print(exc, file=sys.stderr)
            return 2
    if not args.folder.is_dir():
        print("the input is not a folder", file=sys.stderr)
        return 2

    rows: Optional[Dict[str, list]] = None
    if args.detect:
        rows = {"image_scan": [], "image_pages": []} if out is not None else None
        summary = survey_detect(args.folder, _detector(use_gliner=not args.no_gliner),
                                documents=args.documents, pages=args.pages, dpi=args.dpi,
                                detect_all_text=args.all_text, batch_size=args.batch_size,
                                engines=OcrEngineCache(), policy=MemoryPolicy(), rows=rows,
                                page_images_to=out if args.page_images else None,
                                run_id=new_run_id() if args.page_images else None)
    else:
        summary = survey(args.folder, documents=args.documents, pages=args.pages,
                         dpi=args.dpi, engines=OcrEngineCache(), policy=MemoryPolicy())
    print(format_summary(summary))
    if out is not None:
        out.mkdir(parents=True, exist_ok=True)
        if rows is not None:
            _write_csv(out / "image_scan.csv", ("document",) + IMAGE_SCAN_COLUMNS,
                       rows["image_scan"])
            _write_csv(out / "image_pages.csv", ("document",) + IMAGE_PAGE_COLUMNS,
                       rows["image_pages"])
        (out / "pdf_image_scan_summary.json").write_text(json.dumps(summary, indent=1),
                                                          encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
