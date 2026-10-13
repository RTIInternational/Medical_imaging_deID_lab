"""Counts from the PDF review's text scans over a local folder of PDFs.

    python tools/pdf_text_scans.py <folder> [--pages 1,2] [--detect [--no-gliner]]
                                   [--batch-size 16] [--out <dir>]

Opens every ``*.pdf`` directly inside ``<folder>`` (not its subfolders) with
:class:`deid_lab.pdf.document.PdfDocumentHandle` and reads each page's text
layer with :func:`deid_lab.pdf.text_layer.read_text_lines`. Prints **counts
only** -- documents, pages read, pages with text, lines, characters, lines by
visibility and by angle, lines in a hidden optional-content layer and lines
that cannot be told (``hidden_layer_lines``, ``hidden_layer_unknown_lines``;
4b-H), page errors by kind, the places no scan reads yet
(:func:`deid_lab.pdf.coverage.not_scanned`: totals, and how many documents
have each), seconds -- never a file name and never a value read from a
document: both are PHI.

``--detect`` also runs the scans with a
:class:`~deid_lab.redaction.ocr_pii.PIIDetector` (GLiNER and the built-in
patterns; ``--no-gliner`` for the patterns alone): scan 2,
:func:`deid_lab.pdf.text_layer.scan_text_layer` (findings by label, lines
flagged, flagged lines in a hidden layer, lines GLiNER read in chunks), scan 3,
:func:`deid_lab.pdf.metadata.scan_metadata` (values read and values flagged,
by field class, and findings by label) and scan 4,
:func:`deid_lab.pdf.annotations.scan_annotations` (annotations, widgets,
orphan widgets, attachments, values flagged, findings by label and by
part); scan errors by scan and kind. The PyTorch thread count is recorded, because it moves
GLiNER's scores near the 0.5 threshold, and so is a self-check: GLiNER is
asked about one made-up sentence before the run (``ok``, ``off``, ``no
entity`` or the error's type).

``--out`` writes the rows as CSV -- ``text_layer.csv`` (one row per finding
with ``--detect``, else one per line) and, with ``--detect``,
``metadata.csv`` and ``annotations.csv``; every row with its document's file
name --
and the counts as ``pdf_text_scans_summary.json`` into ``<dir>``, which must
be outside every git checkout. Those files hold PHI, which is why they exist
only on request and only there.

This is the caller the dead-exports rule needs for the Phase 4a scans until
the PDF runner exists (Phase 5); it grows with each 4a commit.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Dict, List, Optional

from deid_lab.pdf.annotations import ANNOTATION_COLUMNS, scan_annotations
from deid_lab.pdf.coverage import not_scanned
from deid_lab.pdf.document import PdfDocumentHandle, PdfOpenError
from deid_lab.pdf.metadata import METADATA_COLUMNS, scan_metadata
from deid_lab.pdf.render import PageError
from deid_lab.pdf.text_layer import TEXT_LAYER_COLUMNS, read_text_lines, scan_text_layer
from deid_lab.utils.output_guard import OutputInsideRepositoryError, refuse_if_in_git_repo

SECTIONS = ("documents", "errors", "text_layer", "angles", "page_errors", "not_scanned",
            "not_scanned_documents")
DETECT_SECTIONS = ("text_layer_findings", "text_layer_labels", "metadata_findings",
                   "metadata_labels", "annotation_findings", "annotation_labels",
                   "annotation_parts", "scan_errors")
#: The CSVs --out writes with --detect: file -> columns after "document".
CSV_COLUMNS = {"text_layer": TEXT_LAYER_COLUMNS, "metadata": METADATA_COLUMNS,
               "annotations": ANNOTATION_COLUMNS}

LINE_COLUMNS = ("document", "page_number", "line_number", "text", "x0", "y0", "x1",
                "y1", "visible", "hidden_layer", "angle", "em_pt")


def _pdfs(folder: Path) -> List[Path]:
    return sorted(p for p in folder.iterdir() if p.is_file() and p.suffix.lower() == ".pdf")


def _angle_key(angle: float) -> str:
    return f"{angle:g}" if angle in (0.0, 90.0, 180.0, 270.0) else "other"


def _detector(use_gliner: bool):
    from deid_lab.redaction.ocr_pii import PIIDetector

    return PIIDetector(use_gliner=use_gliner)


#: Made up. Checked before a run, so a GLiNER that loads but finds nothing is
#: seen before it reads a corpus, not after.
SELF_CHECK_TEXT = "Patient Maria Lopez was seen on 04/05/1966"


def gliner_self_check(detector) -> str:
    """``"ok"``, ``"off"`` (no model), ``"no entity"``, or the error's type."""
    findings = detector.find_pii(SELF_CHECK_TEXT)
    if findings.gliner_error:
        return findings.gliner_error
    if not findings.gliner_ran:
        return "off"
    return "ok" if any(s.source == "gliner" for s in findings.spans) else "no entity"


def _torch_threads(detector) -> Optional[int]:
    """PyTorch's thread count when GLiNER is in use, else None."""
    if not (getattr(detector, "use_gliner", False) and getattr(detector, "model", None)):
        return None
    try:
        import torch
    except ImportError:          # pragma: no cover -- GLiNER cannot load without it
        return None
    return int(torch.get_num_threads())


def _text_layer(handle: PdfDocumentHandle, name: str, counts: Dict[str, Counter],
                rows: Optional[List[Dict[str, object]]], pages) -> None:
    tally = counts["text_layer"]
    for key in ("hidden_layer_lines", "hidden_layer_unknown_lines"):
        tally.setdefault(key, 0)                  # printed even when zero
    for result in read_text_lines(handle, pages=pages):
        if isinstance(result, PageError):
            counts["page_errors"][result.kind.value] += 1
            continue
        tally["pages_read"] += 1
        tally["chars"] += result.chars
        if result.lines:
            tally["pages_with_text"] += 1
        for line in result.lines:
            tally["lines"] += 1
            tally[f"visible_{line.visible}"] += 1
            tally["hidden_layer_lines"] += line.hidden_layer is True
            tally["hidden_layer_unknown_lines"] += line.hidden_layer is None
            counts["angles"][_angle_key(line.angle)] += 1
            if rows is not None:
                x0, y0, x1, y1 = line.box
                rows.append({"document": name, "page_number": line.page_number,
                             "line_number": line.line_number, "text": line.text,
                             "x0": round(x0, 2), "y0": round(y0, 2), "x1": round(x1, 2),
                             "y1": round(y1, 2), "visible": line.visible,
                             "hidden_layer": line.hidden_layer,
                             "angle": line.angle, "em_pt": line.em})


def _detect(handle: PdfDocumentHandle, name: str, counts: Dict[str, Counter],
            rows: Optional[Dict[str, list]], pages, detector, batch_size: int) -> None:
    result = scan_text_layer(handle, detector, pages=pages, batch_size=batch_size)
    found = counts["text_layer_findings"]
    found["findings"] += len(result.rows)
    found["lines_flagged"] += len({(r["page_number"], r["line_number"]) for r in result.rows})
    for key in ("gliner_ran", "gliner_failed", "chunked"):
        found[f"lines_{key}"] += result.read_counts[key]
    for key in ("hidden_layer_lines", "hidden_layer_unknown_lines"):
        found[key] += result.read_counts[key]
    found["lines_flagged_hidden_layer"] += len({(r["page_number"], r["line_number"])
                                                for r in result.rows if r["hidden_layer"]})
    for row in result.rows:
        counts["text_layer_labels"][row["label"]] += 1
    for error in result.errors:
        counts["scan_errors"][f"text_layer:{error.kind}"] += 1
    if rows is not None:
        rows["text_layer"].extend({"document": name, **row} for row in result.rows)

    meta = scan_metadata(handle, detector, batch_size=batch_size)
    found = counts["metadata_findings"]
    found["findings"] += len(meta.rows)
    for key in ("values", "descriptive", "technical", "gliner_failed", "chunked"):
        found[f"values_{key}" if key != "values" else "values"] += meta.read_counts[key]
    flagged = {(r["place"], r["key"], r["page_number"], r["text"], r["field_class"])
               for r in meta.rows}
    for *_where, field_class in flagged:
        found[f"values_flagged_{field_class}"] += 1
    for row in meta.rows:
        counts["metadata_labels"][row["label"]] += 1
    for error in meta.errors:
        counts["scan_errors"][f"metadata:{error.kind}"] += 1
    if rows is not None:
        rows["metadata"].extend({"document": name, **row} for row in meta.rows)

    annots = scan_annotations(handle, detector, pages=pages, batch_size=batch_size)
    found = counts["annotation_findings"]
    for key in ("annotations", "popups", "widgets", "orphan_widgets", "attachments", "values",
                "xfa_form", "gliner_failed", "chunked"):
        found[key] += annots.read_counts[key]
    findings = [r for r in annots.rows if r["label"] is not None]
    found["findings"] += len(findings)
    found["values_flagged"] += len({(r["page_number"], r["annot_index"], r["part"], r["text"])
                                    for r in findings})
    found["attachment_name_rows"] += sum(r["part"] == "attachment_name" for r in annots.rows)
    for row in findings:
        counts["annotation_labels"][row["label"]] += 1
        counts["annotation_parts"][f"{row['part']}:{row['variant']}"] += 1
    for error in annots.errors:
        counts["scan_errors"][f"annotations:{error.kind}"] += 1
    if rows is not None:
        rows["annotations"].extend({"document": name, **row} for row in annots.rows)


def survey(folder: Path, *, pages=None, rows: Optional[Dict[str, list]] = None,
           detector=None, batch_size: int = 16) -> Dict[str, object]:
    """Read every PDF in *folder* and count what the scans found. No names kept.

    With a *detector*, the scans run too. *rows*, when given, is filled with
    one list per CSV (:data:`CSV_COLUMNS`): findings with a detector, else
    ``text_layer`` holds the lines.
    """
    sections = SECTIONS + (DETECT_SECTIONS if detector is not None else ())
    counts: Dict[str, Counter] = {name: Counter() for name in sections}
    total_pages = 0
    started = time.perf_counter()
    self_check = gliner_self_check(detector) if detector is not None else None
    if rows is not None:
        for key in CSV_COLUMNS:
            rows.setdefault(key, [])
    text_rows = None if rows is None else rows["text_layer"]
    for path in _pdfs(folder):
        counts["documents"]["found"] += 1
        try:
            handle = PdfDocumentHandle.open(path)
        except PdfOpenError as exc:
            counts["documents"]["failed"] += 1
            counts["errors"][exc.kind.value] += 1
            continue
        with handle:
            counts["documents"]["opened"] += 1
            total_pages += handle.page_count
            wanted = None if pages is None else [p for p in pages if p <= handle.page_count]
            _text_layer(handle, path.name, counts, None if detector else text_rows, wanted)
            for place in not_scanned(handle):
                counts["not_scanned"][place.place] += place.count
                counts["not_scanned_documents"][place.place] += 1
            if detector is not None:
                _detect(handle, path.name, counts, rows, wanted, detector, batch_size)
    summary: Dict[str, object] = {name: dict(counts[name]) for name in sections}
    summary["pages"] = total_pages
    summary["seconds"] = round(time.perf_counter() - started, 3)
    if detector is not None:
        summary["torch_threads"] = _torch_threads(detector)
        summary["gliner_self_check"] = self_check
    return summary


def format_summary(summary: Dict[str, object]) -> str:
    lines = []
    for section in SECTIONS + DETECT_SECTIONS:
        if section not in summary:
            continue
        values = summary[section]
        lines.append(f"{section}:" + ("" if values else " none"))
        for key, value in sorted(values.items()):
            lines.append(f"  {key:<28}{value:>10,}")
    lines.append(f"pages: {summary['pages']:,}")
    lines.append(f"seconds: {summary['seconds']:,}")
    for key in ("torch_threads", "gliner_self_check"):
        if key in summary:
            lines.append(f"{key}: {summary[key]}")
    return "\n".join(lines)


def _write_csv(path: Path, columns, rows) -> None:
    with open(path, "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(columns))
        writer.writeheader()
        writer.writerows(rows)


def _page_list(text: str) -> List[int]:
    try:
        return [int(part) for part in text.split(",") if part.strip()]
    except ValueError:
        raise argparse.ArgumentTypeError("pages are whole numbers separated by commas") from None


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("folder", type=Path)
    parser.add_argument("--pages", type=_page_list, default=None,
                        help="read only these pages of each document, e.g. 1,2")
    parser.add_argument("--detect", action="store_true",
                        help="also check the text for PII (scan 2)")
    parser.add_argument("--no-gliner", action="store_true",
                        help="with --detect: the regex patterns alone, no GLiNER")
    parser.add_argument("--batch-size", type=int, default=16,
                        help="with --detect: GLiNER batch size")
    parser.add_argument("--out", type=Path, default=None,
                        help="write the rows as CSV and the counts as JSON here "
                             "(outside any repository)")
    args = parser.parse_args(argv)

    out = None
    if args.out is not None:
        try:
            out = refuse_if_in_git_repo(args.out, what="PDF text scan output")
        except OutputInsideRepositoryError as exc:
            print(exc, file=sys.stderr)
            return 2
    if not args.folder.is_dir():
        print("the input is not a folder", file=sys.stderr)
        return 2

    detector = _detector(use_gliner=not args.no_gliner) if args.detect else None
    rows: Optional[Dict[str, list]] = {} if out is not None else None
    summary = survey(args.folder, pages=args.pages, rows=rows, detector=detector,
                     batch_size=args.batch_size)
    print(format_summary(summary))
    if out is not None:
        out.mkdir(parents=True, exist_ok=True)
        if detector is None:
            _write_csv(out / "text_layer.csv", LINE_COLUMNS, rows["text_layer"])
        else:
            for name, columns in CSV_COLUMNS.items():
                _write_csv(out / f"{name}.csv", ("document",) + columns, rows[name])
        (out / "pdf_text_scans_summary.json").write_text(json.dumps(summary, indent=1),
                                                         encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
