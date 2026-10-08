"""Counts from the PDF review's text scans over a local folder of PDFs.

    python tools/pdf_text_scans.py <folder> [--pages 1,2] [--out <dir>]

Opens every ``*.pdf`` directly inside ``<folder>`` (not its subfolders) with
:class:`deid_lab.pdf.document.PdfDocumentHandle` and reads each page's text
layer with :func:`deid_lab.pdf.text_layer.read_text_lines`. Prints **counts
only** -- documents, pages read, pages with text, lines, characters, lines by
visibility and by angle, page errors by kind, seconds -- never a file name
and never a value read from a document: both are PHI.

``--out`` writes the rows as CSV (``text_layer.csv``: one row per line, with
its document's file name) and the counts as ``pdf_text_scans_summary.json``
into ``<dir>``, which must be outside every git checkout. Those files hold
PHI, which is why they exist only on request and only there.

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

from deid_lab.pdf.document import PdfDocumentHandle, PdfOpenError
from deid_lab.pdf.render import PageError
from deid_lab.pdf.text_layer import read_text_lines
from deid_lab.utils.output_guard import OutputInsideRepositoryError, refuse_if_in_git_repo

SECTIONS = ("documents", "errors", "text_layer", "angles", "page_errors")

TEXT_LAYER_COLUMNS = ("document", "page_number", "line_number", "text", "x0", "y0", "x1",
                      "y1", "visible", "angle", "em_pt")


def _pdfs(folder: Path) -> List[Path]:
    return sorted(p for p in folder.iterdir() if p.is_file() and p.suffix.lower() == ".pdf")


def _angle_key(angle: float) -> str:
    return f"{angle:g}" if angle in (0.0, 90.0, 180.0, 270.0) else "other"


def _text_layer(handle: PdfDocumentHandle, name: str, counts: Dict[str, Counter],
                rows: Optional[List[Dict[str, object]]], pages) -> None:
    for result in read_text_lines(handle, pages=pages):
        if isinstance(result, PageError):
            counts["page_errors"][result.kind.value] += 1
            continue
        tally = counts["text_layer"]
        tally["pages_read"] += 1
        tally["chars"] += result.chars
        if result.lines:
            tally["pages_with_text"] += 1
        for line in result.lines:
            tally["lines"] += 1
            tally[f"visible_{line.visible}"] += 1
            counts["angles"][_angle_key(line.angle)] += 1
            if rows is not None:
                x0, y0, x1, y1 = line.box
                rows.append({"document": name, "page_number": line.page_number,
                             "line_number": line.line_number, "text": line.text,
                             "x0": round(x0, 2), "y0": round(y0, 2), "x1": round(x1, 2),
                             "y1": round(y1, 2), "visible": line.visible,
                             "angle": line.angle, "em_pt": line.em})


def survey(folder: Path, *, pages=None, rows: Optional[Dict[str, list]] = None
           ) -> Dict[str, object]:
    """Read every PDF in *folder* and count what the scans found. No names kept.

    *rows*, when given, is filled with ``{"text_layer": [...]}`` for the CSVs.
    """
    counts: Dict[str, Counter] = {name: Counter() for name in SECTIONS}
    total_pages = 0
    started = time.perf_counter()
    text_rows = None
    if rows is not None:
        text_rows = rows.setdefault("text_layer", [])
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
            _text_layer(handle, path.name, counts, text_rows, wanted)
    summary: Dict[str, object] = {name: dict(counts[name]) for name in SECTIONS}
    summary["pages"] = total_pages
    summary["seconds"] = round(time.perf_counter() - started, 3)
    return summary


def format_summary(summary: Dict[str, object]) -> str:
    lines = []
    for section in SECTIONS:
        values = summary[section]
        lines.append(f"{section}:" + ("" if values else " none"))
        for key, value in sorted(values.items()):
            lines.append(f"  {key:<28}{value:>10,}")
    lines.append(f"pages: {summary['pages']:,}")
    lines.append(f"seconds: {summary['seconds']:,}")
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

    rows: Optional[Dict[str, list]] = {} if out is not None else None
    summary = survey(args.folder, pages=args.pages, rows=rows)
    print(format_summary(summary))
    if out is not None:
        out.mkdir(parents=True, exist_ok=True)
        _write_csv(out / "text_layer.csv", TEXT_LAYER_COLUMNS, rows.get("text_layer", []))
        (out / "pdf_text_scans_summary.json").write_text(json.dumps(summary, indent=1),
                                                         encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
