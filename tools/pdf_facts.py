"""Counts of what the PDFs in a local folder are, and whether they open.

    python tools/pdf_facts.py <folder> [--out <dir>]

Opens every ``*.pdf`` directly inside ``<folder>`` (not its subfolders) with
:class:`deid_lab.pdf.document.PdfDocumentHandle` and prints **counts only**:
how many opened, how many failed and why, how many are encrypted or
incomplete. Never a file name -- file names are PHI.

``--out`` also writes the counts as ``pdf_facts_summary.json`` into ``<dir>``,
which must be outside every git checkout.

This is the caller the dead-exports rule needs for ``deid_lab/pdf/`` until the
PDF runner exists (Phase 5); it grows with each step of Phase 2b.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Dict, List, Optional

from deid_lab.pdf.document import PdfDocumentHandle, PdfOpenError
from deid_lab.utils.output_guard import OutputInsideRepositoryError, refuse_if_in_git_repo


def _pdfs(folder: Path) -> List[Path]:
    return sorted(p for p in folder.iterdir() if p.is_file() and p.suffix.lower() == ".pdf")


def survey(folder: Path) -> Dict[str, object]:
    """Open each PDF in *folder* and count what happened. No names kept."""
    counts: Dict[str, Counter] = {"documents": Counter(), "errors": Counter(),
                                  "problems": Counter(), "pdf_versions": Counter()}
    pages = 0
    started = time.perf_counter()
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
            pages += handle.page_count
            if handle.encrypted:
                counts["documents"]["encrypted"] += 1
            if not handle.complete:
                counts["documents"]["incomplete"] += 1
            for problem in handle.problems:
                counts["problems"][problem.kind.value] += 1
            if handle.pypdf_notes:
                counts["documents"]["repaired_by_pypdf"] += 1
            if handle.pypdf is not None:
                counts["pdf_versions"][handle.pypdf.pdf_header.lstrip("%")] += 1
    return {
        "documents": dict(counts["documents"]),
        "errors": dict(counts["errors"]),
        "problems": dict(counts["problems"]),
        "pdf_versions": dict(counts["pdf_versions"]),
        "pages": pages,
        "seconds": round(time.perf_counter() - started, 3),
    }


def format_summary(summary: Dict[str, object]) -> str:
    lines = []
    for section in ("documents", "errors", "problems", "pdf_versions"):
        values = summary[section]
        lines.append(f"{section}:" + ("" if values else " none"))
        for key, value in sorted(values.items()):
            lines.append(f"  {key:<28}{value:>8,}")
    lines.append(f"pages: {summary['pages']:,}")
    lines.append(f"seconds: {summary['seconds']}")
    return "\n".join(lines)


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("folder", type=Path)
    parser.add_argument("--out", type=Path, default=None,
                        help="write pdf_facts_summary.json here (outside any repository)")
    args = parser.parse_args(argv)

    out = None
    if args.out is not None:
        try:
            out = refuse_if_in_git_repo(args.out, what="PDF facts summary")
        except OutputInsideRepositoryError as exc:
            print(exc, file=sys.stderr)
            return 2
    if not args.folder.is_dir():
        print("the input is not a folder", file=sys.stderr)
        return 2

    summary = survey(args.folder)
    print(format_summary(summary))
    if out is not None:
        out.mkdir(parents=True, exist_ok=True)
        (out / "pdf_facts_summary.json").write_text(json.dumps(summary, indent=1),
                                                    encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
