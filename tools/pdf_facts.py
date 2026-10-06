"""Counts of what the PDFs in a local folder are, and whether they open.

    python tools/pdf_facts.py <folder> [--render first|all] [--dpi 200] [--out <dir>]

Opens every ``*.pdf`` directly inside ``<folder>`` (not its subfolders) with
:class:`deid_lab.pdf.document.PdfDocumentHandle` and prints **counts only**:
how many opened, how many failed and why, how many are encrypted or
incomplete; from :func:`deid_lab.pdf.facts.document_facts`, counts by format
version, form type, encryption method and page rotation, and how many
documents carry warnings; and the PDF libraries' versions. Never a file
name -- file names are PHI.

``--render first`` also renders the first page of each document (``all``:
every page) with :func:`deid_lab.pdf.render.iter_page_images` and counts the
pages rendered, the pixel-cap step-downs and the page errors by kind.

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
from deid_lab.pdf.facts import document_facts, library_versions
from deid_lab.pdf.render import PageError, iter_page_images
from deid_lab.utils.output_guard import OutputInsideRepositoryError, refuse_if_in_git_repo

SECTIONS = ("documents", "errors", "problems", "pdf_versions", "form_types", "encryption",
            "rotations", "rendering", "page_errors")


def _pdfs(folder: Path) -> List[Path]:
    return sorted(p for p in folder.iterdir() if p.is_file() and p.suffix.lower() == ".pdf")


def _render(handle: PdfDocumentHandle, counts: Dict[str, Counter], render: str,
            dpi: int) -> None:
    pages = None if render == "all" else [1]
    for result in iter_page_images(handle, dpi=dpi, pages=pages):
        if isinstance(result, PageError):
            counts["page_errors"][result.kind.value] += 1
            continue
        counts["rendering"]["pages_rendered"] += 1
        if result.stepped_down:
            counts["rendering"]["stepped_down"] += 1
        counts["rendering"]["pixels"] += result.pixels.shape[0] * result.pixels.shape[1]


def survey(folder: Path, *, render: Optional[str] = None, dpi: int = 200) -> Dict[str, object]:
    """Open each PDF in *folder* and count what happened. No names kept."""
    counts: Dict[str, Counter] = {name: Counter() for name in SECTIONS}
    pages = 0
    started = time.perf_counter()
    render_seconds = 0.0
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
            facts = document_facts(handle)
            counts["pdf_versions"][facts.pdf_version or "unknown"] += 1
            counts["form_types"][facts.form_type] += 1
            counts["encryption"][facts.encryption or "none"] += 1
            for page in facts.pages:
                counts["rotations"]["unknown" if page.rotate is None else str(page.rotate)] += 1
            if facts.warnings:
                counts["documents"]["with_warnings"] += 1
                counts["documents"]["warnings"] += len(facts.warnings)
            if render:
                tick = time.perf_counter()
                _render(handle, counts, render, dpi)
                render_seconds += time.perf_counter() - tick
    summary: Dict[str, object] = {name: dict(counts[name]) for name in SECTIONS}
    summary["versions"] = library_versions()
    summary["pages"] = pages
    summary["seconds"] = round(time.perf_counter() - started, 3)
    if render:
        summary["render_seconds"] = round(render_seconds, 3)
    return summary


def format_summary(summary: Dict[str, object]) -> str:
    lines = []
    for section in SECTIONS:
        values = summary[section]
        lines.append(f"{section}:" + ("" if values else " none"))
        for key, value in sorted(values.items()):
            lines.append(f"  {key:<28}{value:>8,}")
    for key in ("pages", "seconds", "render_seconds"):
        if key in summary:
            lines.append(f"{key}: {summary[key]:,}")
    lines.append("versions: " + ", ".join(f"{k} {v}" for k, v in summary["versions"].items()))
    return "\n".join(lines)


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("folder", type=Path)
    parser.add_argument("--render", choices=("first", "all"), default=None,
                        help="also render the first page of each document, or every page")
    parser.add_argument("--dpi", type=int, default=200)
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

    summary = survey(args.folder, render=args.render, dpi=args.dpi)
    print(format_summary(summary))
    if out is not None:
        out.mkdir(parents=True, exist_ok=True)
        (out / "pdf_facts_summary.json").write_text(json.dumps(summary, indent=1),
                                                    encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
