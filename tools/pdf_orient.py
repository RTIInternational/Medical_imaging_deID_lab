"""Page orientation over a folder of PDFs, in counts only.

    python tools/pdf_orient.py <folder> [--pages first|all] [--dpi 200] [--out <dir>]
                               [--check-mapping]

Renders the pages of every ``*.pdf`` directly inside ``<folder>`` (not its
subfolders) -- ``--pages first`` is page 1 of each, the default; ``all`` is
every page -- and decides each page's orientation with
:func:`deid_lab.pdf.orient.orient_page`, using engines from
:class:`deid_lab.pdf.ocr_engines.OcrEngineCache`. Prints **counts only**:
documents opened and failed (by kind); pages oriented and page errors (by
kind; ``ocr_failed`` when the engine raised, and the run goes on); pages by
rotation, by state, by flag reason, by candidates scored (one after an early
exit, a pair, or all four)
and by number of text regions (0, 1-2, 3+); early exits; the engines built
(how many, their limits, seconds spent building them); and the orientation
seconds per page, mean and max. Never a file name, and never detected text --
file names and page text are PHI.

Memory (4b-M): one engine, built at the memory policy's limit
(:class:`deid_lab.pdf.memory.MemoryPolicy`, 4128) before the first page,
serves orientation and every page. Each page is planned -- detected
``whole`` or in ``tiled`` passes -- and counted, its ``pages.csv`` memory
columns join its row, and every engine's temporary memory is released after
it. The summary ends with the policy's preflight estimate for an image scan
and the memory available now.

``--check-mapping`` also checks the coordinates the image scan will rely on:
for each rotation a page's ``scan_rotations`` lists, it detects text on the
upright copy (:func:`~deid_lab.pdf.orient.upright_pixels`) as the memory
policy plans it -- whole, or tiles plus an overview, merged -- maps every box
to PDF user space through ``page.geometry.upright(rotation)``, and counts
the rotations, the boxes and those landing more than a pixel outside the
visible box -- which should be none. It runs full-page detection, so it is
slow.

``--out`` also writes the counts as ``pdf_orient_summary.json`` and one row
per oriented page as ``pdf_orient_pages.csv`` (:meth:`PageOrientation.as_row`
-- the ``pages.csv`` columns -- after a ``document`` column that is the
document's position in name order, 1 first, never its name) into ``<dir>``,
which must be outside every git checkout.

This is the caller the dead-exports rule needs for the orientation step until
the PDF runner exists (Phase 5).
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
from deid_lab.pdf.memory import MemoryPolicy, available_memory
from deid_lab.pdf.ocr_engines import OcrEngineCache
from deid_lab.pdf.orient import orient_page, upright_pixels
from deid_lab.pdf.render import PageError, iter_page_images
from deid_lab.redaction.ocr_pii import OCRFailed
from deid_lab.utils.output_guard import OutputInsideRepositoryError, refuse_if_in_git_repo

SECTIONS = ("documents", "errors", "pages", "page_errors", "rotations", "states",
            "flagged", "candidates", "text_regions")
#: Detection modes, counted per oriented page (4b-M).
MODES = ("whole", "tiled")


def _pdfs(folder: Path) -> List[Path]:
    return sorted(p for p in folder.iterdir() if p.is_file() and p.suffix.lower() == ".pdf")


def _bucket(regions: int) -> str:
    return "0" if regions == 0 else "1-2" if regions < 3 else "3+"


def _count(counts: Dict[str, Counter], result) -> None:
    counts["pages"]["oriented"] += 1
    counts["rotations"]["none" if result.rotation is None else str(result.rotation)] += 1
    counts["states"][result.state] += 1
    if result.flagged:
        counts["flagged"][result.reason] += 1
    scored = len(result.candidates_scored)
    counts["candidates"][{0: "none", 1: "one", 2: "pair", 4: "four"}[scored]] += 1
    counts["text_regions"][_bucket(result.text_regions)] += 1
    if result.early_exit:
        counts["pages"]["early_exit"] += 1


def _check_mapping(page, result, engines: OcrEngineCache, mapping: Counter,
                   policy: MemoryPolicy) -> None:
    """Detect on the upright copy for each rotation the scan would read, as
    *policy* plans it, map every box to PDF user space, and count those off
    the visible box."""
    x0, y0, x1, y1 = page.geometry.visible_box
    slack = 72 / page.dpi_used                       # one pixel, in points
    for rotation in result.scan_rotations:
        geometry = page.geometry.upright(rotation)
        mapping["rotations"] += 1
        upright = upright_pixels(page.pixels, rotation)
        plan = policy.plan(*upright.shape[:2])
        for bx0, by0, bx1, by1 in policy.detect(engines, upright, plan):
            px0, py0, px1, py1 = geometry.box_to_points(bx0, by0, bx1 - bx0, by1 - by0)
            mapping["boxes"] += 1
            if (px0 < x0 - slack or py0 < y0 - slack
                    or px1 > x1 + slack or py1 > y1 + slack):
                mapping["outside"] += 1


def survey(folder: Path, *, pages: str = "first", dpi: int = 200,
           engines: Optional[OcrEngineCache] = None,
           rows: Optional[List[Dict[str, object]]] = None,
           check_mapping: bool = False,
           policy: Optional[MemoryPolicy] = None) -> Dict[str, object]:
    """Orient the chosen pages of each PDF in *folder*. No names kept.

    Each oriented page's row is appended to *rows* when it is given. With
    *check_mapping*, see :func:`_check_mapping`. *policy* is the memory
    policy, ``MemoryPolicy()`` by default.
    """
    engines = engines if engines is not None else OcrEngineCache()
    policy = policy if policy is not None else MemoryPolicy()
    engines.for_limit(policy.engine_limit)          # the one engine, before any page
    counts: Dict[str, Counter] = {name: Counter() for name in SECTIONS}
    modes: Counter = Counter({mode: 0 for mode in MODES})
    mapping: Counter = Counter({"rotations": 0, "boxes": 0, "outside": 0})
    page_seconds: List[float] = []
    started = time.perf_counter()
    for document, path in enumerate(_pdfs(folder), start=1):
        counts["documents"]["found"] += 1
        try:
            handle = PdfDocumentHandle.open(path)
        except PdfOpenError as exc:
            counts["documents"]["failed"] += 1
            counts["errors"][exc.kind.value] += 1
            continue
        with handle:
            counts["documents"]["opened"] += 1
            chosen = None if pages == "all" else [1][:handle.page_count]
            for page in iter_page_images(handle, dpi=dpi, pages=chosen):
                if isinstance(page, PageError):
                    counts["page_errors"][page.kind.value] += 1
                    continue
                plan = policy.plan(*page.pixels.shape[:2])
                try:
                    result = orient_page(page, engines, limit=policy.engine_limit)
                    if check_mapping:
                        _check_mapping(page, result, engines, mapping, policy)
                except OCRFailed:
                    # Seen on the corpus under memory pressure (oneDNN "could
                    # not create a primitive"): one page, not the whole run.
                    counts["page_errors"]["ocr_failed"] += 1
                    continue
                finally:
                    policy.after_page(engines)
                page_seconds.append(result.orientation_seconds)
                _count(counts, result)
                modes[plan.mode] += 1
                if rows is not None:
                    rows.append({"document": document, **result.as_row(),
                                 **plan.ledger_fields()})
    summary: Dict[str, object] = {name: dict(counts[name]) for name in SECTIONS}
    if check_mapping:
        summary["mapping"] = dict(mapping)
    summary["engines"] = {"built": engines.engines_built, "limits": list(engines.limits),
                          "start_seconds": round(engines.start_seconds, 1)}
    summary["seconds_per_page"] = {
        "mean": round(sum(page_seconds) / len(page_seconds), 3) if page_seconds else None,
        "max": round(max(page_seconds), 3) if page_seconds else None,
    }
    free = available_memory()
    summary["memory"] = {**dict(modes),
                         "estimate_gb": round(policy.estimate_peak_bytes(gliner=True) / 1e9, 1),
                         "available_gb": None if free is None else round(free / 1e9, 1)}
    summary["seconds"] = round(time.perf_counter() - started, 1)
    return summary


def format_summary(summary: Dict[str, object]) -> str:
    lines = []
    for section in SECTIONS:
        values = summary[section]
        lines.append(f"{section}:" + ("" if values else " none"))
        for key, value in sorted(values.items()):
            lines.append(f"  {key:<28}{value:>8,}")
    if "mapping" in summary:
        lines.append("mapping:")
        for key, value in summary["mapping"].items():
            lines.append(f"  {key:<28}{value:>8,}")
    engines = summary["engines"]
    lines.append(f"engines: {engines['built']} built, limits {engines['limits']}, "
                 f"{engines['start_seconds']} s to build")
    memory = summary["memory"]
    lines.append(f"detection: whole {memory['whole']:,}, tiled {memory['tiled']:,} pages")
    available = "unknown" if memory["available_gb"] is None else f"{memory['available_gb']} GB"
    lines.append(f"memory estimate for an image scan: {memory['estimate_gb']} GB "
                 f"(GLiNER included); available now: {available}")
    per_page = summary["seconds_per_page"]
    lines.append(f"orientation seconds per page: mean {per_page['mean']}, "
                 f"max {per_page['max']}")
    lines.append(f"seconds: {summary['seconds']}")
    return "\n".join(lines)


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("folder", type=Path)
    parser.add_argument("--pages", choices=("first", "all"), default="first",
                        help="page 1 of each document (default), or every page")
    parser.add_argument("--dpi", type=int, default=200)
    parser.add_argument("--out", type=Path, default=None,
                        help="write pdf_orient_summary.json here (outside any repository)")
    parser.add_argument("--check-mapping", action="store_true",
                        help="also detect text on each upright copy the scan would read "
                             "and count boxes that map off the page (slow)")
    args = parser.parse_args(argv)

    out = None
    if args.out is not None:
        try:
            out = refuse_if_in_git_repo(args.out, what="PDF orientation summary")
        except OutputInsideRepositoryError as exc:
            print(exc, file=sys.stderr)
            return 2
    if not args.folder.is_dir():
        print("the input is not a folder", file=sys.stderr)
        return 2

    rows: List[Dict[str, object]] = []
    summary = survey(args.folder, pages=args.pages, dpi=args.dpi,
                     engines=OcrEngineCache(), rows=rows,
                     check_mapping=args.check_mapping, policy=MemoryPolicy())
    print(format_summary(summary))
    if out is not None:
        out.mkdir(parents=True, exist_ok=True)
        (out / "pdf_orient_summary.json").write_text(json.dumps(summary, indent=1),
                                                     encoding="utf-8")
        with open(out / "pdf_orient_pages.csv", "w", newline="", encoding="utf-8") as fh:
            if rows:
                writer = csv.DictWriter(fh, fieldnames=list(rows[0]))
                writer.writeheader()
                writer.writerows(rows)
    return 0


if __name__ == "__main__":
    sys.exit(main())
