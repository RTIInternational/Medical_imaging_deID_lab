"""Where the public PDF test corpus is, for the tests that use it.

The 15 public PDFs (``SOURCES.md`` lists each one's URL, licence and SHA-256)
live outside every repository on purpose: the private repo tracks the whole
tree it sits in, and a public clone must never carry them. So a test that
needs one finds the folder, or skips.

``DEID_PDF_CORPUS`` names the folder explicitly. Otherwise the first
``deid_pdf_samples`` folder beside any parent of this file is used -- on the
development machine that is ``Documents/deid_pdf_samples`` for both the main
checkout and a worktree under ``.claude/worktrees/``. Never the user's name in
a path.
"""
from __future__ import annotations

import os
from pathlib import Path
from typing import Optional

import pytest

FOLDER = "deid_pdf_samples"


def corpus_dir() -> Optional[Path]:
    named = os.environ.get("DEID_PDF_CORPUS")
    if named:
        path = Path(named)
        return path if path.is_dir() else None
    for parent in Path(__file__).resolve().parents:
        candidate = parent / FOLDER
        if (candidate / "SOURCES.md").is_file():
            return candidate
    return None


def corpus_file(name: str) -> Path:
    """The corpus file *name*, or skip the test."""
    root = corpus_dir()
    if root is None:
        pytest.skip("the public PDF corpus is not on this machine")
    path = root / name
    if not path.is_file():
        pytest.skip(f"corpus file {name} is missing")
    return path


_SYNTH: dict = {}


def synth_corpus(tmp_path_factory, seed: int = 0):
    """``(folder, manifest)`` of the small synthetic set, built once per session.

    Several test modules read the same files; building them once keeps the
    suite fast. Tests must treat the folder as read-only -- copy a file before
    changing or deleting it.
    """
    if seed not in _SYNTH:
        import pdf_synth

        out = tmp_path_factory.mktemp(f"pdf_synth_{seed}")
        _SYNTH[seed] = (out, pdf_synth.build_corpus(out, seed=seed, profile="small"))
    return _SYNTH[seed]


# ─────────────────────────────────────────────── damaged copies of a PDF ──
# Each takes the bytes of a valid synthetic PDF and returns a damaged copy,
# made the way the 2b probes made them.

def count_tamper(data: bytes, real: int, claimed: int) -> bytes:
    """The page tree claims *claimed* pages where there are *real*.

    Probed: pdfium believes ``/Count`` (5 pages, the last two fail to load);
    pypdf walks the kids (3 pages).
    """
    old, new = f"/Count {real}".encode(), f"/Count {claimed}".encode()
    assert data.count(old) == 1, "expected exactly one /Count to tamper with"
    return data.replace(old, new)


def bad_startxref(data: bytes, shift: int = 7) -> bytes:
    """``startxref`` points a few bytes off. Both libraries repair it."""
    import re

    match = list(re.finditer(rb"startxref\s+(\d+)", data))[-1]
    return data[: match.start(1)] + str(int(match.group(1)) + shift).encode() + data[match.end(1):]


def tail_cut(data: bytes) -> bytes:
    """The file ends just before its last ``startxref``: no offset, no ``%%EOF``.

    Probed: pdfium finds the trailer, rebuilds and opens it; pypdf fails in
    both modes. (The 2b plan called this "xref and trailer removed". It was
    made by cutting at the last ``xref`` -- which is the one inside
    ``startxref`` -- so the table and trailer were in fact still there.)
    """
    at = data.rfind(b"startxref")
    assert at > 0 and b"trailer" in data[:at]
    return data[:at]


def xref_and_trailer_cut(data: bytes) -> bytes:
    """The cross-reference table and the trailer really are gone.

    Probed: pdfium cannot find the catalogue without a trailer (error 3), and
    pypdf fails too -- so this one is CORRUPT.
    """
    at = data.rfind(b"\nxref")
    assert at > 0
    return data[: at + 1]


# ─────────────────────────────────────────────── page-tree inheritance ──
INHERITED_MEDIABOX = [0, 0, 500, 700]
INHERITED_CROPBOX = [20, 30, 420, 630]
INHERITED_ROTATE = 90


def inherited_boxes_pdf(pages: int = 2) -> bytes:
    """MediaBox, CropBox and /Rotate set only on the Pages node.

    Probed: pdfium's ``get_mediabox()`` / ``get_cropbox()`` do not inherit --
    with the default ``fallback_ok=True`` they return US letter
    ``(0, 0, 612, 792)``, which is silently wrong; with ``fallback_ok=False``,
    ``None``. ``get_bbox()``, ``get_rotation()``, ``get_size()``, rendering and
    pypdf all inherit.
    """
    import io

    from pypdf import PdfReader, PdfWriter
    from pypdf.generic import NameObject, NumberObject, RectangleObject
    from reportlab.pdfgen import canvas

    buf = io.BytesIO()
    c = canvas.Canvas(buf, pagesize=(300, 300), invariant=1)
    for i in range(pages):
        c.drawString(150, 400, f"inherited page {i + 1}")
        c.rect(40, 50, 360, 560)
        c.showPage()
    c.save()
    writer = PdfWriter(clone_from=PdfReader(io.BytesIO(buf.getvalue())))
    node = writer._root_object["/Pages"].get_object()
    node[NameObject("/MediaBox")] = RectangleObject(INHERITED_MEDIABOX)
    node[NameObject("/CropBox")] = RectangleObject(INHERITED_CROPBOX)
    node[NameObject("/Rotate")] = NumberObject(INHERITED_ROTATE)
    for page in writer.pages:
        for key in ("/MediaBox", "/CropBox", "/Rotate"):
            if key in page:
                del page[NameObject(key)]
    out = io.BytesIO()
    writer.write(out)
    data = out.getvalue()
    assert data.count(b"/MediaBox") == 1 and data.count(b"/Rotate") == 1
    return data


def corpus_inventory() -> dict:
    """``{file name: page count}`` read from ``SOURCES.md``'s table, or skip."""
    root = corpus_dir()
    if root is None:
        pytest.skip("the public PDF corpus is not on this machine")
    counts = {}
    for line in (root / "SOURCES.md").read_text(encoding="utf-8").splitlines():
        cells = [c.strip() for c in line.strip().strip("|").split("|")]
        if len(cells) > 2 and cells[0].startswith("`") and cells[0].endswith(".pdf`"):
            counts[cells[0].strip("`")] = int(cells[1])
    return counts
