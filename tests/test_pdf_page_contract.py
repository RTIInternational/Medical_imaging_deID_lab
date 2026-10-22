"""The page contract every per-page scan of the PDF review keeps.

Approved with the page limit (2026-10-07): each per-page scan takes
``pages``, counting from 1 like ``PageImage.page_number``, ``None`` meaning
every page in order. It is checked up front by ``check_page_numbers``, a page
outside the list is **never loaded**, every row or result carries its page
number, and an empty list gives nothing. The runner builds the per-document
page limit on this; the scans never see the limit itself.

One test, parametrised over the scans, counts pdfium's ``get_page`` calls --
as ``test_pdf_render`` does -- so "never loaded" is measured, not assumed.
Each 4a commit adds its scan to :data:`SCANS`.
"""
from __future__ import annotations

import io

import pytest

pypdfium2 = pytest.importorskip("pypdfium2")
pytest.importorskip("pypdf")
pytest.importorskip("reportlab")

from deid_lab.pdf.document import PdfDocumentHandle  # noqa: E402
from deid_lab.pdf.text_layer import read_text_lines, scan_text_layer  # noqa: E402
from deid_lab.redaction.ocr_pii import PIIDetector  # noqa: E402

PAGES = 4
DETECTOR = PIIDetector(use_gliner=False)


def _document() -> bytes:
    """Four pages, each with a line of text holding an MRN and a sticky note
    naming its page -- so every scan finds something on every page."""
    from pypdf import PdfReader, PdfWriter
    from pypdf.annotations import Text
    from reportlab.pdfgen import canvas

    buf = io.BytesIO()
    c = canvas.Canvas(buf, pagesize=(612, 792), invariant=1)
    for n in range(1, PAGES + 1):
        c.setFont("Helvetica", 10)
        c.drawString(72, 700, f"Text on page {n} MRN 2261884{n}")
        c.showPage()
    c.save()
    writer = PdfWriter(clone_from=PdfReader(io.BytesIO(buf.getvalue())))
    for n in range(1, PAGES + 1):
        writer.add_annotation(n - 1, Text(rect=(400, 700, 420, 720),
                                          text=f"Note on page {n} MRN 2261885{n}"))
    out = io.BytesIO()
    writer.write(out)
    return out.getvalue()


def _text_layer(handle, pages):
    return [r.page_number for r in read_text_lines(handle, pages=pages)]


def _text_layer_scan(handle, pages):
    result = scan_text_layer(handle, DETECTOR, pages=pages)
    assert result.errors == ()
    return [row["page_number"] for row in result.rows]


def _annotation_scan(handle, pages):
    from deid_lab.pdf.annotations import scan_annotations

    result = scan_annotations(handle, DETECTOR, pages=pages)
    assert result.errors == ()
    return [row["page_number"] for row in result.rows]


class _ReadsEveryLine:
    """An OCR engine for the image scan (4b-3): three wide regions on any
    image, each read as an MRN line -- confidently enough that orientation
    stops at 0 degrees -- so every scanned page has rows."""

    REGIONS = [(60.0, 80.0, 400.0, 100.0), (60.0, 120.0, 400.0, 140.0),
               (60.0, 160.0, 400.0, 180.0)]

    def __init__(self, **kwargs):
        pass

    def detect_text_regions(self, image):
        return list(self.REGIONS)

    def detect_text_quads(self, image):
        return [((x0, y0), (x1, y0), (x1, y1), (x0, y1)) for x0, y0, x1, y1 in self.REGIONS]

    def recognize_crops(self, crops):
        return [("Scanned line MRN 22618841", 0.97)] * len(crops)

    def release_workspace(self):
        pass


def _image_scan(handle, pages):
    from deid_lab.pdf.image_scan import scan_image
    from deid_lab.pdf.ocr_engines import OcrEngineCache

    result = scan_image(handle, DETECTOR, OcrEngineCache(factory=_ReadsEveryLine),
                        pages=pages, dpi=72)
    assert result.errors == ()
    return [row["page_number"] for row in result.rows]


#: name -> function(handle, pages) returning the page number of every result,
#: in order. A scan's results must name only listed pages.
SCANS = {
    "read_text_lines": _text_layer,
    "scan_text_layer": _text_layer_scan,
    "scan_annotations": _annotation_scan,
    "scan_image": _image_scan,
}


@pytest.fixture(scope="module")
def document():
    return _document()


@pytest.fixture
def loads(monkeypatch):
    seen = []
    real = pypdfium2.PdfDocument.get_page
    monkeypatch.setattr(pypdfium2.PdfDocument, "get_page",
                        lambda self, i: seen.append(i) or real(self, i))
    return seen


def test_the_metadata_scan_loads_no_page(document, loads):
    """Scan 3 has no ``pages``: it reads the document's own structures, and
    page-level XMP through pypdf's page dictionaries."""
    from deid_lab.pdf.metadata import scan_metadata

    with PdfDocumentHandle.open(document) as handle:
        result = scan_metadata(handle, DETECTOR)
    assert result.read_counts["values"] > 0
    assert loads == []


@pytest.mark.parametrize("scan", sorted(SCANS))
class TestEveryPerPageScan:
    def test_only_listed_pages_are_loaded(self, scan, document, loads):
        with PdfDocumentHandle.open(document) as handle:
            got = SCANS[scan](handle, [3, 1])
        assert sorted(set(loads)) == [0, 2], loads
        assert set(got) == {1, 3}
        assert got == sorted(got, key=[3, 1].index)

    def test_none_is_every_page_in_order(self, scan, document, loads):
        with PdfDocumentHandle.open(document) as handle:
            got = SCANS[scan](handle, None)
        assert sorted(set(loads)) == list(range(PAGES))
        assert sorted(set(got)) == list(range(1, PAGES + 1))
        assert got == sorted(got)

    def test_an_empty_list_is_nothing(self, scan, document, loads):
        with PdfDocumentHandle.open(document) as handle:
            assert SCANS[scan](handle, []) == []
        assert loads == []

    @pytest.mark.parametrize("bad", [[1, 1], [0], [PAGES + 1], [True], [1.0], "12", 3])
    def test_a_bad_list_is_refused_before_any_page_loads(self, scan, bad, document, loads):
        with PdfDocumentHandle.open(document) as handle:
            with pytest.raises(ValueError):
                SCANS[scan](handle, bad)
        assert loads == []
