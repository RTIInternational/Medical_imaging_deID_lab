"""PDF pipeline 3-2: page orientation with the real PaddleOCR (opt-in).

``@pytest.mark.models``: runs only with ``DEID_MODEL_TESTS=1``. The fast
tests in ``test_pdf_orient.py`` check the logic with drawn pages and a fake
reader; only real OCR can say whether real pages come out right. The pages:

* synthetic, full profile: S2's twelve pages (every rotation, a blank page
  and a photo), S3's three (stored turned, ``/Rotate`` turning them back --
  they display upright), S10 (content upside down under ``/Rotate 90``);
* the public corpus: 01 and 09 pages 1-4 (0, 90, 180 and 270 as displayed),
  08 page 4 -- the planning run's one wrong call, which must be flagged and
  keep the right answer among the rotations scanned -- and two pages with
  too little text, 12 p1 and 04 p2.

The expected rotation is the manifest's ``displayed_rotation`` for synthetic
pages and the visual label for the corpus.
"""
from __future__ import annotations

import pytest

pytest.importorskip("pypdfium2")
pytest.importorskip("pypdf")
pytest.importorskip("reportlab")

import pdf_corpus  # noqa: E402
from deid_lab.pdf.document import PdfDocumentHandle  # noqa: E402
from deid_lab.pdf.render import PageImage, iter_page_images  # noqa: E402

pytestmark = pytest.mark.models

#: Corpus pages and their rotation as displayed (visual labels).
CORPUS_PAGES = {
    ("01_cardinal.pdf", 1): 0, ("01_cardinal.pdf", 2): 90,
    ("01_cardinal.pdf", 3): 180, ("01_cardinal.pdf", 4): 270,
    ("09_cropped-rotated-scaled.pdf", 1): 0, ("09_cropped-rotated-scaled.pdf", 2): 90,
    ("09_cropped-rotated-scaled.pdf", 3): 180, ("09_cropped-rotated-scaled.pdf", 4): 270,
}
TOO_LITTLE = [("12_output_with_metadata_pymupdf.pdf", 1), ("04_multipage.pdf", 2)]


@pytest.fixture(scope="module")
def engines():
    import importlib.util

    # Not importorskip: importing paddleocr before torch fails on Windows
    # (WinError 127); OCREngine imports them in the right order.
    if importlib.util.find_spec("paddleocr") is None:
        pytest.skip("PaddleOCR is not installed")
    from deid_lab.pdf.ocr_engines import OcrEngineCache

    return OcrEngineCache()


@pytest.fixture(scope="module")
def full_synth(tmp_path_factory):
    import pdf_synth

    out = tmp_path_factory.mktemp("pdf_synth_full")
    return out, pdf_synth.build_corpus(out, seed=0, profile="full")


def _orient(path, number, engines):
    from deid_lab.pdf.orient import orient_page

    with PdfDocumentHandle.open(path) as handle:
        [page] = list(iter_page_images(handle, pages=[number]))
    assert isinstance(page, PageImage)
    return orient_page(page, engines)


def _synth_pages(manifest, sets):
    for doc in manifest["documents"]:
        if doc["set"] in sets:
            for page in doc["pages"]:
                yield doc["file"], page


def _check_text_page(result, expected):
    assert result.state == "text"
    assert result.rotation == expected, result.as_row()
    assert expected in result.scan_rotations
    if not result.flagged:
        assert result.scan_rotations == (expected,)


class TestSynthetic:
    def test_s2_every_page(self, full_synth, engines):
        folder, manifest = full_synth
        pages = list(_synth_pages(manifest, {"S2"}))
        assert len(pages) == 12
        for file, page in pages:
            result = _orient(folder / file, page["page"], engines)
            if page["kind"] in ("blank", "photo"):
                assert result.state == "no_text", (page["kind"], result.as_row())
                assert result.rotation is None and not result.flagged
                assert result.scan_rotations == (0,)
            else:
                _check_text_page(result, page["displayed_rotation"])

    def test_s3_and_s10(self, full_synth, engines):
        folder, manifest = full_synth
        pages = list(_synth_pages(manifest, {"S3", "S10"}))
        assert [p["displayed_rotation"] for _f, p in pages] == [0, 0, 0, 270]
        for file, page in pages:
            _check_text_page(_orient(folder / file, page["page"], engines),
                             page["displayed_rotation"])


class TestCorpus:
    @pytest.mark.parametrize("name, number", sorted(CORPUS_PAGES))
    def test_each_rotation(self, engines, name, number):
        result = _orient(pdf_corpus.corpus_file(name), number, engines)
        _check_text_page(result, CORPUS_PAGES[(name, number)])

    def test_08_page_4_is_flagged(self, engines):
        """The planning run's one wrong call: a dense form, margin 0.30."""
        result = _orient(pdf_corpus.corpus_file("08_cms1500.pdf"), 4, engines)
        assert result.state == "text"
        assert result.flagged, result.as_row()
        assert 0 in result.scan_rotations

    @pytest.mark.parametrize("name, number", TOO_LITTLE)
    def test_too_little_text(self, engines, name, number):
        result = _orient(pdf_corpus.corpus_file(name), number, engines)
        assert result.state == "too_little_text", result.as_row()
        assert result.flagged and result.reason == "too_little_text"
        assert result.scan_rotations == (0, 90, 180, 270)
