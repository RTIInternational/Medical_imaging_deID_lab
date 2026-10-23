"""PDF pipeline 4b-4: scan 1 with the real PaddleOCR and GLiNER (opt-in).

``@pytest.mark.models``: runs only with ``DEID_MODEL_TESTS=1``. The binding
acceptance check for the image scan (operator, 2026-10-16):

* **every planted item** on the page images of S1, S2, S3, S7 and S10
  (synthetic, full profile -- names, dates of birth, MRNs, study IDs,
  phones, addresses and SSNs; small print down to 6 pt; every rotation,
  ``/Rotate``, an offset crop box) is flagged: a finding whose box, in PDF
  points, holds the item's centre and whose matched text shares at least
  four characters with it (all of it, when shorter);
* S2's blank page is ``no_text`` and its photo page ``ink_no_text``;
* CMS-1500 (corpus 08) page 4 -- the one page orientation reads the wrong
  way and flags -- is scanned at two rotations, with no finding reported
  twice at one place;
* corpus 04 page 2 (6000 x 6000 px) is tiled and reads at least four of
  its five large words.

The numeric table (lean rule against every string) is in
``test_pii_threads.py``.
"""
from __future__ import annotations

import difflib
import re
from collections import Counter

import pytest

pytest.importorskip("pypdfium2")
pytest.importorskip("pypdf")
pytest.importorskip("reportlab")

import pdf_corpus  # noqa: E402
from deid_lab.pdf.document import PdfDocumentHandle  # noqa: E402
from deid_lab.pdf.geometry import PageGeometry  # noqa: E402
from deid_lab.pdf.render import PageImage, iter_page_images  # noqa: E402

pytestmark = pytest.mark.models

#: Corpus 04 page 2's words (4b-M acceptance): four of five is the bar.
P04_WORDS = Counter({"9000x9000": 1, "pixels": 1, "300": 1, "DPI": 1, "megapixels": 1})


@pytest.fixture(scope="module")
def engines():
    import importlib.util

    # Not importorskip: importing paddleocr before torch fails on Windows.
    if importlib.util.find_spec("paddleocr") is None:
        pytest.skip("PaddleOCR is not installed")
    from deid_lab.pdf.ocr_engines import OcrEngineCache

    return OcrEngineCache()


@pytest.fixture(scope="module")
def detector():
    from deid_lab.redaction.ocr_pii import PIIDetector

    found = PIIDetector(torch_threads=6)
    if found.model is None:
        pytest.fail("GLiNER did not load")
    return found


@pytest.fixture(scope="module")
def full_synth(tmp_path_factory):
    import pdf_synth

    out = tmp_path_factory.mktemp("pdf_synth_full_4b4")
    return out, pdf_synth.build_corpus(out, seed=0, profile="full")


def _key(text):
    return re.sub(r"\W+", "", text or "").casefold()


def _shares(matched, value):
    """At least four characters in a row in common -- all of *value* when shorter."""
    a, b = _key(matched), _key(value)
    if not a or not b:
        return False
    match = difflib.SequenceMatcher(None, a, b).find_longest_match(0, len(a), 0, len(b))
    return match.size >= min(4, len(b))


def _planted(entry, page: PageImage):
    """``(item, box in PDF points)`` for each planted item on the page image."""
    rotation = entry["displayed_rotation"]
    g = page.geometry
    reference = PageGeometry(g.visible_box, g.rotate, 612, 792, (360 - rotation) % 360)
    for item in entry["planted"]:
        if item.get("layer", "image") != "image" or item["kind"] == "decoy":
            continue
        if "bbox_user_pt" in item:
            yield item, tuple(item["bbox_user_pt"])
        else:
            x0, top, x1, bottom = item["bbox_pt"]
            yield item, reference.box_to_points(x0, top, x1 - x0, bottom - top)


def _flagged(item, box, rows):
    cx, cy = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
    return any(r["x0"] - 2 <= cx <= r["x1"] + 2 and r["y0"] - 2 <= cy <= r["y1"] + 2
               and _shares(r["matched"], item["text"]) for r in rows)


def _scan(path, numbers, engines, detector, **kwargs):
    from deid_lab.pdf.image_scan import scan_image

    with PdfDocumentHandle.open(path) as handle:
        pages = {p.page_number: p for p in iter_page_images(handle, pages=numbers)}
        result = scan_image(handle, detector, engines, pages=numbers, **kwargs)
    return result, pages


def _check_set(set_name, full_synth, engines, detector):
    folder, manifest = full_synth
    [doc] = [d for d in manifest["documents"] if d["set"] == set_name]
    numbers = [e["page"] for e in doc["pages"]]
    result, pages = _scan(folder / doc["file"], numbers, engines, detector)
    assert result.errors == ()
    missed, planted = [], 0
    for entry in doc["pages"]:
        rows = [r for r in result.rows if r["page_number"] == entry["page"]
                and r["label"] is not None]
        for item, box in _planted(entry, pages[entry["page"]]):
            planted += 1
            if not _flagged(item, box, rows):
                missed.append((entry["page"], item["kind"], item.get("font_pt")))
    return result, planted, missed


@pytest.mark.parametrize("set_name, expected", [("S1", 11), ("S3", 33), ("S7", 15),
                                                ("S10", 11)])
def test_every_planted_item_is_flagged(set_name, expected, full_synth, engines, detector):
    _result, planted, missed = _check_set(set_name, full_synth, engines, detector)
    assert planted == expected
    assert missed == [], missed


def test_s2_every_item_and_the_blank_and_photo_pages(full_synth, engines, detector):
    """Twelve pages: every rotation, a blank page and a photo."""
    folder, manifest = full_synth
    [doc] = [d for d in manifest["documents"] if d["set"] == "S2"]
    result, planted, missed = _check_set("S2", full_synth, engines, detector)
    assert planted == 11 * sum(e["kind"] == "form" for e in doc["pages"])
    assert missed == [], missed
    states = {p["page_number"]: p for p in result.pages}
    for entry in doc["pages"]:
        page = states[entry["page"]]
        if entry["kind"] == "blank":
            assert (page["image_state"], page["clean"]) == ("no_text", True), page
        elif entry["kind"] == "photo":
            assert page["image_state"] == "ink_no_text" and page["clean"] is False, page
        else:
            assert page["image_state"] == "text"
            assert str(entry["displayed_rotation"]) in page["rotations_scanned"].split(";")


def _overlap_of_smaller(a, b):
    w = min(a[2], b[2]) - max(a[0], b[0])
    h = min(a[3], b[3]) - max(a[1], b[1])
    if w <= 0 or h <= 0:
        return 0.0
    return w * h / min((a[2] - a[0]) * (a[3] - a[1]), (b[2] - b[0]) * (b[3] - b[1]))


def test_cms1500_page_4_two_rotations_no_finding_twice(engines, detector):
    """Orientation's one wrong call (read 180 degrees out, flagged): both
    rotations are read, and a line read at both is one box -- so no
    finding is reported twice at one place."""
    result, _pages = _scan(pdf_corpus.corpus_file("08_cms1500.pdf"), [4], engines, detector)
    [page] = [p for p in result.pages if p["page_number"] == 4]
    assert page["flagged"] is True
    assert len(page["rotations_scanned"].split(";")) == 2
    assert page["merged"] > 0
    rows = [r for r in result.rows if r["page_number"] == 4 and r["label"] is not None]
    assert rows
    boxes = [(r["x0"], r["y0"], r["x1"], r["y1"]) for r in rows]
    twice = [(i, j) for i in range(len(rows)) for j in range(i + 1, len(rows))
             if rows[i]["box_number"] != rows[j]["box_number"]
             and rows[i]["label"] == rows[j]["label"]
             and _key(rows[i]["matched"]) == _key(rows[j]["matched"])
             and _overlap_of_smaller(boxes[i], boxes[j]) >= 0.5]
    assert twice == []


def test_corpus_04_page_2_is_tiled_and_reads_its_words(engines, detector):
    result, _pages = _scan(pdf_corpus.corpus_file("04_multipage.pdf"), [2], engines, detector,
                           detect_all_text=True)
    [page] = [p for p in result.pages if p["page_number"] == 2]
    assert page["det_mode"] == "tiled" and page["tiles"] == 9
    found = Counter(t for r in result.rows for t in re.findall(r"[A-Za-z0-9]{3,}", r["text"]))
    assert sum((found & P04_WORDS).values()) >= 4, found
