"""PDF pipeline 4b-H: text-layer lines inside a hidden optional-content layer.

pdfium's text page holds the text of a layer that is off (S11, 2026-10-08),
so scan 2 reports it, yet nothing in that layer is drawn: not on screen, not
in the image scan. A reviewer must be able to tell. Each line now carries
``hidden_layer``: True (in a hidden layer), False (shown), None (cannot be
told from the file).

The cases (``tests/pdf_oc_cases.py``) each plant lines under one rule of
optional content. Two checks per case: every line is what the case expects,
and **every decided line agrees with what pdfium actually draws** -- no dark
pixel in a hidden line's box, some in a shown one's -- so the expectations
cannot drift from the renderer.
"""
from __future__ import annotations

import logging

import numpy as np
import pytest

pypdfium2 = pytest.importorskip("pypdfium2")
pytest.importorskip("pypdf")
pytest.importorskip("reportlab")

import pdf_corpus  # noqa: E402
import pdf_oc_cases  # noqa: E402
from deid_lab.pdf.document import PdfDocumentHandle  # noqa: E402
from deid_lab.pdf.optional_content import OptionalContent  # noqa: E402
from deid_lab.pdf.text_layer import (  # noqa: E402
    COLUMN_GAP_EM,
    PageText,
    TextChar,
    build_lines,
    read_text_lines,
    scan_text_layer,
)

SCALE = 2.0
DARK = 160


@pytest.fixture(scope="module")
def synth(tmp_path_factory):
    return pdf_corpus.synth_corpus(tmp_path_factory)


@pytest.fixture(scope="module")
def built():
    return {name: pdf_oc_cases.build(name) for name in pdf_oc_cases.CASES}


def _read(data: bytes):
    with PdfDocumentHandle.open(data) as handle:
        pages = list(read_text_lines(handle))
    assert all(isinstance(p, PageText) for p in pages), pages
    return pages


def _ink(data: bytes):
    """``[(line, dark pixels in its box)]`` for every line of page 1."""
    with PdfDocumentHandle.open(data) as handle:
        (page,) = list(read_text_lines(handle, pages=[1]))
        pdf_page = handle.pdfium[0]
        try:
            image = pdf_page.render(scale=SCALE).to_numpy()[:, :, :3].copy()
        finally:
            pdf_page.close()
    height = image.shape[0]
    out = []
    for line in page.lines:
        x0, y0, x1, y1 = line.box
        crop = image[int(height - y1 * SCALE):int(np.ceil(height - y0 * SCALE)),
                     int(x0 * SCALE):int(np.ceil(x1 * SCALE))]
        out.append((line, int((crop.min(axis=2) < DARK).sum())))
    return out


# ──────────────────────────────────────────────────────────── the cases ──
class TestEveryCase:
    @pytest.mark.parametrize("name", list(pdf_oc_cases.CASES))
    def test_every_line_is_what_the_case_expects(self, built, name):
        data, expected = built[name]
        (page,) = _read(data)
        got = {line.text: line.hidden_layer for line in page.lines}
        assert set(got) == set(expected), name
        for text, want in expected.items():
            assert got[text] is want, (name, text, got[text])

    @pytest.mark.parametrize("name", list(pdf_oc_cases.CASES))
    def test_every_decided_line_agrees_with_the_rendered_page(self, built, name):
        data, _expected = built[name]
        for line, ink in _ink(data):
            if line.hidden_layer is True:
                assert ink == 0, (name, line.text, ink)
            elif line.hidden_layer is False:
                assert ink > 100, (name, line.text, ink)

    def test_the_cases_cover_each_answer(self, built):
        """35 cases on 2026-10-13: 33 hidden lines, 65 shown, 6 unknown."""
        answers = [want for _data, expected in built.values() for want in expected.values()]
        assert len(built) >= 35
        assert answers.count(True) >= 33
        assert answers.count(False) >= 65
        assert answers.count(None) >= 6

    def test_unknown_is_never_a_guess(self, built):
        """Same-named twins: one is drawn and one is not, so either answer
        would be wrong for one of them."""
        inks = {line.text: ink for line, ink in _ink(built["same_name"][0])}
        assert inks["Twin one Alan Price"] > 100 and inks["Twin two Bea Price"] == 0
        inks = {line.text: ink for line, ink in _ink(built["ocmd_look_alike"][0])}
        assert inks["Look alike AnyOn Linda Diaz"] > 100
        assert inks["Look alike AllOn Mary Blake"] == 0


class TestS11:
    def test_the_hidden_line_is_marked_and_the_visible_one_is_not(self, synth):
        doc = next(d for d in synth[1]["documents"] if d["file"] == "s11_hidden_layer.pdf")
        items = {p["layer"]: p["text"] for p in doc["pages"][0]["planted"]}
        data = (synth[0] / "s11_hidden_layer.pdf").read_bytes()
        (page,) = _read(data)
        hidden = [line for line in page.lines if items["hidden_layer"] in line.text]
        shown = [line for line in page.lines if items["text_layer"] in line.text]
        assert [line.hidden_layer for line in hidden] == [True]
        assert [line.hidden_layer for line in shown] == [False]
        assert all(ink == 0 for line, ink in _ink(data) if line.hidden_layer)


# ───────────────────────────────────────────────────── lines never mix ──
class TestLinesNeverMix:
    @staticmethod
    def _chars(pieces):
        """``[(text, x, hidden)]`` on one baseline, 5 pt per glyph."""
        chars, index = [], 0
        for text, x, hidden in pieces:
            for ch in text:
                chars.append(TextChar(ch, x, 700.0, (x, 698.0, x + 5.0, 709.0), 0.0, 11.0,
                                      False, index, hidden))
                x += 5.0
                index += 1
        return chars

    def test_hidden_shown_and_unknown_text_on_one_baseline_are_three_lines(self):
        chars = self._chars([("Name: ", 72.0, False), ("Linda ", 102.0, True),
                             ("Ross", 132.0, None), ("DOB", 104.0, False)])
        lines = build_lines(chars, column_gap_em=COLUMN_GAP_EM)
        got = {line.text: line.hidden_layer for line in lines}
        assert got == {"Name: DOB": False, "Linda": True, "Ross": None}

    def test_a_char_defaults_to_shown_and_so_does_its_line(self):
        char = TextChar("A", 72.0, 700.0, (72.0, 698.0, 77.0, 709.0), 0.0, 11.0)
        assert char.hidden_layer is False
        (line,) = build_lines([char], column_gap_em=COLUMN_GAP_EM)
        assert line.hidden_layer is False


# ──────────────────────────────────────────────── fast path and failures ──
class TestFastPath:
    def test_a_page_with_nothing_optional_reads_no_mark(self, built, monkeypatch):
        import pypdfium2.raw as pdfium_c

        calls = []
        real = pdfium_c.FPDFPageObj_CountMarks
        monkeypatch.setattr(pdfium_c, "FPDFPageObj_CountMarks",
                            lambda obj: calls.append(1) or real(obj))
        (page,) = _read(built["no_layers"][0])
        assert {line.hidden_layer for line in page.lines} == {False}
        assert calls == []
        (page,) = _read(built["off_list"][0])
        assert calls                                           # the slow path does read them

    def test_without_ocproperties_a_group_can_still_hide(self, built):
        """pdfium applies a group's own View usage with no /OCProperties
        at all, so "no /OCProperties" is not a fast path; "no /Properties
        and no form /OC on the page" is."""
        data, expected = built["usage_without_properties"]
        with PdfDocumentHandle.open(data) as handle:
            assert OptionalContent.read(handle).present is False
        (page,) = _read(data)
        assert {line.text: line.hidden_layer for line in page.lines} == expected


#: With pypdf unable to read the file (METADATA_UNREADABLE) nothing can be
#: matched: text under an OC mark or inside a form is unknown, the rest shown.
UNREADABLE = {
    "off_list": {pdf_oc_cases.VISIBLE: False, "Layer on line Linda Castellano": None,
                 "Layer off line Mary Jones": None},
    "form_marks": {pdf_oc_cases.VISIBLE: False, "Mark inside form Paul Price": None,
                   "Form inside mark Karen Ross": None, "Plain form Omar Smith": None},
    "no_layers": {pdf_oc_cases.VISIBLE: False, "Plain line Karen Smith": False},
}


class TestWhenPypdfCannotRead:
    @pytest.mark.parametrize("name", list(UNREADABLE))
    def test_marked_or_form_text_is_unknown_and_the_rest_shown(self, built, name):
        cut = pdf_corpus.tail_cut(built[name][0])
        with PdfDocumentHandle.open(cut) as handle:
            assert handle.pypdf is None
            (page,) = list(read_text_lines(handle))
        got = {line.text: line.hidden_layer for line in page.lines}
        assert got == UNREADABLE[name]


# ─────────────────────────────────────────────────────────── the scan ──
class TestScanRows:
    def test_each_row_says_whether_its_line_is_hidden(self, synth):
        from deid_lab.redaction.ocr_pii import PIIDetector
        from test_find_pii import StubGliner

        doc = next(d for d in synth[1]["documents"] if d["file"] == "s11_hidden_layer.pdf")
        items = {p["layer"]: p["text"] for p in doc["pages"][0]["planted"]}
        detector = PIIDetector(use_gliner=False)
        detector.model, detector.use_gliner = StubGliner(names=list(items.values())), True
        with PdfDocumentHandle.open((synth[0] / "s11_hidden_layer.pdf").read_bytes()) as handle:
            result = scan_text_layer(handle, detector)
        by_value = {r["matched"]: r["hidden_layer"] for r in result.rows}
        assert by_value[items["hidden_layer"]] is True
        assert by_value[items["text_layer"]] is False
        assert result.read_counts["hidden_layer_lines"] == 1
        assert result.read_counts["hidden_layer_unknown_lines"] == 0

    def test_unknown_lines_are_counted(self, built):
        from deid_lab.redaction.ocr_pii import PIIDetector

        with PdfDocumentHandle.open(built["same_name"][0]) as handle:
            result = scan_text_layer(handle, PIIDetector(use_gliner=False))
        assert result.read_counts["hidden_layer_lines"] == 0
        assert result.read_counts["hidden_layer_unknown_lines"] == 2

    def test_reading_logs_no_text(self, built, caplog, capsys):
        with caplog.at_level(logging.DEBUG):
            for data, _expected in built.values():
                _read(data)
        out = capsys.readouterr()
        assert out.out == "" and out.err == ""
        assert "Price" not in caplog.text and "Robert" not in caplog.text


# ──────────────────────────────────────────────────────────── the corpus ──
class TestCorpus:
    def test_no_line_of_the_corpus_is_hidden_or_unknown(self):
        """No corpus file has optional content; 07 and 08 carry other marks
        (Artifact, Figure, Span) that must not count."""
        root = pdf_corpus.corpus_dir()
        if root is None:
            pytest.skip("the public PDF corpus is not on this machine")
        lines, files = 0, 0
        for path in sorted(root.glob("*.pdf")):
            try:
                handle = PdfDocumentHandle.open(path)
            except Exception:  # noqa: BLE001 -- files that will not open are not this test's
                continue
            with handle:
                files += 1
                for page in read_text_lines(handle):
                    if isinstance(page, PageText):
                        for line in page.lines:
                            lines += 1
                            assert line.hidden_layer is False, (path.name, page.page_number)
        assert files >= 14 and lines > 1500
