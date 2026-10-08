"""PDF pipeline 4a-1 -- the text layer, read as lines with positions.

Phase 0 (M3) chose the line as the unit for scan 2: words alone split a phone
number, whole pages bury one name in thousands of words. The plan review then
asked for two things a naive "merge by baseline" gets wrong: two columns
sharing a baseline must not become one line, and text outside the visible
area must be read and marked, not dropped. The planner's probes fixed the
numbers these tests pin: rows within 0.35 em across the text direction, a
space inserted where the gap is over 0.15 em (pdfium's own generated spaces
have no position), a new line where it is over 2.0 em, and the em taken from
the character's loose box -- **not** ``FPDFText_GetFontSize``, which is 1 on
the IRS 1040 because its text matrix carries the size.

Two layers of tests: :func:`build_lines` on hand-made characters, where every
gap and angle is exact, and :func:`read_text_lines` on real PDFs -- the
synthetic S4 and S10, small vector PDFs made here, and two corpus files when
the corpus is on this machine.
"""
from __future__ import annotations

import io
import logging
import math

import pytest

pypdfium2 = pytest.importorskip("pypdfium2")
pytest.importorskip("pypdf")
pytest.importorskip("reportlab")

import pdf_corpus  # noqa: E402
from deid_lab.pdf.document import PdfDocumentHandle, PdfErrorKind  # noqa: E402
from deid_lab.pdf.render import PageError  # noqa: E402
from deid_lab.pdf.text_layer import (  # noqa: E402
    COLUMN_GAP_EM,
    PageText,
    TextChar,
    TextLine,
    build_lines,
    read_text_lines,
)


@pytest.fixture(scope="module")
def synth(tmp_path_factory):
    return pdf_corpus.synth_corpus(tmp_path_factory)


def _open(synth, name):
    return PdfDocumentHandle.open((synth[0] / name).read_bytes())


# ───────────────────────────────────────────── hand-made characters ──
SIZE = 10.0


class _Pen:
    """Lays characters along a direction, the way a content stream would.

    Each glyph is ``0.5 * size`` wide along the direction and spans
    ``-0.2 .. 0.9 * size`` across it, so its em is ``1.1 * size``. Boxes are
    the axis-aligned bounds of the turned glyph, as pdfium's loose boxes are.
    """

    def __init__(self, x, y, size=SIZE, angle=0.0):
        self.x, self.y, self.size, self.angle = x, y, size, angle
        self.index = 0
        self.chars = []

    @property
    def em(self):
        return 1.1 * self.size

    def _step(self):
        a = math.radians(self.angle)
        return math.cos(a), math.sin(a)

    def write(self, text):
        dx, dy = self._step()
        nx, ny = -dy, dx
        adv = 0.5 * self.size
        for ch in text:
            corners = [(self.x + s * dx + t * nx, self.y + s * dy + t * ny)
                       for s in (0.0, adv) for t in (-0.2 * self.size, 0.9 * self.size)]
            xs, ys = zip(*corners)
            self.chars.append(TextChar(ch, self.x, self.y, (min(xs), min(ys), max(xs), max(ys)),
                                       self.angle, self.em, False, self.index))
            self.index += 1
            self.x += adv * dx
            self.y += adv * dy
        return self

    def skip(self, em):
        """Move on by *em* ems without drawing -- a positioned gap."""
        dx, dy = self._step()
        self.x += em * self.em * dx
        self.y += em * self.em * dy
        return self


def _texts(lines):
    return [line.text for line in lines]


class TestOneRow:
    def test_real_spaces_are_kept(self):
        pen = _Pen(72, 700).write("Patient Name: Maria Lopez")
        assert _texts(build_lines(pen.chars, column_gap_em=COLUMN_GAP_EM)) == \
            ["Patient Name: Maria Lopez"]

    def test_a_space_is_inserted_where_words_are_positioned_apart(self):
        """OCR text layers often place each word and draw no space; pdfium's
        generated space then has no position to sort by."""
        pen = _Pen(72, 700).write("Maria").skip(0.3).write("Lopez")
        lines = build_lines(pen.chars, column_gap_em=COLUMN_GAP_EM)
        assert _texts(lines) == ["Maria Lopez"]
        assert lines[0].char_boxes[5] is None              # the inserted space
        assert all(b is not None for i, b in enumerate(lines[0].char_boxes) if i != 5)

    def test_kerning_is_not_a_space(self):
        pen = _Pen(72, 700).write("Mar").skip(0.1).write("ia")
        assert _texts(build_lines(pen.chars, column_gap_em=COLUMN_GAP_EM)) == ["Maria"]

    def test_generated_characters_are_ignored(self):
        """pdfium's generated spaces and line breaks sit at made-up positions."""
        pen = _Pen(72, 700).write("Maria").skip(0.3).write("Lopez")
        junk = [TextChar(" ", 0.0, 0.0, (0.0, 0.0, 0.0, 0.0), 0.0, 0.0, True, 99),
                TextChar("\n", 500.0, 10.0, (500.0, 10.0, 500.0, 10.0), 0.0, 0.0, True, 100)]
        assert _texts(build_lines(pen.chars + junk, column_gap_em=COLUMN_GAP_EM)) == \
            ["Maria Lopez"]

    def test_runs_of_spaces_become_one(self):
        pen = _Pen(72, 700).write("MRN   12345678")
        assert _texts(build_lines(pen.chars, column_gap_em=COLUMN_GAP_EM)) == ["MRN 12345678"]

    def test_leading_and_trailing_spaces_are_dropped(self):
        pen = _Pen(72, 700).write("  DOB 04/05/1966  ")
        assert _texts(build_lines(pen.chars, column_gap_em=COLUMN_GAP_EM)) == ["DOB 04/05/1966"]

    def test_a_row_of_spaces_is_no_line(self):
        pen = _Pen(72, 700).write("    ")
        assert build_lines(pen.chars, column_gap_em=COLUMN_GAP_EM) == []

    def test_nothing_is_no_lines(self):
        assert build_lines([], column_gap_em=COLUMN_GAP_EM) == []


class TestColumns:
    """Two columns on one baseline are two lines. S4-hidden's second column
    sits 10.6 em away; the planner measured 2.0 em as the threshold that cut
    the fewest real entities (9/4/4/4 at 1.5/2/3/5 em)."""

    def test_a_wide_gap_starts_a_new_line(self):
        pen = _Pen(72, 700).write("Patient Name: Maria Lopez").skip(2.5).write("Emergency contact")
        assert _texts(build_lines(pen.chars, column_gap_em=COLUMN_GAP_EM)) == \
            ["Patient Name: Maria Lopez", "Emergency contact"]

    def test_a_gap_under_the_threshold_is_a_space(self):
        pen = _Pen(72, 700).write("Maria").skip(1.5).write("Lopez")
        assert _texts(build_lines(pen.chars, column_gap_em=COLUMN_GAP_EM)) == ["Maria Lopez"]

    @pytest.mark.parametrize("size", [0.5, 1.0, 10.0, 30.0])
    def test_the_gap_is_measured_in_em_not_points(self, size):
        """1.5 em at 30 pt is 45 pt -- still one line; 2.5 em at 0.5 pt is
        1.25 pt -- still two."""
        joined = _Pen(72, 700, size=size).write("Maria").skip(1.5).write("Lopez")
        assert _texts(build_lines(joined.chars, column_gap_em=2.0)) == ["Maria Lopez"]
        split = _Pen(72, 700, size=size).write("Maria").skip(2.5).write("Lopez")
        assert _texts(build_lines(split.chars, column_gap_em=2.0)) == ["Maria", "Lopez"]

    def test_the_threshold_is_the_argument(self):
        pen = _Pen(72, 700).write("Maria").skip(1.5).write("Lopez")
        assert _texts(build_lines(pen.chars, column_gap_em=1.0)) == ["Maria", "Lopez"]

    @pytest.mark.parametrize("bad", [0, -1.0, float("nan"), "2"])
    def test_a_threshold_must_be_a_positive_number(self, bad):
        with pytest.raises(ValueError):
            build_lines([], column_gap_em=bad)

    def test_the_default_is_two_em(self):
        assert COLUMN_GAP_EM == 2.0


class TestRows:
    def test_two_baselines_are_two_lines_in_content_order(self):
        first = _Pen(72, 700).write("Patient Name: Maria Lopez")
        second = _Pen(72, 678).write("DOB: 04/05/1966")
        second.chars = [TextChar(c.text, c.x, c.y, c.box, c.angle, c.em, False, c.index + 100)
                        for c in second.chars]
        lines = build_lines(first.chars + second.chars, column_gap_em=COLUMN_GAP_EM)
        assert _texts(lines) == ["Patient Name: Maria Lopez", "DOB: 04/05/1966"]
        assert [line.line_number for line in lines] == [1, 2]

    def test_a_baseline_jitter_within_tolerance_stays_on_the_row(self):
        pen = _Pen(72, 700).write("Maria")
        pen.y += 0.3 * pen.em                       # 0.3 em up: within 0.35
        pen.write(" Lopez")
        assert _texts(build_lines(pen.chars, column_gap_em=COLUMN_GAP_EM)) == ["Maria Lopez"]

    def test_a_shift_beyond_tolerance_is_another_row(self):
        pen = _Pen(72, 700).write("Maria")
        pen.y += 0.5 * pen.em
        pen.write(" Lopez")
        assert sorted(_texts(build_lines(pen.chars, column_gap_em=COLUMN_GAP_EM))) == \
            ["Lopez", "Maria"]

    def test_characters_are_ordered_by_position_not_by_index(self):
        """A content stream may draw a line's second half first."""
        pen = _Pen(72, 700).write("Maria Lopez")
        reordered = [TextChar(c.text, c.x, c.y, c.box, c.angle, c.em, False, 100 - c.index)
                     for c in pen.chars]
        assert _texts(build_lines(reordered, column_gap_em=COLUMN_GAP_EM)) == ["Maria Lopez"]
        assert _texts(build_lines(list(reversed(reordered)), column_gap_em=COLUMN_GAP_EM)) == \
            ["Maria Lopez"]


class TestDirection:
    def test_skewed_text_is_one_line(self):
        """A scan's OCR layer tilted 2 degrees: one line, read left to right."""
        pen = _Pen(72, 700, angle=2.0).write("Patient Name: Maria Lopez")
        lines = build_lines(pen.chars, column_gap_em=COLUMN_GAP_EM)
        assert _texts(lines) == ["Patient Name: Maria Lopez"]
        assert lines[0].angle == pytest.approx(2.0)

    def test_two_skewed_lines_stay_apart(self):
        a = _Pen(72, 700, angle=2.0).write("Patient Name: Maria Lopez")
        b = _Pen(72 + 22 * math.sin(math.radians(2)), 700 - 22 * math.cos(math.radians(2)),
                 angle=2.0).write("DOB: 04/05/1966")
        b.chars = [TextChar(c.text, c.x, c.y, c.box, c.angle, c.em, False, c.index + 50)
                   for c in b.chars]
        assert _texts(build_lines(a.chars + b.chars, column_gap_em=COLUMN_GAP_EM)) == \
            ["Patient Name: Maria Lopez", "DOB: 04/05/1966"]

    @pytest.mark.parametrize("angle", [90.0, 180.0, 270.0])
    def test_turned_text_reads_along_its_own_direction(self, angle):
        """Read along the text: up the page at 90, right to left at 180 (S10's
        upside-down content), down at 270."""
        pen = _Pen(300, 300, angle=angle).write("Maria").skip(0.3).write("Lopez")
        lines = build_lines(pen.chars, column_gap_em=COLUMN_GAP_EM)
        assert _texts(lines) == ["Maria Lopez"]
        assert lines[0].angle == pytest.approx(angle)

    def test_vertical_text_is_not_one_row_per_character(self):
        """Ignoring the angle puts every character of a vertical line on its
        own "row" -- or, sorted by x, runs a column of labels together."""
        pen = _Pen(300, 300, angle=90.0).write("VERTICAL LABEL")
        assert _texts(build_lines(pen.chars, column_gap_em=COLUMN_GAP_EM)) == ["VERTICAL LABEL"]

    def test_text_at_different_angles_is_never_one_line(self):
        flat = _Pen(300, 300).write("ABC")
        up = _Pen(300 + 1.5 * SIZE, 300, angle=90.0).write("DEF")
        up.chars = [TextChar(c.text, c.x, c.y, c.box, c.angle, c.em, False, c.index + 10)
                    for c in up.chars]
        assert sorted(_texts(build_lines(flat.chars + up.chars, column_gap_em=COLUMN_GAP_EM))) \
            == ["ABC", "DEF"]


class TestWhatALineCarries:
    def test_box_char_boxes_em_and_numbering(self):
        pen = _Pen(72, 700).write("Maria").skip(0.3).write("Lopez")
        (line,) = build_lines(pen.chars, column_gap_em=COLUMN_GAP_EM, page_number=4)
        assert isinstance(line, TextLine)
        assert line.page_number == 4 and line.line_number == 1
        assert len(line.char_boxes) == len(line.text)
        assert line.char_boxes[0] == pen.chars[0].box
        assert line.char_boxes[-1] == pen.chars[-1].box
        x0, y0, x1, y1 = line.box
        assert x0 == pytest.approx(72.0)
        assert x1 == pytest.approx(pen.chars[-1].box[2])
        assert y0 == pytest.approx(700 - 0.2 * SIZE) and y1 == pytest.approx(700 + 0.9 * SIZE)
        assert line.em == pytest.approx(1.1 * SIZE)
        assert line.visible is None                      # no visible box was given

    @pytest.mark.parametrize("x,expected", [(100.0, "inside"), (195.0, "partly"),
                                            (300.0, "outside"), (-80.0, "outside")])
    def test_visibility_against_the_visible_box(self, x, expected):
        pen = _Pen(x, 700).write("MRN 12345678")           # 60 pt wide
        (line,) = build_lines(pen.chars, column_gap_em=COLUMN_GAP_EM,
                              visible_box=(50.0, 50.0, 200.0, 750.0))
        assert line.visible == expected


# ───────────────────────────────────────────────── real PDFs, made here ──
def _vector_pdf(draw, pages=1, pagesize=(612, 792), cropbox=None) -> bytes:
    from reportlab.pdfgen import canvas

    buf = io.BytesIO()
    c = canvas.Canvas(buf, pagesize=pagesize, invariant=1)
    for number in range(1, pages + 1):
        if cropbox:
            c.setCropBox(cropbox)
        draw(c, number)
        c.showPage()
    c.save()
    return buf.getvalue()


def _lines(data: bytes, **kwargs):
    with PdfDocumentHandle.open(data) as handle:
        results = list(read_text_lines(handle, **kwargs))
    assert all(isinstance(r, PageText) for r in results), results
    return results


class TestReadingVectorPdfs:
    def test_a_size_carried_by_the_text_matrix(self):
        """Like the 1040: font size 1, scaled to 9 pt by the text matrix.
        pdfium's font size says 1; the loose box says about 10 pt."""
        def draw(c, _n):
            t = c.beginText()
            t.setTextTransform(9, 0, 0, 9, 72, 700)
            t.setFont("Helvetica", 1)
            t.textOut("Scaled text MRN 12345678")
            c.drawText(t)

        (page,) = _lines(_vector_pdf(draw))
        assert _texts(page.lines) == ["Scaled text MRN 12345678"]
        assert 9.0 <= page.lines[0].em <= 11.0

    def test_text_drawn_up_the_page(self):
        def draw(c, _n):
            c.saveState()
            c.translate(300, 300)
            c.rotate(90)
            c.setFont("Helvetica", 9)
            c.drawString(0, 0, "Patient Maria Lopez")
            c.restoreState()

        (page,) = _lines(_vector_pdf(draw))
        assert _texts(page.lines) == ["Patient Maria Lopez"]
        assert page.lines[0].angle == pytest.approx(90.0)

    def test_visibility_against_the_crop_box(self):
        def draw(c, _n):
            c.setFont("Helvetica", 10)
            c.drawString(150, 400, "Inside the crop")
            c.drawString(60, 300, "Half in half out")
            c.drawString(10, 200, "Beyond it")

        (page,) = _lines(_vector_pdf(draw, cropbox=(100, 100, 500, 700)))
        got = {line.text: line.visible for line in page.lines}
        assert got == {"Inside the crop": "inside", "Half in half out": "partly",
                       "Beyond it": "outside"}
        assert page.visible_box == pytest.approx((100, 100, 500, 700))

    def test_page_numbers_are_the_documents(self):
        def draw(c, n):
            c.setFont("Helvetica", 10)
            c.drawString(72, 700, f"This is page {n}")

        pages = _lines(_vector_pdf(draw, pages=4), pages=[3, 1])
        assert [p.page_number for p in pages] == [3, 1]
        assert [p.lines[0].text for p in pages] == ["This is page 3", "This is page 1"]
        assert all(line.page_number == p.page_number for p in pages for line in p.lines)

    def test_a_threshold_reaches_the_lines(self):
        def draw(c, _n):
            c.setFont("Helvetica", 10)
            c.drawString(72, 700, "Name:")
            c.drawString(72 + 60, 700, "Maria")        # about 2.8 em after "Name:"

        (default,) = _lines(_vector_pdf(draw))
        (wide,) = _lines(_vector_pdf(draw), column_gap_em=5.0)
        assert _texts(default.lines) == ["Name:", "Maria"]
        assert _texts(wide.lines) == ["Name: Maria"]


# ───────────────────────────────────────────────── the synthetic sets ──
def _planted(manifest, name, layer="text_layer"):
    doc = next(d for d in manifest["documents"] if d["file"] == name)
    return [p for p in doc["pages"][0]["planted"] if p["layer"] == layer]


class TestS4:
    @pytest.mark.parametrize("name", ["s4_text_layer.pdf", "s4_hidden_text.pdf"])
    def test_every_planted_item_is_inside_one_line(self, synth, name):
        with _open(synth, name) as handle:
            (page,) = list(read_text_lines(handle))
        texts = _texts(page.lines)
        planted = _planted(synth[1], name)
        assert len(planted) >= 15
        for item in planted:
            assert any(item["text"] in t for t in texts), item["kind"]

    def test_the_hidden_columns_are_separate_lines(self, synth):
        """S4-hidden draws "Emergency contact: <name>" on the same baseline as
        "Patient Name: <name>", 10.6 em to its right."""
        with _open(synth, "s4_hidden_text.pdf") as handle:
            (page,) = list(read_text_lines(handle))
        items = _planted(synth[1], "s4_hidden_text.pdf")
        contact = next(p for p in items if p.get("text_layer_only") and p["kind"] == "name")
        phone = next(p for p in items if p.get("text_layer_only") and p["kind"] == "phone")
        patient = next(p for p in items if p["kind"] == "name")
        texts = _texts(page.lines)
        assert f"Emergency contact: {contact['text']}" in texts
        assert f"Contact phone: {phone['text']}" in texts
        assert f"Patient Name: {patient['text']}" in texts
        assert not any(contact["text"] in t and patient["text"] in t for t in texts)

    def test_every_line_is_inside_the_page(self, synth):
        with _open(synth, "s4_text_layer.pdf") as handle:
            (page,) = list(read_text_lines(handle))
        assert {line.visible for line in page.lines} == {"inside"}
        assert all(line.angle == 0.0 for line in page.lines)

    def test_an_image_only_page_has_no_lines(self, synth):
        with _open(synth, "s1_baseline.pdf") as handle:
            (page,) = list(read_text_lines(handle))
        assert page.lines == () and page.page_number == 1


class TestS10:
    """S10: the content upside down inside a larger, cropped, /Rotate 90 page,
    with every planted item's box in user space in the manifest."""

    def test_line_boxes_match_the_manifest(self, synth):
        with _open(synth, "s10_rotate_crop_content.pdf") as handle:
            (page,) = list(read_text_lines(handle))
        items = _planted(synth[1], "s10_rotate_crop_content.pdf")
        assert len(items) >= 15
        for item in items:
            want = item["bbox_user_pt"]
            found = []                      # a name is on two lines; take the nearer
            for line in page.lines:
                at = line.text.find(item["text"])
                while at >= 0:
                    boxes = [b for b in line.char_boxes[at:at + len(item["text"])]
                             if b is not None]
                    got = (min(b[0] for b in boxes), min(b[1] for b in boxes),
                           max(b[2] for b in boxes), max(b[3] for b in boxes))
                    found.append((abs(got[0] - want[0]) + abs(got[1] - want[1]), line, got))
                    at = line.text.find(item["text"], at + 1)
            assert found, item["kind"]
            _distance, line, got = min(found, key=lambda f: f[0])
            # x: advance widths, exact. y: pdfium's loose box is the font's
            # bounding box, a little taller than reportlab's ascent/descent.
            assert got[0] == pytest.approx(want[0], abs=0.05), item["kind"]
            assert got[2] == pytest.approx(want[2], abs=0.05), item["kind"]
            assert abs(got[1] - want[1]) < 0.3 * item["font_pt"], item["kind"]
            assert abs(got[3] - want[3]) < 0.3 * item["font_pt"], item["kind"]
            lx0, ly0, lx1, ly1 = line.box
            assert lx0 <= got[0] and got[2] <= lx1 and ly0 <= got[1] and got[3] <= ly1
            assert line.angle == pytest.approx(180.0)
            assert line.visible == "inside"


# ───────────────────────────────────────────────────────── page errors ──
class TestAPageErrorNeverEndsTheDocument:
    def _three_pages(self):
        def draw(c, n):
            c.setFont("Helvetica", 10)
            c.drawString(72, 700, f"Page {n} text")
        return _vector_pdf(draw, pages=3)

    def test_a_page_that_will_not_load(self, monkeypatch):
        real = pypdfium2.PdfDocument.get_page

        def get_page(self, i):
            if i == 1:
                raise pypdfium2.PdfiumError("Failed to load page.")
            return real(self, i)

        monkeypatch.setattr(pypdfium2.PdfDocument, "get_page", get_page)
        with PdfDocumentHandle.open(self._three_pages()) as handle:
            results = list(read_text_lines(handle))
        assert [type(r) for r in results] == [PageText, PageError, PageText]
        assert results[1].page_number == 2
        assert results[1].kind is PdfErrorKind.PAGE_LOAD_FAILED
        assert results[1].detail
        assert results[2].lines[0].text == "Page 3 text"

    def test_a_text_page_that_will_not_load(self, monkeypatch):
        real = pypdfium2.PdfPage.get_textpage
        calls = []

        def get_textpage(self):
            calls.append(1)
            if len(calls) == 2:
                raise pypdfium2.PdfiumError("Failed to load text page.")
            return real(self)

        monkeypatch.setattr(pypdfium2.PdfPage, "get_textpage", get_textpage)
        with PdfDocumentHandle.open(self._three_pages()) as handle:
            results = list(read_text_lines(handle))
        assert [type(r) for r in results] == [PageText, PageError, PageText]
        assert results[1].kind is PdfErrorKind.PAGE_LOAD_FAILED
        assert "text" in results[1].detail

    def test_pages_are_closed_even_when_reading_fails(self, monkeypatch):
        closed = []
        real_get_page = pypdfium2.PdfDocument.get_page

        def get_page(self, i):
            page = real_get_page(self, i)
            real_close = page.close
            page.close = lambda *a, **k: (closed.append(i), real_close(*a, **k))[1]
            return page

        def boom(self):
            raise pypdfium2.PdfiumError("no text page")

        monkeypatch.setattr(pypdfium2.PdfDocument, "get_page", get_page)
        monkeypatch.setattr(pypdfium2.PdfPage, "get_textpage", boom)
        with PdfDocumentHandle.open(self._three_pages()) as handle:
            assert all(isinstance(r, PageError) for r in read_text_lines(handle))
        assert closed == [0, 1, 2]


class TestArguments:
    def test_checked_before_anything_is_read(self, synth, monkeypatch):
        loads = []
        real = pypdfium2.PdfDocument.get_page
        monkeypatch.setattr(pypdfium2.PdfDocument, "get_page",
                            lambda self, i: loads.append(i) or real(self, i))
        with _open(synth, "s2_mixed_rotation.pdf") as handle:
            for bad in ([1, 1], [0], [True], "12", [1.5]):
                with pytest.raises(ValueError):
                    read_text_lines(handle, pages=bad)
            with pytest.raises(ValueError):
                read_text_lines(handle, column_gap_em=0)
        assert loads == []

    def test_a_closed_document_is_refused(self, synth):
        handle = _open(synth, "s1_baseline.pdf")
        handle.close()
        with pytest.raises(ValueError):
            read_text_lines(handle)


class TestQuiet:
    def test_reading_prints_nothing_and_logs_no_text(self, synth, capsys, caplog):
        with caplog.at_level(logging.DEBUG):
            with _open(synth, "s4_hidden_text.pdf") as handle:
                list(read_text_lines(handle))
        out = capsys.readouterr()
        assert out.out == "" and out.err == ""
        for item in _planted(synth[1], "s4_hidden_text.pdf"):
            assert item["text"] not in caplog.text


# ──────────────────────────────────────────────────────────── the corpus ──
class TestCorpus:
    def test_09_text_outside_the_visible_box_is_read_and_marked(self):
        """Corpus 09 page 1 has text from x=30 to x=601 under a crop box from
        132 to 516. The planner counted 160 characters wholly outside the
        visible box across the four pages; every one is read, on a line
        marked outside or partly."""
        path = pdf_corpus.corpus_file("09_cropped-rotated-scaled.pdf")
        with PdfDocumentHandle.open(path) as handle:
            pages = list(read_text_lines(handle))
        assert all(isinstance(p, PageText) for p in pages) and len(pages) == 4
        outside_chars = 0
        marks = set()
        for page in pages:
            vx0, vy0, vx1, vy1 = page.visible_box
            for line in page.lines:
                for ch, box in zip(line.text, line.char_boxes):
                    if box is None or ch.isspace():
                        continue
                    if box[2] < vx0 or box[0] > vx1 or box[3] < vy0 or box[1] > vy1:
                        outside_chars += 1
                        marks.add(line.visible)
        assert outside_chars == 160
        assert marks <= {"outside", "partly"} and "outside" in marks
        assert sum(line.visible == "inside" for p in pages for line in p.lines) > 0

    def test_1040_page_1_line_count(self):
        """The 1040 sets its size in the text matrix (font size 1). With the
        em taken from the font size every word gap would look like a column
        and the page would shatter into hundreds more lines."""
        path = pdf_corpus.corpus_file("07_f1040.pdf")
        with PdfDocumentHandle.open(path) as handle:
            (page,) = list(read_text_lines(handle, pages=[1]))
        assert LINES_1040_P1[0] <= len(page.lines) <= LINES_1040_P1[1]
        assert min(line.em for line in page.lines) > 3.0
        assert any("Your first name and middle initial" in line.text for line in page.lines)


#: Measured with this module on 2026-10-08: 182 lines. Bounds +-10%.
LINES_1040_P1 = (164, 200)
