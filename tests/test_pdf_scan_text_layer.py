"""PDF pipeline 4a-2: scan 2 -- the text layer checked for PII, line by line.

``scan_text_layer`` reads each listed page's lines (4a-1), checks every line
of the document in one ``find_pii_many`` call (identical lines once), and
returns a :class:`~deid_lab.pdf.scan.ScanResult`: one row per finding --
every GLiNER entity and every pattern match, never one label per line --
with the line's position and the **matched text's own box**, plus the
errors: page errors, and GLINER_FAILED wherever the model failed, so a page
read by the patterns alone is never reported as fully scanned.

A stub stands in for GLiNER; the real model runs in the ``models`` tests.
"""
from __future__ import annotations

import io
import logging

import pytest

pypdfium2 = pytest.importorskip("pypdfium2")
pytest.importorskip("pypdf")
pytest.importorskip("reportlab")

import pdf_corpus  # noqa: E402
from deid_lab.pdf.document import PdfDocumentHandle, PdfErrorKind  # noqa: E402
from deid_lab.pdf.scan import GLINER_FAILED, ScanError, ScanResult  # noqa: E402
from deid_lab.pdf.text_layer import TEXT_LAYER_COLUMNS, scan_text_layer  # noqa: E402
from deid_lab.redaction.ocr_pii import PIIDetector  # noqa: E402
from test_find_pii import StubGliner  # noqa: E402


@pytest.fixture(scope="module")
def synth(tmp_path_factory):
    return pdf_corpus.synth_corpus(tmp_path_factory)


def _open(synth, name):
    return PdfDocumentHandle.open((synth[0] / name).read_bytes())


def _planted(synth, name):
    doc = next(d for d in synth[1]["documents"] if d["file"] == name)
    return [p for p in doc["pages"][0]["planted"] if p["layer"] == "text_layer"]


def _names(synth, name):
    return sorted({p["text"] for p in _planted(synth, name) if p["kind"] == "name"})


def _detector(model=None, **kwargs):
    d = PIIDetector(use_gliner=False, **kwargs)
    if model is not None:
        d.model, d.use_gliner = model, True
    return d


def _user_box(item):
    """The manifest's upright box ``[x0, top, x1, bottom]`` on an upright
    letter page, in user space."""
    x0, top, x1, bottom = item["bbox_pt"]
    return (x0, 792 - bottom, x1, 792 - top)


class TestRows:
    def test_the_columns(self):
        assert TEXT_LAYER_COLUMNS == (
            "page_number", "line_number", "text", "x0", "y0", "x1", "y1", "visible",
            "hidden_layer", "angle", "em_pt", "label", "source", "start", "end", "matched", "score", "mx0", "my0",
            "mx1", "my1", "chunked")

    def test_every_planted_item_is_found_on_s4_hidden(self, synth):
        name = "s4_hidden_text.pdf"
        d = _detector(StubGliner(names=_names(synth, name)))
        with _open(synth, name) as handle:
            result = scan_text_layer(handle, d)
        assert isinstance(result, ScanResult) and result.errors == ()
        assert all(tuple(row) == TEXT_LAYER_COLUMNS for row in result.rows)
        for item in _planted(synth, name):
            if item["kind"] == "decoy":
                continue
            hits = [r for r in result.rows if r["matched"] and
                    (item["text"] in r["text"]) and
                    r["text"].find(item["text"]) < r["end"] and
                    r["start"] < r["text"].find(item["text"]) + len(item["text"])]
            assert hits, item["kind"]

    def test_a_study_id_with_a_site_pattern(self, synth):
        """M3: the bare M9832837 form needs a custom pattern such as M-?\\d{7}."""
        name = "s4_hidden_text.pdf"
        d = _detector(custom_patterns={"STUDY_ID": r"M-?\d{7}"})
        with _open(synth, name) as handle:
            result = scan_text_layer(handle, d)
        study = [p["text"] for p in _planted(synth, name) if p["kind"] == "study_id"]
        assert len(study) == 2
        found = {r["matched"] for r in result.rows if r["label"] == "STUDY_ID"}
        assert set(study) <= found

    def test_every_finding_is_a_row_not_one_label_per_line(self, synth):
        """A line with a name and an MRN gives two rows."""
        name = "s4_text_layer.pdf"
        mrn = next(p["text"] for p in _planted(synth, name) if p["kind"] == "mrn")
        d = _detector(StubGliner(names=["MRN"], label="id"), use_builtin_patterns=False,
                      custom_patterns={"MRN": r"(?<!\d)\d{6,10}(?!\d)"})
        with _open(synth, name) as handle:
            result = scan_text_layer(handle, d)
        line = [r for r in result.rows if r["text"] == f"MRN: {mrn}"]
        assert [(r["source"], r["label"], r["matched"]) for r in line] == [
            ("gliner", "id", "MRN"), ("pattern", "MRN", mrn)]

    def test_the_matched_box_is_the_matched_characters(self, synth):
        """Not the line's box: the box of exactly ``text[start:end]``."""
        name = "s4_text_layer.pdf"
        with _open(synth, name) as handle:
            result = scan_text_layer(handle, _detector())
        checked = 0
        for item in _planted(synth, name):
            if item["kind"] not in ("mrn", "ssn", "dob") or item["font_pt"] < 10:
                continue
            row = next(r for r in result.rows if r["matched"] == item["text"])
            want = _user_box(item)
            assert row["mx0"] == pytest.approx(want[0], abs=0.05), item["kind"]
            assert row["mx1"] == pytest.approx(want[2], abs=0.05), item["kind"]
            assert row["my0"] < want[1] + 1 and row["my1"] > want[3] - 1
            assert row["mx0"] > row["x0"] + 10           # the label precedes it
            checked += 1
        assert checked == 3

    def test_line_position_and_numbers(self, synth):
        with _open(synth, "s4_text_layer.pdf") as handle:
            result = scan_text_layer(handle, _detector())
        assert result.rows
        for row in result.rows:
            assert row["page_number"] == 1 and row["line_number"] >= 1
            assert row["x0"] < row["x1"] and row["y0"] < row["y1"]
            assert row["visible"] == "inside" and row["angle"] == 0.0 and row["em_pt"] > 5
            assert row["hidden_layer"] is False
            assert row["chunked"] is False
            assert row["text"][row["start"]:row["end"]] == row["matched"]

    def test_a_document_with_no_text_layer_has_no_rows(self, synth):
        with _open(synth, "s2_mixed_rotation.pdf") as handle:
            result = scan_text_layer(handle, _detector(StubGliner(names=["x"])))
        assert result.rows == () and result.errors == ()
        assert result.read_counts["pages_read"] == 6
        assert result.read_counts["lines"] == 0
        assert result.read_counts["hidden_layer_lines"] == 0
        assert result.read_counts["hidden_layer_unknown_lines"] == 0


class TestOneModelCallPerDocument:
    def test_lines_are_checked_together_and_once(self, synth):
        model = StubGliner()
        d = _detector(model)
        calls = []
        real = d.find_pii_many
        d.find_pii_many = lambda texts, **kw: calls.append(list(texts)) or real(texts, **kw)
        with _open(synth, "s4_hidden_text.pdf") as handle:
            result = scan_text_layer(handle, d, batch_size=5)
        assert len(calls) == 1
        assert len(calls[0]) == result.read_counts["lines"]
        assert len(model.texts_seen) == len(set(calls[0]))
        assert {c["batch_size"] for c in model.calls} == {5}


class TestErrors:
    def test_a_gliner_failure_is_an_error_and_the_patterns_still_count(self, synth, caplog):
        name = "s4_text_layer.pdf"
        mrn = next(p["text"] for p in _planted(synth, name) if p["kind"] == "mrn")
        d = _detector(StubGliner(raises=RuntimeError("stub naming Maria")))
        with caplog.at_level(logging.ERROR):
            with _open(synth, name) as handle:
                result = scan_text_layer(handle, d)
        assert [e.kind for e in result.errors] == [GLINER_FAILED]
        error = result.errors[0]
        assert isinstance(error, ScanError) and error.page_number == 1
        assert "RuntimeError" in error.detail
        assert result.read_counts["gliner_failed"] == result.read_counts["lines"]
        assert any(r["matched"] == mrn for r in result.rows)
        assert "Maria" not in caplog.text

    def test_a_page_error_is_an_error_row_and_the_scan_carries_on(self, synth, monkeypatch):
        real = pypdfium2.PdfDocument.get_page

        def get_page(self, i):
            if i == 1:
                raise pypdfium2.PdfiumError("Failed to load page.")
            return real(self, i)

        monkeypatch.setattr(pypdfium2.PdfDocument, "get_page", get_page)
        data = _three_pages()
        with PdfDocumentHandle.open(data) as handle:
            result = scan_text_layer(handle, _detector())
        assert [(e.page_number, e.kind) for e in result.errors] == [
            (2, PdfErrorKind.PAGE_LOAD_FAILED.value)]
        assert sorted({r["page_number"] for r in result.rows}) == [1, 3]
        assert result.read_counts["page_errors"] == 1

    def test_no_model_is_not_an_error(self, synth):
        with _open(synth, "s4_text_layer.pdf") as handle:
            result = scan_text_layer(handle, _detector())
        assert result.errors == ()
        assert result.read_counts["gliner_ran"] == 0


def _three_pages():
    from reportlab.pdfgen import canvas

    buf = io.BytesIO()
    c = canvas.Canvas(buf, invariant=1)
    for n in (1, 2, 3):
        c.setFont("Helvetica", 10)
        c.drawString(72, 700, f"MRN 2261884{n}")
        c.showPage()
    c.save()
    return buf.getvalue()


class TestChunkedLines:
    def test_a_line_over_384_words_is_chunked_and_marked(self):
        from reportlab.pdfgen import canvas

        words = " ".join(["word"] * 500 + ["MRN", "22618841"])
        buf = io.BytesIO()
        c = canvas.Canvas(buf, pagesize=(30000, 200), invariant=1)
        c.setFont("Helvetica", 8)
        c.drawString(10, 100, words)
        c.showPage()
        c.save()
        model = StubGliner(names=["22618841"], label="medical record number")
        with PdfDocumentHandle.open(buf.getvalue()) as handle:
            result = scan_text_layer(handle, _detector(model))
        gl = [r for r in result.rows if r["source"] == "gliner"]
        assert [r["matched"] for r in gl] == ["22618841"]
        assert all(r["chunked"] is True for r in result.rows)
        assert model.max_words <= 384


class TestQuiet:
    def test_nothing_printed_and_no_value_logged(self, synth, capsys, caplog):
        name = "s4_hidden_text.pdf"
        with caplog.at_level(logging.DEBUG):
            with _open(synth, name) as handle:
                scan_text_layer(handle, _detector(StubGliner(names=_names(synth, name))))
        out = capsys.readouterr()
        assert out.out == "" and out.err == ""
        for item in _planted(synth, name):
            assert item["text"] not in caplog.text


@pytest.mark.models
class TestWithTheRealModel:
    def test_s4_recall(self, synth):
        """Planner: S4 recall 11/11 and 13/13 with a study-ID pattern."""
        d = PIIDetector(use_gliner=True, custom_patterns={"STUDY_ID": r"M-?\d{7}"})
        for name in ("s4_text_layer.pdf", "s4_hidden_text.pdf"):
            with _open(synth, name) as handle:
                result = scan_text_layer(handle, d)
            assert result.errors == ()
            real = [p for p in _planted(synth, name) if p["kind"] != "decoy"]
            missed = []
            for item in real:
                ok = False
                for r in result.rows:
                    at = r["text"].find(item["text"])
                    if at >= 0 and r["start"] < at + len(item["text"]) and at < r["end"]:
                        ok = True
                if not ok:
                    missed.append(item["kind"])
            assert not missed, (name, missed)
