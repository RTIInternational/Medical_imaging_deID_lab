"""PDF pipeline 4a-3: scan 3 -- the document's metadata, one value at a time.

Where text about a document lives outside its pages: the document
information dictionary (every key, not just the eight standard ones -- a
producer may write ``/PatientName``), the XMP packet (every leaf and every
attribute of an ``rdf:Description``, at document **and** page level), the
outline's titles, and page labels that are not plain numbers. pdfium has no
XMP reader at all (M4), so pypdf reads the dictionary and XMP; pdfium reads
the outline and labels -- and still does when pypdf could not read the file
(METADATA_UNREADABLE, decided 2026-10-06).

Approved 2026-10-07: every field is scanned, each with a ``field_class``
(``descriptive`` or ``technical`` -- dates, Producer, CreatorTool), so false
alarms can be counted where they matter. An XMP packet declaring a DOCTYPE or
an ENTITY is refused, never parsed, and recorded.
"""
from __future__ import annotations

import io
import logging

import pytest

pypdfium2 = pytest.importorskip("pypdfium2")
pypdf = pytest.importorskip("pypdf")
pytest.importorskip("reportlab")

import pdf_corpus  # noqa: E402
from deid_lab.pdf.document import PdfDocumentHandle, PdfErrorKind  # noqa: E402
from deid_lab.pdf.metadata import (  # noqa: E402
    METADATA_COLUMNS,
    XMP_UNPARSEABLE,
    MetadataValue,
    read_metadata,
    scan_metadata,
)
from deid_lab.pdf.scan import GLINER_FAILED  # noqa: E402
from deid_lab.redaction.ocr_pii import PIIDetector  # noqa: E402
from test_find_pii import StubGliner  # noqa: E402


@pytest.fixture(scope="module")
def synth(tmp_path_factory):
    return pdf_corpus.synth_corpus(tmp_path_factory)


def _open(synth, name):
    return PdfDocumentHandle.open((synth[0] / name).read_bytes())


def _detector(model=None, **kwargs):
    d = PIIDetector(use_gliner=False, **kwargs)
    if model is not None:
        d.model, d.use_gliner = model, True
    return d


def _xmp(description_attrs="", body=""):
    return (
        '<?xpacket begin="﻿" id="W5M0MpCehiHzreSzNTczkc9d"?>'
        '<x:xmpmeta xmlns:x="adobe:ns:meta/">'
        '<rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#">'
        '<rdf:Description rdf:about="" xmlns:dc="http://purl.org/dc/elements/1.1/" '
        'xmlns:pdf="http://ns.adobe.com/pdf/1.3/" xmlns:xmp="http://ns.adobe.com/xap/1.0/" '
        f'{description_attrs}>{body}'
        '</rdf:Description></rdf:RDF></x:xmpmeta><?xpacket end="w"?>'
    ).encode("utf-8")


def _stream(writer, data: bytes):
    from pypdf.generic import NameObject, StreamObject

    stream = StreamObject()
    stream.set_data(data)
    stream.update({NameObject("/Type"): NameObject("/Metadata"),
                   NameObject("/Subtype"): NameObject("/XML")})
    return writer._add_object(stream)


def _pdf(*, info=None, xmp=None, page_xmp=None, outline=(), labels=(), pages=3) -> bytes:
    """A small PDF with exactly the metadata asked for."""
    from pypdf import PdfWriter
    from pypdf.generic import NameObject

    writer = PdfWriter()
    for _ in range(pages):
        writer.add_blank_page(200, 200)
    if info:
        writer.add_metadata(info)
    if xmp is not None:
        writer._root_object[NameObject("/Metadata")] = _stream(writer, xmp)
    for number, data in (page_xmp or {}).items():
        writer.pages[number - 1][NameObject("/Metadata")] = _stream(writer, data)
    parent = None
    for title in outline:
        parent = writer.add_outline_item(title, 0, parent=parent)
    for first, last, prefix in labels:
        writer.set_page_label(first, last, style="/D", prefix=prefix)
    out = io.BytesIO()
    writer.write(out)
    return out.getvalue()


def _values(data: bytes):
    with PdfDocumentHandle.open(data) as handle:
        return read_metadata(handle)


def _keyed(values):
    return {(v.place, v.key, v.page_number): v for v in values}


# ───────────────────────────────────────────────────────── the places ──
class TestS5:
    def test_every_planted_value_is_read_once_and_keyed(self, synth):
        with _open(synth, "s5_metadata.pdf") as handle:
            values, errors = read_metadata(handle)
        assert errors == []
        doc = next(d for d in synth[1]["documents"] if d["file"] == "s5_metadata.pdf")
        for item in doc["metadata_planted"]:
            place, key = ("xmp", "dc:creator") if item["field"] == "xmp:dc:creator" \
                else ("info", item["field"])
            holding = [v for v in values if item["text"] in v.text]
            assert [(v.place, v.key) for v in holding] == [(place, key)], item
            assert holding[0].field_class == "descriptive"
        # each place/key once
        assert len(_keyed(values)) == len(values)

    def test_the_rows_find_every_planted_value(self, synth):
        doc = next(d for d in synth[1]["documents"] if d["file"] == "s5_metadata.pdf")
        names = [p["text"] for p in doc["metadata_planted"] if p["kind"] == "name"]
        with _open(synth, "s5_metadata.pdf") as handle:
            result = scan_metadata(handle, _detector(StubGliner(names=names)))
        assert result.errors == ()
        assert all(tuple(r) == METADATA_COLUMNS for r in result.rows)
        for item in doc["metadata_planted"]:
            hit = False
            for r in result.rows:
                at = r["text"].find(item["text"])
                if at >= 0 and r["start"] < at + len(item["text"]) and at < r["end"]:
                    hit = True
            assert hit, item

    def test_the_clean_twin_gives_no_descriptive_finding(self, synth):
        doc = next(d for d in synth[1]["documents"] if d["file"] == "s5_metadata.pdf")
        names = [p["text"] for p in doc["metadata_planted"] if p["kind"] == "name"]
        with _open(synth, "s5_metadata_clean.pdf") as handle:
            result = scan_metadata(handle, _detector(StubGliner(names=names)))
        assert [r for r in result.rows if r["field_class"] == "descriptive"] == []
        assert result.read_counts["values"] >= 10


class TestInfo:
    def test_every_key_is_read_including_non_standard_ones(self):
        values, errors = _values(_pdf(info={"/Title": "Report", "/PatientName": "Maria Lopez",
                                            "/X-Study": "M-1234567"}))
        keyed = _keyed(values)
        assert keyed[("info", "/PatientName", None)].text == "Maria Lopez"
        assert keyed[("info", "/X-Study", None)].text == "M-1234567"
        assert keyed[("info", "/PatientName", None)].field_class == "descriptive"
        assert errors == []

    def test_technical_fields_are_read_and_marked(self):
        values, _ = _values(_pdf(info={"/Producer": "Acme PDF 1.0",
                                       "/CreationDate": "D:19660405120000Z",
                                       "/Author": "Maria Lopez"}))
        keyed = _keyed(values)
        assert keyed[("info", "/Producer", None)].field_class == "technical"
        assert keyed[("info", "/CreationDate", None)].field_class == "technical"
        assert keyed[("info", "/CreationDate", None)].text == "D:19660405120000Z"
        assert keyed[("info", "/Author", None)].field_class == "descriptive"

    def test_a_technical_field_still_produces_rows(self):
        data = _pdf(info={"/Creator": "Scanned for MRN 22618841"})
        with PdfDocumentHandle.open(data) as handle:
            result = scan_metadata(handle, _detector())
        rows = [r for r in result.rows if r["key"] == "/Creator"]
        assert [(r["field_class"], r["matched"]) for r in rows] == [("technical", "22618841")]


class TestXmp:
    def test_leaves_and_description_attributes(self):
        xmp = _xmp('pdf:Keywords="MRN 22618841" xmp:CreatorTool="Acme Scan 2"',
                   '<dc:creator><rdf:Seq><rdf:li>Maria Lopez</rdf:li></rdf:Seq></dc:creator>'
                   '<dc:title><rdf:Alt><rdf:li xml:lang="x-default">Echo</rdf:li></rdf:Alt>'
                   '</dc:title>')
        values, errors = _values(_pdf(xmp=xmp))
        keyed = _keyed(values)
        assert keyed[("xmp", "dc:creator", None)].text == "Maria Lopez"
        assert keyed[("xmp", "dc:title", None)].text == "Echo"
        assert keyed[("xmp", "pdf:Keywords", None)].text == "MRN 22618841"
        assert keyed[("xmp", "pdf:Keywords", None)].field_class == "descriptive"
        assert keyed[("xmp", "xmp:CreatorTool", None)].field_class == "technical"
        assert errors == []

    def test_several_list_items_are_several_values(self):
        xmp = _xmp(body='<dc:creator><rdf:Seq><rdf:li>Maria Lopez</rdf:li>'
                        '<rdf:li>Ana Wu</rdf:li></rdf:Seq></dc:creator>')
        values, _ = _values(_pdf(xmp=xmp))
        assert [v.text for v in values if v.key == "dc:creator"] == ["Maria Lopez", "Ana Wu"]

    def test_page_level_xmp_is_read_with_its_page(self):
        xmp = _xmp(body='<dc:description><rdf:Alt><rdf:li xml:lang="x-default">'
                        'Scan of Maria Lopez</rdf:li></rdf:Alt></dc:description>')
        values, _ = _values(_pdf(page_xmp={2: xmp}))
        page = [v for v in values if v.place == "page_xmp"]
        assert [(v.key, v.page_number, v.text) for v in page] == [
            ("dc:description", 2, "Scan of Maria Lopez")]

    def test_malformed_xmp_is_an_error_not_silence(self):
        values, errors = _values(_pdf(xmp=b"<x:xmpmeta><rdf:RDF><unclosed>Maria"))
        assert [e.kind for e in errors] == [XMP_UNPARSEABLE]
        assert errors[0].page_number is None
        assert "Maria" not in errors[0].detail
        assert not [v for v in values if v.place == "xmp"]

    @pytest.mark.parametrize("decl", [
        '<!DOCTYPE x [<!ENTITY a "Maria Lopez">]>',
        '<!doctype x>',
        '<!ENTITY b SYSTEM "file:///etc/passwd">',
    ])
    def test_a_doctype_or_entity_is_refused(self, decl):
        body = _xmp(body="<dc:title><rdf:Alt><rdf:li>&a;</rdf:li></rdf:Alt></dc:title>")
        head, rest = body.split(b"<x:xmpmeta", 1)
        data = head + decl.encode() + b"<x:xmpmeta" + rest
        values, errors = _values(_pdf(xmp=data, page_xmp={1: data}))
        assert [(e.kind, e.page_number) for e in errors] == [(XMP_UNPARSEABLE, None),
                                                            (XMP_UNPARSEABLE, 1)]
        assert "DOCTYPE" in errors[0].detail or "ENTITY" in errors[0].detail
        assert not [v for v in values if v.place in ("xmp", "page_xmp")]

    def test_the_rows_name_the_place_and_page(self):
        xmp = _xmp(body='<dc:description><rdf:Alt><rdf:li>MRN 22618841</rdf:li></rdf:Alt>'
                        '</dc:description>')
        with PdfDocumentHandle.open(_pdf(page_xmp={3: xmp})) as handle:
            result = scan_metadata(handle, _detector())
        assert [(r["place"], r["key"], r["page_number"], r["matched"]) for r in result.rows] == [
            ("page_xmp", "dc:description", 3, "22618841")]


class TestOutlineAndLabels:
    def test_every_outline_title_at_every_depth(self):
        titles = [f"Level {i} Maria Lopez" for i in range(20)]       # deeper than pypdfium2's 15
        values, _ = _values(_pdf(outline=titles))
        assert [v.text for v in values if v.place == "outline"] == titles
        assert {v.field_class for v in values if v.place == "outline"} == {"descriptive"}

    def test_page_labels_that_are_not_plain_numbers(self):
        values, _ = _values(_pdf(labels=[(0, 1, "Lopez-"), (2, 2, None)]))
        labels = [(v.page_number, v.text) for v in values if v.place == "page_label"]
        assert labels == [(1, "Lopez-1"), (2, "Lopez-2")]


class TestWhenPypdfCannotRead:
    def test_the_pdfium_places_are_still_scanned(self):
        data = pdf_corpus.tail_cut(_pdf(info={"/Author": "Maria Lopez"},
                                        outline=["Outline MRN 22618841"],
                                        labels=[(0, 2, "Lopez-")]))
        with PdfDocumentHandle.open(data) as handle:
            assert handle.pypdf is None
            result = scan_metadata(handle, _detector())
        assert [e.kind for e in result.errors] == [PdfErrorKind.METADATA_UNREADABLE.value]
        assert {r["place"] for r in result.rows} == {"outline"}
        assert result.read_counts["outline"] == 1
        assert result.read_counts["page_label"] == 3
        # pdfium's standard Info keys are read instead
        assert result.read_counts["info"] >= 1


class TestScanning:
    def test_values_go_to_the_detector_together_and_once(self):
        data = _pdf(info={"/Title": "Maria Lopez", "/Subject": "Maria Lopez"},
                    outline=["Maria Lopez"])
        model = StubGliner(names=["Maria Lopez"])
        with PdfDocumentHandle.open(data) as handle:
            result = scan_metadata(handle, _detector(model), batch_size=7)
        assert len(model.calls) == 1 and model.calls[0]["batch_size"] == 7
        assert model.texts_seen.count("Maria Lopez") == 1
        assert sorted((r["place"], r["key"]) for r in result.rows) == [
            ("info", "/Subject"), ("info", "/Title"), ("outline", "title")]

    def test_a_gliner_failure_is_an_error(self, caplog):
        data = _pdf(info={"/Title": "Maria Lopez MRN 22618841"})
        with caplog.at_level(logging.ERROR):
            with PdfDocumentHandle.open(data) as handle:
                result = scan_metadata(handle, _detector(StubGliner(raises=RuntimeError("x"))))
        assert [e.kind for e in result.errors] == [GLINER_FAILED]
        assert any(r["matched"] == "22618841" for r in result.rows)
        assert "Maria" not in caplog.text

    def test_a_long_value_is_chunked(self):
        long_text = " ".join(["keyword"] * 500 + ["Maria", "Lopez"])
        data = _pdf(info={"/Keywords": long_text})
        model = StubGliner(names=["Maria Lopez"])
        with PdfDocumentHandle.open(data) as handle:
            result = scan_metadata(handle, _detector(model))
        rows = [r for r in result.rows if r["source"] == "gliner"]
        assert [(r["key"], r["matched"], r["chunked"]) for r in rows] == [
            ("/Keywords", "Maria Lopez", True)]

    def test_no_page_is_loaded(self, monkeypatch):
        loads = []
        real = pypdfium2.PdfDocument.get_page
        monkeypatch.setattr(pypdfium2.PdfDocument, "get_page",
                            lambda self, i: loads.append(i) or real(self, i))
        xmp = _xmp(body="<dc:title><rdf:Alt><rdf:li>x</rdf:li></rdf:Alt></dc:title>")
        with PdfDocumentHandle.open(_pdf(info={"/Title": "t"}, page_xmp={2: xmp},
                                         outline=["o"], labels=[(0, 2, "L-")])) as handle:
            scan_metadata(handle, _detector())
        assert loads == []

    def test_nothing_printed_and_no_value_logged(self, synth, capsys, caplog):
        with caplog.at_level(logging.DEBUG):
            with _open(synth, "s5_metadata.pdf") as handle:
                scan_metadata(handle, _detector(StubGliner(names=["x"])))
        out = capsys.readouterr()
        assert out.out == "" and out.err == ""
        doc = next(d for d in synth[1]["documents"] if d["file"] == "s5_metadata.pdf")
        for item in doc["metadata_planted"]:
            assert item["text"] not in caplog.text

    def test_metadata_value_is_plain(self):
        values, _ = _values(_pdf(info={"/Title": "t"}))
        assert all(isinstance(v, MetadataValue) for v in values)


@pytest.mark.models
class TestWithTheRealModel:
    """The planner measured S5 at 6/6 checking one string at a time and 5/6
    in a batched dry run under a stricter start check; this is the
    reconciliation, with the scan as built (batched, overlap counts)."""

    @pytest.fixture(scope="class")
    def detector(self):
        return PIIDetector(use_gliner=True)

    def test_s5_every_planted_value_and_a_clean_twin(self, synth, detector):
        doc = next(d for d in synth[1]["documents"] if d["file"] == "s5_metadata.pdf")
        with _open(synth, "s5_metadata.pdf") as handle:
            result = scan_metadata(handle, detector)
        assert result.errors == ()
        missed = []
        for item in doc["metadata_planted"]:
            if not any((at := r["text"].find(item["text"])) >= 0
                       and r["start"] < at + len(item["text"]) and at < r["end"]
                       for r in result.rows):
                missed.append(item["kind"])
        assert missed == []
        with _open(synth, "s5_metadata_clean.pdf") as handle:
            clean = scan_metadata(handle, detector)
        assert [r for r in clean.rows if r["field_class"] == "descriptive"] == []


class TestCorpus:
    def test_12_names_only_in_xmp_are_read(self):
        """Corpus 12: the contributor's name exists only in XMP."""
        path = pdf_corpus.corpus_file("12_output_with_metadata_pymupdf.pdf")
        with PdfDocumentHandle.open(path) as handle:
            values, errors = read_metadata(handle)
        assert errors == []
        assert {v.key for v in values if v.place == "xmp"} >= {"dc:creator", "dc:source"}

    def test_04_bookmarks_are_read(self):
        path = pdf_corpus.corpus_file("04_multipage.pdf")
        with PdfDocumentHandle.open(path) as handle:
            values, _ = read_metadata(handle)
        assert sum(v.place == "outline" for v in values) >= 1
