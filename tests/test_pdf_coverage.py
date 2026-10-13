"""PDF pipeline 4a-5: what no scan reads yet, listed per document.

The plan review (high) named places PHI can sit that none of the four scans
reads. Each is either scanned or listed, never silent. ``not_scanned``
counts, per document, the places still unread after 4a:

==========================  ===================================================
``attachment_contents``     attached files' bytes (their *names* are scanned,
                            4a-4); PDFs inside PDFs counted separately as
                            ``attachment_pdfs`` -- they are Phase 5's
``earlier_revisions``       incremental saves keep what was overwritten;
                            a linearized file's first-page section is not one
``xfa_datasets``            an XFA form's data (pdfium here has no XFA)
``javascript``              document, page, annotation and field scripts
``structure_tree_text``     alt text, ActualText and expansions in the
                            structure tree
``piece_info``              /PieceInfo: an application's private data
``hidden_layers``           optional-content groups that are off: nothing in
                            them is drawn, so the image scan cannot see it
                            (4b-H: by the rules ``optional_content`` uses)
==========================  ===================================================

Only places with a count above zero are listed.

S11 settles one question (approved 2026-10-07): pdfium's text page **does**
include text drawn inside a hidden optional-content layer -- scan 2 reads
it -- while the renderer draws none of it.
"""
from __future__ import annotations

import io

import numpy as np
import pytest

pypdfium2 = pytest.importorskip("pypdfium2")
pypdf = pytest.importorskip("pypdf")
pytest.importorskip("reportlab")

import pdf_corpus  # noqa: E402
from deid_lab.pdf.coverage import NotScanned, linearized, not_scanned  # noqa: E402
from deid_lab.pdf.document import PdfDocumentHandle  # noqa: E402
from deid_lab.pdf.render import iter_page_images  # noqa: E402
from deid_lab.pdf.text_layer import read_text_lines  # noqa: E402


@pytest.fixture(scope="module")
def synth(tmp_path_factory):
    return pdf_corpus.synth_corpus(tmp_path_factory)


def _blank(pages=1) -> bytes:
    from reportlab.pdfgen import canvas

    buf = io.BytesIO()
    c = canvas.Canvas(buf, invariant=1)
    for _ in range(pages):
        c.setFont("Helvetica", 10)
        c.drawString(72, 700, "text")
        c.showPage()
    c.save()
    return buf.getvalue()


def _edit(data: bytes, change, incremental=False) -> bytes:
    from pypdf import PdfReader, PdfWriter

    if incremental:
        writer = PdfWriter(io.BytesIO(data), incremental=True)
    else:
        writer = PdfWriter(clone_from=PdfReader(io.BytesIO(data)))
    change(writer)
    out = io.BytesIO()
    writer.write(out)
    return out.getvalue()


def _named_js(writer, script: str) -> None:
    """A document-level script in the /Names /JavaScript tree."""
    from pypdf.generic import ArrayObject, DictionaryObject, NameObject, TextStringObject

    action = writer._add_object(DictionaryObject({
        NameObject("/S"): NameObject("/JavaScript"),
        NameObject("/JS"): TextStringObject(script)}))
    tree = writer._add_object(DictionaryObject({
        NameObject("/Names"): ArrayObject([TextStringObject("doc"), action])}))
    names = writer._root_object.get("/Names")
    names = names.get_object() if names is not None else DictionaryObject()
    names[NameObject("/JavaScript")] = tree
    writer._root_object[NameObject("/Names")] = names


def _places(data: bytes):
    with PdfDocumentHandle.open(data) as handle:
        return {n.place: n.count for n in not_scanned(handle)}


# ───────────────────────────────────────────────── one fixture per place ──
class TestEachPlace:
    def test_a_clean_document_lists_nothing(self):
        assert _places(_blank()) == {}

    def test_attachment_contents_and_pdfs_separately(self):
        inner = _blank()

        def change(writer):
            writer.add_attachment("labs.txt", b"synthetic, no data\n")
            writer.add_attachment("scan.pdf", inner)
            writer.add_attachment("other.bin", b"\x00" * 2000 + b"%PDF-1.4")  # not at the head
        assert _places(_edit(_blank(), change)) == {"attachment_contents": 2,
                                                    "attachment_pdfs": 1}

    def test_an_attachment_on_a_page(self, synth):
        data = (synth[0] / "s6_annotations.pdf").read_bytes()
        from pypdf.annotations import Text  # noqa: F401 -- S6 carries one document attachment

        def change(writer):
            from pypdf.generic import (ArrayObject, DecodedStreamObject, DictionaryObject,
                                       FloatObject, NameObject, TextStringObject)
            ef = DecodedStreamObject()
            ef.set_data(_blank())
            ef[NameObject("/Type")] = NameObject("/EmbeddedFile")
            spec = DictionaryObject({
                NameObject("/Type"): NameObject("/Filespec"),
                NameObject("/F"): TextStringObject("inner.pdf"),
                NameObject("/EF"): DictionaryObject({NameObject("/F"): writer._add_object(ef)}),
            })
            annot = DictionaryObject({
                NameObject("/Type"): NameObject("/Annot"),
                NameObject("/Subtype"): NameObject("/FileAttachment"),
                NameObject("/Rect"): ArrayObject([FloatObject(v) for v in (10, 10, 30, 30)]),
                NameObject("/FS"): writer._add_object(spec),
            })
            writer.pages[0][NameObject("/Annots")].append(writer._add_object(annot))
        assert _places(_edit(data, change)) == {"attachment_contents": 1, "attachment_pdfs": 1}

    def test_an_earlier_revision(self):
        def change(writer):
            writer.add_metadata({"/Title": "edited"})
        updated = _edit(_blank(), change, incremental=True)
        assert updated.count(b"startxref") == 2
        assert _places(updated) == {"earlier_revisions": 1}

    def test_javascript(self):
        def change(writer):
            _named_js(writer, "app.alert('hello');")
        assert _places(_edit(_blank(), change)) == {"javascript": 1}

    def test_javascript_on_an_annotation_and_on_open(self):
        from pypdf.generic import DictionaryObject, NameObject, TextStringObject

        def action():
            return DictionaryObject({NameObject("/S"): NameObject("/JavaScript"),
                                     NameObject("/JS"): TextStringObject("app.alert(1);")})

        def change(writer):
            from pypdf.annotations import Link
            link = Link(rect=(10, 10, 50, 30), url="https://example.org")
            link[NameObject("/A")] = action()
            writer.add_annotation(0, link)
            writer._root_object[NameObject("/OpenAction")] = action()
        assert _places(_edit(_blank(), change)) == {"javascript": 2}

    def test_the_structure_tree(self):
        from pypdf.generic import ArrayObject, DictionaryObject, NameObject, TextStringObject

        def change(writer):
            figure = DictionaryObject({NameObject("/S"): NameObject("/Figure"),
                                       NameObject("/Alt"): TextStringObject("Photo of a patient")})
            span = DictionaryObject({NameObject("/S"): NameObject("/Span"),
                                     NameObject("/ActualText"): TextStringObject("MRN"),
                                     NameObject("/K"): ArrayObject([figure])})
            writer._root_object[NameObject("/StructTreeRoot")] = writer._add_object(
                DictionaryObject({NameObject("/Type"): NameObject("/StructTreeRoot"),
                                  NameObject("/K"): ArrayObject([span])}))
        assert _places(_edit(_blank(), change)) == {"structure_tree_text": 2}

    def test_piece_info(self):
        from pypdf.generic import DictionaryObject, NameObject

        def change(writer):
            for page in writer.pages:
                page[NameObject("/PieceInfo")] = DictionaryObject()
        assert _places(_edit(_blank(pages=2), change)) == {"piece_info": 2}

    def test_hidden_layers(self, synth):
        assert _places((synth[0] / "s11_hidden_layer.pdf").read_bytes()) == {"hidden_layers": 1}

    @pytest.mark.parametrize("case,count", [
        ("off_list", 1), ("on_and_off_lists", 1), ("same_name", 1), ("nested", 2),
        ("base_state_off", 1),            # /BaseState /OFF: no /OFF list at all (4b-H)
        ("ocmd_all_off", 1),              # an OCMD hides content while its group is on
        ("usage_without_properties", 1),  # a group's own /ViewState, no /OCProperties
        ("form_oc", 1),                   # a form XObject's own /OC
        ("view_usage", 1), ("pdfium_rules", 4), ("ocmd_any_on", 1), ("ocmd_all_on", 2),
        ("no_layers", 0), ("no_properties", 0), ("configs_without_intent", 0)])
    def test_hidden_layers_follow_the_rules_the_text_layer_uses(self, case, count):
        """4b-H: counted by the same rules that mark text-layer lines -- the
        old count read ``/D /OFF`` alone and missed ``/BaseState /OFF``."""
        import pdf_oc_cases

        places = _places(pdf_oc_cases.build(case)[0])
        assert places.get("hidden_layers", 0) == count

    def test_xfa(self, synth):
        from pypdf.generic import NameObject, StreamObject

        def change(writer):
            stream = StreamObject()
            stream.set_data(b"<xdp:xdp xmlns:xdp='http://ns.adobe.com/xdp/'></xdp:xdp>")
            writer._root_object["/AcroForm"].get_object()[NameObject("/XFA")] = \
                writer._add_object(stream)
        data = _edit((synth[0] / "s6_annotations.pdf").read_bytes(), change)
        assert _places(data) == {"attachment_contents": 1, "xfa_datasets": 1}

    def test_the_result_is_plain_and_ordered(self):
        def change(writer):
            _named_js(writer, "x();")
            writer.add_attachment("a.txt", b"x")
        with PdfDocumentHandle.open(_edit(_blank(), change)) as handle:
            listed = not_scanned(handle)
        assert listed == (NotScanned("attachment_contents", 1), NotScanned("javascript", 1))

    def test_no_page_is_loaded(self, synth, monkeypatch):
        loads = []
        real = pypdfium2.PdfDocument.get_page
        monkeypatch.setattr(pypdfium2.PdfDocument, "get_page",
                            lambda self, i: loads.append(i) or real(self, i))
        with PdfDocumentHandle.open((synth[0] / "s6_annotations.pdf").read_bytes()) as handle:
            not_scanned(handle)
        assert loads == []


class TestLinearization:
    def test_a_linearized_files_second_section_is_not_a_revision(self):
        """A stand-in for a linearized file: two sections, and a linearization
        dictionary at the head (inserted, so both libraries repair the
        offsets). The corpus's real ones are checked below when present."""
        def change(writer):
            writer.add_metadata({"/Title": "t"})
        data = _edit(_blank(), change, incremental=True)
        at = data.index(b"\n", data.index(b"\n") + 1) + 1           # after the two header lines
        fake = data[:at] + b"99 0 obj\n<</Linearized 1/L 1000>>\nendobj\n" + data[at:]
        assert _places(data) == {"earlier_revisions": 1}
        assert _places(fake) == {}

    def test_the_head_is_read_for_a_linearization_dictionary(self):
        assert linearized(b"%PDF-1.6\n%\xe2\xe3\n12 0 obj\n<</Linearized 1/L 220237>>\nendobj")
        assert not linearized(b"%PDF-1.6\n% /Linearized in a comment\n1 0 obj\n<<>>\nendobj")
        assert not linearized(b"%PDF-1.4\n1 0 obj\n<</Type/Catalog>>\nendobj" + b" " * 2000
                              + b"5 0 obj<</Linearized 1>>endobj")


# ───────────────────────────────────────────────────────────────── S11 ──
class TestS11HiddenLayer:
    """Settled 2026-10-08: pdfium reads hidden-layer text; it does not draw it."""

    def test_the_text_page_includes_hidden_layer_text(self, synth):
        doc = next(d for d in synth[1]["documents"] if d["file"] == "s11_hidden_layer.pdf")
        items = doc["pages"][0]["planted"]
        assert {p["layer"] for p in items} == {"text_layer", "hidden_layer"}
        with PdfDocumentHandle.open((synth[0] / "s11_hidden_layer.pdf").read_bytes()) as handle:
            (page,) = list(read_text_lines(handle))
            image = next(iter_page_images(handle, dpi=72)).pixels
        texts = [line.text for line in page.lines]
        for item in items:
            assert any(item["text"] in t for t in texts), item["layer"]
        gray = image.mean(axis=2)
        ink = {}
        for item in items:
            x0, top, x1, bottom = (int(round(v)) for v in item["bbox_pt"])
            ink[item["layer"]] = int((gray[top:bottom, x0:x1] < 128).sum())
        assert ink["text_layer"] > 100 and ink["hidden_layer"] == 0


# ──────────────────────────────────────────────────────────────── corpus ──
class TestCorpus:
    def test_07_one_earlier_revision_xfa_and_scripts(self):
        path = pdf_corpus.corpus_file("07_f1040.pdf")
        places = _places(path.read_bytes())
        assert places["earlier_revisions"] == 1
        assert places["xfa_datasets"] == 1
        assert places["javascript"] >= 3

    @pytest.mark.parametrize("name", ["02_rotated_skew.pdf",
                                      "05_Kelly_Springfield_Kant_Slip_Tires_1921.pdf",
                                      "08_cms1500.pdf"])
    def test_linearized_files_have_no_earlier_revision(self, name):
        data = pdf_corpus.corpus_file(name).read_bytes()
        assert linearized(data[:1024])
        assert "earlier_revisions" not in _places(data)

    def test_09_and_11_attachments(self):
        assert _places(pdf_corpus.corpus_file("11_with-attachment.pdf").read_bytes()).get(
            "attachment_contents", 0) + _places(pdf_corpus.corpus_file(
                "11_with-attachment.pdf").read_bytes()).get("attachment_pdfs", 0) == 1
        places = _places(pdf_corpus.corpus_file("09_cropped-rotated-scaled.pdf").read_bytes())
        assert places.get("attachment_contents", 0) + places.get("attachment_pdfs", 0) == 32
