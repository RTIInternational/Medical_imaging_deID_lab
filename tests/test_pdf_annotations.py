"""PDF pipeline 4a-4: scan 4 -- annotations, form fields and attachment names.

Text a viewer shows beside the page rather than on it: comments and their
authors, free text, highlights' notes, form-field names, values, defaults
(``/DV``), tooltips (``/TU``) and choice options, link URIs, and the names and
descriptions of attached files -- the last checked both raw and split on
``_ - .`` (Phase 0: ``<Surname>_labs.txt`` was missed raw; the plan review:
splitting alone breaks ``123-45-6789``).

Decisions built in (2026-10-07): **every attachment name is a row**, flagged
or not; form-field names go through GLiNER, identical strings once per
document. Corpus 09's widgets have no ``/AcroForm``, so pdfium reads them
only with a form environment forced on -- which is created for the scan
alone, never attached to the handle (rendering must not change), and always
exited. An XFA form is logged once and flagged: its datasets are not read.
"""
from __future__ import annotations

import io
import logging
import re

import numpy as np
import pytest

pypdfium2 = pytest.importorskip("pypdfium2")
pypdf = pytest.importorskip("pypdf")
pytest.importorskip("reportlab")

import pdf_corpus  # noqa: E402
from deid_lab.pdf.annotations import (  # noqa: E402
    ANNOTATION_COLUMNS,
    XFA_FORM,
    read_annotations,
    scan_annotations,
)
from deid_lab.pdf.document import PdfDocumentHandle  # noqa: E402
from deid_lab.pdf.render import iter_page_images  # noqa: E402
from deid_lab.pdf.scan import GLINER_FAILED  # noqa: E402
from deid_lab.redaction.ocr_pii import PIIDetector  # noqa: E402
from test_find_pii import StubGliner  # noqa: E402


@pytest.fixture(scope="module")
def synth(tmp_path_factory):
    return pdf_corpus.synth_corpus(tmp_path_factory)


class WordStub(StubGliner):
    """GLiNER-like on words: finds a name only where it stands as words --
    ``Fairbanks`` in ``Fairbanks labs txt``, not in ``Fairbanks_labs.txt``."""

    def _one(self, text):
        found = []
        for name in self.names:
            for m in re.finditer(r"(?<![\w])" + re.escape(name) + r"(?![\w])", text):
                found.append({"start": m.start(), "end": m.end(), "text": name,
                              "label": self.label, "score": 0.9})
        return sorted(found, key=lambda p: p["start"])


def _detector(model=None, **kwargs):
    d = PIIDetector(use_gliner=False, **kwargs)
    if model is not None:
        d.model, d.use_gliner = model, True
    return d


def _s6(synth):
    doc = next(d for d in synth[1]["documents"] if d["file"] == "s6_annotations.pdf")
    return (synth[0] / "s6_annotations.pdf").read_bytes(), doc["annotations_planted"]


def _edit(data: bytes, change) -> bytes:
    from pypdf import PdfReader, PdfWriter

    writer = PdfWriter(clone_from=PdfReader(io.BytesIO(data)))
    change(writer)
    out = io.BytesIO()
    writer.write(out)
    return out.getvalue()


def _without_acroform(data: bytes) -> bytes:
    """S6 with the form dictionary removed: its widgets become orphans, as in
    corpus 09."""
    from pypdf.generic import NameObject

    def change(writer):
        del writer._root_object[NameObject("/AcroForm")]
    return _edit(data, change)


def _scan(data: bytes, detector, **kwargs):
    with PdfDocumentHandle.open(data) as handle:
        return scan_annotations(handle, detector, **kwargs)


def _people(planted):
    return sorted({p["text"] for p in planted if p["kind"] == "name"} |
                  {p["text"].split("_")[0] for p in planted if p["where"] == "attachment_name"})


def _hit(rows, text, **where):
    for r in rows:
        if all(r[k] == v for k, v in where.items()):
            at = r["text"].find(text)
            if r["label"] is not None and at >= 0 and r["start"] < at + len(text) and at < r["end"]:
                return True
    return False


# ──────────────────────────────────────────────────────────────── S6 ──
class TestS6:
    def test_every_planted_item_is_found_in_its_part(self, synth):
        data, planted = _s6(synth)
        result = _scan(data, _detector(WordStub(names=_people(planted))))
        assert all(tuple(r) == ANNOTATION_COLUMNS for r in result.rows)
        part_of = {"contents": "contents", "author": "author", "field_value": "value"}
        for item in planted:
            if item["where"] == "attachment_name":
                stem = item["text"].split("_")[0]
                assert _hit(result.rows, stem, part="attachment_name", variant="split"), item
                continue
            assert _hit(result.rows, item["text"], part=part_of[item["where"]]), item

    def test_the_rows_say_where(self, synth):
        data, planted = _s6(synth)
        result = _scan(data, _detector(WordStub(names=_people(planted))))
        name = next(p["text"] for p in planted if p["where"] == "field_value")
        row = next(r for r in result.rows if r["part"] == "value" and r["matched"] == name)
        assert row["page_number"] == 1 and row["subtype"] == "Widget"
        assert row["field_type"] == "text" and row["orphan"] is False
        assert (row["x0"], row["y0"], row["x1"], row["y1"]) == pytest.approx((330, 600, 530, 618))
        assert row["variant"] == "raw" and row["annot_index"] >= 0

    def test_the_field_default_and_name(self, synth):
        data, planted = _s6(synth)
        name = next(p["text"] for p in planted if p["where"] == "field_value")
        result = _scan(data, _detector(WordStub(names=[name, "patient_name"])))
        assert _hit(result.rows, name, part="default")
        assert _hit(result.rows, "patient_name", part="field_name")

    def test_the_attachment_name_is_a_row_even_unflagged(self, synth):
        data, planted = _s6(synth)
        result = _scan(data, _detector(use_builtin_patterns=False))
        attachment = next(p["text"] for p in planted if p["where"] == "attachment_name")
        rows = [r for r in result.rows if r["part"] == "attachment_name"]
        assert [(r["text"], r["variant"], r["label"], r["page_number"]) for r in rows] == [
            (attachment, "raw", None, None)]
        assert all(r[c] is None for r in rows for c in ("source", "start", "end", "matched"))
        assert result.read_counts["attachments"] == 1

    def test_without_findings_only_attachments_make_rows(self, synth):
        data, _ = _s6(synth)
        result = _scan(data, _detector(use_builtin_patterns=False))
        assert {r["part"] for r in result.rows} == {"attachment_name"}
        assert result.read_counts["annotations"] >= 5


class TestFileNames:
    def _with_attachment(self, name, description=None):
        def change(writer):
            writer.add_attachment(name, b"synthetic, no data\n")
            if description:
                from pypdf.generic import NameObject, TextStringObject
                names = writer._root_object["/Names"]["/EmbeddedFiles"]["/Names"]
                names[-1].get_object()[NameObject("/Desc")] = TextStringObject(description)
        from reportlab.pdfgen import canvas

        buf = io.BytesIO()
        c = canvas.Canvas(buf, invariant=1)
        c.showPage()
        c.save()
        return _edit(buf.getvalue(), change)

    def test_a_surname_glued_by_underscores_is_found_split(self):
        result = _scan(self._with_attachment("Fairbanks_labs.txt"),
                       _detector(WordStub(names=["Fairbanks"])))
        flagged = [(r["variant"], r["matched"]) for r in result.rows if r["label"]]
        assert flagged == [("split", "Fairbanks")]

    def test_a_hyphenated_ssn_is_found_raw(self):
        """Splitting on '-' breaks it: 123 45 6789 matches no SSN pattern."""
        result = _scan(self._with_attachment("123-45-6789.pdf"), _detector())
        flagged = {(r["variant"], r["label"], r["matched"]) for r in result.rows if r["label"]}
        assert ("raw", "SSN", "123-45-6789") in flagged
        assert not any(v == "split" and lab == "SSN" for v, lab, _m in flagged)

    def test_the_description_is_read(self):
        result = _scan(self._with_attachment("labs.txt", "Labs for MRN 22618841"), _detector())
        assert _hit(result.rows, "22618841", part="attachment_description")

    def test_a_name_with_nothing_to_split_is_one_row(self):
        result = _scan(self._with_attachment("notes"), _detector(use_builtin_patterns=False))
        assert [(r["text"], r["variant"]) for r in result.rows] == [("notes", "raw")]


class TestOrphanWidgets:
    """Widgets with no /AcroForm (corpus 09): read with a form environment
    that exists for the scan only."""

    def test_their_names_and_values_are_read(self, synth):
        data, planted = _s6(synth)
        orphaned = _without_acroform(data)
        name = next(p["text"] for p in planted if p["where"] == "field_value")
        with PdfDocumentHandle.open(orphaned) as handle:
            assert handle.form_type == pypdfium2.raw.FORMTYPE_NONE
            result = scan_annotations(handle, _detector(WordStub(names=[name, "patient_name"])))
        rows = [r for r in result.rows if r["subtype"] == "Widget"]
        assert _hit(rows, name, part="value") and _hit(rows, "patient_name", part="field_name")
        assert {r["orphan"] for r in rows} == {True}
        assert result.read_counts["orphan_widgets"] == 2

    def test_the_environment_is_never_attached_and_always_exited(self, synth, monkeypatch):
        import pypdfium2.raw as raw

        data, _ = _s6(synth)
        made, exited = [], []
        real_init, real_exit = raw.FPDFDOC_InitFormFillEnvironment, raw.FPDFDOC_ExitFormFillEnvironment
        monkeypatch.setattr(raw, "FPDFDOC_InitFormFillEnvironment",
                            lambda *a: made.append(1) or real_init(*a))
        monkeypatch.setattr(raw, "FPDFDOC_ExitFormFillEnvironment",
                            lambda env: exited.append(1) or real_exit(env))
        with PdfDocumentHandle.open(_without_acroform(data)) as handle:
            scan_annotations(handle, _detector())
            assert handle.pdfium.formenv is None and handle.forms_initialised is False
            scan_annotations(handle, _detector(), pages=[])
        assert len(made) == len(exited) == 2

    def test_it_is_exited_when_reading_fails(self, synth, monkeypatch):
        import pypdfium2.raw as raw

        data, _ = _s6(synth)
        exited = []
        real_exit = raw.FPDFDOC_ExitFormFillEnvironment
        monkeypatch.setattr(raw, "FPDFDOC_ExitFormFillEnvironment",
                            lambda env: exited.append(1) or real_exit(env))
        monkeypatch.setattr(raw, "FPDFDoc_GetAttachmentCount",
                            lambda doc: (_ for _ in ()).throw(RuntimeError("boom")))
        with PdfDocumentHandle.open(_without_acroform(data)) as handle:
            with pytest.raises(RuntimeError):
                scan_annotations(handle, _detector())
        assert exited == [1]

    def test_a_document_with_its_own_form_gets_no_second_environment(self, synth, monkeypatch):
        import pypdfium2.raw as raw

        data, _ = _s6(synth)
        made = []
        real_init = raw.FPDFDOC_InitFormFillEnvironment
        monkeypatch.setattr(raw, "FPDFDOC_InitFormFillEnvironment",
                            lambda *a: made.append(1) or real_init(*a))
        with PdfDocumentHandle.open(data) as handle:
            made.clear()                         # the handle's own, made at open
            result = scan_annotations(handle, _detector())
        assert made == []
        assert result.read_counts["widgets"] == 2 and result.read_counts["orphan_widgets"] == 0

    @pytest.mark.parametrize("orphaned", [False, True])
    def test_rendering_is_byte_identical_before_and_after(self, synth, orphaned):
        data, _ = _s6(synth)
        data = _without_acroform(data) if orphaned else data
        with PdfDocumentHandle.open(data) as handle:
            before = next(iter_page_images(handle, dpi=72)).pixels
            scan_annotations(handle, _detector())
            after = next(iter_page_images(handle, dpi=72)).pixels
        assert np.array_equal(before, after)


class TestParts:
    def test_link_uris_are_read(self):
        from pypdf.annotations import Link

        def change(writer):
            writer.add_annotation(0, Link(rect=(10, 10, 100, 30),
                                          url="https://example.org/r?mrn=22618841"))
        result = _scan(_edit(_blank(), change), _detector())
        assert _hit(result.rows, "22618841", part="link_uri", subtype="Link")

    def test_a_popup_is_not_read_a_second_time(self):
        from pypdf.annotations import Popup, Text
        from pypdf.generic import NameObject, TextStringObject

        def change(writer):
            note = writer.add_annotation(0, Text(rect=(10, 10, 30, 30), text="MRN 22618841"))
            popup = Popup(rect=(40, 10, 200, 100), parent=note)
            popup[NameObject("/Contents")] = TextStringObject("MRN 22618841")
            writer.add_annotation(0, popup)
        result = _scan(_edit(_blank(), change), _detector())
        rows = [r for r in result.rows if r["matched"] == "22618841"]
        assert [(r["subtype"], r["part"]) for r in rows] == [("Text", "contents")]
        assert result.read_counts["popups"] == 1

    def test_subject_and_author(self):
        from pypdf.annotations import Text
        from pypdf.generic import NameObject, TextStringObject

        def change(writer):
            note = Text(rect=(10, 10, 30, 30), text="call back")
            note[NameObject("/T")] = TextStringObject("Maria Lopez")
            note[NameObject("/Subj")] = TextStringObject("MRN 22618841")
            writer.add_annotation(0, note)
        result = _scan(_edit(_blank(), change), _detector(WordStub(names=["Maria Lopez"])))
        assert _hit(result.rows, "Maria Lopez", part="author")
        assert _hit(result.rows, "22618841", part="subject")


def _blank() -> bytes:
    from reportlab.pdfgen import canvas

    buf = io.BytesIO()
    c = canvas.Canvas(buf, invariant=1)
    c.showPage()
    c.save()
    return buf.getvalue()


class TestXfa:
    def _xfa(self):
        from pypdf.generic import NameObject, StreamObject

        def change(writer):
            stream = StreamObject()
            stream.set_data(b"<xdp:xdp xmlns:xdp='http://ns.adobe.com/xdp/'></xdp:xdp>")
            form = writer._root_object["/AcroForm"].get_object()
            form[NameObject("/XFA")] = writer._add_object(stream)
        return change

    def test_logged_once_without_a_path_and_flagged(self, synth, caplog, tmp_path):
        data, _ = _s6(synth)
        path = tmp_path / "Lopez_Maria_form.pdf"
        path.write_bytes(_edit(data, self._xfa()))
        with caplog.at_level(logging.WARNING, logger="deid_lab.pdf.annotations"):
            with PdfDocumentHandle.open(path) as handle:
                result = scan_annotations(handle, _detector())
        mine = [r for r in caplog.records if r.name == "deid_lab.pdf.annotations"]
        assert len(mine) == 1 and "XFA" in mine[0].getMessage()
        assert "Lopez" not in caplog.text and str(tmp_path) not in caplog.text
        assert [e.kind for e in result.errors] == [XFA_FORM]
        assert result.read_counts["xfa_form"] == 1

    def test_no_xfa_no_flag(self, synth, caplog):
        data, _ = _s6(synth)
        with caplog.at_level(logging.WARNING, logger="deid_lab.pdf.annotations"):
            result = _scan(data, _detector())
        assert result.errors == () and result.read_counts["xfa_form"] == 0
        assert not [r for r in caplog.records if r.name == "deid_lab.pdf.annotations"]


class TestPages:
    def test_pages_limit_page_annotations_but_never_attachments(self, synth):
        data, _ = _s6(synth)
        result = _scan(data, _detector(use_builtin_patterns=False), pages=[])
        assert [r["part"] for r in result.rows] == ["attachment_name"]
        assert result.read_counts["annotations"] == 0 and result.read_counts["pages_read"] == 0


class TestScanning:
    def test_strings_go_to_the_detector_together_and_once(self, synth):
        data, planted = _s6(synth)
        model = WordStub(names=_people(planted))
        result = _scan(data, _detector(model), batch_size=3)
        assert len(model.calls) == 1 and model.calls[0]["batch_size"] == 3
        assert len(model.texts_seen) == len(set(model.texts_seen))
        assert result.errors == ()

    def test_a_gliner_failure_is_an_error(self, synth, caplog):
        data, planted = _s6(synth)
        mrn = next(p["text"] for p in planted if p["kind"] == "mrn")
        with caplog.at_level(logging.ERROR):
            result = _scan(data, _detector(StubGliner(raises=RuntimeError("x"))))
        assert [e.kind for e in result.errors] == [GLINER_FAILED]
        assert any(r["matched"] == mrn for r in result.rows)
        for item in planted:
            assert item["text"] not in caplog.text

    def test_read_values_are_plain(self, synth):
        data, _ = _s6(synth)
        with PdfDocumentHandle.open(data) as handle:
            values, errors, counts = read_annotations(handle)
        assert errors == [] and counts["annotations"] == len({v.annot_index for v in values
                                                              if v.page_number is not None})

    def test_nothing_printed_and_no_value_logged(self, synth, capsys, caplog):
        data, planted = _s6(synth)
        with caplog.at_level(logging.DEBUG):
            _scan(data, _detector(WordStub(names=_people(planted))))
        out = capsys.readouterr()
        assert out.out == "" and out.err == ""
        for item in planted:
            assert item["text"] not in caplog.text


class TestWhenPypdfCannotRead:
    def test_pdfium_parts_are_read_and_the_gap_recorded(self, synth):
        data, planted = _s6(synth)
        cut = pdf_corpus.tail_cut(data)
        with PdfDocumentHandle.open(cut) as handle:
            if handle.pypdf is not None:
                pytest.skip("pypdf repaired this cut")
            result = scan_annotations(handle, _detector())
        mrn = next(p["text"] for p in planted if p["kind"] == "mrn")
        assert any(r["matched"] == mrn for r in result.rows)
        assert [e.kind for e in result.errors] == ["metadata_unreadable"]


@pytest.mark.models
class TestWithTheRealModel:
    def test_s6(self, synth):
        """Planner: 6 of 7 with real GLiNER, the miss a bare surname in a file
        name (0 of 14 in every form tried) -- which is why every attachment
        name is a row, flagged or not."""
        data, planted = _s6(synth)
        result = _scan(data, PIIDetector(use_gliner=True))
        assert result.errors == ()
        part_of = {"contents": "contents", "author": "author", "field_value": "value"}
        missed = [p["where"] for p in planted if p["where"] != "attachment_name"
                  and not _hit(result.rows, p["text"], part=part_of[p["where"]])]
        assert missed == []
        attachment = next(p["text"] for p in planted if p["where"] == "attachment_name")
        assert any(r["part"] == "attachment_name" and r["text"] == attachment
                   for r in result.rows)


# ──────────────────────────────────────────────────────────── corpus ──
class TestCorpus:
    def test_09_orphan_widgets(self):
        path = pdf_corpus.corpus_file("09_cropped-rotated-scaled.pdf")
        with PdfDocumentHandle.open(path) as handle:
            values, errors, counts = read_annotations(handle)
            before = [p.pixels for p in iter_page_images(handle, dpi=72)]
            scan_annotations(handle, _detector())
            after = [p.pixels for p in iter_page_images(handle, dpi=72)]
        assert errors == []
        assert counts["orphan_widgets"] == 96
        assert sum(v.part == "field_name" for v in values) == 96
        assert sum(v.part == "attachment_name" for v in values) == 32
        assert counts["popups"] == 64
        assert all(np.array_equal(a, b) for a, b in zip(before, after))

    def test_1040_field_names_and_xfa(self, caplog):
        path = pdf_corpus.corpus_file("07_f1040.pdf")
        with caplog.at_level(logging.WARNING, logger="deid_lab.pdf.annotations"):
            with PdfDocumentHandle.open(path) as handle:
                values, errors, counts = read_annotations(handle)
        assert sum(v.part == "field_name" for v in values) == 199
        assert [e.kind for e in errors] == [XFA_FORM]
        assert len([r for r in caplog.records if r.name == "deid_lab.pdf.annotations"]) == 1

    def test_13_defaults(self):
        """13 has 8 /DV keys (the planner's count): 7 on widgets and 1 on a
        radio group's parent field. 3 are empty strings. The other 5 give 6
        values: the group's default is inherited by both its widgets."""
        path = pdf_corpus.corpus_file("13_libreoffice-form.pdf")
        with PdfDocumentHandle.open(path) as handle:
            values, errors, _counts = read_annotations(handle)
        assert errors == []
        defaults = [v for v in values if v.part == "default"]
        assert len(defaults) == 6
        assert sum(v.field_type == "radiobutton" for v in defaults) == 2
        assert sum(v.part == "options" for v in values) == 1

    def test_11_a_document_attachment(self):
        path = pdf_corpus.corpus_file("11_with-attachment.pdf")
        with PdfDocumentHandle.open(path) as handle:
            result = scan_annotations(handle, _detector(use_builtin_patterns=False))
        assert [(r["part"], r["page_number"]) for r in result.rows] == [("attachment_name", None)]
