"""PDF pipeline 2b-4 -- a plain record of what each document is.

The documents ledger (Phase 5) needs, per PDF: page count, version,
encryption, form type, and per page the boxes, rotation and ``/UserUnit``;
plus the library versions that read it, because pdfium and pypdf disagree in
known ways and an upgrade can change an answer. :func:`document_facts`
collects that into frozen dataclasses holding only plain values, so a record
outlives the open document and can be copied, pickled and written anywhere.

Where the two libraries disagree the record says which one it believed and
why (pypdf for boxes, because pdfium's box getters ignore page-tree
inheritance; pdfium for rotation, because it is what the renderer applies),
and a disagreement becomes a warning rather than a silent choice.
"""
from __future__ import annotations

import copy
import enum
import io
import pickle
from importlib.metadata import version

import pytest

pypdfium2 = pytest.importorskip("pypdfium2")
pypdf = pytest.importorskip("pypdf")
pytest.importorskip("reportlab")

import pdf_corpus  # noqa: E402
from deid_lab.pdf.document import PdfDocumentHandle, PdfErrorKind  # noqa: E402
from deid_lab.pdf.facts import DocumentFacts, PageFacts, document_facts, library_versions  # noqa: E402,E501


@pytest.fixture(scope="module")
def synth(tmp_path_factory):
    return pdf_corpus.synth_corpus(tmp_path_factory)


def _facts(source) -> DocumentFacts:
    with PdfDocumentHandle.open(source) as handle:
        return document_facts(handle)


def _rotated(rotations, user_units=None) -> bytes:
    """One small page per /Rotate value, written raw with pypdf."""
    from pypdf.generic import FloatObject, NameObject, NumberObject
    from reportlab.pdfgen import canvas

    buf = io.BytesIO()
    c = canvas.Canvas(buf, pagesize=(400, 300), invariant=1)
    for _ in rotations:
        c.drawString(40, 40, "page")
        c.showPage()
    c.save()
    writer = pypdf.PdfWriter(clone_from=pypdf.PdfReader(io.BytesIO(buf.getvalue())))
    for page, rot, unit in zip(writer.pages, rotations, user_units or [None] * len(rotations)):
        page[NameObject("/Rotate")] = NumberObject(rot)
        if unit is not None:
            page[NameObject("/UserUnit")] = FloatObject(unit)
    out = io.BytesIO()
    writer.write(out)
    return out.getvalue()


# ─────────────────────────────────────────────────────────── corpus 09 ──
class TestCorpus09:
    """py-pdf's cropped-rotated-scaled sample, as measured by the 2b probes."""

    EXPECTED = [
        # rotate, visible (= crop) box, media box, displayed size
        (0, (132, 108, 516, 612), (12, 12, 612, 732), (384, 504)),
        (90, (99, 81, 387, 459), (9, 9, 459, 549), (378, 288)),
        (180, (121, 63, 473, 357), (11, 7, 561, 427), (352, 294)),
        (270, (121, 117, 473, 663), (11, 13, 561, 793), (546, 352)),
    ]

    def test_document_level_facts(self):
        facts = _facts(pdf_corpus.corpus_file("09_cropped-rotated-scaled.pdf"))
        assert facts.page_count == 4 == len(facts.pages)
        assert facts.pdf_version == "1.7"
        assert (facts.encrypted, facts.encryption) == (False, None)
        assert facts.form_type == "none" and not facts.forms_initialised
        assert facts.complete and facts.problems == ()

    def test_every_page(self):
        facts = _facts(pdf_corpus.corpus_file("09_cropped-rotated-scaled.pdf"))
        for page, (rotate, visible, media, size) in zip(facts.pages, self.EXPECTED):
            assert page.rotate == rotate == page.rotate_raw
            assert page.visible_box == visible
            assert page.cropbox == visible
            assert page.mediabox == media
            assert page.size_pt == size
            assert page.user_unit == 1.0
        assert [p.page_number for p in facts.pages] == [1, 2, 3, 4]
        assert facts.warnings == ()


# ────────────────────────────────────────────────────── boxes and rotation ──
class TestInheritanceAndRotation:
    def test_inherited_boxes_and_rotation_are_recorded(self):
        data = pdf_corpus.inherited_boxes_pdf()
        # The fact this rests on: pdfium's raw getters do not inherit.
        page = pypdfium2.PdfDocument(data)[0]
        assert page.get_mediabox(fallback_ok=False) is None
        assert page.get_cropbox(fallback_ok=False) is None
        assert page.get_mediabox() == (0, 0, 612, 792)          # silently wrong
        facts = _facts(data)
        for p in facts.pages:
            assert p.mediabox == tuple(pdf_corpus.INHERITED_MEDIABOX)
            assert p.cropbox == tuple(pdf_corpus.INHERITED_CROPBOX)
            assert p.visible_box == tuple(pdf_corpus.INHERITED_CROPBOX)
            assert p.rotate == p.rotate_raw == 90
            assert p.size_pt == (600, 400)
        assert facts.warnings == ()

    def test_rotate_is_normalised_and_the_raw_value_kept(self):
        facts = _facts(_rotated([-90, 450, 180, 45]))
        assert [p.rotate for p in facts.pages] == [270, 90, 180, 0]
        assert [p.rotate_raw for p in facts.pages] == [-90, 450, 180, 45]

    def test_only_a_non_right_angle_is_a_warning(self):
        facts = _facts(_rotated([-90, 450, 180, 45]))
        assert len(facts.warnings) == 1
        assert "page 4" in facts.warnings[0] and "45" in facts.warnings[0]
        # Said as what it is -- not mistaken for the libraries disagreeing.
        assert "not a multiple of 90" in facts.warnings[0]
        assert "disagree" not in facts.warnings[0]

    def test_user_unit_is_recorded_and_warned_about(self):
        facts = _facts(_rotated([0, 0], user_units=[None, 2.0]))
        assert [p.user_unit for p in facts.pages] == [1.0, 2.0]
        assert len(facts.warnings) == 1
        assert "page 2" in facts.warnings[0] and "UserUnit" in facts.warnings[0]

    def test_s10(self, synth):
        out, manifest = synth
        [doc] = [d for d in manifest["documents"] if d["set"] == "S10"]
        facts = _facts(out / doc["file"])
        [page] = facts.pages
        assert page.mediabox == tuple(doc["pages"][0]["mediabox"])
        assert page.cropbox == page.visible_box == tuple(doc["pages"][0]["cropbox"])
        assert page.rotate == 90
        assert page.size_pt == (822, 630)

    def test_a_visible_box_disagreement_is_a_warning(self, synth, monkeypatch):
        real = pypdfium2.PdfPage.get_bbox
        monkeypatch.setattr(pypdfium2.PdfPage, "get_bbox",
                            lambda self: tuple(v + 5 for v in real(self)))
        facts = _facts(synth[0] / "s1_baseline.pdf")
        assert len(facts.warnings) == 1 and "visible box" in facts.warnings[0]

    def test_a_rotation_disagreement_is_a_warning(self, synth, monkeypatch):
        monkeypatch.setattr(pypdfium2.PdfPage, "get_rotation", lambda self: 180)
        facts = _facts(synth[0] / "s1_baseline.pdf")
        assert len(facts.warnings) == 1 and "rotat" in facts.warnings[0].lower()


# ──────────────────────────────────────────────────── encryption, forms ──
class TestEncryptionAndForms:
    def test_owner_only_encryption_is_aesv2_revision_4(self, synth):
        facts = _facts(synth[0] / "s9_owner_only.pdf")
        assert facts.encrypted is True
        assert facts.encryption == "AESV2 R4"

    def test_an_unencrypted_file_has_no_method(self, synth):
        facts = _facts(synth[0] / "s1_baseline.pdf")
        assert (facts.encrypted, facts.encryption) == (False, None)

    @pytest.mark.parametrize("name, form_type", [
        ("13_libreoffice-form.pdf", "acroform"),
        ("07_f1040.pdf", "xfa_foreground"),
        ("09_cropped-rotated-scaled.pdf", "none"),
    ])
    def test_corpus_form_types(self, name, form_type):
        facts = _facts(pdf_corpus.corpus_file(name))
        assert facts.form_type == form_type
        assert facts.forms_initialised == (form_type != "none")

    def test_an_xfa_form_is_a_warning(self):
        facts = _facts(pdf_corpus.corpus_file("07_f1040.pdf"))
        assert any("XFA" in w for w in facts.warnings)

    def test_synthetic_form_types(self, synth):
        assert _facts(synth[0] / "s1_baseline.pdf").form_type == "none"
        s6 = _facts(synth[0] / "s6_annotations.pdf")
        assert s6.form_type == "acroform" and s6.forms_initialised

    def test_versions_of_the_file_format(self, synth):
        assert _facts(synth[0] / "s1_baseline.pdf").pdf_version == "1.3"
        assert _facts(pdf_corpus.corpus_file("13_libreoffice-form.pdf")).pdf_version == "1.5"


# ───────────────────────────────────────────────── incomplete documents ──
class TestIncompleteDocuments:
    def test_pages_are_still_described_without_pypdf(self, synth):
        data = pdf_corpus.tail_cut((synth[0] / "s1_baseline.pdf").read_bytes())
        facts = _facts(data)
        assert not facts.complete
        assert [p.kind for p in facts.problems] == [PdfErrorKind.METADATA_UNREADABLE]
        [page] = facts.pages
        assert page.visible_box == (0, 0, 612, 792) and page.rotate == 0
        assert page.mediabox is None and page.cropbox is None
        assert page.rotate_raw is None and page.user_unit is None
        assert facts.pdf_version == "1.3"

    def test_repair_notes_are_carried(self, synth):
        data = pdf_corpus.bad_startxref((synth[0] / "s1_baseline.pdf").read_bytes())
        facts = _facts(data)
        assert any("startxref" in n for n in facts.pypdf_notes)

    def test_a_page_pdfium_cannot_load_is_recorded_not_raised(self, synth, monkeypatch):
        real = pypdfium2.PdfDocument.get_page

        def get_page(self, i):
            if i == 1:
                raise pypdfium2.PdfiumError("Failed to load page.")
            return real(self, i)

        monkeypatch.setattr(pypdfium2.PdfDocument, "get_page", get_page)
        facts = _facts(synth[0] / "s3_rotate_flag.pdf")
        assert facts.pages[1].visible_box is None and facts.pages[1].rotate is None
        assert facts.pages[1].mediabox is not None             # pypdf still read it
        assert facts.pages[0].visible_box is not None
        assert any("page 2" in w for w in facts.warnings)


# ─────────────────────────────────────────────────────── library versions ──
class TestLibraryVersions:
    def test_they_match_what_is_installed(self):
        from pypdfium2.version import PDFIUM_INFO

        versions = library_versions()
        assert versions["pypdfium2"] == version("pypdfium2")
        assert versions["pypdf"] == version("pypdf")
        assert versions["cryptography"] == version("cryptography")
        assert versions["pdfium"] == str(PDFIUM_INFO.version)
        assert set(versions) == {"pypdfium2", "pdfium", "pypdf", "cryptography"}

    def test_they_are_read_once_per_process(self, monkeypatch):
        first = library_versions()
        monkeypatch.setattr(pypdf, "__version__", "0.0.0-changed")
        assert library_versions() == first

    def test_a_caller_cannot_change_the_cached_copy(self):
        library_versions()["pypdf"] = "tampered"
        assert library_versions()["pypdf"] == version("pypdf")

    def test_every_record_carries_them(self, synth):
        assert _facts(synth[0] / "s1_baseline.pdf").versions == library_versions()


# ──────────────────────────────────────────────────────── plain values ──
def _leaves(value):
    if isinstance(value, (DocumentFacts, PageFacts)):
        for field in value.__dataclass_fields__:
            yield from _leaves(getattr(value, field))
    elif isinstance(value, (tuple, list)):
        for item in value:
            yield from _leaves(item)
    elif isinstance(value, dict):
        for k, v in value.items():
            yield from _leaves(k)
            yield from _leaves(v)
    elif hasattr(value, "__dataclass_fields__"):
        for field in value.__dataclass_fields__:
            yield from _leaves(getattr(value, field))
    else:
        yield value


class TestTheRecordHoldsNoHandles:
    def test_it_holds_only_plain_values(self, synth):
        facts = _facts(synth[0] / "s3_rotate_flag.pdf")
        for leaf in _leaves(facts):
            assert leaf is None or isinstance(leaf, (str, int, float, bool, enum.Enum)), (
                type(leaf))

    def test_it_copies_and_pickles(self, synth):
        facts = _facts(synth[0] / "s9_owner_only.pdf")
        assert copy.deepcopy(facts) == facts
        assert pickle.loads(pickle.dumps(facts)) == facts

    def test_it_outlives_the_document(self, synth):
        handle = PdfDocumentHandle.open(synth[0] / "s2_mixed_rotation.pdf")
        facts = document_facts(handle)
        handle.close()
        assert facts.page_count == 6 and len(facts.pages) == 6
        assert facts.pages[1].size_pt == (792, 612)

    def test_a_closed_handle_is_refused(self, synth):
        handle = PdfDocumentHandle.open(synth[0] / "s1_baseline.pdf")
        handle.close()
        with pytest.raises(ValueError):
            document_facts(handle)

    def test_collecting_facts_leaves_no_page_open(self, synth, monkeypatch):
        opened, closed = [], []
        real = pypdfium2.PdfDocument.get_page

        def get_page(self, i):
            page = real(self, i)
            real_close = page.close
            opened.append(i)

            def close(*a, **k):
                closed.append(i)
                return real_close(*a, **k)
            page.close = close
            return page

        monkeypatch.setattr(pypdfium2.PdfDocument, "get_page", get_page)
        _facts(synth[0] / "s2_mixed_rotation.pdf")
        assert opened == closed == list(range(6))
