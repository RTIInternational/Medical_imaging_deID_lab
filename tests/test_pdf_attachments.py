"""``pdf/attachments.py`` -- files attached inside a PDF, as documents of their own.

PDF pipeline, Phase 5-5. The failure this guards against: an attachment that
goes unread while its parent reads as clean. So every attached file -- on the
document (``/EmbeddedFiles``) or on a page (``FileAttachment``) -- comes back
as a record: a PDF with its bytes, an archive walked within the parent's
depth and byte budget, anything else as a refusal. No model is loaded.
"""
from __future__ import annotations

import dataclasses
import io
import logging
import re

import pytest

pytest.importorskip("pypdfium2")
pytest.importorskip("pypdf")
pytest.importorskip("reportlab")

from pdf_containers_fixtures import std_zip, tar_bytes, tiny_pdf  # noqa: E402

from deid_lab.pdf.attachments import iter_attachments  # noqa: E402
from deid_lab.pdf.containers import ArchiveBudget, ArchiveLimits, walk  # noqa: E402
from deid_lab.pdf.coverage import not_scanned  # noqa: E402
from deid_lab.pdf.document import PdfDocumentHandle  # noqa: E402
from deid_lab.pdf.records import (  # noqa: E402
    ARCHIVE_TOTAL_LIMIT,
    DEPTH_LIMIT,
    ENCRYPTED_MEMBER,
    KIND_ARCHIVE,
    KIND_PDF,
    MEMBER_TOO_LARGE,
    NOT_EXAMINED,
    NOT_PDF,
    OK,
    UNREADABLE,
    UNSUPPORTED_FORMAT,
)
from deid_lab.pdf.workdir import MARKER_NAME, LOCK_NAME, Payload, WorkDir  # noqa: E402
from deid_lab.utils.run_stamp import new_run_id  # noqa: E402

PARENT = ("batch/parent.pdf",)
COUNTER = re.compile(r"^\d{6}\.bin$")


# ───────────────────────────────────────────────────────────── builders ──
def _pages(n: int, text: str = "Synthetic page. No real data.") -> bytes:
    from reportlab.pdfgen import canvas

    buf = io.BytesIO()
    c = canvas.Canvas(buf, pagesize=(200, 200), invariant=1)
    for i in range(n):
        c.drawString(20, 100, f"{text} {i + 1}")
        c.showPage()
    c.save()
    return buf.getvalue()


def attach(base: bytes, *, document=(), pages=(), no_file=()) -> bytes:
    """*base* with document-level attachments ``(name, data)``, page-level
    ones ``(page_index, name, data)``, and page-level file specifications
    that embed nothing ``(page_index, name)``."""
    from pypdf import PdfReader, PdfWriter
    from pypdf.generic import (ArrayObject, DecodedStreamObject, DictionaryObject,
                               FloatObject, NameObject, TextStringObject)

    writer = PdfWriter(clone_from=PdfReader(io.BytesIO(base)))
    for name, data in document:
        writer.add_attachment(name, data)

    def annotate(index, spec):
        annot = DictionaryObject({
            NameObject("/Type"): NameObject("/Annot"),
            NameObject("/Subtype"): NameObject("/FileAttachment"),
            NameObject("/Rect"): ArrayObject([FloatObject(v) for v in (10, 10, 30, 30)]),
            NameObject("/FS"): writer._add_object(spec),
        })
        page = writer.pages[index]
        if "/Annots" not in page:
            page[NameObject("/Annots")] = ArrayObject()
        page["/Annots"].append(writer._add_object(annot))

    for index, name, data in pages:
        ef = DecodedStreamObject()
        ef.set_data(data)
        ef[NameObject("/Type")] = NameObject("/EmbeddedFile")
        annotate(index, DictionaryObject({
            NameObject("/Type"): NameObject("/Filespec"),
            NameObject("/F"): TextStringObject(name),
            NameObject("/UF"): TextStringObject(name),
            NameObject("/EF"): DictionaryObject({NameObject("/F"): writer._add_object(ef)}),
        }))
    for index, name in no_file:
        annotate(index, DictionaryObject({
            NameObject("/Type"): NameObject("/Filespec"),
            NameObject("/F"): TextStringObject(name),
        }))
    out = io.BytesIO()
    writer.write(out)
    return out.getvalue()


def encrypted(data: bytes, *, user: str = "u") -> bytes:
    from pypdf import PdfReader, PdfWriter

    writer = PdfWriter(clone_from=PdfReader(io.BytesIO(data)))
    writer.encrypt(user_password=user, owner_password="owner")
    out = io.BytesIO()
    writer.write(out)
    return out.getvalue()


@dataclasses.dataclass
class Seen:
    record: object
    content: bytes | None
    spilled: bool
    files: tuple


def _content(payload: Payload) -> bytes:
    with payload.open() as fh:
        return fh.read()


def _files(work: WorkDir) -> tuple:
    return tuple(sorted(p.name for p in work.root.iterdir()
                        if p.name not in (MARKER_NAME, LOCK_NAME)))


def run(data: bytes, tmp_path, *, chain=PARENT, positions=(0,), limits=None, budget=None,
        stop_after=None):
    """Every item iter_attachments yields for *data*, with each payload's
    bytes and the work folder's files at the moment it was yielded; then the
    files left once the iteration ended (before the work folder closes)."""
    seen = []
    with WorkDir(tmp_path / "review", new_run_id()) as work:
        with PdfDocumentHandle.open(data) as handle:
            items = iter_attachments(handle, chain=chain, positions=positions, work=work,
                                     limits=limits, budget=budget)
            for item in items:
                payload = item.payload
                seen.append(Seen(item.record,
                                 _content(payload) if payload is not None else None,
                                 payload is not None and payload.path is not None,
                                 _files(work)))
                if payload is not None and payload.path is not None:
                    assert payload.path.parent == work.root
                if stop_after is not None and len(seen) >= stop_after:
                    break
            items.close()
        left = _files(work)
    return seen, left


def records(seen):
    return [(s.record.identity, s.record.kind, s.record.status) for s in seen]


INNER = tiny_pdf("Attached page. No real data.")


# ─────────────────────────────────────────────────────── the attachment shapes ──
class TestEachShape:
    def test_nothing_attached_yields_nothing(self, tmp_path):
        seen, left = run(_pages(1), tmp_path)
        assert seen == [] and left == ()

    def test_a_document_level_pdf_is_a_nested_document(self, tmp_path):
        seen, _ = run(attach(_pages(1), document=[("inner.pdf", INNER)]), tmp_path)
        assert records(seen) == [("batch/parent.pdf!/inner.pdf", KIND_PDF, OK)]
        assert seen[0].content == INNER
        assert seen[0].record.positions == (0, 0)
        assert seen[0].record.chain == PARENT + ("inner.pdf",)
        assert seen[0].record.size == len(INNER)

    def test_a_page_level_pdf_is_a_nested_document(self, tmp_path):
        seen, _ = run(attach(_pages(3), pages=[(1, "on_page.pdf", INNER)]), tmp_path)
        assert records(seen) == [("batch/parent.pdf!/on_page.pdf", KIND_PDF, OK)]
        assert seen[0].content == INNER
        assert "page 2" in seen[0].record.detail

    def test_document_level_first_then_pages_in_order(self, tmp_path):
        other = tiny_pdf("Another attached page.")
        data = attach(_pages(3), document=[("d1.pdf", INNER), ("d2.txt", b"plain")],
                      pages=[(2, "p3.pdf", other), (0, "p1.pdf", INNER)])
        seen, _ = run(data, tmp_path)
        assert [s.record.chain[-1] for s in seen] == ["d1.pdf", "d2.txt", "p1.pdf", "p3.pdf"]
        assert [s.record.positions for s in seen] == [(0, 0), (0, 1), (0, 2), (0, 3)]
        assert len({(s.record.chain, s.record.positions) for s in seen}) == 4

    def test_an_attached_zip_is_walked(self, tmp_path):
        bundle = std_zip([("inside.pdf", INNER), ("notes.txt", b"no data")])
        seen, _ = run(attach(_pages(1), document=[("bundle.zip", bundle)]), tmp_path)
        assert records(seen) == [
            ("batch/parent.pdf!/bundle.zip!/inside.pdf", KIND_PDF, OK),
            ("batch/parent.pdf!/bundle.zip", KIND_ARCHIVE, OK)]
        assert seen[0].content == INNER
        assert seen[0].record.positions == (0, 0, 0)
        assert seen[1].record.pdfs_found == 1 and seen[1].record.not_pdf == 1

    def test_an_attached_tar_on_a_page_is_walked(self, tmp_path):
        bundle = tar_bytes([("deep/inside.pdf", INNER)], compression="gz")
        seen, _ = run(attach(_pages(2), pages=[(1, "bundle.tgz", bundle)]), tmp_path)
        assert records(seen) == [
            ("batch/parent.pdf!/bundle.tgz!/deep/inside.pdf", KIND_PDF, OK),
            ("batch/parent.pdf!/bundle.tgz", KIND_ARCHIVE, OK)]
        assert seen[0].content == INNER

    def test_a_pdf_misnamed_as_text_is_still_a_pdf(self, tmp_path):
        seen, _ = run(attach(_pages(1), document=[("readme.txt", INNER)]), tmp_path)
        assert records(seen) == [("batch/parent.pdf!/readme.txt", KIND_PDF, OK)]

    def test_a_non_pdf_is_a_record_never_dropped(self, tmp_path):
        data = attach(_pages(2), document=[("labs.txt", b"synthetic, no data\n")],
                      pages=[(1, "photo.jpg", b"\xff\xd8\xff\xe0 not really")])
        seen, _ = run(data, tmp_path)
        assert records(seen) == [("batch/parent.pdf!/labs.txt", "entry", NOT_PDF),
                                 ("batch/parent.pdf!/photo.jpg", "entry", NOT_PDF)]
        assert all(s.content is None for s in seen)
        assert all(not s.record.complete or s.record.status != OK for s in seen)

    def test_an_empty_attachment_is_a_record(self, tmp_path):
        seen, _ = run(attach(_pages(1), document=[("empty.bin", b"")]), tmp_path)
        assert records(seen) == [("batch/parent.pdf!/empty.bin", "entry", NOT_PDF)]

    @pytest.mark.parametrize("name", ["empty.pdf", "NOTE.PDF"])
    def test_one_named_pdf_that_is_not_is_a_pdf_that_failed(self, tmp_path, name):
        """5-15: a file that claims to be a PDF by its name and is not one is
        recorded as a PDF that is not one -- an error, as an archive member
        or a listed file named .pdf is -- not as an attached non-PDF."""
        for data in (b"", b"just some text, no data\n"):
            seen, _ = run(attach(_pages(1), document=[(name, data)]), tmp_path)
            assert records(seen) == [(f"batch/parent.pdf!/{name}", KIND_PDF, NOT_PDF)]

    def test_seven_zip_is_recorded_unsupported(self, tmp_path):
        seen, _ = run(attach(_pages(1), document=[("x.7z", b"7z\xbc\xaf\x27\x1c" + b"\0" * 40)]),
                      tmp_path)
        assert records(seen) == [("batch/parent.pdf!/x.7z", KIND_ARCHIVE, UNSUPPORTED_FORMAT)]
        assert seen[0].record.complete is False

    def test_an_encrypted_attached_pdf_is_an_error_record(self, tmp_path):
        seen, left = run(attach(_pages(1), document=[("locked.pdf", encrypted(INNER))]),
                         tmp_path)
        assert records(seen) == [("batch/parent.pdf!/locked.pdf", KIND_PDF, ENCRYPTED_MEMBER)]
        assert seen[0].content is None
        assert "encrypted" in seen[0].record.detail
        assert left == ()

    def test_an_owner_password_only_pdf_opens(self, tmp_path):
        seen, _ = run(attach(_pages(1), document=[("owner.pdf", encrypted(INNER, user=""))]),
                      tmp_path)
        assert records(seen) == [("batch/parent.pdf!/owner.pdf", KIND_PDF, OK)]

    def test_a_file_specification_with_nothing_embedded_is_unreadable(self, tmp_path):
        seen, _ = run(attach(_pages(1), no_file=[(0, "external.pdf")]), tmp_path)
        assert records(seen) == [("batch/parent.pdf!/external.pdf", "entry", UNREADABLE)]
        assert seen[0].record.complete is False

    def test_an_unsafe_name_is_read_and_flagged(self, tmp_path):
        data = attach(_pages(1), document=[("../evil.pdf", INNER),
                                           ("C:\\Windows\\x.pdf", INNER), ("fine.pdf", INNER)])
        seen, left = run(data, tmp_path, limits=ArchiveLimits(spill_bytes=10))
        assert [(s.record.chain[-1], s.record.status, s.record.unsafe_name) for s in seen] == [
            ("../evil.pdf", OK, True), ("C:\\Windows\\x.pdf", OK, True), ("fine.pdf", OK, False)]
        assert all(s.content == INNER for s in seen)
        assert left == ()
        assert not (tmp_path / "evil.pdf").exists()

    def test_names_are_read_verbatim_on_every_platform(self, tmp_path):
        """pdfium turns '/' into '\\' on Windows and drops a one-character
        name; the identity is the file specification's own name."""
        data = attach(_pages(1), document=[("dir/sub.pdf", INNER), ("a", INNER)],
                      pages=[(0, "x/y.pdf", INNER)])
        seen, _ = run(data, tmp_path)
        assert [s.record.identity for s in seen] == [
            "batch/parent.pdf!/a", "batch/parent.pdf!/dir/sub.pdf",
            "batch/parent.pdf!/x/y.pdf"]

    def test_without_pypdf_pdfiums_names_are_used(self, tmp_path, monkeypatch):
        monkeypatch.setattr(PdfDocumentHandle, "pypdf", property(lambda self: None))
        data = attach(_pages(1), document=[("inner.pdf", INNER)],
                      pages=[(0, "page.pdf", INNER)])
        seen, _ = run(data, tmp_path)
        assert records(seen) == [("batch/parent.pdf!/inner.pdf", KIND_PDF, OK),
                                 ("batch/parent.pdf!/page.pdf", KIND_PDF, OK)]


# ──────────────────────────────────────────────────────────── limits ──
class TestLimits:
    def test_the_size_limit_bounds_attachments(self, tmp_path):
        small = ArchiveLimits(max_member_bytes=len(INNER) - 1)
        seen, _ = run(attach(_pages(1), document=[("big.pdf", INNER), ("ok.txt", b"x")]),
                      tmp_path, limits=small)
        assert records(seen) == [("batch/parent.pdf!/big.pdf", "entry", MEMBER_TOO_LARGE),
                                 ("batch/parent.pdf!/ok.txt", "entry", NOT_PDF)]
        assert seen[0].content is None and seen[0].record.size == len(INNER)

    def test_depth_is_the_parents(self, tmp_path):
        """A PDF is a layer, as an archive is: its attachments are opened
        only while its chain is within ``max_depth``."""
        data = attach(_pages(1), document=[("inner.pdf", INNER),
                                           ("bundle.zip", std_zip([("z.pdf", INNER)]))])
        three = ("a.zip", "b.zip", "c.pdf")
        seen, _ = run(data, tmp_path, chain=three, positions=(0, 1, 2))
        # the name tree is sorted: bundle.zip comes first
        assert records(seen) == [
            ("a.zip!/b.zip!/c.pdf!/bundle.zip", KIND_ARCHIVE, DEPTH_LIMIT),
            ("a.zip!/b.zip!/c.pdf!/inner.pdf", KIND_PDF, OK)]
        assert seen[1].record.positions == (0, 1, 2, 1)

        two = ("a.zip", "c.pdf")
        seen, _ = run(data, tmp_path, chain=two, positions=(0, 2))
        assert records(seen) == [
            ("a.zip!/c.pdf!/bundle.zip!/z.pdf", KIND_PDF, OK),
            ("a.zip!/c.pdf!/bundle.zip", KIND_ARCHIVE, OK),
            ("a.zip!/c.pdf!/inner.pdf", KIND_PDF, OK)]

        four = three + ("d.pdf",)
        seen, left = run(data, tmp_path, chain=four, positions=(0, 1, 2, 0))
        assert records(seen) == [
            ("a.zip!/b.zip!/c.pdf!/d.pdf!/bundle.zip", "entry", DEPTH_LIMIT),
            ("a.zip!/b.zip!/c.pdf!/d.pdf!/inner.pdf", "entry", DEPTH_LIMIT)]
        assert all(s.content is None and not s.record.complete for s in seen)
        assert left == ()

    def test_nesting_to_the_depth_limit(self, tmp_path):
        """Nested the way the runner will nest them: each attached PDF opened
        and its own attachments read, until the limit records the rest."""
        level4 = tiny_pdf("level 4")
        level3 = attach(tiny_pdf("level 3"), document=[("l4.pdf", level4)])
        level2 = attach(tiny_pdf("level 2"), document=[("l3.pdf", level3)])
        level1 = attach(tiny_pdf("level 1"), document=[("l2.pdf", level2)])
        top = attach(_pages(1), document=[("l1.pdf", level1)])
        found = []
        with WorkDir(tmp_path / "review", new_run_id()) as work:
            budget = ArchiveBudget(ArchiveLimits())

            def expand(data, chain, positions):
                with PdfDocumentHandle.open(data) as handle:
                    for item in iter_attachments(handle, chain=chain, positions=positions,
                                                 work=work, budget=budget):
                        record = item.record
                        found.append((record.identity, record.status))
                        if record.kind == KIND_PDF and record.status == OK:
                            expand(_content(item.payload), record.chain, record.positions)
            expand(top, ("top.pdf",), (0,))
        assert found == [("top.pdf!/l1.pdf", OK),
                         ("top.pdf!/l1.pdf!/l2.pdf", OK),
                         ("top.pdf!/l1.pdf!/l2.pdf!/l3.pdf", OK),
                         ("top.pdf!/l1.pdf!/l2.pdf!/l3.pdf!/l4.pdf", DEPTH_LIMIT)]

    def test_the_byte_budget_is_shared_with_archive_members(self, tmp_path):
        """The parent came out of an archive: what the walk wrote out counts
        against the attachments too, and the walk inside an attached archive
        charges the same budget."""
        parent = attach(_pages(1), document=[("a1.pdf", INNER), ("a2.pdf", INNER),
                                             ("a3.txt", b"x")])
        outer = std_zip([("parent.pdf", parent)])
        limit = len(parent) + len(INNER) + 10
        budget = ArchiveBudget(ArchiveLimits(max_total_bytes=limit))
        with WorkDir(tmp_path / "walk", new_run_id()) as work:
            members = [item for item in walk(Payload(data=outer), ["outer.zip"], [0], budget,
                                             work) if item.record.kind == KIND_PDF]
            assert budget.used == len(parent)
            for item in members:
                item.payload.close()
        seen, _ = run(parent, tmp_path, chain=("outer.zip", "parent.pdf"), positions=(0, 0),
                      budget=budget)
        assert records(seen) == [
            ("outer.zip!/parent.pdf!/a1.pdf", KIND_PDF, OK),
            ("outer.zip!/parent.pdf!/a2.pdf", "entry", ARCHIVE_TOTAL_LIMIT),
            ("outer.zip!/parent.pdf!/a3.txt", "entry", NOT_EXAMINED)]
        assert budget.used == len(parent) + len(INNER) and budget.exhausted

    def test_an_attached_archive_charges_the_same_budget(self, tmp_path):
        bundle = std_zip([("inside.pdf", INNER)])
        budget = ArchiveBudget(ArchiveLimits())
        run(attach(_pages(1), document=[("bundle.zip", bundle)]), tmp_path, budget=budget)
        assert budget.used == len(bundle) + len(INNER)

    def test_limits_and_budget_must_agree(self, tmp_path):
        with pytest.raises(ValueError):
            run(attach(_pages(1), document=[("a.pdf", INNER)]), tmp_path,
                limits=ArchiveLimits(max_depth=2), budget=ArchiveBudget(ArchiveLimits()))


# ───────────────────────────────────────────────────── temporary files ──
class TestTemporaryFiles:
    LIMITS = ArchiveLimits(spill_bytes=64)

    def _data(self):
        return attach(_pages(2), document=[("Jane_Doe_scan.pdf", INNER),
                                           ("bundle.zip", std_zip([("Doe_inner.pdf", INNER)]))],
                      pages=[(1, "Doe_page.pdf", INNER)])

    def test_spilled_payloads_are_counter_named_in_the_run_folder(self, tmp_path):
        seen, left = run(self._data(), tmp_path, limits=self.LIMITS)
        pdfs = [s for s in seen if s.record.kind == KIND_PDF]
        assert len(pdfs) == 3 and all(s.spilled and s.content == INNER for s in pdfs)
        for s in seen:
            assert all(COUNTER.match(name) for name in s.files), s.files
        assert left == ()

    def test_files_are_removed_when_the_iteration_is_abandoned(self, tmp_path):
        seen, left = run(self._data(), tmp_path, limits=self.LIMITS, stop_after=1)
        assert len(seen) == 1 and seen[0].files
        assert left == ()

    def test_each_payload_is_closed_before_the_next_item(self, tmp_path):
        seen, _ = run(self._data(), tmp_path, limits=self.LIMITS)
        # one PDF payload (and at most the archive it came from) at a time
        assert max(len(s.files) for s in seen) <= 2

    def test_an_encrypted_pdf_leaves_no_file(self, tmp_path):
        seen, left = run(attach(_pages(1), document=[("locked.pdf", encrypted(INNER))]),
                         tmp_path, limits=self.LIMITS)
        assert [s.record.status for s in seen] == [ENCRYPTED_MEMBER]
        assert seen[0].files == () and left == ()

    def test_nothing_goes_to_the_system_temp_folder(self, tmp_path, monkeypatch):
        import tempfile

        def refuse(*_a, **_k):
            raise AssertionError("the system temp folder was used")
        for name in ("mkstemp", "mkdtemp", "NamedTemporaryFile", "TemporaryFile",
                     "SpooledTemporaryFile", "TemporaryDirectory"):
            monkeypatch.setattr(tempfile, name, refuse)
        seen, left = run(self._data(), tmp_path, limits=self.LIMITS)
        assert len(seen) == 4 and left == ()


# ────────────────────────────────────────────────────────────── logs ──
class TestLogs:
    def test_only_counts_are_logged(self, tmp_path, caplog):
        caplog.set_level(logging.DEBUG)
        data = attach(_pages(2), document=[("Jane_Doe_scan.pdf", INNER),
                                           ("Jane_Doe_labs.txt", b"x"),
                                           ("Doe_locked.pdf", encrypted(INNER))],
                      pages=[(1, "Fairbanks_note.pdf", INNER)])
        run(data, tmp_path, chain=("Patient_Smith/visit.pdf",))
        logged = "\n".join(r.getMessage() for r in caplog.records
                           if r.name.startswith("deid_lab"))
        assert "attachment" in logged.lower()
        for planted in ("Jane", "Doe", "Fairbanks", "Smith", "visit", "scan", "labs"):
            assert planted not in logged, planted

    def test_the_log_counts_by_status(self, tmp_path, caplog):
        caplog.set_level(logging.INFO, logger="deid_lab.pdf.attachments")
        data = attach(_pages(1), document=[("a.pdf", INNER), ("b.txt", b"x"),
                                           ("c.pdf", INNER)])
        run(data, tmp_path)
        messages = [r.getMessage() for r in caplog.records
                    if r.name == "deid_lab.pdf.attachments"]
        assert len(messages) == 1
        assert "3 record(s)" in messages[0] and "2 ok" in messages[0] \
            and "1 not_pdf" in messages[0]


# ─────────────────────────────────────────────────────────── coverage ──
class TestCoverage:
    """``not_scanned`` lists attached PDFs as unscanned by default; with
    ``attachments_scanned=True`` -- once 5-6 scans them -- it lists only the
    attachments whose contents no scan reads."""

    def _data(self):
        return attach(_pages(2), document=[("labs.txt", b"no data"), ("scan.pdf", INNER),
                                           ("bundle.zip", std_zip([("x.pdf", INNER)])),
                                           ("x.7z", b"7z\xbc\xaf\x27\x1c" + b"\0" * 40)],
                      pages=[(1, "page.pdf", INNER), (0, "page.txt", b"plain")])

    def _places(self, **kwargs):
        with PdfDocumentHandle.open(self._data()) as handle:
            return {n.place: n.count for n in not_scanned(handle, **kwargs)}

    def test_the_default_is_unchanged(self):
        assert self._places() == {"attachment_contents": 4, "attachment_pdfs": 2}

    def test_scanned_attachments_are_not_listed(self):
        assert self._places(attachments_scanned=True) == {"attachment_contents": 3}
