"""PDF pipeline 2b-1 -- opening a document, and saying exactly why it would not open.

A PDF that cannot be read must become an error row, never a clean one: an
encrypted file holds PHI nobody looked at. So every way a file can fail to
open gets its own :class:`PdfErrorKind`, decided from pdfium's error *code*
(the message text is free to change between builds), and the detail carries
no path -- file names are PHI.

The damaged files are made the way the 2b probes made them
(``tests/pdf_corpus.py``); the library behaviour each test relies on is
asserted directly in :class:`TestTheProbedLibraryFacts`, so a pdfium or pypdf
upgrade that changes it fails there first, with a clear name.
"""
from __future__ import annotations

import io
import logging
import os
import pathlib
import shutil
import sys

import pytest

pypdfium2 = pytest.importorskip("pypdfium2")
pypdf = pytest.importorskip("pypdf")
pytest.importorskip("reportlab")

import pdf_corpus  # noqa: E402  (tests/ is on sys.path)
from deid_lab.pdf import document as document_module  # noqa: E402
from deid_lab.pdf.document import (  # noqa: E402
    PdfDocumentHandle,
    PdfErrorKind,
    PdfOpenError,
)

windows_only = pytest.mark.skipif(
    sys.platform != "win32", reason="only Windows refuses to delete an open file")


@pytest.fixture(scope="module")
def synth(tmp_path_factory):
    return pdf_corpus.synth_corpus(tmp_path_factory)


def _bytes(synth, name):
    out, _manifest = synth
    return (out / name).read_bytes()


def _write(tmp_path, data, name="document.pdf"):
    path = tmp_path / name
    path.write_bytes(data)
    return path


def _open_error(source) -> PdfOpenError:
    with pytest.raises(PdfOpenError) as info:
        PdfDocumentHandle.open(source)
    return info.value


# ─────────────────────────────────────────────── the library facts we use ──
class TestTheProbedLibraryFacts:
    """What 2b relies on, asserted against the installed libraries."""

    def test_pdfium_reports_a_password_as_error_code_4(self, synth):
        data = _bytes(synth, "s9_user_password.pdf")
        for password in (None, "", "wrong"):
            with pytest.raises(pypdfium2.PdfiumError) as info:
                pypdfium2.PdfDocument(data, password=password)
            assert info.value.err_code == 4

    def test_pdfium_reports_truncation_as_a_format_error(self, synth):
        with pytest.raises(pypdfium2.PdfiumError) as info:
            pypdfium2.PdfDocument(_bytes(synth, "s9_truncated.pdf"))
        assert info.value.err_code == 3

    def test_pypdf_cannot_decrypt_the_user_password_file(self, synth):
        reader = pypdf.PdfReader(io.BytesIO(_bytes(synth, "s9_user_password.pdf")))
        with pytest.raises(pypdf.errors.FileNotDecryptedError):
            len(reader.pages)

    def test_the_count_tamper_splits_the_libraries(self, synth):
        data = pdf_corpus.count_tamper(_bytes(synth, "s3_rotate_flag.pdf"), 3, 5)
        assert len(pypdfium2.PdfDocument(data)) == 5
        assert len(pypdf.PdfReader(io.BytesIO(data), strict=False).pages) == 3

    def test_without_startxref_pdfium_opens_and_pypdf_does_not(self, synth):
        data = pdf_corpus.tail_cut(_bytes(synth, "s1_baseline.pdf"))
        assert b"startxref" not in data and b"%%EOF" not in data
        assert len(pypdfium2.PdfDocument(data)) == 1
        for strict in (False, True):
            with pytest.raises(Exception):
                len(pypdf.PdfReader(io.BytesIO(data), strict=strict).pages)

    def test_without_xref_and_trailer_neither_opens(self, synth):
        data = pdf_corpus.xref_and_trailer_cut(_bytes(synth, "s1_baseline.pdf"))
        assert b"trailer" not in data
        with pytest.raises(pypdfium2.PdfiumError) as info:
            pypdfium2.PdfDocument(data)
        assert info.value.err_code == 3


# ──────────────────────────────────────────────────────── classification ──
class TestEachFailureHasItsOwnKind:
    def test_a_user_password_file_is_encrypted(self, synth, tmp_path):
        path = _write(tmp_path, _bytes(synth, "s9_user_password.pdf"), "Fairbanks_Maria.pdf")
        err = _open_error(path)
        assert err.kind is PdfErrorKind.ENCRYPTED
        assert err.kind.fatal

    def test_the_detail_never_names_the_file(self, synth, tmp_path):
        """File names are PHI. Not the path, not the name, not the stem."""
        cases = {
            "s9_user_password.pdf": PdfErrorKind.ENCRYPTED,
            "s9_truncated.pdf": PdfErrorKind.CORRUPT,
            "s8_not_really.pdf": PdfErrorKind.CORRUPT,
        }
        for source, kind in cases.items():
            path = _write(tmp_path, _bytes(synth, source), "Okafor_Linda_DOB.pdf")
            err = _open_error(path)
            assert err.kind is kind
            for text in (str(err), err.detail, repr(err)):
                assert str(tmp_path) not in text
                assert "Okafor" not in text and "Linda" not in text
        err = _open_error(tmp_path / "Okafor_Linda_missing.pdf")
        assert "Okafor" not in str(err) and str(tmp_path) not in str(err)
        # Nor in the chain a traceback would print.
        assert err.__cause__ is None and err.__suppress_context__

    def test_an_owner_password_only_file_opens(self, synth):
        with PdfDocumentHandle.open(_bytes(synth, "s9_owner_only.pdf")) as handle:
            assert handle.encrypted is True
            assert handle.page_count == 1
            assert handle.complete

    def test_an_unencrypted_file_says_so(self, synth):
        with PdfDocumentHandle.open(_bytes(synth, "s1_baseline.pdf")) as handle:
            assert handle.encrypted is False

    def test_a_truncated_file_is_corrupt(self, synth):
        assert _open_error(_bytes(synth, "s9_truncated.pdf")).kind is PdfErrorKind.CORRUPT

    def test_a_text_file_named_pdf_is_corrupt(self, synth, tmp_path):
        path = _write(tmp_path, _bytes(synth, "s8_not_really.pdf"))
        assert _open_error(path).kind is PdfErrorKind.CORRUPT

    def test_no_xref_and_no_trailer_is_corrupt(self, synth):
        data = pdf_corpus.xref_and_trailer_cut(_bytes(synth, "s1_baseline.pdf"))
        assert _open_error(data).kind is PdfErrorKind.CORRUPT

    def test_empty_bytes_are_corrupt(self):
        assert _open_error(b"").kind is PdfErrorKind.CORRUPT

    def test_a_missing_file_is_unreadable(self, tmp_path):
        assert _open_error(tmp_path / "absent.pdf").kind is PdfErrorKind.UNREADABLE

    def test_a_directory_is_unreadable(self, tmp_path):
        assert _open_error(tmp_path).kind is PdfErrorKind.UNREADABLE

    def test_a_page_count_disagreement_is_fatal(self, synth):
        data = pdf_corpus.count_tamper(_bytes(synth, "s3_rotate_flag.pdf"), 3, 5)
        err = _open_error(data)
        assert err.kind is PdfErrorKind.PAGE_COUNT_MISMATCH
        assert err.kind.fatal
        assert "5" in err.detail and "3" in err.detail

    @pytest.mark.parametrize("code, kind", [
        (0, PdfErrorKind.CORRUPT),        # opened, but no pages
        (1, PdfErrorKind.CORRUPT),        # unknown
        (2, PdfErrorKind.UNREADABLE),     # file
        (3, PdfErrorKind.CORRUPT),        # format
        (4, PdfErrorKind.ENCRYPTED),      # password
        (5, PdfErrorKind.UNSUPPORTED_SECURITY),
        (6, PdfErrorKind.CORRUPT),        # page
        (None, PdfErrorKind.CORRUPT),
    ])
    def test_the_code_decides_not_the_message(self, monkeypatch, code, kind):
        """Each message names a *different* failure from its code."""
        def refuse(*_args, **_kwargs):
            raise pypdfium2.PdfiumError(
                "Failed to load document (PDFium: Incorrect password error, "
                "unsupported security scheme, file not found).", err_code=code)
        monkeypatch.setattr(document_module.pdfium, "PdfDocument", refuse)
        assert _open_error(b"%PDF-1.4 anything").kind is kind

    def test_an_os_error_is_unreadable(self, monkeypatch):
        def refuse(*_args, **_kwargs):
            raise PermissionError(13, "Permission denied", "C:/patients/Okafor.pdf")
        monkeypatch.setattr(document_module.pdfium, "PdfDocument", refuse)
        err = _open_error(b"%PDF-1.4 anything")
        assert err.kind is PdfErrorKind.UNREADABLE
        assert "Okafor" not in str(err)


class TestTheKindsThemselves:
    def test_document_level_failures_are_fatal(self):
        fatal = {k for k in PdfErrorKind if k.fatal}
        assert fatal == {PdfErrorKind.ENCRYPTED, PdfErrorKind.UNSUPPORTED_SECURITY,
                         PdfErrorKind.CORRUPT, PdfErrorKind.PAGE_COUNT_MISMATCH,
                         PdfErrorKind.UNREADABLE}

    def test_metadata_and_page_problems_are_not(self):
        for kind in (PdfErrorKind.METADATA_UNREADABLE, PdfErrorKind.PAGE_LOAD_FAILED,
                     PdfErrorKind.RENDER_FAILED, PdfErrorKind.PAGE_TOO_LARGE,
                     PdfErrorKind.BAD_GEOMETRY):
            assert not kind.fatal

    def test_kinds_are_strings_for_a_ledger(self):
        assert PdfErrorKind.ENCRYPTED == "encrypted"
        assert PdfErrorKind("page_too_large") is PdfErrorKind.PAGE_TOO_LARGE

    def test_an_open_error_needs_a_fatal_kind(self):
        with pytest.raises(ValueError):
            PdfOpenError(PdfErrorKind.METADATA_UNREADABLE, "not a reason to refuse")


# ─────────────────────────────────────────────────── repair, and pypdf ──
class TestRepairsAndHalfReadableFiles:
    def test_a_bad_startxref_opens_with_a_repair_note(self, synth):
        data = pdf_corpus.bad_startxref(_bytes(synth, "s1_baseline.pdf"))
        with PdfDocumentHandle.open(data) as handle:
            assert handle.page_count == 1
            assert handle.complete
            assert any("startxref" in note for note in handle.pypdf_notes), handle.pypdf_notes

    def test_a_clean_file_has_no_notes(self, synth):
        with PdfDocumentHandle.open(_bytes(synth, "s1_baseline.pdf")) as handle:
            assert handle.pypdf_notes == ()
            assert handle.problems == ()

    def test_notes_do_not_leak_to_other_pypdf_reads(self, synth, caplog):
        """The capture is removed after open; pypdf logging is left as found."""
        logger = logging.getLogger("pypdf")
        handlers, level = list(logger.handlers), logger.level
        data = pdf_corpus.bad_startxref(_bytes(synth, "s1_baseline.pdf"))
        with PdfDocumentHandle.open(data):
            pass
        assert logger.handlers == handlers and logger.level == level

    def test_without_startxref_the_pages_open_and_the_document_is_incomplete(self, synth):
        """Operator decision: scan the pages anyway, record why the rest can't be."""
        data = pdf_corpus.tail_cut(_bytes(synth, "s1_baseline.pdf"))
        with PdfDocumentHandle.open(data) as handle:
            assert handle.page_count == 1
            assert handle.pypdf is None
            assert not handle.complete
            assert [p.kind for p in handle.problems] == [PdfErrorKind.METADATA_UNREADABLE]
            assert not handle.problems[0].kind.fatal
            page = handle.pdfium[0]
            assert page.render(scale=0.5).to_numpy().shape[2] == 3
            page.close()

    def test_a_pypdf_failure_detail_names_no_file(self, synth, tmp_path):
        path = _write(tmp_path, pdf_corpus.tail_cut(_bytes(synth, "s1_baseline.pdf")),
                      "Brennan_Karen.pdf")
        with PdfDocumentHandle.open(path) as handle:
            detail = handle.problems[0].detail
            assert "Brennan" not in detail and str(tmp_path) not in detail
            assert detail  # but it does say something

    def test_both_libraries_are_available_on_a_good_file(self, synth):
        with PdfDocumentHandle.open(_bytes(synth, "s3_rotate_flag.pdf")) as handle:
            assert len(handle.pdfium) == 3
            assert len(handle.pypdf.pages) == 3


# ──────────────────────────────────────────────────────────────── forms ──
class TestForms:
    def test_a_form_document_gets_its_form_environment(self, synth):
        """S6 has an AcroForm: pdfium must draw its filled values."""
        with PdfDocumentHandle.open(_bytes(synth, "s6_annotations.pdf")) as handle:
            assert handle.form_type == 1
            assert handle.forms_initialised
            assert handle.pdfium.formenv is not None

    def test_a_plain_document_gets_none(self, synth):
        with PdfDocumentHandle.open(_bytes(synth, "s1_baseline.pdf")) as handle:
            assert handle.form_type == 0
            assert not handle.forms_initialised
            assert handle.pdfium.formenv is None

    def test_forms_are_initialised_before_any_page_is_loaded(self, synth, monkeypatch):
        calls = []
        real_init = pypdfium2.PdfDocument.init_forms
        real_page = pypdfium2.PdfDocument.get_page

        def init_forms(self, *a, **k):
            calls.append("init_forms")
            return real_init(self, *a, **k)

        def get_page(self, *a, **k):
            calls.append("get_page")
            return real_page(self, *a, **k)

        monkeypatch.setattr(pypdfium2.PdfDocument, "init_forms", init_forms)
        monkeypatch.setattr(pypdfium2.PdfDocument, "get_page", get_page)
        with PdfDocumentHandle.open(_bytes(synth, "s6_annotations.pdf")) as handle:
            handle.pdfium[0].close()
        assert calls[0] == "init_forms", calls


# ────────────────────────────────────────────────────────── the lifecycle ──
class TestClosing:
    def test_close_is_idempotent(self, synth):
        handle = PdfDocumentHandle.open(_bytes(synth, "s1_baseline.pdf"))
        handle.close()
        handle.close()
        assert handle.closed

    def test_a_closed_handle_refuses_use(self, synth):
        handle = PdfDocumentHandle.open(_bytes(synth, "s1_baseline.pdf"))
        handle.close()
        with pytest.raises(ValueError):
            handle.pdfium
        with pytest.raises(ValueError):
            handle.pypdf

    def test_the_with_block_closes(self, synth):
        with PdfDocumentHandle.open(_bytes(synth, "s1_baseline.pdf")) as handle:
            assert not handle.closed
        assert handle.closed

    def test_no_password_parameter_exists(self):
        """Never take a password: a locked file is an error row, full stop."""
        import inspect

        assert list(inspect.signature(PdfDocumentHandle.open).parameters) == ["path_or_bytes"]

    def test_the_repr_names_no_file(self, synth, tmp_path):
        path = _write(tmp_path, _bytes(synth, "s1_baseline.pdf"), "Moreau_David.pdf")
        with PdfDocumentHandle.open(path) as handle:
            assert "Moreau" not in repr(handle) and str(tmp_path) not in repr(handle)


@windows_only
class TestTheWindowsFileLockIsReleased:
    """pdfium holds the OS handle of a file it opened by path until close().

    A temp file holding PHI that cannot be deleted stays behind, so every path
    out of a handle -- close, an exception in the ``with`` body, a failed open
    -- must release it.
    """

    def _copy(self, synth, tmp_path, name="s1_baseline.pdf", data=None):
        path = tmp_path / "held.pdf"
        if data is None:
            shutil.copyfile(synth[0] / name, path)
        else:
            path.write_bytes(data)
        return path

    def test_the_file_is_locked_while_open_and_free_after_close(self, synth, tmp_path):
        path = self._copy(synth, tmp_path)
        handle = PdfDocumentHandle.open(path)
        with pytest.raises(PermissionError):
            os.remove(path)
        handle.close()
        os.remove(path)

    def test_an_exception_in_the_with_block_releases_it(self, synth, tmp_path):
        path = self._copy(synth, tmp_path)
        with pytest.raises(RuntimeError):
            with PdfDocumentHandle.open(path):
                raise RuntimeError("the scan failed")
        os.remove(path)

    def test_a_failed_open_releases_it(self, synth, tmp_path):
        """pdfium opened this one; the page-count check then refused it."""
        data = pdf_corpus.count_tamper(_bytes(synth, "s3_rotate_flag.pdf"), 3, 5)
        path = self._copy(synth, tmp_path, data=data)
        with pytest.raises(PdfOpenError):
            PdfDocumentHandle.open(path)
        os.remove(path)

    def test_an_unexpected_failure_in_the_pypdf_step_releases_it(
            self, synth, tmp_path, monkeypatch):
        class Interrupted(BaseException):
            pass

        def explode(*_a, **_k):
            raise Interrupted()

        monkeypatch.setattr(document_module, "PdfReader", explode)
        path = self._copy(synth, tmp_path)
        with pytest.raises(Interrupted):
            PdfDocumentHandle.open(path)
        os.remove(path)

    def test_an_incomplete_document_still_holds_until_closed(self, synth, tmp_path):
        data = pdf_corpus.tail_cut(_bytes(synth, "s1_baseline.pdf"))
        path = self._copy(synth, tmp_path, data=data)
        with PdfDocumentHandle.open(path) as handle:
            assert not handle.complete
            with pytest.raises(PermissionError):
                os.remove(path)
        os.remove(path)


# ──────────────────────────────────────────────────────────── the corpus ──
class TestThePublicCorpus:
    def test_every_file_opens_with_the_page_count_sources_md_records(self):
        inventory = pdf_corpus.corpus_inventory()
        assert len(inventory) == 15
        for name, pages in sorted(inventory.items()):
            with PdfDocumentHandle.open(pdf_corpus.corpus_file(name)) as handle:
                assert handle.page_count == pages, name
                assert handle.complete, (name, handle.problems)
                assert not handle.encrypted, name


# ───────────────────────────────────────────────────────── dependencies ──
class TestRuntimeDependencies:
    """2b makes both libraries runtime dependencies; pypdf needs
    ``cryptography`` for AES, which every owner-password file from Acrobat uses."""

    def _dependencies(self):
        try:
            import tomllib
        except ImportError:  # pragma: no cover -- Python 3.10
            tomllib = pytest.importorskip("tomli")
        root = pathlib.Path(__file__).resolve().parents[1]
        with open(root / "pyproject.toml", "rb") as fh:
            return tomllib.load(fh)["project"]["dependencies"]

    def test_the_pdf_libraries_are_declared(self):
        deps = self._dependencies()
        assert "pypdfium2>=5.7,<6" in deps
        assert "pypdf>=6.19,<7" in deps
        assert "cryptography>=3.1" in deps

    def test_the_installed_versions_satisfy_them(self):
        from importlib.metadata import version

        from packaging.specifiers import SpecifierSet

        for requirement in ("pypdfium2>=5.7,<6", "pypdf>=6.19,<7", "cryptography>=3.1"):
            name, _, spec = requirement.partition(">=")
            assert version(name) in SpecifierSet(">=" + spec), requirement

    def test_aes_decryption_actually_works(self, synth):
        """The owner-only S9 file is AES-128: pypdf reads it only with cryptography."""
        with PdfDocumentHandle.open(_bytes(synth, "s9_owner_only.pdf")) as handle:
            assert handle.pypdf is not None
            assert len(handle.pypdf.pages) == 1
            assert handle.pypdf.trailer["/Encrypt"]["/CF"]["/StdCF"]["/CFM"] == "/AESV2"
