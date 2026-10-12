"""Finding PDFs: ``sniff``, ``PdfClassifier`` and ``discover_pdfs`` (PDF 2a-1).

A file is a PDF if its name ends in ``.pdf`` in any case, or if it carries
``%PDF-`` within its first 1024 bytes. Phase 0 (M6) said "check for the PDF
header before trying archive formats", and Phase 2 corrected it: a ZIP whose
first member is a stored PDF has ``%PDF-`` near byte 30, a plain tar with a
PDF first has it at byte 512, so "any ``%PDF-`` in the first 1 KB wins" reads
both as one PDF and silently skips every other member. So the order is:

1. fixed-position signatures -- ``%PDF-``, ZIP, gzip, bz2, xz, 7z, RAR at
   byte 0, ``ustar`` at byte 257;
2. only then ``%PDF-`` anywhere in bytes 0..1023.

``zipfile.is_zipfile`` is never used to decide what a file is: it looks for a
ZIP's end record at the *end* of the file, so a PDF with a ZIP appended is a
"ZIP" to it.

The kind a classifier assigns only nominates; the content decides when the
file is opened (2a-4), and a disagreement is recorded there.
"""
from __future__ import annotations

import ast
import io
import os
import pathlib
import re
import tarfile
import threading
import zipfile

import pytest

import pdf_synth  # noqa: E402  (tests/ is on sys.path)
from pdf_containers_fixtures import std_zip, tar_bytes, tiny_pdf

from deid_lab.pdf import discover
from deid_lab.pdf.discover import (
    ARCHIVE,
    HEAD_BYTES,
    PDF,
    UNREADABLE,
    UNSUPPORTED,
    PdfClassifier,
    PdfDiscovery,
    discover_pdfs,
    sniff,
)
from deid_lab.runner import discovery
from deid_lab.runner.discovery import ListedKey, NameFilter, classify_keys, list_keys

PDF_PACKAGE = pathlib.Path(discover.__file__).parent


# ───────────────────────────────────────────────────────────── fakes ──
class FakeS3:
    """Listing in insertion order; ``get_object`` honours ``Range``.

    *fail* maps a key to the exception its ``get_object`` raises. Every request
    is recorded as ``(key, range, thread id)``.
    """

    def __init__(self, objects: dict, fail: dict | None = None):
        self.objects = dict(objects)
        self.fail = dict(fail or {})
        self.requests: list = []
        self._lock = threading.Lock()

    def get_paginator(self, name):
        assert name == "list_objects_v2"
        return self

    def paginate(self, *, Bucket, Prefix):
        keys = [k for k in self.objects if k.startswith(Prefix)]
        yield {"Contents": [{"Key": k} for k in keys]}

    def get_object(self, *, Bucket, Key, Range=None):
        with self._lock:
            self.requests.append((Key, Range, threading.get_ident()))
        if Key in self.fail:
            raise self.fail[Key]
        data = self.objects[Key]
        if Range:
            start, end = map(int, re.fullmatch(r"bytes=(\d+)-(\d+)", Range).groups())
            data = data[start:end + 1]
        return {"Body": io.BytesIO(data), "ContentLength": len(data)}


class ClientError(Exception):
    """Shaped like botocore's: ``response["Error"]["Code"]`` and the status."""

    def __init__(self, code: str, status: int):
        super().__init__(f"An error occurred ({code})")
        self.response = {"Error": {"Code": code},
                         "ResponseMetadata": {"HTTPStatusCode": status}}


def write(path: pathlib.Path, data: bytes = b"x") -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    return str(path)


def key(path: str) -> ListedKey:
    return ListedKey(path, os.path.basename(path))


@pytest.fixture(scope="module")
def pdf() -> bytes:
    return tiny_pdf()


@pytest.fixture(scope="module")
def corpus(tmp_path_factory):
    root = tmp_path_factory.mktemp("synth")
    pdf_synth.build_corpus(root, seed=7, profile="small")
    return root


# ───────────────────────────────────────────────────────────── sniff ──
SIGNATURES = [
    (b"%PDF-1.7\n", "pdf"),
    (b"PK\x03\x04" + b"\0" * 26, "zip"),
    (b"PK\x05\x06" + b"\0" * 18, "zip"),          # an empty archive
    (b"\x1f\x8b\x08\0", "compressed"),             # gzip
    (b"BZh91AY&SY", "compressed"),                 # bz2
    (b"\xfd7zXZ\x00\x00", "compressed"),           # xz
    (b"7z\xbc\xaf\x27\x1c\x00\x04", "7z"),
    (b"Rar!\x1a\x07\x00", "rar"),                  # RAR 4
    (b"Rar!\x1a\x07\x01\x00", "rar"),              # RAR 5
    (b"\0" * 257 + b"ustar\x0000", "tar"),
    (b"\0" * 257 + b"ustar  \0", "tar"),           # GNU tar
    (b"hello, plain text", None),
    (b"", None),
    (b"\0" * 2048, None),
]


class TestSniff:

    @pytest.mark.parametrize("head,kind", SIGNATURES,
                             ids=[f"{i:02d}-{k}" for i, (_h, k) in enumerate(SIGNATURES)])
    def test_signature_table(self, head, kind):
        assert sniff(head) == kind

    def test_head_bytes_is_1024(self):
        assert HEAD_BYTES == 1024

    def test_pdf_header_ending_at_byte_1023_is_found(self):
        head = b"\0" * (1024 - 5) + b"%PDF-"
        assert len(head) == 1024
        assert sniff(head) == "pdf"

    def test_pdf_header_ending_at_byte_1024_is_not(self):
        # One byte later and the header no longer fits in the first 1024.
        assert sniff(b"\0" * (1024 - 4) + b"%PDF-") is None

    def test_a_longer_head_is_cut_to_1024(self):
        """Whatever the caller read, only the first 1024 bytes count."""
        assert sniff(b"\0" * 1020 + b"%PDF-" + b"\0" * 100) is None
        assert sniff(b"\0" * 1019 + b"%PDF-" + b"\0" * 100) == "pdf"

    def test_pdf_header_after_some_junk_is_found(self):
        # Scanners and mail gateways prepend junk; pdfium accepts it.
        assert sniff(b"\r\n\0garbage" + b"%PDF-1.4") == "pdf"

    def test_zip_with_a_stored_pdf_first_is_a_zip(self, pdf):
        data = std_zip([("a.pdf", pdf), ("b.pdf", pdf)],
                       compression=zipfile.ZIP_STORED)
        assert b"%PDF-" in data[:HEAD_BYTES]          # the trap is set
        assert sniff(data[:HEAD_BYTES]) == "zip"

    def test_plain_tar_with_a_pdf_first_is_a_tar(self, pdf):
        data = tar_bytes([("a.pdf", pdf), ("b.pdf", pdf)])
        assert data.index(b"%PDF-") == 512             # the trap is set
        assert sniff(data[:HEAD_BYTES]) == "tar"

    def test_pdf_with_a_zip_appended_is_a_pdf(self, pdf):
        data = pdf + std_zip([("x.txt", b"hello")])
        # is_zipfile reads the end of the file, so it says "ZIP" -- which is
        # exactly why it must never decide what a file is.
        assert zipfile.is_zipfile(io.BytesIO(data))
        assert sniff(data[:HEAD_BYTES]) == "pdf"

    def test_tar_gz_is_compressed_not_tar(self, pdf):
        assert sniff(tar_bytes([("a.pdf", pdf)], compression="gz")[:HEAD_BYTES]) == "compressed"


class TestNothingDecidesByTheEndOfTheFile:

    def test_no_pdf_module_uses_is_zipfile(self):
        for path in sorted(PDF_PACKAGE.glob("*.py")):
            tree = ast.parse(path.read_text(encoding="utf-8"))
            names = {n.attr for n in ast.walk(tree) if isinstance(n, ast.Attribute)}
            names |= {n.id for n in ast.walk(tree) if isinstance(n, ast.Name)}
            assert "is_zipfile" not in names, f"{path.name} calls is_zipfile"

    def test_misnamed_pdf_with_zip_appended_classifies_as_pdf(self, tmp_path, pdf):
        path = write(tmp_path / "doc.bin", pdf + std_zip([("x.txt", b"hi")]))
        assert PdfClassifier().classify_local(key(path)) == PDF


# ──────────────────────────────────────────────────────── classifier ──
class TestTheClassifier:

    def test_kinds(self):
        assert PDF == "pdf"
        assert ARCHIVE == discovery.ARCHIVE
        assert UNSUPPORTED == "unsupported"
        assert UNREADABLE == "unreadable"

    @pytest.mark.parametrize("name,kind", [
        ("a.pdf", PDF), ("A.PDF", PDF), ("scan.Pdf", PDF),
        ("b.zip", ARCHIVE), ("B.ZIP", ARCHIVE), ("c.tar.gz", ARCHIVE),
        ("C.TGZ", ARCHIVE), ("d.tar", ARCHIVE), ("e.tar.bz2", ARCHIVE),
        ("f.tar.xz", ARCHIVE), ("g.7z", UNSUPPORTED), ("G.7Z", UNSUPPORTED),
        ("h.rar", UNSUPPORTED), ("H.RAR", UNSUPPORTED),
    ])
    def test_names_decide_in_any_case_without_opening(self, tmp_path, name, kind):
        # The file does not exist: opening it would make it UNREADABLE.
        missing = str(tmp_path / "nowhere" / name)
        clf = PdfClassifier()
        assert clf.classify_local(key(missing)) == kind
        assert clf.classify_name(key(missing)) == kind

    @pytest.mark.parametrize("name", ["notes.txt", "IMG0001", "report.pdf.txt"])
    def test_other_names_are_undecided_by_name(self, name):
        assert PdfClassifier().classify_name(key("p/" + name)) is None

    def test_content_decides_an_undecided_local_name(self, tmp_path, pdf):
        clf = PdfClassifier()
        assert clf.classify_local(key(write(tmp_path / "m.bin", pdf))) == PDF
        assert clf.classify_local(key(write(tmp_path / "z.bin", std_zip([("a", b"x")])))) == ARCHIVE
        assert clf.classify_local(key(write(tmp_path / "t.bin", tar_bytes([("a", b"x")])))) == ARCHIVE
        assert clf.classify_local(key(write(tmp_path / "g.bin", tar_bytes([("a", b"x")], compression="gz")))) == ARCHIVE
        assert clf.classify_local(key(write(tmp_path / "x.bin", b"plain"))) is None

    def test_7z_and_rar_by_signature_are_unsupported(self, tmp_path):
        clf = PdfClassifier()
        assert clf.classify_local(key(write(tmp_path / "a.bin", b"7z\xbc\xaf\x27\x1c\0\4"))) == UNSUPPORTED
        assert clf.classify_local(key(write(tmp_path / "b.bin", b"Rar!\x1a\x07\x01\0"))) == UNSUPPORTED

    def test_a_local_file_that_cannot_be_read_is_unreadable(self, tmp_path):
        # A directory named like a file: opening it raises (an OSError).
        (tmp_path / "IMG0001").mkdir()
        assert PdfClassifier().classify_local(key(str(tmp_path / "IMG0001"))) == UNREADABLE

    def test_only_the_first_1024_bytes_are_read(self, tmp_path, monkeypatch):
        path = write(tmp_path / "m.bin", b"\0" * 5000)
        sizes = []
        real_open = open

        class Spy:
            def __init__(self, fh):
                self.fh = fh

            def __enter__(self):
                return self

            def __exit__(self, *a):
                self.fh.close()

            def read(self, n=-1):
                sizes.append(n)
                return self.fh.read(n)

        monkeypatch.setattr(discover, "open", lambda p, m="r": Spy(real_open(p, m)),
                            raising=False)
        assert PdfClassifier().classify_local(key(path)) is None
        assert sizes == [1024]


class TestTheS3Probe:

    def objects(self, pdf):
        return {
            "p/a.pdf": pdf,                                  # by name
            "p/b.ZIP": std_zip([("x.pdf", pdf)]),            # by name
            "p/misnamed.bin": b"\0" * 600 + b"%PDF-1.7",    # by content
            "p/tarred": tar_bytes([("x.pdf", pdf)]),         # by content
            "p/seven": b"7z\xbc\xaf\x27\x1c\0\4",            # by content
            "p/notes.txt": b"hello" * 400,                   # not ours
            "p/late.bin": b"\0" * 1500 + b"%PDF-1.7",        # header too late
        }

    def test_one_1kb_range_request_per_undecided_key(self, pdf):
        client = FakeS3(self.objects(pdf))
        out = discover_pdfs("p/", bucket="b", s3_client=client)
        requested = sorted((k, r) for k, r, _t in client.requests)
        assert requested == sorted((k, "bytes=0-1023") for k in
                                   ["p/misnamed.bin", "p/tarred", "p/seven",
                                    "p/notes.txt", "p/late.bin"])
        assert dict(out.units) == {
            "p/a.pdf": PDF, "p/b.ZIP": ARCHIVE, "p/misnamed.bin": PDF,
            "p/tarred": ARCHIVE, "p/seven": UNSUPPORTED}
        assert out.unrecognised == ("p/late.bin", "p/notes.txt")

    def test_probe_is_one_batched_call(self, pdf):
        calls = []

        class Spy(PdfClassifier):
            def probe_s3(self, s3_client, bucket, keys, *, max_workers):
                calls.append(list(keys))
                return super().probe_s3(s3_client, bucket, keys, max_workers=max_workers)

        client = FakeS3(self.objects(pdf))
        listing = list_keys("p/", bucket="b", s3_client=client)
        classify_keys(listing, Spy(), s3_client=client)
        assert len(calls) == 1 and len(calls[0]) == 5

    def test_no_probe_when_probing_is_off(self, pdf):
        client = FakeS3(self.objects(pdf))
        out = discover_pdfs("p/", bucket="b", s3_client=client, probe=False)
        assert client.requests == []
        assert dict(out.units) == {"p/a.pdf": PDF, "p/b.ZIP": ARCHIVE}
        assert len(out.unrecognised) == 5

    def test_a_failed_probe_is_unreadable_and_kept(self, pdf):
        objs = self.objects(pdf)
        client = FakeS3(objs, fail={"p/tarred": ClientError("AccessDenied", 403),
                                    "p/notes.txt": ConnectionError("reset")})
        out = discover_pdfs("p/", bucket="b", s3_client=client)
        units = dict(out.units)
        assert units["p/tarred"] == UNREADABLE
        assert units["p/notes.txt"] == UNREADABLE

    def test_416_on_a_zero_byte_object_is_simply_not_a_pdf(self):
        client = FakeS3({"p/empty": b""},
                        fail={"p/empty": ClientError("InvalidRange", 416)})
        out = discover_pdfs("p/", bucket="b", s3_client=client)
        assert out.units == ()
        assert out.unrecognised == ("p/empty",)

    def test_max_workers_is_the_thread_count(self, pdf, monkeypatch):
        sizes = []
        real = discover.ThreadPoolExecutor

        class Recording(real):
            def __init__(self, max_workers=None, **kw):
                sizes.append(max_workers)
                super().__init__(max_workers=max_workers, **kw)

        monkeypatch.setattr(discover, "ThreadPoolExecutor", Recording)
        objs = {f"p/k{i:02d}": b"x" for i in range(10)}
        client = FakeS3(objs)
        discover_pdfs("p/", bucket="b", s3_client=client, io_workers=1)
        assert sizes == [1]
        assert len({t for _k, _r, t in client.requests}) == 1
        discover_pdfs("p/", bucket="b", s3_client=client, io_workers=3)
        assert sizes == [1, 3]

    def test_never_more_threads_than_keys(self, monkeypatch):
        sizes = []
        real = discover.ThreadPoolExecutor

        class Recording(real):
            def __init__(self, max_workers=None, **kw):
                sizes.append(max_workers)
                super().__init__(max_workers=max_workers, **kw)

        monkeypatch.setattr(discover, "ThreadPoolExecutor", Recording)
        discover_pdfs("p/", bucket="b", s3_client=FakeS3({"p/a": b"x", "p/b": b"y"}))
        assert sizes == [2]

    def test_probe_logs_counts_never_keys(self, pdf, caplog):
        caplog.set_level("DEBUG", logger="deid_lab")
        client = FakeS3(self.objects(pdf), fail={"p/tarred": ClientError("AccessDenied", 403)})
        discover_pdfs("p/", bucket="b", s3_client=client)
        text = caplog.text
        assert "p/" not in text and "tarred" not in text and "misnamed" not in text
        assert "ClientError" in text            # the class name, not the message


# ─────────────────────────────────────────────────────── discover_pdfs ──
class TestDiscoverPdfs:

    def test_the_s8_and_s9_kinds(self, corpus):
        out = discover_pdfs(str(corpus))
        kinds = {os.path.basename(k): v for k, v in out.units}
        assert kinds == {
            "s10_rotate_crop_content.pdf": PDF,   # added with 2b-3
            "s11_hidden_layer.pdf": PDF,          # added with 4a-5
            "s1_baseline.pdf": PDF, "s2_mixed_rotation.pdf": PDF,
            "s3_rotate_flag.pdf": PDF, "s4_hidden_text.pdf": PDF,
            "s4_text_layer.pdf": PDF, "s5_metadata.pdf": PDF,
            "s5_metadata_clean.pdf": PDF, "s6_annotations.pdf": PDF,
            "s7_small_print.pdf": PDF,
            "s8_in.tar.gz": ARCHIVE, "s8_in.zip": ARCHIVE,
            "s8_misnamed.bin": PDF, "s8_nested.zip": ARCHIVE,
            "s8_not_really.pdf": PDF,           # nominated by name; 2a-4 judges
            "s9_owner_only.pdf": PDF, "s9_truncated.pdf": PDF,
            "s9_user_password.pdf": PDF,
        }
        assert [os.path.basename(k) for k in out.unrecognised] == ["manifest.json"]
        assert out.listed == out.matched == 20          # 18 + S10 (2b-3) + S11 (4a-5)
        assert out.label == str(corpus) and out.bucket is None

    def test_one_list_sorted_by_key_pdfs_and_archives_interleaved(self, tmp_path, pdf):
        root = tmp_path / "in"
        # os.walk yields a folder's own files before its subfolders, so the
        # walk order here is z.pdf, b.zip, then a/...; sorted is a/..., b, z.
        write(root / "z.pdf", pdf)
        write(root / "b.zip", std_zip([("x.pdf", pdf)]))
        write(root / "a" / "c.pdf", pdf)
        write(root / "a" / "d.tar", tar_bytes([("x.pdf", pdf)]))
        out = discover_pdfs(str(root))
        keys = [k for k, _ in out.units]
        assert keys == sorted(keys)
        assert [os.path.relpath(k, root) for k in keys] == [
            os.path.join("a", "c.pdf"), os.path.join("a", "d.tar"), "b.zip", "z.pdf"]
        assert isinstance(out.units, tuple)

    def test_s3_units_are_sorted_too(self, pdf):
        client = FakeS3({"p/z.pdf": pdf, "p/b.zip": b"PK\x03\x04", "p/a/c.pdf": pdf})
        out = discover_pdfs("p/", bucket="b", s3_client=client)
        assert [k for k, _ in out.units] == ["p/a/c.pdf", "p/b.zip", "p/z.pdf"]
        assert out.label == "s3://b/p/" and out.bucket == "b"

    def test_excluded_and_unmatched_files_are_never_opened(self, tmp_path, monkeypatch):
        root = tmp_path / "in"
        write(root / "keep" / "IMG01", b"\0" * 10)
        write(root / "review" / "IMG02", b"\0" * 10)
        write(root / "other" / "IMG03", b"\0" * 10)
        opened = []
        real_open = open
        monkeypatch.setattr(discover, "open",
                            lambda p, m="r": (opened.append(p), real_open(p, m))[1],
                            raising=False)
        out = discover_pdfs(str(root), exclude_dir="review",
                            name_filter=NameFilter(["keep", "other"], require_all=False))
        assert sorted(os.path.basename(p) for p in opened) == ["IMG01", "IMG03"]
        assert out.listed == 2 and out.matched == 2
        opened.clear()
        discover_pdfs(str(root), exclude_dir="review", name_filter=NameFilter(["keep"]))
        assert [os.path.basename(p) for p in opened] == ["IMG01"]

    def test_counts_and_unrecognised(self, tmp_path, pdf):
        root = tmp_path / "in"
        write(root / "a.pdf", pdf)
        write(root / "b.txt", b"x")
        write(root / "c.txt", b"x")
        out = discover_pdfs(str(root), name_filter=NameFilter(["a.pdf", "b.txt"], require_all=False))
        assert isinstance(out, PdfDiscovery)
        assert out.listed == 3 and out.matched == 2
        assert [os.path.basename(k) for k in out.unrecognised] == ["b.txt"]

    def test_s3_needs_a_client(self):
        with pytest.raises(ValueError):
            discover_pdfs("p/", bucket="b")
