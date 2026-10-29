"""Opening what discovery found: ``iter_documents`` (PDF 2a-4).

One stream of :class:`SourceItem` carries a record for **every** listed
unit and every refusal, and the documents ledger will be written from it --
the guarantee that nothing is silently dropped. These tests hold:

* every S8 shape gives its exact identity (``a.zip!/b.zip!/c.pdf``) and a
  payload whose SHA-256 is S1's; S9 files are yielded, not judged (2b
  judges them);
* S3 and local give the same identities, an S3 object is fully downloaded
  before anything from it is yielded, and the client passed in is the one
  used;
* a payload is invalid once the next item is requested, and abandoning the
  iteration cleans up;
* no key, member name or path reaches a log or the screen;
* ``path_filter`` applies to the listed key only, never to members.
"""
from __future__ import annotations

import hashlib
import io
import logging
import os
import re
import threading
from pathlib import Path

import pytest

import pdf_synth  # noqa: E402  (tests/ is on sys.path)
from pdf_containers_fixtures import std_zip, tar_bytes, tiny_pdf

from deid_lab.pdf import source as source_module
from deid_lab.pdf.containers import ArchiveLimits
from deid_lab.pdf.discover import discover_pdfs
from deid_lab.pdf.records import (
    CORRUPT_ARCHIVE,
    KIND_ARCHIVE,
    KIND_PDF,
    NOT_PDF,
    OK,
    UNREADABLE,
    UNSUPPORTED_FORMAT,
)
from deid_lab.pdf.source import SourceItem, SourceRecord, iter_documents
from deid_lab.pdf.workdir import WorkDir
from deid_lab.runner import discovery as discovery_module
from deid_lab.runner.discovery import NameFilter

PREFIX = "p/"


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


# ───────────────────────────────────────────────────────────── fakes ──
class Body:
    """An S3 body that remembers how far it has been read."""

    def __init__(self, data: bytes, log: list, key: str):
        self._inner = io.BytesIO(data)
        self.size = len(data)
        self._log = log
        self._key = key

    def read(self, n=-1):
        chunk = self._inner.read(n if n is not None else -1)
        self._log.append((self._key, self._inner.tell(), self.size))
        return chunk

    def close(self):
        pass


class FakeS3:
    """Listing, ranged and whole ``get_object``; *fail* raises per key,
    *short* announces more bytes than the body holds."""

    def __init__(self, objects: dict, *, fail=None, short=()):
        self.objects = dict(objects)
        self.fail = dict(fail or {})
        self.short = set(short)
        self.reads: list = []
        self.calls: list = []
        self._lock = threading.Lock()

    def get_paginator(self, name):
        return self

    def paginate(self, *, Bucket, Prefix):
        yield {"Contents": [{"Key": k} for k in self.objects if k.startswith(Prefix)]}

    def get_object(self, *, Bucket, Key, Range=None):
        with self._lock:
            self.calls.append((Key, Range))
        if Key in self.fail:
            raise self.fail[Key]
        data = self.objects[Key]
        if Range:
            start, end = map(int, re.fullmatch(r"bytes=(\d+)-(\d+)", Range).groups())
            data = data[start:end + 1]
            return {"Body": io.BytesIO(data), "ContentLength": len(data)}
        length = len(data) + (100 if Key in self.short else 0)
        return {"Body": Body(data, self.reads, Key), "ContentLength": length}


@pytest.fixture(scope="module")
def corpus(tmp_path_factory) -> Path:
    root = tmp_path_factory.mktemp("synth")
    pdf_synth.build_corpus(root, seed=7, profile="small")
    return root


@pytest.fixture
def work(tmp_path):
    with WorkDir(tmp_path / "review", "run") as w:
        yield w


def drain(items):
    """``[(record, sha256 of payload or None)]``, closing nothing itself --
    iter_documents closes each payload when the next item is requested."""
    out = []
    for item in items:
        assert isinstance(item, SourceItem) and isinstance(item.record, SourceRecord)
        body = None
        if item.payload is not None:
            with item.payload.open() as fh:
                body = sha(fh.read())
        out.append((item.record, body))
    return out


def s3_objects(corpus: Path) -> dict:
    return {PREFIX + p.name: p.read_bytes() for p in sorted(corpus.iterdir())}


# ─────────────────────────────────────────────────────────── shapes ──
def expected_identities(top: str, sep: str) -> list:
    j = lambda name: top + sep + name if top else name  # noqa: E731
    # s10_ and s11_ sort before s1_baseline ("0", "1" < "_"). S10 arrived
    # with 2b-3, S11 with 4a-5.
    return [
        j("s10_rotate_crop_content.pdf"), j("s11_hidden_layer.pdf"),
        j("s1_baseline.pdf"), j("s2_mixed_rotation.pdf"), j("s3_rotate_flag.pdf"),
        j("s4_hidden_text.pdf"), j("s4_text_layer.pdf"), j("s5_metadata.pdf"),
        j("s5_metadata_clean.pdf"), j("s6_annotations.pdf"), j("s7_small_print.pdf"),
        j("s8_in.tar.gz") + "!/scans/scan.pdf", j("s8_in.tar.gz"),
        j("s8_in.zip") + "!/docs/scan.pdf", j("s8_in.zip"),
        j("s8_misnamed.bin"),
        j("s8_nested.zip") + "!/inner.zip!/deep/scan.pdf",
        j("s8_nested.zip") + "!/inner.zip", j("s8_nested.zip"),
        j("s8_not_really.pdf"),
        j("s9_owner_only.pdf"), j("s9_truncated.pdf"), j("s9_user_password.pdf"),
    ]


class TestEveryShape:

    def test_s8_identities_and_payloads(self, corpus, work):
        found = discover_pdfs(str(corpus))
        res = drain(iter_documents(found, work=work))
        root = str(corpus)
        assert [r.identity for r, _ in res] == expected_identities(root, os.sep)
        s1 = sha((corpus / "s1_baseline.pdf").read_bytes())
        got = {r.identity: (r, h) for r, h in res}
        for ident in (f"{root}{os.sep}s8_in.zip!/docs/scan.pdf",
                      f"{root}{os.sep}s8_nested.zip!/inner.zip!/deep/scan.pdf",
                      f"{root}{os.sep}s8_in.tar.gz!/scans/scan.pdf",
                      f"{root}{os.sep}s8_misnamed.bin"):
            record, digest = got[ident]
            assert (record.kind, record.status, digest) == (KIND_PDF, OK, s1), ident
        nested = got[f"{root}{os.sep}s8_nested.zip!/inner.zip!/deep/scan.pdf"][0]
        assert nested.chain == (f"{root}{os.sep}s8_nested.zip", "inner.zip", "deep/scan.pdf")
        assert nested.positions == (0, 0, 0)
        assert "name is not" in got[f"{root}{os.sep}s8_misnamed.bin"][0].detail
        fake = got[f"{root}{os.sep}s8_not_really.pdf"]
        assert fake[0].status == NOT_PDF and fake[1] is None
        for archive in ("s8_in.zip", "s8_nested.zip", "s8_in.tar.gz"):
            record = got[f"{root}{os.sep}{archive}"][0]
            assert (record.kind, record.status, record.complete) == (KIND_ARCHIVE, OK, True)

    def test_the_caller_can_hold_each_keys_budget(self, corpus, work):
        """5-6: one byte budget per listed key, shared by its archive walk and
        the attachments the runner reads afterwards -- so the walk must use
        the budget the caller holds for that key."""
        from deid_lab.pdf.containers import ArchiveBudget

        asked, budgets = [], {}

        def budget_for(key):
            asked.append(key)
            return budgets.setdefault(key, ArchiveBudget(ArchiveLimits()))

        found = discover_pdfs(str(corpus))
        res = drain(iter_documents(found, work=work, budget_for=budget_for))
        archives = [key for key, kind in found.units if kind == "archive"]
        assert sorted(asked) == sorted(archives), "one budget asked for per archive walked"
        nested = budgets[str(corpus / "s8_nested.zip")]
        assert next(h for r, h in res if r.identity.endswith("deep/scan.pdf")) is not None
        s1 = (corpus / "s1_baseline.pdf").stat().st_size
        assert nested.used > s1, "the walk charged the caller's budget, both layers"
        assert budgets[str(corpus / "s8_in.zip")].used >= s1

    def test_s9_is_yielded_but_not_judged(self, corpus, work):
        res = drain(iter_documents(discover_pdfs(str(corpus)), work=work))
        got = {os.path.basename(r.chain[0]): (r, h) for r, h in res if len(r.chain) == 1}
        for name in ("s9_user_password.pdf", "s9_owner_only.pdf", "s9_truncated.pdf"):
            record, digest = got[name]
            assert (record.kind, record.status) == (KIND_PDF, OK)
            assert digest == sha((corpus / name).read_bytes())

    def test_every_unit_has_a_record(self, corpus, work):
        found = discover_pdfs(str(corpus))
        top = [r.chain[0] for r, _ in drain(iter_documents(found, work=work))
               if len(r.chain) == 1]
        assert top == [key for key, _ in found.units]

    def test_every_unit_has_a_record_whatever_its_kind(self, corpus, work):
        class Denied(Exception):
            pass
        objects = s3_objects(corpus)
        objects["p/IMG01"] = b"x"
        objects["p/old.rar"] = b"Rar!\x1a\x07\x00"
        objects["p/gone.pdf"] = b"%PDF-"
        client = FakeS3(objects, fail={"p/IMG01": Denied(), "p/gone.pdf": Denied()})
        found = discover_pdfs(PREFIX, bucket="b", s3_client=client)
        assert {"unreadable", "unsupported", "pdf", "archive"} == {k for _, k in found.units}
        res = drain(iter_documents(found, work=work, s3_client=client))
        top = [r for r, _ in res if len(r.chain) == 1]
        assert [r.chain[0] for r in top] == [key for key, _ in found.units]
        statuses = {r.chain[0]: r.status for r in top}
        assert statuses["p/IMG01"] == UNREADABLE
        assert statuses["p/gone.pdf"] == UNREADABLE
        assert statuses["p/old.rar"] == UNSUPPORTED_FORMAT

    def test_the_listed_key_is_kept_exactly(self, corpus, work):
        found = discover_pdfs(str(corpus))
        for record, _ in drain(iter_documents(found, work=work)):
            assert record.chain[0] in {k for k, _ in found.units}
            assert os.path.isabs(record.chain[0])

    def test_two_runs_give_identical_records(self, corpus, tmp_path):
        found = discover_pdfs(str(corpus))
        runs = []
        for name in ("one", "two"):
            with WorkDir(tmp_path / "review", name) as w:
                runs.append(drain(iter_documents(found, work=w)))
        assert runs[0] == runs[1]


class TestUnitsThatAreNotPdfs:

    def test_unsupported_and_disagreements(self, tmp_path, work):
        pdf = tiny_pdf()
        root = tmp_path / "in"
        root.mkdir()
        (root / "a.7z").write_bytes(b"7z\xbc\xaf\x27\x1c\0\4")
        (root / "zip_named.pdf").write_bytes(std_zip([("x.pdf", pdf)]))
        (root / "pdf_named.zip").write_bytes(pdf)
        (root / "broken.zip").write_bytes(b"not an archive")
        res = drain(iter_documents(discover_pdfs(str(root)), work=work))
        got = {r.identity.replace(str(root) + os.sep, ""): r for r, _ in res}
        assert got["a.7z"].status == UNSUPPORTED_FORMAT
        assert got["zip_named.pdf!/x.pdf"].status == OK
        assert got["zip_named.pdf"].kind == KIND_ARCHIVE
        assert "content is an archive" in got["zip_named.pdf"].detail
        assert got["pdf_named.zip"].kind == KIND_PDF and got["pdf_named.zip"].status == OK
        assert "content is a PDF" in got["pdf_named.zip"].detail
        assert got["broken.zip"].status == CORRUPT_ARCHIVE

    def test_a_local_file_gone_since_listing_is_unreadable(self, corpus, tmp_path, work):
        root = tmp_path / "in"
        root.mkdir()
        (root / "a.pdf").write_bytes(tiny_pdf())
        (root / "b.zip").write_bytes(std_zip([("x.pdf", tiny_pdf())]))
        found = discover_pdfs(str(root))
        os.remove(root / "b.zip")
        res = drain(iter_documents(found, work=work))
        assert [(os.path.basename(r.chain[0]), r.status) for r, _ in res] == [
            ("a.pdf", OK), ("b.zip", UNREADABLE)]
        assert "FileNotFoundError" in res[1][0].detail

    def test_an_unreadable_s3_unit_is_recorded(self, work):
        class Denied(Exception):
            pass
        client = FakeS3({"p/IMG01": b"x" * 10, "p/a.pdf": tiny_pdf()},
                        fail={"p/IMG01": Denied("no")})
        found = discover_pdfs(PREFIX, bucket="b", s3_client=client)
        res = drain(iter_documents(found, work=work, s3_client=client))
        assert [(r.identity, r.status) for r, _ in res] == [
            ("p/IMG01", UNREADABLE), ("p/a.pdf", OK)]

    def test_a_short_s3_download_is_unreadable_not_clean(self, work):
        client = FakeS3({"p/a.pdf": tiny_pdf(), "p/b.pdf": tiny_pdf()}, short={"p/a.pdf"})
        found = discover_pdfs(PREFIX, bucket="b", s3_client=client)
        res = drain(iter_documents(found, work=work, s3_client=client))
        assert [(r.identity, r.status) for r, _ in res] == [
            ("p/a.pdf", UNREADABLE), ("p/b.pdf", OK)]


# ─────────────────────────────────────────────────────────────── S3 ──
class TestS3:

    def test_s3_identities_and_payloads_match_local(self, corpus, work):
        local = drain(iter_documents(discover_pdfs(str(corpus)), work=work))
        client = FakeS3(s3_objects(corpus))
        remote = drain(iter_documents(discover_pdfs(PREFIX, bucket="b", s3_client=client),
                                      work=work, s3_client=client))
        strip_local = lambda r: r.identity[len(str(corpus)) + 1:]  # noqa: E731
        strip_remote = lambda r: r.identity[len(PREFIX):]          # noqa: E731
        assert [(strip_local(r), r.status, h) for r, h in local] == \
               [(strip_remote(r), r.status, h) for r, h in remote]
        assert [r.identity for r, _ in remote] == expected_identities("p", "/")

    def test_an_s3_archive_is_downloaded_before_its_first_member(self, work):
        pdf = tiny_pdf()
        filler = os.urandom(300_000)
        data = tar_bytes([("a.pdf", pdf), ("pad.bin", filler), ("b.pdf", pdf)],
                         compression="gz")
        client = FakeS3({"p/t.tar.gz": data})
        found = discover_pdfs(PREFIX, bucket="b", s3_client=client)
        it = iter_documents(found, work=work, s3_client=client,
                            limits=ArchiveLimits(spill_bytes=50_000))
        first = next(it)
        assert first.record.chain == ("p/t.tar.gz", "a.pdf")
        key, position, size = client.reads[-1]
        assert key == "p/t.tar.gz" and position == size == len(data)
        rest = list(it)
        assert [i.record.chain[-1] for i in rest] == ["b.pdf", "p/t.tar.gz"]

    def test_a_large_s3_object_is_spilled_and_removed(self, work):
        pdf = tiny_pdf() + b"%" * 5000
        client = FakeS3({"p/a.pdf": pdf, "p/b.pdf": tiny_pdf()})
        found = discover_pdfs(PREFIX, bucket="b", s3_client=client)
        it = iter_documents(found, work=work, s3_client=client,
                            limits=ArchiveLimits(spill_bytes=len(tiny_pdf()) + 100))
        first = next(it)
        path = first.payload.path
        assert path.parent == work.root and path.read_bytes() == pdf
        second = next(it)
        assert not path.exists()
        assert second.payload.data == tiny_pdf()        # small: in memory
        assert list(it) == []

    def test_the_client_passed_in_is_the_one_used(self, corpus, work, monkeypatch):
        def refuse(*_a, **_k):
            raise AssertionError("built its own S3 client")
        monkeypatch.setattr(discovery_module, "make_s3_client", refuse)
        if hasattr(source_module, "make_s3_client"):
            monkeypatch.setattr(source_module, "make_s3_client", refuse)
        client = FakeS3(s3_objects(corpus))
        found = discover_pdfs(PREFIX, bucket="b", s3_client=client)
        res = drain(iter_documents(found, work=work, s3_client=client))
        assert len(res) == 23                      # 22 before S11 (4a-5)
        assert any(key == "p/s8_nested.zip" and rng is None for key, rng in client.calls)

    def test_s3_without_a_client_is_an_error(self, corpus, work):
        client = FakeS3(s3_objects(corpus))
        found = discover_pdfs(PREFIX, bucket="b", s3_client=client)
        with pytest.raises(ValueError):
            next(iter_documents(found, work=work))


@pytest.fixture(scope="module")
def _mocked_aws():
    moto = pytest.importorskip("moto")
    with moto.mock_aws():
        yield


@pytest.mark.slow
class TestMoto:

    def test_zero_byte_objects(self, _mocked_aws, work):
        import boto3

        client = boto3.client("s3", region_name="us-east-1")
        client.create_bucket(Bucket="zero")
        client.put_object(Bucket="zero", Key="z/empty.bin", Body=b"")
        client.put_object(Bucket="zero", Key="z/empty.pdf", Body=b"")
        client.put_object(Bucket="zero", Key="z/a.pdf", Body=tiny_pdf())
        found = discover_pdfs("z/", bucket="zero", s3_client=client)
        assert found.unrecognised == ("z/empty.bin",)    # a 416 is not unreadable
        res = drain(iter_documents(found, work=work, s3_client=client))
        assert [(r.identity, r.status, r.size) for r, _ in res] == [
            ("z/a.pdf", OK, len(tiny_pdf())), ("z/empty.pdf", NOT_PDF, 0)]


# ────────────────────────────────────────────────────────── payloads ──
class TestPayloadLifetime:

    def test_a_payload_is_invalid_once_the_next_item_is_requested(self, corpus, work):
        it = iter_documents(discover_pdfs(str(corpus)), work=work,
                            limits=ArchiveLimits(spill_bytes=100))
        items = []
        for item in it:                   # found by identity, not position,
            items.append(item)            # so a new fixture cannot move it
            if item.record.chain[-1] == "docs/scan.pdf":
                break                     # s8_in.zip!/docs/scan.pdf, spilled
        member = items[-1]
        assert member.record.chain[-1] == "docs/scan.pdf"
        spilled = member.payload.path
        assert spilled.exists()
        nxt = next(it)
        assert nxt.record.chain[-1].endswith("s8_in.zip")
        assert member.payload.closed and not spilled.exists()
        with pytest.raises(ValueError):
            member.payload.path
        assert items[0].payload.closed
        with pytest.raises(ValueError):
            items[0].payload.open()
        it.close()

    def test_abandoning_the_iteration_cleans_up(self, corpus, work):
        it = iter_documents(discover_pdfs(str(corpus)), work=work,
                            limits=ArchiveLimits(spill_bytes=100))
        for item in it:
            if item.record.chain[-1] == "deep/scan.pdf":
                break
        assert item.payload.path.exists()
        assert len(list(work.root.glob("*.bin"))) >= 2   # inner.zip and the PDF
        it.close()
        assert item.payload.closed
        assert list(work.root.glob("*.bin")) == []
        assert work.failures == []


# ────────────────────────────────────────────────────────────── PHI ──
class TestNoPhiInLogsOrOnScreen:

    def test_logs_carry_no_key_member_or_path(self, corpus, work, caplog, capsys):
        caplog.set_level(logging.DEBUG, logger="deid_lab")
        class Denied(Exception):
            pass
        objects = s3_objects(corpus)
        objects["p/Smith_John_IMG01"] = b"x" * 10
        objects["p/Doe_Jane.pdf"] = tiny_pdf()
        client = FakeS3(objects, fail={"p/Smith_John_IMG01": Denied("p/Smith_John_IMG01"),
                                       "p/Doe_Jane.pdf": Denied("p/Doe_Jane.pdf")})
        found = discover_pdfs(PREFIX, bucket="b", s3_client=client)
        drain(iter_documents(found, work=work, s3_client=client,
                             limits=ArchiveLimits(spill_bytes=100)))
        drain(iter_documents(discover_pdfs(str(corpus)), work=work))
        text = caplog.text
        for needle in ("Smith", "Doe_Jane", "s8_", "s1_baseline", "scan.pdf",
                       "inner.zip", str(corpus), str(work.root), "p/"):
            assert needle not in text, needle
        assert "Denied" in text                       # the class name is enough
        out = capsys.readouterr()
        assert out.out == "" and out.err == ""


# ──────────────────────────────────────────────────────────── filter ──
class TestTheFilterAppliesToTheListedKeyOnly:

    def test_members_are_not_filtered(self, corpus, work):
        found = discover_pdfs(str(corpus), name_filter=NameFilter(["s8_nested"]))
        assert [os.path.basename(k) for k, _ in found.units] == ["s8_nested.zip"]
        res = drain(iter_documents(found, work=work))
        assert [r.chain[1:] for r, _ in res] == [
            ("inner.zip", "deep/scan.pdf"), ("inner.zip",), ()]

    def test_exclude_dir_does_not_reach_members(self, tmp_path, work):
        root = tmp_path / "in"
        (root / "review").mkdir(parents=True)
        (root / "review" / "out.pdf").write_bytes(tiny_pdf())
        (root / "a.zip").write_bytes(std_zip([("review/inside.pdf", tiny_pdf())]))
        found = discover_pdfs(str(root), exclude_dir="review")
        res = drain(iter_documents(found, work=work))
        assert [r.chain[1:] for r, _ in res] == [("review/inside.pdf",), ()]
