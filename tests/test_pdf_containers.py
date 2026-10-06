"""Walking archives within limits (PDF 2a-3).

Every member of an archive is yielded as a PDF with its bytes, counted as
"not a PDF", or recorded with a status that says why it was refused. The
limits -- depth, bytes per PDF, bytes written out per listed key, entries,
compression ratio -- each stop the archive they trip in and nothing else.

Most tests use small limits so the hostile shapes stay small; one test pins
the defaults the operator decided (2026-10-06).
"""
from __future__ import annotations

import hashlib
import io
import random
import stat
import tarfile
import zipfile

import pytest

from pdf_containers_fixtures import (
    NonSeekable,
    RawEntry,
    deflate,
    nest_zip,
    patch_member,
    raw_zip,
    std_zip,
    tar_bytes,
    tar_special,
    tiny_pdf,
)

from deid_lab.pdf.containers import (
    ArchiveBudget,
    ArchiveLimits,
    unsafe_name,
    walk,
)
from deid_lab.pdf.records import (
    ARCHIVE_TOTAL_LIMIT,
    CORRUPT_ARCHIVE,
    DEPTH_LIMIT,
    ENCRYPTED_MEMBER,
    ENTRY_LIMIT,
    KIND_ARCHIVE,
    KIND_PDF,
    LINK_NOT_FOLLOWED,
    MEMBER_TOO_LARGE,
    NOT_EXAMINED,
    NOT_PDF,
    OK,
    RATIO_LIMIT,
    SPECIAL_FILE,
    UNSUPPORTED_COMPRESSION,
    UNSUPPORTED_FORMAT,
)
from deid_lab.pdf.workdir import Payload, WorkDir

MiB = 1 << 20
KEY = "in/top.zip"


@pytest.fixture(scope="module")
def pdf() -> bytes:
    return tiny_pdf()


@pytest.fixture
def work(tmp_path):
    with WorkDir(tmp_path / "review", "run") as w:
        yield w


class Source:
    """What walk needs: ``open()`` giving a fresh reader, and ``size``."""

    def __init__(self, data: bytes, *, seekable: bool = True):
        self.data = data
        self.size = len(data)
        self.seekable = seekable

    def open(self):
        if self.seekable:
            return io.BytesIO(self.data)
        return NonSeekable(self.data)


def collect(data, work, limits=ArchiveLimits(), *, key=KEY, budget=None,
            seekable=True, keep=None):
    """Walk *data* and return ``[(record, payload bytes or None), ...]``.

    Payloads are read and closed as they arrive, the way the pipeline uses
    them; *keep* (a list) receives ``(record, path)`` for spilled ones first.
    """
    budget = budget or ArchiveBudget(limits)
    out = []
    for item in walk(Source(data, seekable=seekable), [key], [0], budget, work):
        body = None
        if item.payload is not None:
            if keep is not None:
                keep.append((item.record, item.payload.path))
            with item.payload as p:
                with p.open() as fh:
                    body = fh.read()
        out.append((item.record, body))
    return out


def by_name(results):
    return {r.chain[-1]: (r, b) for r, b in results}


def summary_of(results):
    record, body = results[-1]
    assert record.kind == KIND_ARCHIVE and len(record.chain) == 1 and body is None
    return record


def sha(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def counter_files(work) -> list:
    return sorted(p.name for p in work.root.iterdir() if p.name.endswith(".bin"))


def accounting_holds(results, archive_chain) -> bool:
    """Each examined entry of an archive lands in exactly one bucket: a PDF
    found, a not-PDF count, or a record of its own (refusal or nested
    archive summary). ``not_examined`` rows were never examined."""
    summary = next(r for r, _ in results if r.chain == archive_chain)
    children = [r for r, _ in results
                if len(r.chain) == len(archive_chain) + 1
                and r.chain[:-1] == archive_chain]
    own = [r for r in children
           if not (r.kind == KIND_PDF and r.status == OK)
           and r.status not in (NOT_PDF, NOT_EXAMINED)]
    return summary.entries_seen == summary.pdfs_found + summary.not_pdf + len(own)


# ──────────────────────────────────────────────────────────── basics ──
class TestBasics:

    def test_defaults_are_the_operators(self):
        lim = ArchiveLimits()
        assert lim.max_depth == 3
        assert lim.max_member_bytes == 1 << 30
        assert lim.max_total_bytes == 8 << 30
        assert lim.max_entries == 100_000
        assert lim.max_ratio == 100
        assert lim.ratio_floor_bytes == 16 * MiB
        assert lim.spill_bytes == 64 * MiB
        with pytest.raises(Exception):
            lim.max_depth = 4                     # frozen

    def test_a_zip_yields_its_pdfs_then_its_summary(self, work, pdf):
        res = collect(std_zip([("docs/a.pdf", pdf), ("b.pdf", pdf)]), work)
        assert [r.identity for r, _ in res] == [
            f"{KEY}!/docs/a.pdf", f"{KEY}!/b.pdf", KEY]
        assert [r.positions for r, _ in res] == [(0, 0), (0, 1), (0,)]
        assert all(b == pdf for _r, b in res[:2])
        s = summary_of(res)
        assert (s.status, s.complete, s.entries_seen, s.pdfs_found) == (OK, True, 2, 2)

    def test_members_come_in_stored_order_not_by_name(self, work, pdf):
        res = collect(std_zip([("z.pdf", pdf), ("a.pdf", pdf), ("m.pdf", pdf)]), work)
        assert [r.chain[-1] for r, _ in res[:-1]] == ["z.pdf", "a.pdf", "m.pdf"]

    def test_content_decides_and_a_disagreement_is_recorded(self, work, pdf):
        res = by_name(collect(std_zip([
            ("scan.bin", pdf), ("fake.pdf", b"plain text"), ("notes.txt", b"x"),
            ("seven.7z", b"7z\xbc\xaf\x27\x1c\0\4"), ("broken.zip", b"not a zip")]), work))
        assert res["scan.bin"][0].status == OK and res["scan.bin"][1] == pdf
        assert "name is not" in res["scan.bin"][0].detail
        assert res["fake.pdf"][0].status == NOT_PDF and res["fake.pdf"][1] is None
        assert "notes.txt" not in res                      # counted, not recorded
        assert res["seven.7z"][0].status == UNSUPPORTED_FORMAT
        assert res["broken.zip"][0].status == CORRUPT_ARCHIVE
        s = res[KEY][0]
        assert s.not_pdf == 2 and s.pdfs_found == 1 and s.entries_seen == 5

    @pytest.mark.parametrize("compression", [zipfile.ZIP_STORED, zipfile.ZIP_DEFLATED])
    def test_only_the_first_1kb_of_a_non_pdf_member_is_read(self, work, pdf, compression):
        """Measured on the archive itself: every byte read from the source,
        for an archive holding a 2 MiB member that is not a PDF."""
        rng = random.Random(2)
        filler = rng.randbytes(2 * MiB)              # incompressible either way
        data = std_zip([("data.bin", filler), ("a.pdf", pdf)], compression=compression)

        class Counted(Source):
            total = 0

            def open(self):
                inner = super().open()
                real = inner.read

                def read(n=-1):
                    chunk = real(n)
                    Counted.total += len(chunk)
                    return chunk
                inner.read = read
                return inner

        out = []
        for item in walk(Counted(data), [KEY], [0], ArchiveBudget(), work):
            if item.payload is not None:
                with item.payload as p:
                    out.append(p.data)
        assert out == [pdf]
        assert Counted.total < 128 * 1024            # not the 2 MiB member

    def test_tar_gz_bz2_xz_and_plain(self, work, pdf):
        for compression in (None, "gz", "bz2", "xz"):
            res = collect(tar_bytes([("x/a.pdf", pdf), ("b.txt", b"hi")],
                                    compression=compression), work, key="t.tar")
            assert [r.identity for r, _ in res] == ["t.tar!/x/a.pdf", "t.tar"]
            assert res[0][1] == pdf and summary_of(res).status == OK

    def test_tar_through_a_stream_that_cannot_seek(self, work, pdf):
        for compression in (None, "gz"):
            data = tar_bytes([("a.pdf", pdf), ("b.bin", b"\0" * 5000), ("c.pdf", pdf)],
                             compression=compression)
            res = collect(data, work, seekable=False, key="t.tgz")
            assert [r.chain[-1] for r, _ in res] == ["a.pdf", "c.pdf", "t.tgz"]
            assert summary_of(res).status == OK

    def test_a_nested_tar_gz_inside_a_zip(self, work, pdf):
        inner = tar_bytes([("deep/scan.pdf", pdf)], compression="gz")
        res = collect(std_zip([("inner.tar.gz", inner)]), work)
        assert [r.identity for r, _ in res] == [
            f"{KEY}!/inner.tar.gz!/deep/scan.pdf", f"{KEY}!/inner.tar.gz", KEY]
        assert res[0][1] == pdf

    def test_duplicate_names_are_both_scanned(self, work, pdf):
        other = tiny_pdf("second")
        res = collect(raw_zip([RawEntry("same.pdf", pdf), RawEntry("same.pdf", other)]), work)
        assert [(r.chain, r.positions) for r, _ in res[:2]] == [
            ((KEY, "same.pdf"), (0, 0)), ((KEY, "same.pdf"), (0, 1))]
        assert [b for _r, b in res[:2]] == [pdf, other]
        tres = collect(tar_bytes([("same.pdf", pdf), ("same.pdf", other)]), work, key="t")
        assert [b for _r, b in tres[:2]] == [pdf, other]

    def test_not_an_archive_at_all(self, work):
        res = collect(b"just some text", work)
        assert summary_of(res).status == CORRUPT_ARCHIVE
        assert not summary_of(res).complete


# ─────────────────────────────────────────────────────────── refusals ──
class TestRefusals:

    def test_encrypted_and_aes_and_zstd_members(self, work, pdf):
        data = std_zip([("secret.pdf", pdf), ("aes.pdf", pdf), ("zstd.pdf", pdf),
                        ("plain.pdf", pdf)])
        data = patch_member(data, 0, flags=0x1)
        data = patch_member(data, 1, flags=0x1, method=99)
        data = patch_member(data, 2, method=93)
        res = by_name(collect(data, work))
        assert res["secret.pdf"][0].status == ENCRYPTED_MEMBER
        assert res["aes.pdf"][0].status == UNSUPPORTED_COMPRESSION
        assert "AES" in res["aes.pdf"][0].detail
        assert res["zstd.pdf"][0].status == UNSUPPORTED_COMPRESSION
        assert "93" in res["zstd.pdf"][0].detail
        assert res["plain.pdf"][0].status == OK and res["plain.pdf"][1] == pdf
        assert all(res[n][1] is None for n in ("secret.pdf", "aes.pdf", "zstd.pdf"))

    def test_zip_symlink_and_special_files_are_not_followed(self, work, pdf):
        data = raw_zip([
            RawEntry("link.pdf", b"../../etc/passwd", method=0, mode=stat.S_IFLNK | 0o777),
            RawEntry("fifo", b"", method=0, mode=stat.S_IFIFO | 0o644),
            RawEntry("real.pdf", pdf, mode=stat.S_IFREG | 0o644),
        ])
        res = by_name(collect(data, work))
        assert res["link.pdf"][0].status == LINK_NOT_FOLLOWED
        assert res["fifo"][0].status == SPECIAL_FILE
        assert res["real.pdf"][1] == pdf

    def test_tar_links_devices_and_fifos(self, work, pdf):
        data = tar_bytes([
            ("a.pdf", pdf),
            tar_special("sym.pdf", tarfile.SYMTYPE, linkname="a.pdf"),
            tar_special("hard.pdf", tarfile.LNKTYPE, linkname="a.pdf"),
            tar_special("dev", tarfile.CHRTYPE),
            tar_special("blk", tarfile.BLKTYPE),
            tar_special("pipe", tarfile.FIFOTYPE),
            ("z.pdf", pdf),
        ], compression="gz")
        res = collect(data, work, key="t.tgz")
        got = {r.chain[-1]: r.status for r, _ in res}
        assert got == {"a.pdf": OK, "sym.pdf": LINK_NOT_FOLLOWED,
                       "hard.pdf": LINK_NOT_FOLLOWED, "dev": SPECIAL_FILE,
                       "blk": SPECIAL_FILE, "pipe": SPECIAL_FILE, "z.pdf": OK,
                       "t.tgz": OK}
        assert [b for r, b in res if b is not None] == [pdf, pdf]   # never twice

    def test_traversal_names_are_scanned_flagged_and_never_used(self, work, pdf, tmp_path):
        names = ["../evil.pdf", "/abs.pdf", "C:\\win.pdf", "a/../../b.pdf",
                 "nul\0x.pdf", "ok/fine.pdf"]
        def snapshot():
            return sorted(p for p in tmp_path.rglob("*") if work.root not in p.parents)

        before = snapshot()
        keep = []
        res = collect(raw_zip([RawEntry(n, pdf) for n in names]), work,
                      ArchiveLimits(spill_bytes=100, chunk_bytes=64), keep=keep)
        assert [r.chain[-1] for r, _ in res[:-1]] == names          # verbatim
        assert [r.unsafe_name for r, _ in res[:-1]] == [True] * 5 + [False]
        assert all(b == pdf for _r, b in res[:-1])
        assert all(path.parent == work.root and path.name.endswith(".bin")
                   for _r, path in keep)
        assert snapshot() == before               # nothing written anywhere else
        for escaped in ("evil.pdf", "abs.pdf", "win.pdf", "b.pdf"):
            assert not (work.root.parent / escaped).exists()
            assert not (tmp_path / escaped).exists()
        assert counter_files(work) == []          # and nothing left behind

    def test_an_unsafe_archive_name_flags_what_is_inside(self, work, pdf):
        res = collect(std_zip([("../up.zip", std_zip([("in.pdf", pdf)]))]), work)
        assert [r.unsafe_name for r, _ in res] == [True, True, False]

    @pytest.mark.parametrize("name,unsafe", [
        ("a/b.pdf", False), ("a..b.pdf", False), ("../a.pdf", True),
        ("a/../b", True), ("a\\..\\b", True), ("/a", True), ("\\a", True),
        ("C:a.pdf", True), ("c:/x", True), ("x\0y", True), ("..", True)])
    def test_unsafe_name(self, name, unsafe):
        assert unsafe_name(name) is unsafe

    def test_a_damaged_member_is_recorded_and_the_walk_goes_on(self, work, pdf):
        data = raw_zip([RawEntry("bad.pdf", pdf, crc=12345), RawEntry("good.pdf", pdf)])
        res = by_name(collect(data, work))
        assert res["bad.pdf"][0].status == CORRUPT_ARCHIVE
        assert res["good.pdf"][1] == pdf
        assert res[KEY][0].status == OK


# ────────────────────────────────────────────────────────────── depth ──
class TestDepth:

    def test_depth_3_is_found(self, work, pdf):
        res = collect(nest_zip([("p.pdf", pdf)], ["b.zip", "c.zip"]), work)
        assert res[0][0].identity == f"{KEY}!/b.zip!/c.zip!/p.pdf"
        assert res[0][1] == pdf
        assert [r.status for r, _ in res] == [OK, OK, OK, OK]

    def test_depth_4_is_recorded_and_never_opened(self, work, pdf):
        budget = ArchiveBudget(ArchiveLimits())
        data = nest_zip([("p.pdf", pdf)], ["b.zip", "c.zip", "d.zip"])
        res = collect(data, work, budget=budget)
        ids = [(r.identity, r.status) for r, _ in res]
        assert ids == [(f"{KEY}!/b.zip!/c.zip!/d.zip", DEPTH_LIMIT),
                       (f"{KEY}!/b.zip!/c.zip", OK), (f"{KEY}!/b.zip", OK), (KEY, OK)]
        assert res[0][0].kind == KIND_ARCHIVE and not res[0][0].complete
        b_zip = zipfile.ZipFile(io.BytesIO(data)).read("b.zip")
        c_zip = zipfile.ZipFile(io.BytesIO(b_zip)).read("c.zip")
        assert budget.used == len(b_zip) + len(c_zip)   # d.zip was never read out

    def test_a_listed_archive_beyond_the_limit_is_not_opened(self, work, pdf):
        res = collect(std_zip([("a.pdf", pdf)]), work, ArchiveLimits(max_depth=0))
        assert [(r.status, r.complete) for r, _ in res] == [(DEPTH_LIMIT, False)]


# ───────────────────────────────────────────────────────────── limits ──
@pytest.fixture(scope="module")
def bomb_data() -> bytes:
    return b"%PDF-1.7\n" + b"\0" * (64 * MiB)


@pytest.fixture(scope="module")
def bomb_zip(bomb_data) -> bytes:
    return raw_zip([RawEntry("bomb.pdf", bomb_data), RawEntry("later.pdf", tiny_pdf()),
                    RawEntry("later.zip", b"PK\x05\x06" + b"\0" * 18),
                    RawEntry("notes.txt", b"x")])


SMALL = ArchiveLimits(ratio_floor_bytes=4 * MiB, chunk_bytes=16 * 1024,
                      spill_bytes=8 * MiB)


class TestRatio:

    def test_a_zip_bomb_writes_nothing_and_stops_at_the_floor(self, work, bomb_zip):
        keep = []
        res = collect(bomb_zip, work, SMALL, keep=keep)
        bomb = res[0][0]
        assert bomb.chain[-1] == "bomb.pdf" and bomb.status == RATIO_LIMIT
        assert SMALL.ratio_floor_bytes < bomb.size <= SMALL.ratio_floor_bytes + SMALL.chunk_bytes
        assert keep == [] and counter_files(work) == []
        assert summary_of(res).status == RATIO_LIMIT and not summary_of(res).complete

    def test_the_remaining_pdf_and_archive_entries_are_not_examined(self, work, bomb_zip):
        res = collect(bomb_zip, work, SMALL)
        assert [(r.chain[-1], r.status) for r, _ in res] == [
            ("bomb.pdf", RATIO_LIMIT), ("later.pdf", NOT_EXAMINED),
            ("later.zip", NOT_EXAMINED), (KEY, RATIO_LIMIT)]

    def test_default_limits_stop_a_bomb_before_anything_is_written(self, work):
        data = raw_zip([RawEntry("bomb.pdf", b"%PDF-1.7\n" + b"\0" * (96 * MiB))])
        keep = []
        res = collect(data, work, keep=keep)
        lim = ArchiveLimits()
        assert res[0][0].status == RATIO_LIMIT
        assert res[0][0].size <= lim.ratio_floor_bytes + lim.chunk_bytes
        assert keep == [] and counter_files(work) == []

    def test_the_ratio_is_measured_on_bytes_read_not_declared(self, work, bomb_data):
        """The member stores its deflate stream followed by padding, so its
        declared sizes say 16:1 while the bytes actually read say ~1000:1."""
        stream = deflate(bomb_data)
        padded = stream + b"\0" * (4 * MiB)
        assert len(bomb_data) / len(padded) < 100
        data = raw_zip([RawEntry("padded.pdf", bomb_data, payload=padded)])
        res = collect(data, work, SMALL)
        assert res[0][0].status == RATIO_LIMIT
        assert counter_files(work) == []

    def test_small_compressible_pdfs_are_fine(self, work):
        member = b"%PDF-1.7\n" + b"\0" * (2 * MiB)    # 1000:1 but under the floor
        res = collect(raw_zip([RawEntry("ok.pdf", member)]), work, SMALL)
        assert res[0][0].status == OK and res[0][1] == member

    def test_a_tar_gz_bomb_stops_with_the_remainder_unknown(self, work, bomb_data):
        data = tar_bytes([("bomb.pdf", bomb_data), ("later.pdf", tiny_pdf())],
                         compression="gz")
        res = collect(data, work, SMALL, key="t.tgz")
        s = summary_of(res)
        assert s.status == RATIO_LIMIT and not s.complete
        assert "remainder" in s.detail
        assert counter_files(work) == []
        assert all(b is None for _r, b in res)

    def test_a_limit_stops_the_archive_not_the_caller(self, work, bomb_zip, pdf):
        res = collect(bomb_zip, work, SMALL)          # does not raise
        assert summary_of(res).status == RATIO_LIMIT
        again = collect(std_zip([("a.pdf", pdf)]), work, SMALL, key="next.zip")
        assert again[0][1] == pdf


class TestSizes:

    def test_a_huge_member_is_skipped_and_later_members_still_read(self, work, pdf):
        big = pdf + b"%" * 10_000
        lim = ArchiveLimits(max_member_bytes=len(pdf) + 10)
        for data, key in ((std_zip([("big.pdf", big), ("small.pdf", pdf)]), "z.zip"),
                          (tar_bytes([("big.pdf", big), ("small.pdf", pdf)]), "t.tar")):
            res = by_name(collect(data, work, lim, key=key))
            assert res["big.pdf"][0].status == MEMBER_TOO_LARGE
            assert res["big.pdf"][1] is None and res["big.pdf"][0].size == len(big)
            assert res["small.pdf"][1] == pdf
            assert res[key][0].status == OK and res[key][0].complete

    def test_the_total_budget_is_shared_across_layers(self, work, pdf):
        a, b = tiny_pdf("a"), tiny_pdf("b")
        inner = std_zip([("a.pdf", a), ("b.pdf", b)])
        data = std_zip([("inner.zip", inner), ("later.pdf", pdf), ("notes.txt", b"x")])
        lim = ArchiveLimits(max_total_bytes=len(inner) + len(a) + len(b) - 1)
        res = collect(data, work, lim)
        got = [(r.chain[-1], r.status) for r, _ in res]
        assert got == [("a.pdf", OK), ("b.pdf", ARCHIVE_TOTAL_LIMIT),
                       ("inner.zip", ARCHIVE_TOTAL_LIMIT),
                       ("later.pdf", NOT_EXAMINED), (KEY, ARCHIVE_TOTAL_LIMIT)]
        roomy = collect(data, work, ArchiveLimits(
            max_total_bytes=len(inner) + len(a) + len(b) + len(pdf)))
        assert [r.status for r, _ in roomy] == [OK] * 5

    def test_the_entry_limit_from_the_zip_end_record(self, work, pdf):
        four = std_zip([(f"{i}.pdf", pdf) for i in range(4)])
        res = collect(four, work, ArchiveLimits(max_entries=3))
        assert [(r.status, r.entries_seen) for r, _ in res] == [(ENTRY_LIMIT, 0)]
        assert "4 entries" in res[0][0].detail
        three = std_zip([(f"{i}.pdf", pdf) for i in range(3)])
        assert summary_of(collect(three, work, ArchiveLimits(max_entries=3))).status == OK

    def test_the_entry_limit_in_a_tar_stream(self, work, pdf):
        data = tar_bytes([(f"{i}.pdf", pdf) for i in range(4)])
        res = collect(data, work, ArchiveLimits(max_entries=3), key="t.tar")
        assert [r.chain[-1] for r, _ in res] == ["0.pdf", "1.pdf", "2.pdf", "t.tar"]
        s = summary_of(res)
        assert s.status == ENTRY_LIMIT and s.entries_seen == 3 and "remainder" in s.detail

    def test_the_spill_boundary_is_exact(self, work, pdf):
        n = 4096
        exact = pdf + b"%" * (n - len(pdf))
        over = exact + b"%"
        lim = ArchiveLimits(spill_bytes=n, chunk_bytes=500)
        seen = []
        for item in walk(Source(std_zip([("exact.pdf", exact), ("over.pdf", over)])),
                         [KEY], [0], ArchiveBudget(lim), work):
            if item.payload is not None:
                with item.payload as p:
                    seen.append((item.record.chain[-1], p.data is not None,
                                 p.path.name if p.path else None, p.size))
        assert seen == [("exact.pdf", True, None, n), ("over.pdf", False, "000001.bin", n + 1)]
        assert counter_files(work) == []


# ─────────────────────────────────────────────────── damage and counts ──
class TestDamageAndCounts:

    def test_a_truncated_zip_keeps_its_earlier_members(self, work, pdf):
        a, b = tiny_pdf("a"), tiny_pdf("b")
        rng = random.Random(0)
        c = b"%PDF-1.4\n" + rng.randbytes(20_000)
        data = std_zip([("a.pdf", a), ("b.pdf", b), ("c.pdf", c)])
        cut = data[: len(data) - 12_000]                # c.pdf's data and the directory
        res = collect(cut, work)
        got = by_name(res)
        assert got["a.pdf"][1] == a and got["b.pdf"][1] == b
        assert got["c.pdf"][0].status == CORRUPT_ARCHIVE
        s = summary_of(res)
        assert s.status == CORRUPT_ARCHIVE and not s.complete
        assert "local headers" in s.detail

    def test_a_truncated_tar_gz_keeps_its_earlier_members(self, work):
        a, b = tiny_pdf("a"), tiny_pdf("b")
        rng = random.Random(1)
        big = b"%PDF-1.4\n" + rng.randbytes(200_000)
        data = tar_bytes([("a.pdf", a), ("b.pdf", b), ("big.pdf", big)], compression="gz")
        res = collect(data[: int(len(data) * 0.7)], work, key="t.tgz")
        assert [b_ for _r, b_ in res if b_ is not None] == [a, b]
        s = summary_of(res)
        assert s.status == CORRUPT_ARCHIVE and not s.complete

    def test_per_archive_accounting_adds_up(self, work, pdf):
        nested = std_zip([("x.pdf", pdf), ("y.txt", b"y"), ("z/", b"")])
        data = raw_zip([
            RawEntry("dir/", b"", method=0, mode=stat.S_IFDIR | 0o755),
            RawEntry("a.pdf", pdf),
            RawEntry("b.txt", b"text"),
            RawEntry("c.pdf", b"not really"),
            RawEntry("d.bin", pdf),
            RawEntry("e.lnk", b"a.pdf", method=0, mode=stat.S_IFLNK | 0o777),
            RawEntry("f.pdf", pdf, flags=0x1),
            RawEntry("nested.zip", nested),
            RawEntry("g.7z", b"7z\xbc\xaf\x27\x1c\0\4"),
        ])
        res = collect(data, work)
        s = summary_of(res)
        assert s.entries_seen == 9
        assert s.pdfs_found == 2                          # a.pdf, d.bin
        assert s.not_pdf == 3                             # dir/, b.txt, c.pdf
        assert accounting_holds(res, (KEY,))
        assert accounting_holds(res, (KEY, "nested.zip"))
        inner = next(r for r, _ in res if r.chain == (KEY, "nested.zip"))
        assert (inner.entries_seen, inner.pdfs_found, inner.not_pdf) == (3, 1, 2)

    def test_tar_accounting_adds_up(self, work, pdf):
        data = tar_bytes([("a.pdf", pdf), ("b.txt", b"t"),
                          tar_special("l", tarfile.SYMTYPE, linkname="a.pdf"),
                          ("c.pdf", b"nope")], compression="gz")
        res = collect(data, work, key="t.tgz")
        assert accounting_holds(res, ("t.tgz",))
        s = summary_of(res)
        assert (s.entries_seen, s.pdfs_found, s.not_pdf) == (4, 1, 2)
