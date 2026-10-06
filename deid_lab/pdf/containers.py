"""Walking archives -- ZIP and tar, nested -- for the PDFs inside, within limits.

Standard library only. Every member is either yielded as a PDF with its
bytes, counted (a member that is not a PDF), or recorded with a status that
says why it was refused. Nothing is dropped without a record.

⚠️ **The existing archive code must not be reused.**
``ArchiveHandler.extract_archive`` extracts every member to disk *by name*,
has no limits, decides the format from the extension, and on Python 3.10
extracts tar files without the safety filter; the processing code extracts to
the system temp folder and removes it with ``rmtree(ignore_errors=True)``;
its labels use ``os.sep``. Here:

* **Members are never extracted by name.** Their bytes go to memory, or past
  :attr:`ArchiveLimits.spill_bytes` to a counter-named file in the run's
  :class:`~deid_lab.pdf.workdir.WorkDir`. An absolute, ``..``, drive-letter
  or NUL name is still **scanned** -- refusing to look would miss PHI -- and
  flagged ``unsafe_name``; the name is never used as a path.
* **ZIP members are read in stored order** (the central directory's), and
  only the first 1 KB of a member that turns out not to be a PDF.
* **Tar is read as one forward stream** (``tarfile`` mode ``r|*``) that
  never seeks -- the decompression is done here, so the ratio guard sees
  every byte, including the ones ``tarfile`` skips.
* **Limits** (:class:`ArchiveLimits`): depth, bytes per PDF, bytes written
  out per listed key (shared across nested layers), entries, and the
  compression ratio on bytes *actually* decompressed. When one trips, that
  archive stops with ``complete=False`` -- a ZIP records ``not_examined``
  for its remaining PDF- and archive-named entries, a tar records that the
  remainder is unknown -- and the run carries on.

A truncated ZIP has no central directory, so its members are recovered from
the local headers instead, and the archive is still recorded as corrupt.
"""
from __future__ import annotations

import bz2
import gzip
import lzma
import re
import stat
import struct
import tarfile
import zipfile
import zlib
from dataclasses import dataclass
from typing import BinaryIO, Callable, Iterator, Optional, Sequence

from deid_lab.pdf.discover import (
    ARCHIVE,
    HEAD_BYTES,
    PDF,
    compression_of,
    kind_from_name,
    sniff,
)
from deid_lab.pdf.records import (
    ARCHIVE_TOTAL_LIMIT,
    CORRUPT_ARCHIVE,
    DEPTH_LIMIT,
    ENCRYPTED_MEMBER,
    ENTRY_LIMIT,
    KIND_ARCHIVE,
    KIND_ENTRY,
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
    SourceItem,
    SourceRecord,
)
from deid_lab.pdf.workdir import Payload, WorkDir

_MiB = 1 << 20


@dataclass(frozen=True)
class ArchiveLimits:
    """Archive limits (operator decision, 2026-10-06).

    *max_depth*: archive layers opened; the listed archive is layer 1, and a
    layer beyond this is recorded ``depth_limit`` and never opened.
    *max_member_bytes*: per PDF -- a 2,000-page scan is already days of OCR.
    *max_total_bytes*: bytes actually written out (to memory or disk) per
    listed key, shared across nested layers. *max_entries*: per archive,
    checked from a ZIP's end record before its member list is built.
    *max_ratio*: decompressed to compressed, enforced on bytes actually
    decompressed once a member (or a tar stream) passes *ratio_floor_bytes*
    -- PDFs compress about 1-20:1, bombs about 1000:1.

    *spill_bytes*: payloads up to this size stay in memory; larger ones go to
    a temp file. *chunk_bytes*: the read size, which also bounds how far a
    ratio check can lag behind the bytes it measures.
    """

    max_depth: int = 3
    max_member_bytes: int = 1024 * _MiB
    max_total_bytes: int = 8 * 1024 * _MiB
    max_entries: int = 100_000
    max_ratio: float = 100.0
    ratio_floor_bytes: int = 16 * _MiB
    spill_bytes: int = 64 * _MiB
    chunk_bytes: int = 64 * 1024


class ArchiveBudget:
    """The bytes one listed key may write out, shared by every layer of it."""

    def __init__(self, limits: ArchiveLimits = ArchiveLimits()):
        self.limits = limits
        self.used = 0
        self.exhausted = False

    def charge(self, n: int) -> bool:
        """Count *n* more bytes written out; ``False`` (and exhausted) if
        that would pass the limit."""
        if self.used + n > self.limits.max_total_bytes:
            self.exhausted = True
            return False
        self.used += n
        return True


#: ZIP methods ``zipfile`` reads: stored, deflate, bzip2, lzma.
_ZIP_METHODS = {0, 8, 12, 14}
_ZIP_AES = 99
_LOCAL_HEADER = struct.Struct("<4sHHHHHIIIHH")
_DRIVE = re.compile(r"^[A-Za-z]:")


class _Stop(Exception):
    """A limit or damage that stops the current archive (not the run)."""

    def __init__(self, status: str, detail: str):
        super().__init__(detail)
        self.status = status
        self.detail = detail


class _MemberTooLarge(Exception):
    """A member read past ``max_member_bytes``: skip it, carry on."""


def _too_deep(depth: int, limits: ArchiveLimits) -> bool:
    """Is an archive at layer *depth* (the listed one is 1) beyond the limit?"""
    return depth > limits.max_depth


def unsafe_name(name: str) -> bool:
    """Absolute, ``..``, a drive letter or NUL: a name that would escape a
    folder if anyone used it as a path. Nobody here does; it is flagged."""
    return ("\0" in name or name.startswith(("/", "\\"))
            or bool(_DRIVE.match(name))
            or ".." in re.split(r"[\\/]", name))


class _Counting:
    """Counts the bytes read through it -- the compressed side of a ratio."""

    def __init__(self, fileobj: BinaryIO):
        self._f = fileobj
        self.count = 0
        # zipfile copies these off the file object it is given.
        self.seekable = fileobj.seekable
        self.readable = fileobj.readable

    def read(self, n: int = -1) -> bytes:
        data = self._f.read(n)
        self.count += len(data)
        return data

    def seek(self, *args):
        return self._f.seek(*args)

    def tell(self) -> int:
        return self._f.tell()


class _Guarded:
    """A tar stream, decompressed here and forward-only (no ``seek``, no
    ``tell``, no ``name``), with the ratio checked on every byte that passes
    -- including those ``tarfile`` reads only to skip them."""

    def __init__(self, inner, raw: Optional[_Counting], limits: ArchiveLimits):
        self._inner = inner
        self._raw = raw
        self._limits = limits
        self.out = 0

    def readable(self) -> bool:
        return True

    def read(self, n: int = -1) -> bytes:
        if n is None or n < 0:
            parts = []
            while True:
                part = self.read(self._limits.chunk_bytes)
                if not part:
                    return b"".join(parts)
                parts.append(part)
        data = self._inner.read(n)
        self.out += len(data)
        if self._raw is not None and self.out > self._limits.ratio_floor_bytes:
            consumed = max(1, self._raw.count)
            if self.out / consumed > self._limits.max_ratio:
                raise _Stop(RATIO_LIMIT, f"{self.out} bytes decompressed from "
                                         f"{consumed} read")
        return data


class _Meter:
    """One member's decompressed bytes: a size cap, and -- for ZIP, whose
    members are compressed one by one -- the ratio against the compressed
    bytes actually consumed for it.

    A :class:`_ZipStream` reports exactly what its decompressor consumed.
    The rare bzip2/lzma member goes through ``zipfile``, and is measured by
    the archive's raw reads instead, which run ahead of the decompressor."""

    def __init__(self, stream, limits: ArchiveLimits, *, cap: Optional[int],
                 counter: Optional[_Counting], declared: Optional[int]):
        self._stream = stream
        self._limits = limits
        self._cap = cap
        self._counter = counter
        self._start = counter.count if counter is not None else 0
        self._declared = declared
        self.out = 0

    def _consumed(self) -> Optional[int]:
        exact = getattr(self._stream, "consumed", None)
        if exact is not None:
            return exact
        if self._counter is not None:
            return self._counter.count - self._start
        return None

    def read(self, n: int) -> bytes:
        data = self._stream.read(n)
        self.out += len(data)
        if self._cap is not None and self.out > self._cap:
            raise _MemberTooLarge()
        if self.out > self._limits.ratio_floor_bytes:
            consumed = self._consumed()
            if consumed is not None:
                consumed = max(1, consumed)
                if self.out / consumed > self._limits.max_ratio:
                    raise _Stop(RATIO_LIMIT, f"{self.out} bytes decompressed "
                                             f"from {consumed} ({self._declared} "
                                             f"declared)")
        return data

    def head(self) -> bytes:
        parts, have = [], 0
        while have < HEAD_BYTES:
            part = self.read(HEAD_BYTES - have)
            if not part:
                break
            parts.append(part)
            have += len(part)
        return b"".join(parts)


class _Rest:
    """What :meth:`WorkDir.spill` reads: the bytes already buffered, then the
    rest of the member, each chunk charged to the budget."""

    def __init__(self, first: bytes, meter: _Meter, archive: "_Archive"):
        self._first = first
        self._meter = meter
        self._archive = archive

    def read(self, n: int = -1) -> bytes:
        if self._first:
            data, self._first = self._first, b""
            return data
        data = self._meter.read(self._archive.limits.chunk_bytes)
        self._archive.charge(len(data))
        return data


@dataclass
class _Member:
    name: str
    position: int
    size: Optional[int]               # declared, uncompressed
    compressed_size: Optional[int]
    open: Callable[[], BinaryIO]
    counter: Optional[_Counting]      # ZIP: the archive's raw reads


class _Archive:
    """One archive being walked: where it sits, and its own counts."""

    def __init__(self, chain: Sequence[str], positions: Sequence[int],
                 budget: ArchiveBudget, work: WorkDir):
        self.chain = tuple(chain)
        self.positions = tuple(positions)
        self.budget = budget
        self.limits = budget.limits
        self.work = work
        self.unsafe = any(unsafe_name(c) for c in self.chain[1:])
        self.entries_seen = 0
        self.pdfs_found = 0
        self.not_pdf = 0

    def charge(self, n: int) -> None:
        if not self.budget.charge(n):
            raise _Stop(ARCHIVE_TOTAL_LIMIT,
                        f"{self.limits.max_total_bytes} bytes written out for "
                        f"this listed key")

    def member(self, name: str, position: int, kind: str, status: str, *,
               payload: Optional[Payload] = None, **fields) -> SourceItem:
        return SourceItem(SourceRecord(
            chain=self.chain + (name,), positions=self.positions + (position,),
            kind=kind, status=status,
            unsafe_name=self.unsafe or unsafe_name(name), **fields), payload)

    def summary(self, status: str, detail: str, size: Optional[int]) -> SourceItem:
        return SourceItem(SourceRecord(
            chain=self.chain, positions=self.positions, kind=KIND_ARCHIVE,
            status=status, detail=detail, size=size, unsafe_name=self.unsafe,
            complete=status == OK, entries_seen=self.entries_seen,
            pdfs_found=self.pdfs_found, not_pdf=self.not_pdf))


# ───────────────────────────────────────────────────────────── walking ──
def read_head(source) -> bytes:
    """The first :data:`HEAD_BYTES` of *source* (anything with ``open()``),
    however many reads a stream takes to give them."""
    parts, have = [], 0
    with source.open() as fh:
        while have < HEAD_BYTES:
            part = fh.read(HEAD_BYTES - have)
            if not part:
                break
            parts.append(part)
            have += len(part)
    return b"".join(parts)


def walk(source, chain: Sequence[str], positions: Sequence[int],
         budget: ArchiveBudget, work: WorkDir) -> Iterator[SourceItem]:
    """Yield every member of the archive *source*, then its summary.

    *source* is a :class:`~deid_lab.pdf.workdir.Payload` (anything whose
    ``open()`` gives a fresh binary reader). *chain* and *positions* place it
    -- ``[key]`` and ``[0]`` for a listed archive. *budget* is the listed
    key's, shared with every nested walk. A PDF member is yielded with its
    payload; refusals and nested archives' summaries are yielded as records.

    Never raises for what is in the archive: a limit or damage stops this
    archive (``complete=False``) and the caller carries on.
    """
    archive = _Archive(chain, positions, budget, work)
    size = getattr(source, "size", None)
    if _too_deep(len(archive.chain), archive.limits):
        yield archive.summary(DEPTH_LIMIT, f"deeper than {archive.limits.max_depth} "
                                           f"layers; not opened", size)
        return
    status, detail = OK, ""
    try:
        head = read_head(source)
        kind = sniff(head)
        if kind == "zip":
            yield from _walk_zip(source, archive)
        elif kind in ("tar", "compressed"):
            yield from _walk_tar(source, head, archive)
        else:
            raise _Stop(CORRUPT_ARCHIVE, "content is not a ZIP or tar archive")
    except _Stop as stop:
        status, detail = stop.status, stop.detail
    except Exception as exc:  # noqa: BLE001 -- damage is recorded, never fatal
        status, detail = CORRUPT_ARCHIVE, f"{type(exc).__name__}: {exc}"
    yield archive.summary(status, detail, size)


def _take(m: _Member, archive: _Archive) -> Iterator[SourceItem]:
    """Decide one member by its first 1 KB, and read on only if it is a PDF
    or an archive."""
    limits = archive.limits
    stream = m.open()
    try:
        meter = _Meter(stream, limits, cap=None, counter=m.counter,
                       declared=m.compressed_size)
        try:
            head = meter.head()
        except _Stop as stop:
            yield archive.member(m.name, m.position, KIND_ENTRY, stop.status,
                                 detail=stop.detail, size=meter.out, complete=False)
            raise
        kind = sniff(head)
        named = kind_from_name(m.name)
        if kind is None:
            if named == ARCHIVE:
                yield archive.member(m.name, m.position, KIND_ARCHIVE, CORRUPT_ARCHIVE,
                                     detail="named as an archive; content is not one",
                                     size=m.size, complete=False)
                return
            archive.not_pdf += 1
            if named == PDF:
                yield archive.member(m.name, m.position, KIND_PDF, NOT_PDF,
                                     detail="named .pdf; content is not a PDF",
                                     size=m.size)
            return
        if kind in ("7z", "rar"):
            yield archive.member(m.name, m.position, KIND_ARCHIVE, UNSUPPORTED_FORMAT,
                                 detail=kind, size=m.size, complete=False)
            return
        is_pdf = kind == "pdf"
        if is_pdf and m.size is not None and m.size > limits.max_member_bytes:
            yield archive.member(m.name, m.position, KIND_PDF, MEMBER_TOO_LARGE,
                                 size=m.size, compressed_size=m.compressed_size)
            return
        if not is_pdf and _too_deep(len(archive.chain) + 1, limits):
            yield archive.member(m.name, m.position, KIND_ARCHIVE, DEPTH_LIMIT,
                                 detail=f"deeper than {limits.max_depth} layers; "
                                        f"not opened",
                                 size=m.size, complete=False)
            return
        if is_pdf:
            meter._cap = limits.max_member_bytes
        try:
            payload = _materialise(head, meter, archive)
        except _MemberTooLarge:
            yield archive.member(m.name, m.position,
                                 KIND_PDF if is_pdf else KIND_ARCHIVE,
                                 MEMBER_TOO_LARGE, size=meter.out,
                                 compressed_size=m.compressed_size)
            return
        except _Stop as stop:
            yield archive.member(m.name, m.position, KIND_ENTRY, stop.status,
                                 detail=stop.detail, size=meter.out,
                                 compressed_size=m.compressed_size, complete=False)
            raise
    finally:
        stream.close()

    if is_pdf:
        archive.pdfs_found += 1
        detail = "" if named == PDF else "content is a PDF; the name is not"
        yield archive.member(m.name, m.position, KIND_PDF, OK, payload=payload,
                             detail=detail, size=payload.size,
                             compressed_size=m.compressed_size)
        return
    try:
        yield from walk(payload, archive.chain + (m.name,),
                        archive.positions + (m.position,), archive.budget,
                        archive.work)
    finally:
        payload.close()
    if archive.budget.exhausted:
        raise _Stop(ARCHIVE_TOTAL_LIMIT,
                    f"{limits.max_total_bytes} bytes written out for this "
                    f"listed key")


def _materialise(head: bytes, meter: _Meter, archive: _Archive) -> Payload:
    """The member's bytes: in memory up to ``spill_bytes``, else a temp file.
    Every byte is charged to the listed key's budget as it is read."""
    limits = archive.limits
    buf = bytearray()
    archive.charge(len(head))
    buf += head
    while len(buf) <= limits.spill_bytes:
        chunk = meter.read(limits.chunk_bytes)
        if not chunk:
            return Payload(data=bytes(buf))
        archive.charge(len(chunk))
        buf += chunk
    path = archive.work.spill(_Rest(bytes(buf), meter, archive))
    return Payload(path=path, work=archive.work)


def _not_examined(archive: _Archive, rest) -> Iterator[SourceItem]:
    """After a limit stopped a ZIP: a row for each remaining entry named like
    a PDF or an archive, so the ledger shows what was not looked at."""
    for position, name in rest:
        if kind_from_name(name) is not None:
            yield archive.member(name, position, KIND_ENTRY, NOT_EXAMINED,
                                 detail="the archive stopped at a limit",
                                 complete=False)


# ───────────────────────────────────────────────────────────────── ZIP ──
def _declared_entries(fh: _Counting) -> Optional[int]:
    """The entry count from the end record (ZIP64 if needed), or ``None``
    if there is no end record -- read before ``zipfile`` builds a list."""
    fh.seek(0, 2)
    size = fh.tell()
    back = min(size, 22 + 0xFFFF)
    fh.seek(size - back)
    tail = fh.read(back)
    at = tail.rfind(b"PK\x05\x06")
    if at < 0 or len(tail) - at < 22:
        return None
    total = struct.unpack("<H", tail[at + 10:at + 12])[0]
    if total == 0xFFFF and at >= 20 and tail[at - 20:at - 16] == b"PK\x06\x07":
        offset = struct.unpack("<Q", tail[at - 12:at - 4])[0]
        fh.seek(offset)
        record = fh.read(56)
        if record[:4] == b"PK\x06\x06":
            total = struct.unpack("<Q", record[32:40])[0]
    return total


def _walk_zip(source, archive: _Archive) -> Iterator[SourceItem]:
    limits = archive.limits
    with source.open() as raw:
        counter = _Counting(raw)
        declared = _declared_entries(counter)
        if declared is not None and declared > limits.max_entries:
            raise _Stop(ENTRY_LIMIT, f"{declared} entries declared; the limit "
                                     f"is {limits.max_entries}")
        try:
            zf = zipfile.ZipFile(counter)
        except zipfile.BadZipFile as exc:
            yield from _walk_local_headers(counter, archive, type(exc).__name__)
            return
        with zf:
            infos = zf.infolist()
            ends = _data_ends(infos, getattr(zf, "start_dir", None), counter)
            for index, info in enumerate(infos):
                try:
                    yield from _zip_member(zf, info, index, counter, ends, archive)
                except _Stop:
                    yield from _not_examined(
                        archive, [(i, later.orig_filename) for i, later in
                                  enumerate(infos) if i > index])
                    raise


def _data_ends(infos, start_dir: Optional[int], fh: _Counting) -> dict:
    """``{header offset: where the next member's header begins}`` -- the
    furthest a member's data may run. Data that runs past it overlaps
    another member (the overlapping-entry bomb) or the end of the file."""
    fh.seek(0, 2)
    limit = fh.tell() if start_dir is None else min(start_dir, fh.tell())
    offsets = sorted({info.header_offset for info in infos})
    ends = dict(zip(offsets, offsets[1:] + [limit]))
    return ends


def _data_start(fh: _Counting, offset: int, name: str) -> int:
    """Where a member's data begins, from its local header -- which must
    carry the same name as the central directory."""
    fh.seek(offset)
    header = fh.read(_LOCAL_HEADER.size)
    if len(header) < _LOCAL_HEADER.size or header[:4] != b"PK\x03\x04":
        raise zipfile.BadZipFile("no local header where the directory points")
    fields = _LOCAL_HEADER.unpack(header)
    flags, name_len, extra_len = fields[2], fields[9], fields[10]
    raw_name = fh.read(name_len)
    local = raw_name.decode("utf-8" if flags & 0x800 else "cp437", errors="replace")
    if local != name:
        raise zipfile.BadZipFile("local header and directory disagree on the name")
    return offset + _LOCAL_HEADER.size + name_len + extra_len


def _zip_member(zf: zipfile.ZipFile, info: zipfile.ZipInfo, index: int,
                counter: _Counting, ends: dict,
                archive: _Archive) -> Iterator[SourceItem]:
    name = info.orig_filename
    archive.entries_seen += 1
    ftype = stat.S_IFMT(info.external_attr >> 16)
    if info.is_dir() or ftype == stat.S_IFDIR:
        archive.not_pdf += 1
        return
    if ftype == stat.S_IFLNK:
        yield archive.member(name, index, KIND_ENTRY, LINK_NOT_FOLLOWED,
                             size=info.file_size)
        return
    if ftype and ftype != stat.S_IFREG:
        yield archive.member(name, index, KIND_ENTRY, SPECIAL_FILE,
                             detail=f"file type {ftype:o}")
        return
    if info.compress_type == _ZIP_AES:
        yield archive.member(name, index, KIND_ENTRY, UNSUPPORTED_COMPRESSION,
                             detail="method 99 (AES encryption)",
                             size=info.file_size)
        return
    if info.flag_bits & 0x1:
        yield archive.member(name, index, KIND_ENTRY, ENCRYPTED_MEMBER,
                             size=info.file_size)
        return
    if info.compress_type not in _ZIP_METHODS:
        yield archive.member(name, index, KIND_ENTRY, UNSUPPORTED_COMPRESSION,
                             detail=f"method {info.compress_type}",
                             size=info.file_size)
        return

    def opener():
        if info.compress_type in (0, 8):
            start = _data_start(counter, info.header_offset, name)
            if start + info.compress_size > ends[info.header_offset]:
                raise zipfile.BadZipFile("member data overlaps the next member")
            return _ZipStream(counter, start, info.compress_size, info.file_size,
                              info.compress_type, info.CRC)
        return zf.open(info)        # bzip2, lzma: zipfile's own reader

    member = _Member(name, index, info.file_size, info.compress_size, opener,
                     counter)
    try:
        yield from _take(member, archive)
    except (zipfile.BadZipFile, zlib.error, EOFError, OSError,
            NotImplementedError, lzma.LZMAError) as exc:
        # This member is damaged; the central directory is not, so the
        # walk goes on to the next one.
        yield archive.member(name, index, KIND_ENTRY, CORRUPT_ARCHIVE,
                             detail=f"{type(exc).__name__}: {exc}",
                             complete=False)


class _ZipStream:
    """A stored or deflated ZIP member, read from its data offset.

    Written here rather than taken from ``zipfile`` for one reason: the
    ratio guard needs the compressed bytes the decompressor has actually
    *consumed* (:attr:`consumed`), and ``zipfile`` reads at least 4 KiB of
    compressed data per call whatever it needs, which on a bomb reads about
    16:1 however hostile the member is. Output never exceeds what the
    directory declared, and the size and CRC are checked at the end.
    """

    _RAW_READ = 16 * 1024

    def __init__(self, fh: _Counting, start: int, csize: int, usize: int,
                 method: int, crc: int):
        self._fh = fh
        self._pos = start
        self._left = csize
        self._usize = usize
        self._crc_expected = crc
        self._crc = 0
        self._out = 0
        self._fed = 0
        self._done = False
        self._zlib = zlib.decompressobj(-15) if method == 8 else None

    @property
    def consumed(self) -> int:
        if self._zlib is None:
            return self._fed
        return (self._fed - len(self._zlib.unconsumed_tail)
                - len(self._zlib.unused_data))

    def _raw(self, n: int) -> bytes:
        self._fh.seek(self._pos)
        data = self._fh.read(min(n, self._left))
        if not data:
            raise EOFError("member data ends early")
        self._pos += len(data)
        self._left -= len(data)
        self._fed += len(data)
        return data

    def read(self, n: int) -> bytes:
        if self._done or n <= 0:
            return b""
        out = bytearray()
        while len(out) < n:
            if self._zlib is None:
                if self._left <= 0:
                    break
                out += self._raw(min(n - len(out), self._RAW_READ))
                continue
            if self._zlib.eof:
                break
            data = self._zlib.unconsumed_tail
            if not data:
                if self._left <= 0:
                    raise EOFError("deflate stream ends early")
                data = self._raw(self._RAW_READ)
            out += self._zlib.decompress(data, n - len(out))
        self._out += len(out)
        if self._out > self._usize:
            raise zipfile.BadZipFile("more data than the directory declares")
        self._crc = zlib.crc32(out, self._crc)
        if len(out) < n:
            self._done = True
            if self._out != self._usize or self._crc != self._crc_expected:
                raise zipfile.BadZipFile("size or CRC does not match the directory")
        return bytes(out)

    def close(self) -> None:
        pass


def _walk_local_headers(fh: _Counting, archive: _Archive,
                        why: str) -> Iterator[SourceItem]:
    """A ZIP with no readable central directory -- typically truncated --
    read member by member from its local headers, so the members before the
    damage are still scanned. The archive is recorded corrupt regardless."""
    limits = archive.limits
    fh.seek(0, 2)
    size = fh.tell()
    pos = index = 0
    while True:
        fh.seek(pos)
        header = fh.read(_LOCAL_HEADER.size)
        if len(header) < _LOCAL_HEADER.size or header[:4] != b"PK\x03\x04":
            break
        (_sig, _ver, flags, method, _time, _date, crc, csize, usize,
         name_len, extra_len) = _LOCAL_HEADER.unpack(header)
        raw_name = fh.read(name_len)
        if len(raw_name) < name_len:
            break
        name = raw_name.decode("utf-8" if flags & 0x800 else "cp437",
                               errors="replace")
        start = pos + _LOCAL_HEADER.size + name_len + extra_len
        archive.entries_seen += 1
        if archive.entries_seen > limits.max_entries:
            archive.entries_seen -= 1
            raise _Stop(ENTRY_LIMIT, f"more than {limits.max_entries} entries")
        if flags & 0x08 or csize == 0xFFFFFFFF:
            yield archive.member(name, index, KIND_ENTRY, CORRUPT_ARCHIVE,
                                 detail="sizes are not in the local header",
                                 complete=False)
            break
        if name.endswith("/"):
            archive.not_pdf += 1
        elif method == _ZIP_AES:
            yield archive.member(name, index, KIND_ENTRY, UNSUPPORTED_COMPRESSION,
                                 detail="method 99 (AES encryption)", size=usize)
        elif flags & 0x1:
            yield archive.member(name, index, KIND_ENTRY, ENCRYPTED_MEMBER, size=usize)
        elif method not in (0, 8):
            yield archive.member(name, index, KIND_ENTRY, UNSUPPORTED_COMPRESSION,
                                 detail=f"method {method}", size=usize)
        elif start + csize > size:
            yield archive.member(name, index, KIND_ENTRY, CORRUPT_ARCHIVE,
                                 detail="member data ends early", size=usize,
                                 complete=False)
        else:
            member = _Member(name, index, usize, csize,
                             lambda s=start, c=csize, u=usize, m=method, k=crc:
                             _ZipStream(fh, s, c, u, m, k), fh)
            try:
                yield from _take(member, archive)
            except (zipfile.BadZipFile, zlib.error, EOFError) as exc:
                yield archive.member(name, index, KIND_ENTRY, CORRUPT_ARCHIVE,
                                     detail=f"{type(exc).__name__}: {exc}",
                                     complete=False)
        pos = start + csize
        index += 1
    raise _Stop(CORRUPT_ARCHIVE, f"central directory unreadable ({why}); "
                                 f"{index} member(s) read from local headers")


# ───────────────────────────────────────────────────────────────── tar ──
def _walk_tar(source, head: bytes, archive: _Archive) -> Iterator[SourceItem]:
    limits = archive.limits
    with source.open() as fh:
        raw = _Counting(fh)
        compression = compression_of(head)
        if compression == "gzip":
            inner = gzip.GzipFile(fileobj=raw, mode="rb")
        elif compression == "bz2":
            inner = bz2.BZ2File(raw)
        elif compression == "xz":
            inner = lzma.LZMAFile(raw)
        else:
            inner = raw
        stream = _Guarded(inner, raw if compression else None, limits)
        try:
            with tarfile.open(fileobj=stream, mode="r|*") as tf:
                for index, ti in enumerate(tf):
                    archive.entries_seen += 1
                    if archive.entries_seen > limits.max_entries:
                        archive.entries_seen -= 1
                        raise _Stop(ENTRY_LIMIT,
                                    f"more than {limits.max_entries} entries")
                    yield from _tar_member(tf, ti, index, archive)
        except _Stop as stop:
            raise _Stop(stop.status, f"{stop.detail}; the remainder of the "
                                     f"stream was not examined (count "
                                     f"unknown)") from None


def _tar_member(tf: tarfile.TarFile, ti: tarfile.TarInfo, index: int,
                archive: _Archive) -> Iterator[SourceItem]:
    name = ti.name
    if ti.isdir():
        archive.not_pdf += 1
        return
    if ti.issym() or ti.islnk():
        yield archive.member(name, index, KIND_ENTRY, LINK_NOT_FOLLOWED)
        return
    if not ti.isreg():
        yield archive.member(name, index, KIND_ENTRY, SPECIAL_FILE,
                             detail=f"tar type {ti.type!r}")
        return
    member = _Member(name, index, ti.size, None, lambda: tf.extractfile(ti), None)
    try:
        yield from _take(member, archive)
    except (tarfile.TarError, EOFError, zlib.error, OSError,
            lzma.LZMAError) as exc:
        # A damaged stream cannot be resumed: record the member, stop here.
        yield archive.member(name, index, KIND_ENTRY, CORRUPT_ARCHIVE,
                             detail=f"{type(exc).__name__}: {exc}",
                             complete=False)
        raise _Stop(CORRUPT_ARCHIVE, f"{type(exc).__name__} in the stream")
