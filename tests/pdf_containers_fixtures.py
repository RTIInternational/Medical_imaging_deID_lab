"""Hostile and awkward container shapes for the PDF pipeline's 2a tests.

Test support, not shipped. ``pdf_synth.py`` builds the corpus every phase is
measured on; this builds the shapes nobody would put in a corpus -- a zip
bomb, members named ``../evil.pdf``, symlinks, encrypted and AES members, a
four-deep nest -- each small enough to build inside a test.

:func:`raw_zip` writes the ZIP format by hand because :mod:`zipfile` refuses
to write most of what is being tested: it strips NUL from names, normalises
separators, sets no symlink bits and cannot lie about a size or a method.
"""
from __future__ import annotations

import gzip
import io
import struct
import tarfile
import zipfile
import zlib
from dataclasses import dataclass
from typing import Iterable, List, Optional, Sequence, Tuple


def tiny_pdf(text: str = "Synthetic page. No real data.") -> bytes:
    """A one-page PDF from reportlab, byte-identical on every call."""
    from reportlab.pdfgen import canvas

    buf = io.BytesIO()
    c = canvas.Canvas(buf, pagesize=(200, 200), invariant=1)
    c.drawString(20, 100, text)
    c.showPage()
    c.save()
    return buf.getvalue()


def std_zip(members: Sequence[Tuple[str, bytes]], *,
            compression: int = zipfile.ZIP_DEFLATED) -> bytes:
    """An ordinary archive, written by :mod:`zipfile`, members in the order given."""
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", compression) as zf:
        for name, data in members:
            info = zipfile.ZipInfo(name, date_time=(2020, 1, 1, 0, 0, 0))
            info.compress_type = compression
            zf.writestr(info, data)
    return buf.getvalue()


@dataclass
class RawEntry:
    """One member for :func:`raw_zip`. ``None`` sizes are filled in honestly."""

    name: str
    data: bytes = b""
    method: int = 8                 # 0 stored, 8 deflate, 99 AES, 93 zstd...
    flags: int = 0
    mode: Optional[int] = None      # unix st_mode, placed in external_attr
    payload: Optional[bytes] = None  # the bytes stored; default compresses data
    declared_size: Optional[int] = None
    crc: Optional[int] = None


def deflate(data: bytes, level: int = 9) -> bytes:
    c = zlib.compressobj(level, zlib.DEFLATED, -15)
    return c.compress(data) + c.flush()


def raw_zip(entries: Iterable[RawEntry]) -> bytes:
    """A ZIP written field by field: local headers, data, central directory.

    Names are encoded as UTF-8 with flag bit 11 set, verbatim -- NUL,
    backslash, drive letters and ``..`` included.
    """
    out = io.BytesIO()
    central = []
    for e in entries:
        name = e.name.encode("utf-8")
        if e.payload is not None:
            stored = e.payload
        elif e.method == 8:
            stored = deflate(e.data)
        else:
            stored = e.data
        crc = zlib.crc32(e.data) & 0xFFFFFFFF if e.crc is None else e.crc
        usize = len(e.data) if e.declared_size is None else e.declared_size
        flags = e.flags | 0x800
        offset = out.tell()
        out.write(struct.pack("<4sHHHHHIIIHH", b"PK\x03\x04", 20, flags,
                              e.method, 0, 0x5021, crc, len(stored), usize,
                              len(name), 0))
        out.write(name)
        out.write(stored)
        attr = (e.mode << 16) if e.mode is not None else 0
        central.append(struct.pack(
            "<4sHHHHHHIIIHHHHHII", b"PK\x01\x02", (3 << 8) | 20, 20, flags,
            e.method, 0, 0x5021, crc, len(stored), usize, len(name), 0, 0, 0,
            0, attr, offset) + name)
    cd_start = out.tell()
    for c in central:
        out.write(c)
    cd_size = out.tell() - cd_start
    out.write(struct.pack("<4sHHHHIIH", b"PK\x05\x06", 0, 0, len(central),
                          len(central), cd_size, cd_start, 0))
    return out.getvalue()


def patch_member(data: bytes, index: int, *, flags: Optional[int] = None,
                 method: Optional[int] = None) -> bytes:
    """Overwrite member *index*'s flag bits and/or method in **both** its
    local header and its central-directory entry -- how an encrypted or AES
    member looks to a reader that cannot decrypt it."""
    buf = bytearray(data)
    eocd = buf.rfind(b"PK\x05\x06")
    count, _size, cd = struct.unpack("<HII", buf[eocd + 10:eocd + 20])
    pos = cd
    for i in range(count):
        assert buf[pos:pos + 4] == b"PK\x01\x02"
        name_len, extra_len, comment_len = struct.unpack("<HHH", buf[pos + 28:pos + 34])
        local = struct.unpack("<I", buf[pos + 42:pos + 46])[0]
        if i == index:
            for at, off_flags, off_method in ((pos, 8, 10), (local, 6, 8)):
                if flags is not None:
                    struct.pack_into("<H", buf, at + off_flags, flags)
                if method is not None:
                    struct.pack_into("<H", buf, at + off_method, method)
        pos += 46 + name_len + extra_len + comment_len
    return bytes(buf)


def tar_bytes(members: Sequence, *, compression: Optional[str] = None) -> bytes:
    """A ustar archive. Each member is ``(name, data)`` or a ready ``TarInfo``
    (for links, devices and FIFOs, whose data is empty)."""
    raw = io.BytesIO()
    with tarfile.open(fileobj=raw, mode="w", format=tarfile.USTAR_FORMAT) as tf:
        for m in members:
            if isinstance(m, tarfile.TarInfo):
                tf.addfile(m)
                continue
            name, data = m
            ti = tarfile.TarInfo(name)
            ti.size, ti.mtime, ti.mode = len(data), 0, 0o644
            tf.addfile(ti, io.BytesIO(data))
    data = raw.getvalue()
    if compression == "gz":
        out = io.BytesIO()
        with gzip.GzipFile(fileobj=out, mode="wb", mtime=0) as gz:
            gz.write(data)
        return out.getvalue()
    if compression == "bz2":
        import bz2
        return bz2.compress(data)
    if compression == "xz":
        import lzma
        return lzma.compress(data)
    return data


def tar_special(name: str, kind: bytes, *, linkname: str = "") -> tarfile.TarInfo:
    """A member of type *kind* (``tarfile.SYMTYPE``, ``LNKTYPE``, ``CHRTYPE``,
    ``BLKTYPE``, ``FIFOTYPE``) with no data."""
    ti = tarfile.TarInfo(name)
    ti.type, ti.linkname, ti.mtime, ti.mode = kind, linkname, 0, 0o644
    return ti


class NonSeekable(io.RawIOBase):
    """A read-only stream that refuses to seek or tell -- a network body."""

    def __init__(self, data: bytes):
        self._inner = io.BytesIO(data)
        self.consumed = 0

    def readable(self):
        return True

    def seekable(self):
        return False

    def readinto(self, b):
        chunk = self._inner.read(len(b))
        b[:len(chunk)] = chunk
        self.consumed += len(chunk)
        return len(chunk)

    def seek(self, *_a, **_k):
        raise io.UnsupportedOperation("not seekable")

    def tell(self):
        raise io.UnsupportedOperation("not seekable")


def nest_zip(innermost: List[Tuple[str, bytes]], names: Sequence[str]) -> bytes:
    """``names[0]`` holding ``names[1]`` ... holding *innermost*'s members.

    ``nest_zip([("p.pdf", pdf)], ["b.zip", "c.zip"])`` is an archive whose
    member ``b.zip`` holds ``c.zip``, which holds ``p.pdf``.
    """
    data = std_zip(innermost)
    for name in reversed(names):
        data = std_zip([(name, data)])
    return data
