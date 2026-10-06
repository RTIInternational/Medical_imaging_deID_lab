"""Finding PDFs: what a file is, from its name or its first 1024 bytes.

A file counts as a PDF if its name ends in ``.pdf`` in any case, or if it
carries ``%PDF-`` within its first 1024 bytes. Archives (ZIP and tar, plain
or compressed) are found the same way, and so are 7z and RAR, which are
recorded as unsupported rather than dropped.

⚠️ **The order of the checks is the design.** Phase 0 (M6) said "check for
the PDF header before trying archive formats", and Phase 2 corrected it. A
ZIP whose first member is a stored PDF has ``%PDF-`` near byte 30; a plain
tar with a PDF first has it at byte 512. If any ``%PDF-`` in the first 1 KB
wins, both read as one PDF and every other member is silently skipped. So
:func:`sniff` checks the **fixed-position signatures first** -- ``%PDF-``,
ZIP, gzip, bz2, xz, 7z and RAR at byte 0, ``ustar`` at byte 257 -- and only
then accepts ``%PDF-`` anywhere in the first 1 KB.

``zipfile.is_zipfile`` is never used to decide what a file is. It looks for a
ZIP's end record at the *end* of the file, so a PDF with a ZIP appended is a
"ZIP" to it. One :func:`sniff` serves local files, S3 objects and archive
members alike.

The kind :class:`PdfClassifier` assigns only **nominates** a file. The
content decides when the file is opened (``source.iter_documents``), and a
disagreement -- a ``.pdf`` that is really a ZIP, a ``.zip`` that is really a
PDF -- is recorded there, never resolved silently here.

The listing itself -- the walk, ``exclude_dir`` (#32, #33), ``path_filter``
before any probe (#35) -- is :func:`deid_lab.runner.discovery.list_keys`,
shared with DICOM. This module is only the PDF classifier on that interface.
"""
from __future__ import annotations

import logging
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import List, Mapping, NamedTuple, Optional, Tuple

from deid_lab.runner.discovery import (
    ARCHIVE,
    ListedKey,
    NameFilter,
    S3_PROBE_WORKERS,
    classify_keys,
    list_keys,
)

logger = logging.getLogger(__name__)

#: How much of a file decides what it is: ``%PDF-`` must *end* by byte 1023.
HEAD_BYTES = 1024

#: Kinds :class:`PdfClassifier` assigns. ``ARCHIVE`` is the DICOM side's own
#: constant, so the two pipelines name archives the same way.
PDF = "pdf"
UNSUPPORTED = "unsupported"
UNREADABLE = "unreadable"

PDF_MAGIC = b"%PDF-"

#: ``(offset, magic, sniffed kind, compression)``, checked in this order and
#: before ``%PDF-`` anywhere. ``compression`` names the stream format of a
#: ``"compressed"`` file, for :func:`compression_of`.
SIGNATURES: Tuple[Tuple[int, bytes, str, Optional[str]], ...] = (
    (0, PDF_MAGIC, "pdf", None),
    (0, b"PK\x03\x04", "zip", None),
    (0, b"PK\x05\x06", "zip", None),        # an empty archive is all end record
    (0, b"\x1f\x8b", "compressed", "gzip"),
    (0, b"BZh", "compressed", "bz2"),
    (0, b"\xfd7zXZ\x00", "compressed", "xz"),
    (0, b"7z\xbc\xaf\x27\x1c", "7z", None),
    (0, b"Rar!\x1a\x07", "rar", None),      # RAR 4 and RAR 5 share this prefix
    (257, b"ustar", "tar", None),
)

#: Archive names. The DICOM side's list plus xz-compressed tar, which
#: :func:`sniff` recognises and ``tarfile`` reads.
ARCHIVE_SUFFIXES = (".zip", ".tar", ".tar.gz", ".tgz", ".tar.bz2", ".tbz",
                    ".tbz2", ".tar.xz", ".txz")

#: 7z and RAR are deferred (decided 2026-10-02): recorded, never opened.
UNSUPPORTED_SUFFIXES = (".7z", ".rar")

_SNIFFED_KIND = {"pdf": PDF, "zip": ARCHIVE, "tar": ARCHIVE,
                 "compressed": ARCHIVE, "7z": UNSUPPORTED, "rar": UNSUPPORTED}


def sniff(head: bytes) -> Optional[str]:
    """What the first bytes of a file say it is.

    Returns ``"pdf"``, ``"zip"``, ``"tar"``, ``"compressed"`` (gzip, bz2 or
    xz -- a compressed tar, once opened), ``"7z"``, ``"rar"`` or ``None``.
    Only the first :data:`HEAD_BYTES` of *head* count, whatever was read.

    Fixed-position signatures first, then ``%PDF-`` anywhere: see the module
    docstring for the two archives the other order misreads.
    """
    head = head[:HEAD_BYTES]
    for offset, magic, kind, _compression in SIGNATURES:
        if head[offset:offset + len(magic)] == magic:
            return kind
    if PDF_MAGIC in head:
        return "pdf"
    return None


def compression_of(head: bytes) -> Optional[str]:
    """``"gzip"``, ``"bz2"`` or ``"xz"`` for a compressed stream, else ``None``."""
    for offset, magic, _kind, compression in SIGNATURES:
        if compression and head[offset:offset + len(magic)] == magic:
            return compression
    return None


def kind_from_name(name: str) -> Optional[str]:
    """``PDF``, ``ARCHIVE`` or ``UNSUPPORTED`` by the name alone, in any case."""
    lowered = name.lower()
    if lowered.endswith(".pdf"):
        return PDF
    if lowered.endswith(ARCHIVE_SUFFIXES):
        return ARCHIVE
    if lowered.endswith(UNSUPPORTED_SUFFIXES):
        return UNSUPPORTED
    return None


def kind_from_head(head: bytes) -> Optional[str]:
    """``PDF``, ``ARCHIVE`` or ``UNSUPPORTED`` by content, else ``None``."""
    return _SNIFFED_KIND.get(sniff(head))


def _error_status(exc: BaseException) -> Optional[int]:
    """The HTTP status a botocore ``ClientError`` carries, if any."""
    response = getattr(exc, "response", None)
    if isinstance(response, dict):
        status = response.get("ResponseMetadata", {}).get("HTTPStatusCode")
        code = response.get("Error", {}).get("Code")
        if code == "InvalidRange":
            return 416
        return status
    return None


class PdfClassifier:
    """PDFs, archives and the formats deferred, on the Phase 1 interface.

    A :class:`~deid_lab.runner.discovery.KeyClassifier`: the name first (no
    file opened), then -- locally -- the first 1024 bytes, or -- on S3 -- one
    ``bytes=0-1023`` range request per undecided key, in one batch.

    A file that cannot be read is ``UNREADABLE``, never "not a PDF": a key
    that was listed and could not be looked at must reach the ledger.
    """

    def classify_name(self, key: ListedKey) -> Optional[str]:
        return kind_from_name(key.name)

    def classify_local(self, key: ListedKey) -> Optional[str]:
        kind = kind_from_name(key.name)
        if kind is not None:
            return kind
        try:
            with open(key.key, "rb") as fh:
                head = fh.read(HEAD_BYTES)
        except OSError:
            return UNREADABLE
        return kind_from_head(head)

    def probe_s3(self, s3_client, bucket: str, keys: List[str], *,
                 max_workers: int) -> Mapping[str, str]:
        """``{key: kind}`` for each key recognised by its first 1024 bytes.

        A request that fails makes the key ``UNREADABLE`` -- except a 416 on
        a zero-byte object, whose range cannot be satisfied because there is
        nothing to read: that is simply not a PDF. Logs carry counts and
        exception class names, never keys.
        """
        keys = list(keys)
        if not keys:
            return {}
        failures: List[str] = []

        def probe(k: str) -> Tuple[str, Optional[str]]:
            try:
                resp = s3_client.get_object(
                    Bucket=bucket, Key=k, Range=f"bytes=0-{HEAD_BYTES - 1}")
                return k, kind_from_head(resp["Body"].read())
            except Exception as exc:  # noqa: BLE001 -- recorded, never dropped
                if _error_status(exc) == 416:
                    return k, None
                failures.append(type(exc).__name__)
                return k, UNREADABLE

        found = {}
        with ThreadPoolExecutor(max_workers=min(max_workers, len(keys))) as pool:
            for k, kind in pool.map(probe, keys):
                if kind is not None:
                    found[k] = kind
        logger.info("PDF probe: %d of %d undecided key(s) recognised, "
                    "%d unreadable", len(found) - len(failures), len(keys),
                    len(failures))
        if failures:
            logger.warning("PDF probe: %d key(s) could not be read (%s)",
                           len(failures), ", ".join(sorted(set(failures))))
        return found


class PdfUnit(NamedTuple):
    """One listed key and the kind it was nominated as."""

    key: str
    kind: str


@dataclass(frozen=True)
class PdfDiscovery:
    """What :func:`discover_pdfs` found.

    *units* is **one** tuple sorted by key, PDFs, archives, unsupported and
    unreadable keys interleaved -- every one of them reaches the ledger.
    *unrecognised* holds the listed keys that are none of those, sorted.
    *listed* / *matched* are the listing's counts (``exclude_dir`` survivors,
    then ``path_filter`` survivors), *label* where it was made, *bucket*
    ``None`` locally.
    """

    units: Tuple[PdfUnit, ...]
    listed: int
    matched: int
    unrecognised: Tuple[str, ...]
    label: str
    bucket: Optional[str] = None


def discover_pdfs(
    root: str,
    *,
    bucket: Optional[str] = None,
    s3_client=None,
    exclude_dir: Optional[str] = None,
    name_filter: Optional[NameFilter] = None,
    probe: bool = True,
    io_workers: int = S3_PROBE_WORKERS,
) -> PdfDiscovery:
    """List *root* (a local directory, or with *bucket* an S3 prefix) and
    nominate every PDF and archive under it.

    The listing is :func:`~deid_lab.runner.discovery.list_keys`, so
    ``exclude_dir`` and then *name_filter* run before anything is opened or
    requested (#35) -- and apply to the **listed key only**, never to the
    members of an archive (operator decision, 2026-10-06). *probe* off
    leaves undecided S3 keys unrecognised; *io_workers* is the probe's thread
    count.
    """
    listing = list_keys(root, bucket=bucket, s3_client=s3_client,
                        exclude_dir=exclude_dir, name_filter=name_filter)
    found = classify_keys(listing, PdfClassifier(), s3_client=s3_client,
                          probe=probe, probe_workers=io_workers)
    units = [PdfUnit(k, kind) for kind, keys in found.found.items() for k in keys]
    units.sort(key=lambda unit: unit.key)
    return PdfDiscovery(tuple(units), listing.listed, listing.matched,
                        tuple(sorted(found.unrecognised)), listing.label,
                        listing.bucket)
