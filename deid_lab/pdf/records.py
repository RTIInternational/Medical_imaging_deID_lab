"""One record for everything the PDF pipeline looked at -- or refused to.

The documents ledger is written from one stream of :class:`SourceItem`, and
that stream carries a :class:`SourceRecord` for **every** listed unit and
every refusal: a PDF, an archive's own summary, an encrypted member, a
symlink not followed, a limit that stopped an archive. That is the guarantee
that nothing is silently dropped, so a file with no findings can never be
mistaken for one that was never read.

Identity
--------
``chain[0]`` is the key **exactly as listed** (a local path or an S3 key);
each archive member is appended verbatim, never with ``os.sep``, so an
identity reads the same on every platform::

    a.zip!/b.zip!/c.pdf

``chain`` and ``positions`` (the index of each element within its container;
``0`` for the listed key) together are the unique key -- an archive may hold
two members with the same name. An archive's summary row comes after its
members.

Kept apart from ``source`` and ``containers`` so that both can build records
without importing each other.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import NamedTuple, Optional, Sequence, Tuple

from deid_lab.pdf.workdir import Payload

#: What a record describes.
KIND_PDF = "pdf"
KIND_ARCHIVE = "archive"
KIND_ENTRY = "entry"            # a member refused before its content was known

#: Statuses. ``OK`` is a PDF yielded with its payload, or an archive walked
#: to the end; every other status is a refusal, and says which.
OK = "ok"
UNREADABLE = "unreadable"                    # a listed key that could not be read
UNSUPPORTED_FORMAT = "unsupported_format"    # 7z and RAR: deferred
NOT_PDF = "not_pdf"                          # named .pdf, content is not one
ENCRYPTED_MEMBER = "encrypted_member"
UNSUPPORTED_COMPRESSION = "unsupported_compression"   # AES (99), zstd (93), ...
LINK_NOT_FOLLOWED = "link_not_followed"
SPECIAL_FILE = "special_file"                # device, FIFO, socket
CORRUPT_ARCHIVE = "corrupt_archive"
MEMBER_TOO_LARGE = "member_too_large"
RATIO_LIMIT = "ratio_limit"
ARCHIVE_TOTAL_LIMIT = "archive_total_limit"
ENTRY_LIMIT = "entry_limit"
DEPTH_LIMIT = "depth_limit"
NOT_EXAMINED = "not_examined"                # after a limit stopped the archive

#: Between the elements of a chain in an identity.
SEPARATOR = "!/"


def identity_of(chain: Sequence[str]) -> str:
    """``("a.zip", "b.zip", "c.pdf")`` -> ``"a.zip!/b.zip!/c.pdf"``."""
    return SEPARATOR.join(chain)


@dataclass(frozen=True)
class SourceRecord:
    """One row of what was found.

    *size* is the bytes read out (a PDF's payload, an archive's own size, the
    bytes decompressed when a limit tripped); *compressed_size* what the
    archive stored, when known. *unsafe_name* flags a chain element that is
    absolute, uses ``..``, a drive letter or NUL -- scanned anyway, the name
    never used as a path. *complete* is False for an archive a limit or
    damage stopped. *entries_seen*, *pdfs_found* and *not_pdf* are an
    archive's own counts: entries examined, PDFs found directly in it, and
    entries that were not PDFs (directories included).
    """

    identity: str = field(init=False)
    chain: Tuple[str, ...]
    positions: Tuple[int, ...]
    kind: str
    status: str
    detail: str = ""
    size: Optional[int] = None
    compressed_size: Optional[int] = None
    unsafe_name: bool = False
    complete: bool = True
    entries_seen: int = 0
    pdfs_found: int = 0
    not_pdf: int = 0

    def __post_init__(self) -> None:
        object.__setattr__(self, "chain", tuple(self.chain))
        object.__setattr__(self, "positions", tuple(self.positions))
        object.__setattr__(self, "identity", identity_of(self.chain))


class SourceItem(NamedTuple):
    """A record, and for a PDF yielded ``OK`` its bytes; otherwise ``None``."""

    record: SourceRecord
    payload: Optional[Payload] = None
