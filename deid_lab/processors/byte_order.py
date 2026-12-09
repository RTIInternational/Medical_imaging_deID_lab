"""Big-endian input, converted to little endian when its pixels are rewritten.

Explicit VR Big Endian (retired from DICOM, still found in older archives)
was refused by every run that changed the pixels or compressed: rewritten
and compressed files are written as Explicit VR Little Endian, and pydicom's
``save_as`` will not convert a dataset between byte orders (found
2026-12-07; all seven big-endian files in pydicom's own test data failed).
An untouched file was, and still is, written exactly as read.

pydicom refuses for a reason. Numeric values (US, SS, UL, FL, FD, AT and
the rest) are held as Python numbers once read, and are encoded afresh in
whatever byte order the file is written in. Values of the **OW, OL, OF, OD
and OV** types are held as the raw bytes read from the file, so writing them
little endian would keep their big-endian byte order and change every value:
overlay planes, lookup tables, float pixel data, an icon image. Those are
swapped here, word by word, at their type's word size.

**UN** values -- a type the file did not name, almost always a private tag
-- cannot be swapped, because their word size is unknown. They are kept as
read, counted, and logged; most recipes remove private tags anyway.

The top-level ``PixelData`` is left to the caller, which re-encodes it from
the decoded array: its word size depends on ``BitsAllocated``, not its type
(32-bit pixels are OW), and 1-bit data is packed.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Iterator

import numpy as np
from pydicom.dataset import Dataset
from pydicom.tag import Tag
from pydicom.uid import ExplicitVRBigEndian, ExplicitVRLittleEndian

logger = logging.getLogger(__name__)

__all__ = ["WORD_SIZE", "Conversion", "is_big_endian", "to_little_endian"]

#: Types whose value is held as raw bytes in words of this many bytes, in the
#: byte order of the file it was read from.
WORD_SIZE = {"OW": 2, "OL": 4, "OF": 4, "OD": 8, "OV": 8}

_PIXEL_DATA = Tag(0x7FE0, 0x0010)


@dataclass
class Conversion:
    """What :func:`to_little_endian` did: counts only."""

    swapped: int = 0       # OW/OL/OF/OD/OV values byte-swapped
    kept_un: int = 0       # UN values kept as read


def is_big_endian(dcm: Dataset) -> bool:
    """Whether *dcm*'s transfer syntax is Explicit VR Big Endian."""
    meta = getattr(dcm, "file_meta", None)
    return meta is not None and meta.get("TransferSyntaxUID") == ExplicitVRBigEndian


def _datasets(ds: Dataset) -> Iterator[Dataset]:
    """*ds* and every sequence item in it, at any depth."""
    yield ds
    for elem in ds:
        if elem.VR == "SQ" and elem.value:
            for item in elem.value:
                yield from _datasets(item)


def _swap(value: bytes, size: int) -> bytes:
    """*value* with the bytes of each *size*-byte word reversed."""
    words = np.frombuffer(bytes(value), dtype=np.uint8).reshape(-1, size)
    return words[:, ::-1].tobytes()


def to_little_endian(dcm: Dataset) -> Conversion:
    """Make a big-endian *dcm* writable as Explicit VR Little Endian.

    Every element is decoded with the big-endian encoding it was read with;
    OW/OL/OF/OD/OV values are byte-swapped; the dataset and its sequence
    items are then marked as little endian and the transfer syntax set to
    Explicit VR Little Endian. The top-level ``PixelData`` is **not**
    touched: the caller writes it from the decoded array
    (:func:`deid_lab.processors.pixels.write_pixels`).

    Does nothing to a dataset that is not big endian, so it is safe to call
    twice. Logs what it did -- counts only.
    """
    done = Conversion()
    if not is_big_endian(dcm):
        return done
    for ds in _datasets(dcm):
        for elem in ds:                       # decodes raw elements, big endian
            if ds is dcm and elem.tag == _PIXEL_DATA:
                continue
            if elem.VR == "UN" and elem.value:
                done.kept_un += 1
                continue
            size = WORD_SIZE.get(elem.VR)
            if size and isinstance(elem.value, (bytes, bytearray)) and elem.value:
                if len(elem.value) % size:
                    logger.warning(
                        "%s (%s) has a length that is not a whole number of "
                        "%d-byte words; kept as read", elem.keyword or elem.tag,
                        elem.VR, size)
                    continue
                elem.value = _swap(elem.value, size)
                done.swapped += 1
        ds.set_original_encoding(False, True)
    dcm.file_meta.TransferSyntaxUID = ExplicitVRLittleEndian
    logger.info(
        "Converted from Explicit VR Big Endian to Explicit VR Little Endian; "
        "%d byte-ordered value(s) swapped", done.swapped)
    if done.kept_un:
        logger.warning(
            "%d UN value(s) kept in big-endian byte order: their type is "
            "unknown, so they cannot be converted", done.kept_un)
    return done
