"""Getting pixels out of a DICOM, and back into a comparable shape.

Lifted out of ``processors/dicom.py`` in Phase 5b's successor 5c, **by AST
span rather than retyped**: these bodies carry four phases of detail that a
transcription would quietly lose -- bug #6's removed BGR conversion, the
divide-by-zero guard that the dead windowing twin deleted in Phase 1 did not
have, and the fallback chain in :func:`safe_pixel_array`.

Nothing here knows about de-identification. It decodes, it normalises, it
reports what it could not read; what to *do* about any of that belongs to the
processor.

``DICOMProcessor`` keeps every one of these bound under its original private
name -- ``_safe_pixel_array``, ``_normalize_to_uint8`` and the rest -- as
plain aliases, not reimplementations. That is not ceremony:
``tools/audit_layout_coverage.py`` and ``tools/validate_enhanced_ocr.py`` call
them off the class as unbound statics, and a test asserts each alias *is* the
module function so a divergent copy cannot reappear.
"""
from __future__ import annotations

import io
import logging

import numpy as np
from pydicom.dataset import Dataset
from pydicom.pixels import pack_bits

from deid_lab.processors import byte_order

logger = logging.getLogger(__name__)

__all__ = [
    "apply_windowing",
    "monochrome_to_rgb",
    "safe_pixel_array",
    "decompress_if_needed",
    "normalize_to_uint8",
    "has_pixel_data",
    "DECODED_AS_RGB",
    "decoded_photometric",
    "label_as_decoded",
    "encode_pixels",
    "write_pixels",
]

#: Colour encodings that pydicom 3's ``pixel_array`` hands back as **RGB**.
#: ``YBR_FULL`` / ``YBR_FULL_422`` are converted by pydicom itself
#: (``as_rgb=True`` is the default, for JPEG and native data alike);
#: ``YBR_ICT`` / ``YBR_RCT`` come back as RGB from every JPEG 2000 plugin.
#: The array is always pixel-interleaved, whatever ``PlanarConfiguration``
#: said. ``tests/test_ybr_write_back.py`` checks this set against pydicom's
#: own decoder metadata, so a pydicom upgrade that changes it fails there.
DECODED_AS_RGB = frozenset({"YBR_FULL", "YBR_FULL_422", "YBR_ICT", "YBR_RCT"})


def decoded_photometric(dcm: Dataset) -> str:
    """The photometric interpretation of what ``pixel_array`` returns.

    Not always the header's: a ``YBR_FULL_422`` ultrasound cine decodes to
    RGB. Anything that draws on the decoded array (a fill colour, an
    outline) or writes it back must describe *that* array, not the header.
    """
    photometric = str(dcm.get("PhotometricInterpretation", "") or "").strip().upper()
    try:
        samples = int(dcm.get("SamplesPerPixel", 1) or 1)
    except (TypeError, ValueError):
        samples = 1
    if samples >= 3 and photometric in DECODED_AS_RGB:
        return "RGB"
    return photometric


def label_as_decoded(dcm: Dataset) -> None:
    """Make the header describe decoded pixels just written to ``PixelData``.

    Call it wherever ``dcm.PixelData = <array from pixel_array>.tobytes()``
    happens. Without it a ``YBR_FULL_422`` file was written with RGB bytes
    under a YBR label: a third more data than the header allows, so pydicom
    refused to read the output -- 26 of 27 redacted ultrasound files in the
    local test set (2026-12-07). A ``YBR_FULL`` one stayed readable with
    every colour shifted. pydicom's own ``decompress()`` makes the same two
    changes. Idempotent; a monochrome or RGB dataset keeps its label.
    """
    decoded = decoded_photometric(dcm)
    if decoded and decoded != str(dcm.get("PhotometricInterpretation", "")).strip().upper():
        dcm.PhotometricInterpretation = decoded
    try:
        samples = int(dcm.get("SamplesPerPixel", 1) or 1)
    except (TypeError, ValueError):
        samples = 1
    if samples > 1:
        dcm.PlanarConfiguration = 0


def _bits_allocated(dcm: Dataset) -> int:
    try:
        return int(dcm.get("BitsAllocated", 8) or 8)
    except (TypeError, ValueError):
        return 8


def encode_pixels(dcm: Dataset, array: np.ndarray) -> bytes:
    """``PixelData`` bytes for a decoded *array*, as the header describes them.

    ``pixel_array`` unpacks 1-bit data (``BitsAllocated`` 1) to one byte per
    pixel, so writing ``array.tobytes()`` back put eight times the data under
    a header still saying one bit: pydicom then read the file as eight times
    as many frames, and the run reported success (found 2026-12-08). Such an
    array is packed again, frames contiguous, as PS3.5 8.1.1 stores them.

    Always **little endian**: a big-endian input decodes to a big-endian
    array (``>i2``), and every dataset decoded pixels are written into is
    little endian by then -- :func:`write_pixels` converts it first.
    """
    if _bits_allocated(dcm) == 1:
        return pack_bits(np.asarray(array, dtype=np.uint8))
    array = np.asarray(array)
    if array.dtype.itemsize > 1:
        array = array.astype(array.dtype.newbyteorder("<"), copy=False)
    return array.tobytes()


def write_pixels(dcm: Dataset, array: np.ndarray) -> None:
    """Put a decoded *array* back into ``PixelData``, and label it as decoded.

    The one way decoded pixels go back into a dataset -- every write-back
    site calls this, so a rule about how they are stored (1-bit packing,
    the YBR label) cannot reach some sites and miss others, which is how
    bug #15's fix missed the processor.

    A big-endian dataset is converted to Explicit VR Little Endian first
    (:func:`~deid_lab.processors.byte_order.to_little_endian`): a rewritten
    file is written little endian, and pydicom will not convert byte order
    on save. *array* must already be decoded -- this replaces ``PixelData``.
    """
    byte_order.to_little_endian(dcm)
    dcm.PixelData = encode_pixels(dcm, array)
    label_as_decoded(dcm)


def apply_windowing(pixel_array: np.ndarray, window_center, window_width) -> np.ndarray:
    """Apply windowing to pixel array.

    Args:
        pixel_array: Input pixel array
        window_center: Window center value or array of values
        window_width: Window width value or array of values

    Returns:
        Windowed pixel array
    """
    # Handle MultiValue or array of values - use first value
    if hasattr(window_center, '__iter__') and not isinstance(window_center, str):
        window_center = float(window_center[0])
    else:
        window_center = float(window_center)

    if hasattr(window_width, '__iter__') and not isinstance(window_width, str):
        window_width = float(window_width[0])
    else:
        window_width = float(window_width)

    lower = window_center - window_width / 2
    upper = window_center + window_width / 2
    return np.clip(pixel_array, lower, upper)


def monochrome_to_rgb(ds: Dataset, pixel_array: np.ndarray) -> np.ndarray:
    """Convert monochrome image to RGB with proper normalization.

    Args:
        ds: DICOM dataset containing metadata
        pixel_array: Monochrome pixel array

    Returns:
        RGB pixel array (uint8)
    """
    # Apply RescaleSlope and RescaleIntercept if present
    if 'RescaleSlope' in ds and 'RescaleIntercept' in ds:
        pixel_array = pixel_array * ds.RescaleSlope + ds.RescaleIntercept

    # Apply windowing if present
    if 'WindowCenter' in ds and 'WindowWidth' in ds:
        pixel_array = apply_windowing(pixel_array, ds.WindowCenter, ds.WindowWidth)

    # Normalize to 0-255
    min_val = np.min(pixel_array)
    max_val = np.max(pixel_array)
    if max_val > min_val:
        pixel_array = (pixel_array - min_val) / (max_val - min_val) * 255
    else:
        pixel_array = np.zeros_like(pixel_array, dtype=np.float32)

    # Convert to uint8 and stack to RGB
    return np.stack((pixel_array.astype(np.uint8),) * 3, axis=-1)


def safe_pixel_array(dcm: Dataset) -> np.ndarray:
    """Return ``dcm.pixel_array``, falling back to manual frame extraction.

    pydicom's encapsulation parser requires well-formed Basic Offset
    Table items (tag ``(FFFE,E000)``).  Some DICOM files contain
    unexpected tags at that position, causing ``pixel_array`` to fail
    even though the compressed stream is intact.

    This method catches that specific failure and manually scans the
    raw ``PixelData`` for codec-appropriate markers, then decodes
    each frame with Pillow (JPEG/JPEG 2000) or pylibjpeg.
    """
    try:
        return dcm.pixel_array
    except Exception as exc:
        err_msg = str(exc)
        # Only handle encapsulation / offset-table parse errors
        if "Offset Table" not in err_msg and "unexpected tag" not in err_msg.lower():
            raise

        logger.warning(
            "pixel_array failed due to malformed encapsulation (%s); "
            "attempting manual frame extraction",
            err_msg,
        )

        from PIL import Image as _PILImage

        raw = bytes(dcm["PixelData"].value)

        # Determine codec from transfer syntax
        ts_uid = ""
        if hasattr(dcm, "file_meta") and hasattr(dcm.file_meta, "TransferSyntaxUID"):
            ts_uid = str(dcm.file_meta.TransferSyntaxUID)

        j2k_syntaxes = {
            "1.2.840.10008.1.2.4.90",  # JPEG 2000 Lossless
            "1.2.840.10008.1.2.4.91",  # JPEG 2000
        }

        # --- Extract raw frame byte sequences ---
        raw_frames: list[bytes] = []

        if ts_uid in j2k_syntaxes:
            # JPEG 2000 codestream: SOC = FF 4F, EOC = FF D9
            search_start = 0
            while True:
                soc = raw.find(b"\xff\x4f", search_start)
                if soc == -1:
                    break
                eoc = raw.find(b"\xff\xd9", soc + 2)
                if eoc == -1:
                    break
                raw_frames.append(raw[soc : eoc + 2])
                search_start = eoc + 2
        else:
            # JPEG / JPEG-LS: SOI = FF D8, EOI = FF D9
            search_start = 0
            while True:
                soi = raw.find(b"\xff\xd8", search_start)
                if soi == -1:
                    break
                eoi = raw.find(b"\xff\xd9", soi + 2)
                if eoi == -1:
                    break
                raw_frames.append(raw[soi : eoi + 2])
                search_start = eoi + 2

        # --- Decode each frame ---
        frames: list[np.ndarray] = []
        for idx, frame_bytes in enumerate(raw_frames):
            # Try Pillow first (handles JPEG, JPEG 2000, many others)
            try:
                img = _PILImage.open(io.BytesIO(frame_bytes))
                frames.append(np.asarray(img))
                continue
            except Exception:
                pass

            # Fallback: try pylibjpeg (handles JPEG-LS and edge cases)
            try:
                import pylibjpeg  # noqa: F401 - registers handler
                from pylibjpeg import decode as _pyjpeg_decode

                arr = _pyjpeg_decode(frame_bytes)
                frames.append(arr)
                continue
            except Exception:
                pass

            logger.debug(
                "Frame %d: all decoders failed, skipping (%d bytes)",
                idx,
                len(frame_bytes),
            )

        if not frames:
            raise RuntimeError(
                "Manual frame extraction found no decodable frames in PixelData"
            ) from exc

        if len(frames) == 1:
            result = frames[0]
        else:
            result = np.stack(frames, axis=0)

        logger.info(
            "Manual frame extraction succeeded: %d frame(s), shape %s",
            len(frames),
            result.shape,
        )
        return result


def decompress_if_needed(dcm: Dataset, pixel_already_raw: bool = False):
    """Decompress to uncompressed transfer syntax if needed after pixel modification.

    When pixel data is modified in a DICOM with compressed transfer syntax,
    pydicom requires proper encapsulation. The simplest solution is to switch
    to an uncompressed transfer syntax.

    Args:
        dcm: DICOM dataset.
        pixel_already_raw: If True, a prior step (e.g. pixel redaction or
            tag-based bounding boxes) already decoded the pixel data and
            wrote raw bytes to ``dcm.PixelData``.  In that case, only the
            transfer syntax header needs updating — no decompression is
            attempted.
    """
    from pydicom.uid import ExplicitVRLittleEndian

    # Check if current transfer syntax is compressed BEFORE overwriting
    if not hasattr(dcm, 'file_meta') or not hasattr(dcm.file_meta, 'TransferSyntaxUID'):
        # No transfer syntax info, assume uncompressed
        return

    ts_uid = dcm.file_meta.TransferSyntaxUID

    # List of common compressed transfer syntaxes
    compressed_ts = [
        '1.2.840.10008.1.2.4.50',   # JPEG Baseline (Process 1)
        '1.2.840.10008.1.2.4.51',   # JPEG Extended (Process 2 & 4)
        '1.2.840.10008.1.2.4.57',   # JPEG Lossless, Non-Hierarchical (Process 14)
        '1.2.840.10008.1.2.4.70',   # JPEG Lossless, Non-Hierarchical, First-Order Prediction
        '1.2.840.10008.1.2.4.80',   # JPEG-LS Lossless
        '1.2.840.10008.1.2.4.81',   # JPEG-LS Lossy (Near-Lossless)
        '1.2.840.10008.1.2.4.90',   # JPEG 2000 Lossless Only
        '1.2.840.10008.1.2.4.91',   # JPEG 2000
        '1.2.840.10008.1.2.5',      # RLE Lossless
    ]

    if str(ts_uid) in compressed_ts:
        if pixel_already_raw:
            # Prior step already decoded and wrote raw bytes to PixelData;
            # just update the transfer syntax header to match.
            dcm.file_meta.TransferSyntaxUID = ExplicitVRLittleEndian
            logger.info(
                "Pixel data already decompressed by prior step; "
                "updated TransferSyntaxUID to ExplicitVRLittleEndian"
            )
            return

        logger.info(f"Decompressing from {ts_uid.name} to ExplicitVRLittleEndian")
        # Decompress pixel data by accessing pixel_array and reassigning as raw bytes
        try:
            pixel_array = safe_pixel_array(dcm)
            write_pixels(dcm, pixel_array)
            dcm.file_meta.TransferSyntaxUID = ExplicitVRLittleEndian
            logger.debug("Pixel data decompressed successfully")
        except Exception as e:
            logger.warning(f"Failed to decompress pixel data: {e}. Leaving as-is.")
    elif byte_order.is_big_endian(dcm):
        # Compression of an untouched big-endian file: decode with the byte
        # order it was read with, then convert. Relabelling alone would have
        # read 16- and 32-bit pixels byte-swapped, had pydicom saved it.
        array = safe_pixel_array(dcm) if has_pixel_data(dcm) else None
        byte_order.to_little_endian(dcm)
        if array is not None:
            write_pixels(dcm, array)
    else:
        # Already uncompressed — just ensure consistent transfer syntax.
        # A big-endian file whose pixels were written back was converted
        # then (write_pixels), so it is little endian here.
        dcm.file_meta.TransferSyntaxUID = ExplicitVRLittleEndian


def normalize_to_uint8(array: np.ndarray) -> np.ndarray:
    """Normalize array to uint8 range.

    Args:
        array: Input array to normalize.
    """
    if array.size == 0:
        return array
    min_val = array.min()
    max_val = array.max()
    if max_val > min_val:
        normalized = ((array - min_val) / (max_val - min_val) * 255).astype(np.uint8)
    else:
        normalized = np.zeros_like(array, dtype=np.uint8)
    return normalized


def has_pixel_data(dcm: Dataset) -> bool:
    """Check if DICOM has pixel data."""
    return hasattr(dcm, "PixelData") and dcm.PixelData is not None
