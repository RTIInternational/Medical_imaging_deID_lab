"""Writing pixels back out compressed, and the lock that keeps it alive.

Lifted out of ``processors/dicom.py`` in 5c by AST span. What was
``self.compression`` is now an explicit parameter, which is the whole reason
these could move: they read no other processor state.

⚠️ **``_ENCODE_LOCK`` lives here now, and ``dicom._ENCODE_LOCK`` is the same
object.** Encoding from several threads killed the interpreter with
``0xC0000005`` -- a Windows access violation, no traceback, the process simply
vanished -- because ``compress()`` resolves to ``pylibjpeg`` over OpenJPEG's C
library. Serialising the one call that reaches the encoder fixed it.

The canonical spelling stays ``dicom._ENCODE_LOCK``: ``observer.py``'s
docstring cites it and ``tests/test_encode_lock.py`` reads it off that module
six times. Re-exporting rather than moving the name means those keep working
**and** there is only ever one lock. A test asserts the two names are the same
object, because two locks would serialise nothing while looking exactly like
this code.
"""
from __future__ import annotations

import logging
import threading

import numpy as np
from pydicom.dataset import Dataset

from deid_lab.processors.pixels import (
    has_pixel_data,
    monochrome_to_rgb,
    safe_pixel_array,
)

logger = logging.getLogger(__name__)

# Serialises every call into pydicom's pixel-data encoders.
#
# Compressing from several threads at once killed the interpreter with
# 0xC0000005 -- a Windows access violation.  Python raises nothing for this:
# no traceback, no exception, no audit entry, the process simply vanishes
# mid-run.  Serialising the call made the same workload complete 48/48.
#
# The mechanism is a native one.  In this environment JPEG 2000 has exactly
# one encoder plugin available -- pylibjpeg, over pylibjpeg-openjpeg, over
# the OpenJPEG C library -- so concurrent entry corrupts state somewhere in
# that native path.  (The crash and the fix are measured; blaming OpenJPEG's
# global state specifically is inference from "serialising it fixed it".)
#
# Nothing in the library threads compression today, and the planned
# architecture never will: Phase 8a is *process* parallelism, where each
# worker has its own address space and its own encoder state.  This is
# therefore insurance, not a fix for a live defect -- but it guards a cheap
# mistake with an expensive failure mode.  Wrapping process_dicom_bytes in a
# thread pool is the obvious first move when a run feels slow -- do that with
# compression="jpeg2000" and the process dies with no diagnostic at all.
#
# ⚠️ This warning used to cite ParallelS3Pipeline, whose docstring named
# GLiNER and PaddleOCR as the thread-unsafe pieces and said nothing about the
# encoder.  9c removed that class; the note it carries in batch.py explains
# why, and this lock is the reason the replacement must be process-based.
#
# The cost is a small serialisation on a call that is not the bottleneck, and
# only when compression is enabled at all.
_ENCODE_LOCK = threading.Lock()

#: Accepted ``compression`` values. ``jpeg`` is accepted and cannot work --
#: pydicom 3.0.2 registers no ``JPEGBaseline8Bit`` encoder at all, so it falls
#: back to uncompressed with a warning. ``validate()`` reports that at
#: preflight rather than letting a run find out.
VALID_COMPRESSION_METHODS = {"none", "jpeg", "jpeg2000", "rle"}

__all__ = [
    "VALID_COMPRESSION_METHODS",
    "validate_compression_method",
    "prepare_for_compression",
    "apply_compression",
]


def validate_compression_method(compression: str) -> None:
    """Validate that the requested compression method is supported."""
    if compression not in VALID_COMPRESSION_METHODS:
        raise ValueError(
            f"Invalid compression method '{compression}'. "
            f"Must be one of: {', '.join(sorted(VALID_COMPRESSION_METHODS))}"
        )


def prepare_for_compression(dcm: Dataset, compression: str) -> None:
    """Prepare DICOM image for compression by converting to RGB if needed.

    JPEG2000 works best with RGB images. This converts grayscale to RGB with
    proper windowing/rescaling, and converts YBR color spaces to RGB.
    """
    if not has_pixel_data(dcm):
        return

    try:
        # Only prepare for JPEG2000
        if compression != "jpeg2000":
            return

        # Get current photometric interpretation
        photo_interp = getattr(dcm, 'PhotometricInterpretation', 'MONOCHROME2')

        # Convert YBR color spaces to RGB using pydicom's built-in conversion
        if photo_interp == 'YBR_FULL' or photo_interp == 'YBR_FULL_422':
            logger.info(f"Converting {photo_interp} to RGB for JPEG2000 compression")

            try:
                # Try to get pixel array - pydicom may auto-convert YBR to RGB
                try:
                    image = safe_pixel_array(dcm)
                except Exception as pixel_err:
                    # If pixel_array fails due to size mismatch, the data might already be RGB
                    # Try reading it as RGB directly
                    logger.info(f"Pixel array access failed ({pixel_err}), trying as RGB...")
                    # Temporarily change the photometric interpretation
                    dcm.PhotometricInterpretation = "RGB"
                    image = safe_pixel_array(dcm)
                    # Don't change it back since we're keeping it as RGB

                # Ensure uint8
                if image.dtype != np.uint8:
                    # Normalize to 0-255
                    img_min = image.min()
                    img_max = image.max()
                    if img_max > img_min:
                        image = ((image.astype(float) - img_min) / (img_max - img_min) * 255).astype(np.uint8)
                    else:
                        image = np.zeros_like(image, dtype=np.uint8)

                # Update pixel data and tags
                dcm.PixelData = image.tobytes()
                dcm.PhotometricInterpretation = "RGB"
                dcm.SamplesPerPixel = 3
                dcm.BitsAllocated = 8
                dcm.BitsStored = 8
                dcm.HighBit = 7
                dcm.PlanarConfiguration = 0
                dcm.PixelRepresentation = 0
                dcm.WindowCenter = 128
                dcm.WindowWidth = 256

                logger.info(f"{photo_interp} image converted to RGB")

            except Exception as e:
                logger.warning(f"Failed to convert {photo_interp} to RGB: {e}. Skipping compression for this file.")
                # Don't compress if we can't convert
                return

        # Convert MONOCHROME to RGB with proper windowing and rescaling
        elif photo_interp == 'MONOCHROME1' or photo_interp == 'MONOCHROME2':
            logger.info(f"Converting {photo_interp} to RGB for JPEG2000 compression")

            # Get pixel array
            image = safe_pixel_array(dcm)

            # Invert MONOCHROME1
            if photo_interp == 'MONOCHROME1':
                image = np.max(image) - image

            # Convert to RGB with proper windowing and rescaling
            image = monochrome_to_rgb(dcm, image)

            # Update pixel data
            dcm.PixelData = image.tobytes()

            # Update DICOM tags for RGB
            dcm.PhotometricInterpretation = "RGB"
            dcm.SamplesPerPixel = 3
            dcm.BitsAllocated = 8
            dcm.BitsStored = 8
            dcm.HighBit = 7
            dcm.PlanarConfiguration = 0
            dcm.PixelRepresentation = 0
            dcm.WindowCenter = 128
            dcm.WindowWidth = 256

            logger.info("MONOCHROME image converted to RGB with windowing/rescaling")

        # RGB files are already compatible with JPEG2000
        elif photo_interp == 'RGB':
            logger.info("Image is already RGB - ready for JPEG2000 compression")
            # No conversion needed, will compress as-is

        else:
            logger.warning(f"Unsupported photometric interpretation for JPEG2000: {photo_interp}")
            return

    except Exception as e:
        logger.warning(f"Failed to prepare image for compression: {e}. Proceeding with original format.")


def apply_compression(dcm: Dataset, compression: str, *,
                      keep_instance_uid: bool = False) -> None:
    """Apply compression to the DICOM file using pydicom.

    pydicom's ``compress()`` gives the dataset a fresh ``SOPInstanceUID`` (and
    ``MediaStorageSOPInstanceUID``) by default, once encoding has succeeded.

    Args:
        dcm: pydicom Dataset to compress
        compression: one of :data:`VALID_COMPRESSION_METHODS`
        keep_instance_uid: keep the dataset's ``SOPInstanceUID`` instead.
            The DICOM processor passes ``True`` only when that UID was just
            masked or generated from a UID lookup table, so the masked value
            survives compression. Every other run keeps pydicom's default.
    """
    from pydicom.uid import (
        JPEG2000Lossless,
        JPEGBaseline8Bit,
        RLELossless,
        ExplicitVRLittleEndian,
    )
    from pydicom.pixels import compress

    if not has_pixel_data(dcm):
        return

    # Map compression methods to UIDs
    compression_map = {
        "jpeg": JPEGBaseline8Bit,
        "jpeg2000": JPEG2000Lossless,
        "rle": RLELossless,
        "none": ExplicitVRLittleEndian,
    }

    try:
        if compression == "none":
            return

        # Prepare image for compression if needed
        prepare_for_compression(dcm, compression)

        target_uid = compression_map.get(compression, ExplicitVRLittleEndian)

        logger.info(
            f"Applying {compression} compression using pydicom.pixels.compress"
        )

        # Use pydicom's compress() function which handles encoding and
        # encapsulation.  Serialised: see _ENCODE_LOCK.
        with _ENCODE_LOCK:
            compress(dcm, target_uid,
                     generate_instance_uid=not keep_instance_uid)
        logger.debug(f"Transfer syntax set to {target_uid.name}")

    except Exception as e:
        logger.warning(
            f"Could not apply {compression} compression: {e}. "
            f"Keeping file uncompressed."
        )
        # Fallback: keep it uncompressed
        dcm.file_meta.TransferSyntaxUID = ExplicitVRLittleEndian
