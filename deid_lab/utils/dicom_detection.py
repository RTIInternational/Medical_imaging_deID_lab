"""Utilities for detecting DICOM files by extension, name pattern, or magic bytes."""
from __future__ import annotations

import logging
import os
import re
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Iterable, Set

logger = logging.getLogger(__name__)

# Extensions recognised as DICOM (lowercase, including dot)
DICOM_EXTENSIONS = {".dcm", ".dicom", ".ima"}

# Bytes needed to see the DICM prefix: a 128-byte preamble plus 4 bytes.
MAGIC_BYTE_COUNT = 132
MAGIC_RANGE_HEADER = f"bytes=0-{MAGIC_BYTE_COUNT - 1}"

# Concurrent range requests when probing S3 keys -- the fallback for a caller
# that reaches the probe without a RunConfig. A run sets it from
# ``RunConfig.io_workers``, whose default this equals (pinned by test).
#
# It was 8, the archived notebook's value. The work is entirely network-bound
# -- ~40 ms per 132-byte request -- so the thread count is the whole cost: on a
# 480,844-key prefix, 8 threads is ~40 minutes of discovery and 32 is ~10.
# ⚠️ Threads beyond the client's connection pool queue rather than run;
# botocore's pool defaults to 10, which is why ``make_s3_client`` takes
# ``max_pool_connections`` and every caller sizes it to the worker count.
S3_PROBE_WORKERS = 32


def has_dicom_magic(data: bytes) -> bool:
    """Check if raw bytes contain the DICM magic signature at offset 128.

    The DICOM file format specifies a 128-byte preamble followed by the
    4-byte prefix ``DICM``.  This function checks for that prefix.

    Args:
        data: At least the first 132 bytes of a file.

    Returns:
        True if the DICM signature is present at offset 128.
    """
    return len(data) >= 132 and data[128:132] == b"DICM"


# 9c removed ``is_dicom_content``, a one-line alias for ``has_dicom_magic``
# whose docstring offered it to "callers working with in-memory data (e.g.
# ``process_bytes``)". ``process_bytes`` never called it and neither did
# anything else. The in-memory check on the production path is
# ``_warn_if_not_dicom``, which calls ``has_dicom_magic`` directly.


def is_dicom_file(filepath: str, probe_content: bool = True) -> bool:
    """Determine whether a file is DICOM.

    Detection order (short-circuits on first match):
      1. Known DICOM extension (``.dcm``, ``.dicom``, ``.ima``)
      2. UID-style filename (digits and dots only, e.g. ``1.2.840.113619…``)
      3. DICM magic bytes at offset 128 (reads first 132 bytes from disk)

    Step 3 is only attempted when *probe_content* is ``True`` and the
    filename did not match steps 1 or 2.

    Args:
        filepath: Path to the file (or S3 key / archive entry name).
        probe_content: If ``True``, read the first 132 bytes from disk
            when name-based checks are inconclusive.  Set to ``False``
            when the file is not on the local filesystem (e.g. an S3 key
            that has not been downloaded yet).

    Returns:
        True if the file appears to be DICOM.
    """
    name = os.path.basename(filepath)
    ext = os.path.splitext(name)[1].lower()

    # 1. Extension match
    if ext in DICOM_EXTENSIONS:
        return True

    # 2. UID-style filename (e.g. 1.2.840.113619.2.55.3.604)
    if "." in name and re.match(r"^[\d.]+$", name):
        return True

    # 3. Magic byte probe (local files only)
    if probe_content:
        try:
            with open(filepath, "rb") as f:
                header = f.read(MAGIC_BYTE_COUNT)
            return has_dicom_magic(header)
        except (OSError, PermissionError):
            pass

    return False


def probe_s3_keys(
    s3_client,
    bucket: str,
    keys: Iterable[str],
    *,
    max_workers: int = S3_PROBE_WORKERS,
) -> Set[str]:
    """Return the subset of *keys* whose objects carry the DICM signature.

    The S3 counterpart of :func:`is_dicom_file`'s step 3, and the only way to
    classify an extension-less key: ``IMG00412123`` is the dominant filename
    form in this data, matches no extension and is not UID-style, so nothing
    about the name can decide it.  Each key costs one ``Range: bytes=0-131``
    request -- 132 bytes, not the whole object, which is what makes probing a
    whole prefix affordable.

    *s3_client* is injected rather than constructed here, so this module stays
    free of ``boto3`` and the tests need no credentials.

    Returns a **set**, deliberately.  The notebook appends probe hits to its
    key list in ``as_completed`` order, which makes the listing order depend
    on network timing; index-based selection (``--start-index``,
    ``--max-files``, ``--file-indices``) then picks different files on every
    run over the same prefix.  Handing back an unordered collection puts the
    ordering decision on the caller, where it can be made deterministic.

    A key that cannot be read is not DICOM.  An unreadable object is
    indistinguishable from a non-DICOM one for classification purposes, and
    raising here would abort a listing over thousands of keys because one of
    them was restored from Glacier.  Each failure is logged at DEBUG.

    Args:
        s3_client: A boto3 S3 client (or anything with ``get_object``).
        bucket: Bucket holding the keys.
        keys: Keys to probe.  Pass only those name-based detection could not
            classify -- probing a ``.dcm`` key is a wasted request.
        max_workers: Concurrent range requests.  The work is network-bound.
            Must be at least 1 -- ``ThreadPoolExecutor`` raises on 0, which
            is why ``validate()`` refuses ``io_workers < 1`` -- and is only
            worth raising as far as *s3_client*'s connection pool.

    Returns:
        The keys that carry DICM at offset 128.
    """
    keys = list(keys)
    if not keys:
        return set()

    def probe(key: str):
        try:
            resp = s3_client.get_object(
                Bucket=bucket, Key=key, Range=MAGIC_RANGE_HEADER)
            return key, has_dicom_magic(resp["Body"].read())
        except Exception as e:
            logger.debug("Could not probe s3://%s/%s: %s", bucket, key, e)
            return key, False

    found: Set[str] = set()
    with ThreadPoolExecutor(max_workers=min(max_workers, len(keys))) as pool:
        for future in as_completed(pool.submit(probe, k) for k in keys):
            key, is_dicom = future.result()
            if is_dicom:
                found.add(key)

    logger.info(
        "Magic-byte probe: %d of %d unrecognised keys are DICOM",
        len(found), len(keys),
    )
    return found
