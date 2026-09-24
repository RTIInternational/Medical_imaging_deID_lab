"""De-identifying one unit of work: a loose file, or an archive.

Lifted out of ``cli.py`` in Phase 4f, unchanged. Each function takes an
already-constructed pipeline and returns audits; none of them decide *which*
files to process or render anything, which is what let them move without
touching a line.
"""
from __future__ import annotations

import logging
import os
import tempfile

from deid_lab.pipeline.archive_handler import ArchiveHandler
from deid_lab.runner.discovery import is_dicom_file

logger = logging.getLogger(__name__)


def wants_output(mode: str, destination) -> bool:
    """Whether this unit's result should be written to *destination*.

    Defect #24. All four call sites below used to ask ``mode == "redact" and
    destination``, which made ``deid-lab scan --output`` a **silently ignored
    option**: its own help text offers "marked-up DICOM files (with PII
    boxes)", ``mark_pii_mode`` really does draw those boxes and write them
    into ``PixelData``, and then every result was discarded one layer up.

    The question is only ever whether a destination was given. ``redact``
    requires one at the CLI, ``scan`` does not, and that difference is already
    expressed by the option being ``required``.

    *mode* is kept in the signature so the call sites read as a decision
    rather than a truth test, and so a future mode that must not write has
    one place to say so.
    """
    return bool(destination)


def output_relative_key(pipeline, data: bytes, relative_key: str) -> str:
    """Where *relative_key* should land, after any ID substitution.

    The local surface resolves before processing because it must hand
    ``process_file`` an output path.  Here the bytes are already in memory and
    the key is only needed afterwards, so the peek happens on a ``BytesIO``
    over the same bytes -- one GET, one resolver, no second download.

    Resolution is deliberately repeated rather than read back off the audit:
    ``FileAuditLog.id_resolution`` is a plain dict for reporting, and
    rebuilding an :class:`~deid_lab.ids.IdResolution` from it to call
    ``rewrite_for`` would be a second decoding of the decision -- exactly the
    duplication ``ids.py`` exists to prevent.  ``resolve_ids`` is pure, so
    calling it twice on the same inputs cannot disagree with itself.
    """
    from io import BytesIO

    from deid_lab.ids import resolve_ids, rewrite_for
    from deid_lab.pipeline.batch import BatchPipeline

    table = pipeline.lookup_table_dict
    fuzzy = pipeline.fuzzy_lookup
    resolution = resolve_ids(
        BatchPipeline._peek_patient_id(BytesIO(data)),
        relative_key,
        table,
        fuzzy=fuzzy,
        replace_header_ids=pipeline.replace_header_ids,
        replace_path_ids=pipeline.replace_path_ids,
        skip_unmatched=pipeline.skip_unmatched,
    )
    return rewrite_for(resolution, relative_key, table, fuzzy=fuzzy)


def process_s3_loose(bucket, key, pipeline, s3_client, output_prefix, mode,
                      input_prefix=""):
    """De-identify one loose S3 object.

    *input_prefix* is the prefix the keys were listed under.  It is what makes
    patient-ID resolution correct here: ``process_dicom_bytes`` is given the
    **prefix-relative** path as ``source_path``, so only the folders below the
    prefix are candidates for a path ID.  Passing the whole
    ``s3://bucket/key`` URI instead puts the bucket and every prefix component
    in scope, and with ``fuzzy_lookup`` on a bucket named
    ``imaging-001234-prod`` resolves as patient ``001234``, disagrees with the
    header, and skips the file as an ID conflict -- never de-identifying it.

    The **same** relative key is what the output key is built from, so the
    tree below *input_prefix* is reproduced below the output prefix.  Using
    ``basename(key)`` instead was bug #4: every patient's files landed in one
    folder, and two patients sharing a filename silently left one object.  A
    key that does not start with *input_prefix* falls back to the whole key,
    which nests rather than collides.

    Output placement goes through the same resolver as the header, so a
    blinded ID reaching the folder structure obeys ``replace_path_ids`` and
    nothing else -- see :func:`deid_lab.ids.rewrite_for`.
    """
    from deid_lab.types import FileAuditLog
    from deid_lab.pipeline.s3_archive_handler import S3ArchiveHandler

    try:
        data = s3_client.get_object(Bucket=bucket, Key=key)["Body"].read()
        relative_key = key[len(input_prefix):] if (
            input_prefix and key.startswith(input_prefix)
        ) else key
        audit, out_bytes = pipeline.process_dicom_bytes(
            data, f"s3://{bucket}/{key}", output_path=None,
            source_path=relative_key,
        )
        if out_bytes and wants_output(mode, output_prefix):
            ob, op = S3ArchiveHandler.parse_s3_uri(output_prefix)
            ok = f"{op.rstrip('/')}/{output_relative_key(pipeline, data, relative_key)}"
            s3_client.put_object(Bucket=ob, Key=ok, Body=out_bytes)
        return audit
    except Exception as exc:
        logger.error("Error processing s3://%s/%s: %s", bucket, key, exc)
        return FileAuditLog(
            file_path=f"s3://{bucket}/{key}",
            file_type="dicom",
            input_hash="",
            errors=[str(exc)],
            success=False,
        )


def process_s3_archive(bucket, key, pipeline, s3_client, output_prefix, mode):
    from deid_lab.pipeline.s3_archive_handler import S3ArchiveHandler

    audits: list = []
    archive_name = os.path.splitext(os.path.basename(key))[0]
    with tempfile.TemporaryDirectory() as tmp:
        local_arc = os.path.join(tmp, os.path.basename(key))
        extract_dir = os.path.join(tmp, "extracted")
        os.makedirs(extract_dir, exist_ok=True)
        s3_client.download_file(bucket, key, local_arc)
        ArchiveHandler.extract_archive(local_arc, extract_dir)
        for root, _d, files in os.walk(extract_dir):
            for fname in files:
                fpath = os.path.join(root, fname)
                if not is_dicom_file(fpath):
                    continue
                rel = os.path.relpath(fpath, extract_dir)
                label = f"s3://{bucket}/{key}!{rel}"
                with open(fpath, "rb") as fh:
                    data = fh.read()
                audit, out_bytes = pipeline.process_dicom_bytes(data, label)
                if out_bytes and wants_output(mode, output_prefix):
                    ob, op = S3ArchiveHandler.parse_s3_uri(output_prefix)
                    ok = f"{op.rstrip('/')}/{archive_name}/{rel.replace(os.sep, '/')}"
                    s3_client.put_object(Bucket=ob, Key=ok, Body=out_bytes)
                audits.append(audit)
    return audits


def process_local_dicom(filepath, pipeline, output_dir, input_root, mode):
    with open(filepath, "rb") as fh:
        data = fh.read()
    out_path = None
    if wants_output(mode, output_dir):
        rel = os.path.relpath(filepath, input_root)
        out_path = os.path.join(output_dir, rel)
    audit, _ = pipeline.process_dicom_bytes(data, filepath, output_path=out_path)
    return audit


def process_local_archive(archive_path, pipeline, output_dir, mode):
    audits: list = []
    archive_name = os.path.splitext(os.path.basename(archive_path))[0]
    with tempfile.TemporaryDirectory() as tmp:
        extract_dir = os.path.join(tmp, "extracted")
        os.makedirs(extract_dir, exist_ok=True)
        ArchiveHandler.extract_archive(archive_path, extract_dir)
        for root, _d, files in os.walk(extract_dir):
            for fname in files:
                fpath = os.path.join(root, fname)
                if not is_dicom_file(fpath):
                    continue
                rel = os.path.relpath(fpath, extract_dir)
                label = f"{archive_path}!{rel}"
                with open(fpath, "rb") as fh:
                    data = fh.read()
                out_path = None
                if wants_output(mode, output_dir):
                    out_path = os.path.join(output_dir, archive_name, rel)
                audit, _ = pipeline.process_dicom_bytes(data, label, output_path=out_path)
                audits.append(audit)
    return audits
