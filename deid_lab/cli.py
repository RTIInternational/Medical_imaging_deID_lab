"""Command-line interface for DEID Lab.

Provides ``scan`` and ``redact`` subcommands that mirror the
functionality of the unified Jupyter notebook, plus a ``report``
command and a deprecated ``run`` alias for backward compatibility.
"""
from __future__ import annotations

import csv
import json
import logging
import os
import sys
import tempfile
import time
from datetime import datetime
from typing import List, Optional, Tuple

import click

from deid_lab import __version__
from deid_lab.logging_config import configure_logging
from deid_lab.pipeline.batch import BatchPipeline
from deid_lab.pipeline.archive_handler import ArchiveHandler
from deid_lab.observer import RunProgress, TqdmObserver
from deid_lab.runner import RunConfig
from deid_lab.audit.logger import ReportGenerator

logger = logging.getLogger(__name__)

# ────────────────────────────────────────────────────────────
# Constants
# ────────────────────────────────────────────────────────────
ARCHIVE_EXTENSIONS = {".zip", ".tar", ".tar.gz", ".tgz", ".tar.bz2", ".tbz", ".tbz2"}


# ────────────────────────────────────────────────────────────
# Helpers — file classification & discovery
# ────────────────────────────────────────────────────────────
from deid_lab.utils.dicom_detection import (
    is_dicom_file as _is_dicom_file_util,
    probe_s3_keys,
)

def _is_dicom_file(filepath: str) -> bool:
    """Check whether *filepath* is a DICOM file.

    Uses the shared detection utility which checks extensions, UID-style
    names, and DICM magic bytes.

    Takes a **path**, not a bare filename.  The magic-byte probe has to open
    the file, so a basename is only correct when it happens to sit in the
    working directory -- which is bug #1: every extension-less DICOM was
    dropped from discovery because the probe opened the wrong path and the
    resulting ``OSError`` reads as "not DICOM".
    """
    return _is_dicom_file_util(filepath, probe_content=True)


def _is_archive_file(filename: str) -> bool:
    fl = filename.lower()
    return any(fl.endswith(ext) for ext in ARCHIVE_EXTENSIONS)


def _discover_local_files(root_dir: str) -> Tuple[List[str], List[str]]:
    """Walk *root_dir* and return ``(dicom_files, archive_files)``."""
    dicom_files: list[str] = []
    archive_files: list[str] = []
    for root, _dirs, files in os.walk(root_dir):
        for fname in files:
            fpath = os.path.join(root, fname)
            if _is_archive_file(fname):
                archive_files.append(fpath)
            elif _is_dicom_file(fpath):
                dicom_files.append(fpath)
    return dicom_files, archive_files


def _list_s3_objects(
    bucket: str,
    prefix: str,
    exclude_dir: Optional[str],
    s3_client,
    probe_magic: bool = True,
) -> Tuple[List[str], List[str], int]:
    """List S3 objects under *prefix* as ``(loose_dicom, archives, skipped)``.

    Name-based detection runs first because it is free.  Whatever it cannot
    classify is then probed with a 132-byte range request per key, which is
    the only way to recognise the extension-less keys that dominate this data.
    Set *probe_magic* to ``False`` to skip that -- worth doing on a prefix
    known to hold many non-DICOM files, since each one costs a request.

    *skipped* is the count of keys that survived both checks and were
    discarded.  Returning it is the point: a listing that hands back two lists
    and no accounting makes a prefix full of unrecognised names look exactly
    like an empty one, so "0 candidate DICOM objects" can mean the prefix is
    wrong, the filter is wrong, or the probe is off, and nothing distinguishes
    them.

    The returned ``loose`` list is **sorted**.  ``_apply_filters_and_selection``
    slices it by index, so a nondeterministic order would make
    ``--start-index`` and ``--file-indices`` select different files on every
    run -- see :func:`deid_lab.utils.dicom_detection.probe_s3_keys`.
    """
    paginator = s3_client.get_paginator("list_objects_v2")
    loose: list[str] = []
    archives: list[str] = []
    unknown: list[str] = []
    for page in paginator.paginate(Bucket=bucket, Prefix=prefix):
        for obj in page.get("Contents", []):
            key = obj["Key"]
            if key.endswith("/"):
                continue
            if exclude_dir and exclude_dir in key:
                continue
            fname = os.path.basename(key)
            if _is_archive_file(fname):
                archives.append(key)
            elif _is_dicom_file_util(fname, probe_content=False):
                # Name-based only here: the object is not on disk, so an
                # on-disk probe would read whatever local file shares the
                # basename. The real probe is the range request below.
                loose.append(key)
            else:
                unknown.append(key)

    probed: set = set()
    if probe_magic and unknown:
        logger.info("Probing %d unrecognised keys for DICOM magic bytes",
                    len(unknown))
        probed = probe_s3_keys(s3_client, bucket, unknown)
        loose.extend(probed)

    skipped = len(unknown) - len(probed)
    if skipped:
        logger.info("Skipped %d non-DICOM keys under %s", skipped, prefix)

    return sorted(loose), archives, skipped


# ────────────────────────────────────────────────────────────
# Helpers — streaming processors
# ────────────────────────────────────────────────────────────
def _output_relative_key(pipeline, data: bytes, relative_key: str) -> str:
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


def _process_s3_loose(bucket, key, pipeline, s3_client, output_prefix, mode,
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
        if mode == "redact" and out_bytes and output_prefix:
            ob, op = S3ArchiveHandler.parse_s3_uri(output_prefix)
            ok = f"{op.rstrip('/')}/{_output_relative_key(pipeline, data, relative_key)}"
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


def _process_s3_archive(bucket, key, pipeline, s3_client, output_prefix, mode):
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
                if not _is_dicom_file(fpath):
                    continue
                rel = os.path.relpath(fpath, extract_dir)
                label = f"s3://{bucket}/{key}!{rel}"
                with open(fpath, "rb") as fh:
                    data = fh.read()
                audit, out_bytes = pipeline.process_dicom_bytes(data, label)
                if mode == "redact" and out_bytes and output_prefix:
                    ob, op = S3ArchiveHandler.parse_s3_uri(output_prefix)
                    ok = f"{op.rstrip('/')}/{archive_name}/{rel.replace(os.sep, '/')}"
                    s3_client.put_object(Bucket=ob, Key=ok, Body=out_bytes)
                audits.append(audit)
    return audits


def _process_local_dicom(filepath, pipeline, output_dir, input_root, mode):
    with open(filepath, "rb") as fh:
        data = fh.read()
    out_path = None
    if mode == "redact" and output_dir:
        rel = os.path.relpath(filepath, input_root)
        out_path = os.path.join(output_dir, rel)
    audit, _ = pipeline.process_dicom_bytes(data, filepath, output_path=out_path)
    return audit


def _process_local_archive(archive_path, pipeline, output_dir, mode):
    audits: list = []
    archive_name = os.path.splitext(os.path.basename(archive_path))[0]
    with tempfile.TemporaryDirectory() as tmp:
        extract_dir = os.path.join(tmp, "extracted")
        os.makedirs(extract_dir, exist_ok=True)
        ArchiveHandler.extract_archive(archive_path, extract_dir)
        for root, _d, files in os.walk(extract_dir):
            for fname in files:
                fpath = os.path.join(root, fname)
                if not _is_dicom_file(fpath):
                    continue
                rel = os.path.relpath(fpath, extract_dir)
                label = f"{archive_path}!{rel}"
                with open(fpath, "rb") as fh:
                    data = fh.read()
                out_path = None
                if mode == "redact" and output_dir:
                    out_path = os.path.join(output_dir, archive_name, rel)
                audit, _ = pipeline.process_dicom_bytes(data, label, output_path=out_path)
                audits.append(audit)
    return audits


# ────────────────────────────────────────────────────────────
# Helpers — file selection & filtering
# ────────────────────────────────────────────────────────────
def _apply_filters_and_selection(
    pool: List[str],
    path_filters: Tuple[str, ...],
    require_all: bool,
    start_index: int,
    max_files: Optional[int],
    file_indices: Optional[str],
) -> List[str]:
    """Apply path filters then index/count limits to a file list."""
    if path_filters:
        terms = list(path_filters)
        if require_all:
            pool = [p for p in pool if all(t.lower() in p.lower() for t in terms)]
        else:
            pool = [p for p in pool if any(t.lower() in p.lower() for t in terms)]

    if file_indices is not None:
        indices = [int(i.strip()) for i in file_indices.split(",") if i.strip()]
        pool = [pool[i] for i in indices if i < len(pool)]
    else:
        end = (start_index + max_files) if max_files else len(pool)
        pool = pool[start_index:end]

    return pool


# ────────────────────────────────────────────────────────────
# Helpers — structured logging
# ────────────────────────────────────────────────────────────
def _setup_structured_logging(log_dir: str, mode: str, verbosity: int = 0):
    """Create per-run log files and configure the deid_lab logger.

    Delegates to :func:`deid_lab.logging_config.configure_logging`, which owns
    handler setup and third-party quieting alike -- this used to build a
    handler by hand and call a separate ``_silence_library_loggers`` that knew
    the names of four dependencies.
    """
    os.makedirs(log_dir, exist_ok=True)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    debug_path = os.path.join(log_dir, f"{mode}_{ts}_debug.log")
    errors_path = os.path.join(log_dir, f"{mode}_{ts}_errors.jsonl")

    deid_logger = configure_logging(verbosity=verbosity, log_file=debug_path)
    file_handler = next(
        (h for h in deid_logger.handlers if isinstance(h, logging.FileHandler)), None
    )

    return debug_path, errors_path, file_handler


# ────────────────────────────────────────────────────────────
# Helpers — CSV export
# ────────────────────────────────────────────────────────────
def _export_csv(audits, output_file: str, detect_all_text: bool):
    """Write detected text / PII from audit objects to CSV."""
    fieldnames = [
        "filename", "filepath", "frame", "is_pii",
        "pii_type", "detected_text", "x", "y", "width", "height",
    ]
    rows: list[dict] = []
    for a in audits:
        fp = getattr(a, "file_path", "")
        fn = os.path.basename(fp)
        # detected_text contains all OCR text when detect_all_text=True
        dt = getattr(a, "detected_text", None)
        dp = getattr(a, "detected_pii", None)
        if detect_all_text and dt:
            for entry in dt:
                rows.append({
                    "filename": fn, "filepath": fp,
                    "frame": entry.get("frame", 0),
                    "is_pii": entry.get("is_pii", False),
                    "pii_type": entry.get("pii_type", ""),
                    "detected_text": entry.get("text", ""),
                    "x": entry.get("x", ""), "y": entry.get("y", ""),
                    "width": entry.get("width", ""), "height": entry.get("height", ""),
                })
        elif dp:
            for pii in dp:
                rows.append({
                    "filename": fn, "filepath": fp,
                    "frame": pii.get("frame", 0),
                    "is_pii": True,
                    "pii_type": pii.get("pii_type", "unknown"),
                    "detected_text": pii.get("text", ""),
                    "x": pii.get("x", ""), "y": pii.get("y", ""),
                    "width": pii.get("width", ""), "height": pii.get("height", ""),
                })

    os.makedirs(os.path.dirname(output_file) or ".", exist_ok=True)
    with open(output_file, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    return len(rows)


# ────────────────────────────────────────────────────────────
# Helpers — error tracking
# ────────────────────────────────────────────────────────────
class _ErrorTracker:
    """Lightweight structured error logger for CLI runs."""

    def __init__(self, errors_path: str):
        self.errors_path = errors_path
        self.count = 0

    def log(self, error_type: str, message: str, context: dict | None = None):
        import traceback as tb

        self.count += 1
        entry = {
            "timestamp": datetime.now().isoformat(),
            "error_type": error_type,
            "message": message,
            "traceback": tb.format_exc(),
        }
        if context:
            entry["context"] = context
        with open(self.errors_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(entry) + "\n")


# ────────────────────────────────────────────────────────────
# Shared Click option decorators
# ────────────────────────────────────────────────────────────
def _shared_options(fn):
    """Options common to both scan and redact commands."""
    decorators = [
        click.option("--recipe", required=True, type=click.Path(exists=True),
                      help="Path to de-identification recipe file"),
        click.option("--input", "input_path", required=True, type=str,
                      help="Local directory/file OR s3://bucket/prefix/"),
        click.option("--audit", type=click.Path(file_okay=False), default=None,
                      help="Audit log directory"),
        click.option("--enable-ocr/--no-ocr", default=True,
                      help="Enable OCR-based pixel de-identification (default: enabled)"),
        click.option("--use-gpu/--no-gpu", default=False,
                      help="Use GPU for OCR (default: CPU)"),
        click.option("--compression",
                      type=click.Choice(["none", "jpeg", "jpeg2000", "rle"], case_sensitive=False),
                      default="none", help="Output DICOM compression (default: none)"),
        click.option("--lookup-table", type=click.Path(exists=True), default=None,
                      help="Lookup table TSV for PatientID/PatientName replacement"),
        click.option("--custom-pii-patterns", type=click.Path(exists=True), default=None,
                      help="JSON file with custom regex PII patterns"),
        click.option("--detect-all-text/--pii-only", default=False,
                      help="Log ALL OCR text vs PII-only (default: PII-only)"),
        click.option("--pii-output", type=click.Path(), default=None,
                      help="CSV file for detected text/PII export"),
        click.option("--start-index", type=int, default=0,
                      help="First file index to process (default: 0)"),
        click.option("--max-files", type=int, default=None,
                      help="Max number of files to process (default: all)"),
        click.option("--file-indices", type=str, default=None,
                      help="Comma-separated file indices, e.g. '217,273,367' (overrides start-index/max-files)"),
        click.option("--path-filter", multiple=True,
                      help="Filter paths containing this term (repeatable)"),
        click.option("--require-all-filters/--require-any-filter", default=True,
                      help="ALL vs ANY path filter matching (default: all)"),
        click.option("--preserve-archive-format/--no-preserve-archive-format", default=True,
                      help="Preserve original archive format on output (default: yes)"),
        click.option("--log-dir", type=click.Path(), default=None,
                      help="Directory for structured run logs (debug, errors)"),
        click.option("--aws-access-key-id", type=str, default=None,
                      envvar="AWS_ACCESS_KEY_ID", help="AWS access key ID (or set env var)"),
        click.option("--aws-secret-access-key", type=str, default=None,
                      envvar="AWS_SECRET_ACCESS_KEY", help="AWS secret access key (or set env var)"),
        click.option("--aws-region", type=str, default="us-east-1",
                      help="AWS region (default: us-east-1)"),
        click.option("--exclude-dir", type=str, default=None,
                      help="Skip S3 keys / local paths containing this segment"),
        click.option("--bounding-box-rules", type=click.Path(exists=True), default=None,
                      help="JSON file with custom bounding box rules for pixel redaction"),
        click.option("--ocr-all-frames/--ocr-first-frame", default=False,
                      help="OCR every frame of multi-frame images in redact mode (default: first frame only)"),
        click.option("--match-patient-tags/--no-match-patient-tags", default=False,
                      help="Fuzzy-match OCR text against PatientName/PatientID tags to detect PII (default: off)"),
        click.option("--fuzzy-lookup/--no-fuzzy-lookup", default=False,
                      help="Enable partial/substring matching for lookup table PatientID replacement (default: off)"),
        click.option("--skip-unmatched/--no-skip-unmatched", default=False,
                      help="Skip files whose PatientID is not found in the lookup table (default: off)"),
        click.option("--probe-magic/--no-probe-magic", default=True,
                      help="Range-request unrecognised S3 keys for DICM magic bytes "
                           "(default: on; one 132-byte request per unrecognised key)"),
        click.option("--strict/--no-strict", "strict", default=False,
                      help="Refuse to run when preflight reports any error "
                           "(default: report them and continue)"),
        click.option("--allow-overwrite/--no-allow-overwrite", default=False,
                      help="Acknowledge that output replaces input in place "
                           "(required when --output equals --input)"),
    ]
    for dec in reversed(decorators):
        fn = dec(fn)
    return fn


# ────────────────────────────────────────────────────────────
# Core pipeline runner (shared by scan & redact)
# ────────────────────────────────────────────────────────────
def _run_pipeline(mode: str, *, input_path, output, recipe, audit,
                  enable_ocr, use_gpu, compression, lookup_table,
                  custom_pii_patterns, detect_all_text, pii_output,
                  start_index, max_files, file_indices, path_filter,
                  require_all_filters, preserve_archive_format, log_dir,
                  aws_access_key_id, aws_secret_access_key, aws_region,
                  exclude_dir, bounding_box_rules, ocr_all_frames,
                  match_patient_tags, fuzzy_lookup, skip_unmatched,
                  probe_magic=True, strict=False, allow_overwrite=False):
    """Shared implementation for scan and redact commands."""
    t0 = time.time()
    click.echo(f"DEID Lab v{__version__}  —  mode: {mode}")
    click.echo(f"Recipe : {recipe}")
    click.echo(f"Input  : {input_path}")
    if output:
        click.echo(f"Output : {output}")
    click.echo(f"OCR    : {enable_ocr}   GPU: {use_gpu}   Compression: {compression}")
    click.echo()

    # ── Structured logging ──────────────────────────────────
    file_handler = None
    error_tracker = None
    if log_dir:
        debug_path, errors_path, file_handler = _setup_structured_logging(log_dir, mode)
        error_tracker = _ErrorTracker(errors_path)
        click.echo(f"Logs → {debug_path}")
    else:
        # No log directory: still take ownership of levels and third-party
        # noise, just without a file handler.
        configure_logging()

    # ── One config, validated once ──────────────────────────
    # Every setting the run has, in one object. Built here rather than passed
    # around as 30 parameters so preflight can see the whole configuration at
    # once -- several checks are about *combinations*, and no single parameter
    # is wrong in "skip_unmatched with no lookup table".
    cfg = RunConfig(
        recipe_path=recipe,
        input_path=input_path,
        mode=mode,
        output=output,
        audit=audit,
        log_dir=log_dir,
        pii_output_file=pii_output,
        exclude_dir=exclude_dir,
        probe_magic=probe_magic,
        path_filter=path_filter,
        require_all_filters=require_all_filters,
        start_index=start_index,
        max_files=max_files,
        file_indices=file_indices,
        allow_overwrite=allow_overwrite,
        enable_ocr=enable_ocr,
        use_gpu=use_gpu,
        compression=compression,
        lookup_table=lookup_table,
        custom_pii_patterns=custom_pii_patterns,
        detect_all_text=detect_all_text,
        preserve_archive_format=preserve_archive_format,
        aws_access_key_id=aws_access_key_id,
        aws_secret_access_key=aws_secret_access_key,
        aws_region=aws_region,
        bounding_box_rules=bounding_box_rules,
        ocr_all_frames=ocr_all_frames,
        match_patient_tags=match_patient_tags,
        fuzzy_lookup=fuzzy_lookup,
        skip_unmatched=skip_unmatched,
        strict_recipe=strict,
    )

    # ── Preflight ───────────────────────────────────────────
    # Before the pipeline, so before OCR and GLiNER load: finding out a run is
    # misconfigured should not cost two model loads first. Reports by default,
    # because several findings are legitimate in context -- built-in patterns
    # are right for most modalities and wrong for ultrasound, and only the
    # operator knows which.
    report = cfg.validate()
    report.log()
    if not report.ok:
        click.echo(report.summary())
        click.echo()
    if strict and report.errors:
        # ClickException rather than a raised error escaping: a config mistake
        # should print a message and exit non-zero, not a traceback that looks
        # like the tool crashed.
        raise click.ClickException(
            f"{len(report.errors)} preflight error(s); re-run with --no-strict "
            f"to proceed anyway"
        )

    # ── Build pipeline ──────────────────────────────────────
    is_s3 = cfg.is_s3_input

    pipeline = BatchPipeline(**cfg.to_pipeline_kwargs())

    # ── Discover files ──────────────────────────────────────
    if is_s3:
        import boto3
        s3_client = boto3.client(
            "s3",
            region_name=aws_region,
            aws_access_key_id=aws_access_key_id or None,
            aws_secret_access_key=aws_secret_access_key or None,
        )
        # Parse bucket / prefix from URI
        parts = input_path.replace("s3://", "").split("/", 1)
        bucket = parts[0]
        prefix = parts[1] if len(parts) > 1 else ""
        click.echo(f"Listing s3://{bucket}/{prefix} …")
        loose_pool, archive_pool, skipped_keys = _list_s3_objects(
            bucket, prefix, exclude_dir, s3_client, probe_magic=probe_magic)
    else:
        if not os.path.isdir(input_path):
            raise click.BadParameter(f"Local input is not a directory: {input_path}")
        click.echo(f"Scanning {input_path} …")
        loose_pool, archive_pool = _discover_local_files(input_path)
        skipped_keys = 0

    click.echo(f"  Found {len(loose_pool)} loose DICOM, {len(archive_pool)} archives")
    if skipped_keys:
        # Reported, never silent: this is the difference between "the prefix
        # holds nothing" and "the prefix holds 4000 files I did not recognise".
        click.echo(f"  Skipped {skipped_keys} non-DICOM files")

    # ── Apply filters / selection ───────────────────────────
    selected_loose = _apply_filters_and_selection(
        loose_pool, path_filter, require_all_filters,
        start_index, max_files, file_indices,
    )
    selected_archives = _apply_filters_and_selection(
        archive_pool, path_filter, require_all_filters,
        start_index, max_files, file_indices,
    )
    total = len(selected_loose) + len(selected_archives)
    click.echo(f"  Selected {len(selected_loose)} loose + {len(selected_archives)} archives = {total} work units")
    if total == 0:
        click.secho("Nothing to process.", fg="yellow")
        return

    # ── Process ────────────────────────────────────────────
    all_audits: list = []
    s3_out = None
    if mode == "redact" and output and output.startswith("s3://"):
        s3_out = output

    # One renderer for the run, driven by the same events the library emits.
    # The CLI used to build its own bar here *and* get one from inside
    # BatchPipeline, so an archive run showed two of them.
    #
    # One loop over tagged units, rather than the four near-identical
    # try/except/update blocks this replaced. The tag says which processor to
    # call and which error key to record; everything else was duplicated.
    units = ([("dicom", p) for p in selected_loose]
             + [("archive", p) for p in selected_archives])
    progress = RunProgress(TqdmObserver(label=mode.title()), units,
                           label=mode.title())
    try:
        for _index, (kind, item) in progress:
            ok = True
            try:
                if kind == "archive":
                    if is_s3:
                        all_audits.extend(_process_s3_archive(
                            bucket, item, pipeline, s3_client, s3_out, mode))
                    else:
                        all_audits.extend(_process_local_archive(
                            item, pipeline, output, mode))
                elif is_s3:
                    audit = _process_s3_loose(
                        bucket, item, pipeline, s3_client, s3_out, mode,
                        input_prefix=prefix,
                    )
                    all_audits.append(audit)
                    ok = audit.success
                else:
                    audit = _process_local_dicom(
                        item, pipeline, output, input_path, mode)
                    all_audits.append(audit)
                    ok = audit.success
            except Exception as exc:
                ok = False
                logger.exception("Failed on %s", item)
                if error_tracker:
                    error_tracker.log(
                        "ARCHIVE_ERROR" if kind == "archive" else "DICOM_ERROR",
                        str(exc),
                        {"key" if is_s3 else "file": item},
                    )
            progress.done(success=ok)
    finally:
        progress.finish()

    # ── CSV export ─────────────────────────────────────────
    csv_path = pii_output
    if csv_path is None and mode == "scan":
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        csv_path = f"detected_text_{ts}.csv"
    if csv_path:
        n_rows = _export_csv(all_audits, csv_path, detect_all_text)
        click.echo(f"CSV export: {n_rows} rows → {csv_path}")

    # ── Summary ────────────────────────────────────────────
    elapsed = time.time() - t0
    ok = sum(1 for a in all_audits if a.success)
    fail = sum(1 for a in all_audits if not a.success)
    click.echo()
    click.echo("=" * 50)
    click.echo(f"  Mode      : {mode}")
    click.echo(f"  Processed : {ok} succeeded, {fail} failed, {len(all_audits)} total")
    click.echo(f"  Elapsed   : {elapsed:.1f}s")
    if log_dir:
        click.echo(f"  Logs      : {log_dir}")
    if error_tracker and error_tracker.count:
        click.echo(f"  Errors    : {error_tracker.count} (see {error_tracker.errors_path})")
    click.echo("=" * 50)

    # Cleanup logging handler
    if file_handler:
        logging.getLogger("deid_lab").removeHandler(file_handler)
        file_handler.close()
    # Restore propagation
    logging.getLogger("deid_lab").propagate = True

    if fail > 0:
        click.secho("[WARN] Completed with errors", fg="yellow")
        sys.exit(1)
    else:
        click.secho("[SUCCESS] Completed successfully!", fg="green")


# ════════════════════════════════════════════════════════════
# CLI group
# ════════════════════════════════════════════════════════════
@click.group()
@click.version_option(version=__version__)
def cli():
    """DEID Lab: Medical imaging de-identification tool."""
    pass


# ────────────────────────────────────────────────────────────
# scan
# ────────────────────────────────────────────────────────────
@cli.command()
@_shared_options
@click.option("--output", default=None, type=str,
              help="Optional output dir for marked-up DICOM files (with PII boxes)")
def scan(output, **kwargs):
    """Scan for PII / text without redacting. Outputs a CSV."""
    _run_pipeline("scan", output=output, **kwargs)


# ────────────────────────────────────────────────────────────
# redact
# ────────────────────────────────────────────────────────────
@cli.command()
@_shared_options
@click.option("--output", required=True, type=str,
              help="Output directory or s3:// URI for redacted files")
def redact(output, **kwargs):
    """Redact PII from files. Requires --output."""
    _run_pipeline("redact", output=output, **kwargs)


# ────────────────────────────────────────────────────────────
# run (deprecated alias → redact behaviour)
# ────────────────────────────────────────────────────────────
@cli.command(hidden=True)
@_shared_options
@click.option("--output", required=True, type=str,
              help="Output directory for de-identified files")
@click.option("--mark-pii/--redact-pii", default=False, hidden=True)
def run(mark_pii, output, **kwargs):
    """[DEPRECATED] Use 'scan' or 'redact' instead."""
    click.secho(
        "Warning: 'deid-lab run' is deprecated. Use 'deid-lab scan' or 'deid-lab redact'.",
        fg="yellow", err=True,
    )
    mode = "scan" if mark_pii else "redact"
    _run_pipeline(mode, output=output, **kwargs)


# ────────────────────────────────────────────────────────────
# report (unchanged)
# ────────────────────────────────────────────────────────────
@cli.command()
@click.option("--audit-dir", required=True,
              type=click.Path(exists=True, file_okay=False),
              help="Audit directory")
@click.option("--output", required=True, type=click.Path(),
              help="Output path for report (CSV format)")
def report(audit_dir, output):
    """Generate audit report from logs."""
    try:
        click.echo(f"Generating report from {audit_dir}...")
        report_gen = ReportGenerator(audit_dir)
        report_gen.generate_csv_report(output)
        summary = report_gen.generate_summary()

        click.echo()
        click.echo("Report Summary")
        click.echo("-" * 50)
        click.echo(f"Total files: {summary['total_files']}")
        click.echo(f"Successful: {summary['successful_files']}")
        click.echo(f"Failed: {summary['failed_files']}")
        click.echo(f"Report saved to: {output}")

    except Exception as e:
        click.secho(f"Error: {e}", fg="red")
        logger.exception("Report generation error")
        sys.exit(1)


def main():
    """Entry point."""
    cli()


if __name__ == "__main__":
    main()
