"""Command-line interface for DEID Lab.

Provides ``scan`` and ``redact`` subcommands that mirror the
functionality of the unified Jupyter notebook, plus a ``report``
command and a deprecated ``run`` alias for backward compatibility.
"""
from __future__ import annotations

import json
import logging
import os
import sys
import time
from datetime import datetime

import click

from deid_lab import __version__
from deid_lab.logging_config import configure_logging
from deid_lab.observer import TqdmObserver
from deid_lab.runner import DeidRunner, RunConfig
from deid_lab.runner import discovery, export, processing
from deid_lab.audit.logger import ReportGenerator

logger = logging.getLogger(__name__)

# ────────────────────────────────────────────────────────────
# Helpers — moved into the library in Phase 4f
# ────────────────────────────────────────────────────────────
# These were defined here. They are now in deid_lab.runner, because the runner
# cannot import from a command-line surface that Phase 7 deletes. The private
# names stay bound so the Phase 0b contract tests -- which call
# cli._list_s3_objects and friends -- run unchanged against the moved code.
_is_dicom_file = discovery.is_dicom_file
_is_archive_file = discovery.is_archive_file
_discover_local_files = discovery.discover_local_files
_list_s3_objects = discovery.list_s3_objects
_apply_filters_and_selection = discovery.apply_filters_and_selection

_output_relative_key = processing.output_relative_key
_process_s3_loose = processing.process_s3_loose
_process_s3_archive = processing.process_s3_archive
_process_local_dicom = processing.process_local_dicom
_process_local_archive = processing.process_local_archive

_export_csv = export.export_csv

ARCHIVE_EXTENSIONS = discovery.ARCHIVE_EXTENSIONS










# ────────────────────────────────────────────────────────────
# Helpers — streaming processors
# ────────────────────────────────────────────────────────────










# ────────────────────────────────────────────────────────────
# Helpers — file selection & filtering
# ────────────────────────────────────────────────────────────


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

    # ── Run ─────────────────────────────────────────────────
    # Everything from here to the summary used to live in this function:
    # discovery, the two selection calls, and a processing loop with four
    # near-identical error handlers. It is now DeidRunner, so the notebook
    # gets the same three steps instead of reimplementing them.
    #
    # Errors are tracked by overriding the runner's hook rather than by
    # threading a tracker through every call.
    class _TrackingRunner(DeidRunner):
        def _on_error(self, kind, item, exc):
            if error_tracker:
                error_tracker.log(
                    "ARCHIVE_ERROR" if kind == "archive" else "DICOM_ERROR",
                    str(exc),
                    {"key" if cfg.is_s3_input else "file": item},
                )

    runner = _TrackingRunner(cfg, observer=TqdmObserver(label=mode.title()))

    if cfg.is_s3_input:
        click.echo(f"Listing {input_path} …")
    else:
        click.echo(f"Scanning {input_path} …")
    try:
        discovered = runner.discover()
    except NotADirectoryError as exc:
        raise click.BadParameter(str(exc))

    click.echo(f"  Found {len(discovered.dicom)} loose DICOM, "
               f"{len(discovered.archives)} archives")
    if discovered.skipped:
        # Reported, never silent: this is the difference between "the prefix
        # holds nothing" and "the prefix holds 4000 files I did not recognise".
        click.echo(f"  Skipped {discovered.skipped} non-DICOM files")

    plan = runner.select(discovered)
    click.echo(f"  Selected {len(plan.dicom)} loose + {len(plan.archives)} "
               f"archives = {plan.total} work units")
    if plan.is_empty:
        click.secho("Nothing to process.", fg="yellow")
        return

    result = runner.run(plan)
    all_audits = result.audits

    # ── CSV export ─────────────────────────────────────────
    csv_path = pii_output
    if csv_path is None and mode == "scan":
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        csv_path = f"detected_text_{ts}.csv"
    if csv_path:
        n_rows = result.write_csv(csv_path,
                                  detect_all_text=detect_all_text)
        click.echo(f"CSV export: {n_rows} rows → {csv_path}")

    # ── Summary ────────────────────────────────────────────
    elapsed = time.time() - t0
    ok, fail = result.succeeded, result.failed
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
