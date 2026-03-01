"""Command-line interface for DEID Lab."""
import logging
import sys
from pathlib import Path

import click

from deid_lab import __version__
from deid_lab.pipeline.batch import BatchPipeline
from deid_lab.audit.logger import ReportGenerator

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger(__name__)


@click.group()
@click.version_option(version=__version__)
def cli():
    """DEID Lab: Medical imaging de-identification tool."""
    pass


@cli.command()
@click.option(
    "--recipe",
    required=True,
    type=click.Path(exists=True),
    help="Path to de-identification recipe file",
)
@click.option(
    "--input",
    required=True,
    type=click.Path(exists=True, file_okay=False),
    help="Input directory containing medical imaging files",
)
@click.option(
    "--output",
    required=True,
    type=click.Path(file_okay=False),
    help="Output directory for de-identified files",
)
@click.option(
    "--audit",
    type=click.Path(file_okay=False),
    default=None,
    help="Audit log directory (default: {output}/audit)",
)
@click.option(
    "--enable-ocr/--no-ocr",
    default=True,
    help="Enable OCR-based pixel de-identification (default: enabled)",
)
@click.option(
    "--use-gpu/--no-gpu",
    default=False,
    help="Use GPU for OCR (default: CPU)",
)
@click.option(
    "--compression",
    type=click.Choice(["none", "jpeg", "jpeg2000", "rle"], case_sensitive=False),
    default="none",
    help="Compression method for output DICOM files (default: none)",
)
@click.option(
    "--lookup-table",
    type=click.Path(exists=True),
    default=None,
    help="Path to lookup table TSV file for PatientID/PatientName replacement",
)
@click.option(
    "--mark-pii/--redact-pii",
    default=False,
    help="Mark PII with boxes instead of redacting (default: redact)",
)
@click.option(
    "--pii-output",
    type=click.Path(),
    default=None,
    help="CSV file to export detected PII (requires --mark-pii)",
)
@click.option(
    "--custom-pii-patterns",
    type=click.Path(exists=True),
    default=None,
    help="Path to JSON file with custom regex patterns for PII detection",
)
def run(recipe, input, output, audit, enable_ocr, use_gpu, compression, lookup_table, mark_pii, pii_output, custom_pii_patterns):
    """Run de-identification pipeline on a directory of files."""
    try:
        click.echo(f"DEID Lab v{__version__}")
        click.echo(f"Recipe: {recipe}")
        click.echo(f"Input: {input}")
        click.echo(f"Output: {output}")
        click.echo(f"OCR enabled: {enable_ocr}")
        click.echo(f"Compression: {compression}")
        if lookup_table:
            click.echo(f"Lookup table: {lookup_table}")
        if mark_pii:
            click.echo(f"PII Marking: ENABLED (boxes will be drawn)")
            if pii_output:
                click.echo(f"PII Output: {pii_output}")
        if custom_pii_patterns:
            click.echo(f"Custom PII patterns: {custom_pii_patterns}")
        click.echo()

        # Initialize pipeline
        pipeline = BatchPipeline(
            recipe, 
            enable_ocr=enable_ocr, 
            use_gpu=use_gpu, 
            compression=compression, 
            lookup_table=lookup_table,
            mark_pii_mode=mark_pii,
            pii_output_file=pii_output,
            custom_pii_patterns=custom_pii_patterns,
        )

        # Run job
        job = pipeline.run_job(input, output, audit_dir=audit)

        # Report results
        click.echo()
        click.echo("=" * 50)
        click.echo("Job Results")
        click.echo("=" * 50)
        click.echo(f"Job ID: {job.job_id}")
        click.echo(f"Status: {job.status}")
        click.echo(f"Total files: {job.total_files}")
        click.echo(f"Processed: {job.processed_files}")
        click.echo(f"Failed: {job.failed_files}")

        if job.errors:
            click.echo("\nErrors:")
            for error in job.errors[:5]:  # Show first 5 errors
                click.echo(f"  - {error}")

        # Generate summary
        audit_dir = audit or f"{output}/audit"
        report_gen = ReportGenerator(audit_dir)
        summary = report_gen.generate_summary()

        click.echo()
        click.echo("Summary Statistics")
        click.echo("-" * 50)
        click.echo(f"Total processing time: {summary['total_processing_time_sec']:.2f}s")
        click.echo(
            f"Average time per file: {summary['avg_processing_time_sec']:.2f}s"
        )
        click.echo(f"Tags blanked: {summary['total_tags_blanked']}")
        click.echo(f"Tags replaced: {summary['total_tags_replaced']}")
        click.echo(f"Tags removed: {summary['total_tags_removed']}")
        click.echo(
            f"Pixel regions redacted: {summary['total_pixel_regions_redacted']}"
        )

        if job.status == "completed" and job.failed_files == 0:
            click.echo()
            click.secho("[SUCCESS] Job completed successfully!", fg="green")
            sys.exit(0)
        else:
            click.echo()
            click.secho("[WARN] Job completed with warnings or errors", fg="yellow")
            sys.exit(1)

    except Exception as e:
        click.secho(f"Error: {e}", fg="red")
        logger.exception("Pipeline error")
        sys.exit(1)


@cli.command()
@click.option(
    "--audit-dir",
    required=True,
    type=click.Path(exists=True, file_okay=False),
    help="Audit directory",
)
@click.option(
    "--output",
    required=True,
    type=click.Path(),
    help="Output path for report (CSV format)",
)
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
