#!/usr/bin/env python
"""Command-line tool for S3-based archive processing with de-identification.

This example demonstrates how to:
1. Download archives from AWS S3
2. Process them through the de-identification pipeline
3. Upload results back to S3

Supported archive formats: ZIP, TAR, TAR.GZ, TAR.BZ2

Environment variables:
    AWS_ACCESS_KEY_ID: AWS access key (optional, uses default credential chain if not set)
    AWS_SECRET_ACCESS_KEY: AWS secret key (optional)
    AWS_REGION: AWS region (default: us-east-1)

Examples:
    # Basic S3 archive processing
    python s3_archive_processing.py \\
        --recipe recipe.yaml \\
        --input s3://my-bucket/input/dicom_archive.tar.gz \\
        --output s3://my-bucket/output/deidentified.tar.gz

    # With path-based ID replacement using lookup table
    python s3_archive_processing.py \\
        --recipe recipe.yaml \\
        --input s3://my-bucket/input/dicom_archive.zip \\
        --output s3://my-bucket/output/deidentified.zip \\
        --lookup-table lookup_table.tsv \\
        --replace-path-ids

    # With OCR and GPU acceleration
    python s3_archive_processing.py \\
        --recipe recipe.yaml \\
        --input s3://my-bucket/input/archive.tar.gz \\
        --output s3://my-bucket/output/processed.tar.gz \\
        --enable-ocr \\
        --use-gpu

    # Extract to uncompressed directory output
    python s3_archive_processing.py \\
        --recipe recipe.yaml \\
        --input s3://my-bucket/input/archive.tar.gz \\
        --output local_output_dir/ \\
        --no-preserve-format

    # Using explicit AWS credentials
    python s3_archive_processing.py \\
        --recipe recipe.yaml \\
        --input s3://my-bucket/input/archive.zip \\
        --output s3://my-bucket/output/processed.zip \\
        --aws-key YOUR_KEY \\
        --aws-secret YOUR_SECRET \\
        --aws-region us-west-2
"""

import argparse
import logging
import sys
from pathlib import Path

from deid_lab.pipeline.batch import BatchPipeline
from deid_lab.pipeline.s3_archive_handler import S3ArchiveHandler


def setup_logging(verbose: bool = False):
    """Configure logging to console."""
    level = logging.DEBUG if verbose else logging.INFO
    logging.basicConfig(
        level=level,
        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
        handlers=[logging.StreamHandler()],
    )


def validate_recipe(recipe_path: str) -> str:
    """Validate recipe file exists and return absolute path."""
    path = Path(recipe_path)
    if not path.exists():
        raise FileNotFoundError(f"Recipe file not found: {recipe_path}")
    if not path.is_file():
        raise ValueError(f"Recipe is not a file: {recipe_path}")
    return str(path.absolute())


def validate_lookup_table(lookup_path: str) -> str:
    """Validate lookup table file exists and return absolute path."""
    if lookup_path is None:
        return None
    path = Path(lookup_path)
    if not path.exists():
        raise FileNotFoundError(f"Lookup table file not found: {lookup_path}")
    if not path.is_file():
        raise ValueError(f"Lookup table is not a file: {lookup_path}")
    return str(path.absolute())


def validate_pii_patterns(patterns_path: str) -> str:
    """Validate custom PII patterns file exists and return absolute path."""
    if patterns_path is None:
        return None
    path = Path(patterns_path)
    if not path.exists():
        raise FileNotFoundError(f"PII patterns file not found: {patterns_path}")
    if not path.is_file():
        raise ValueError(f"PII patterns is not a file: {patterns_path}")
    return str(path.absolute())


def validate_s3_uri(uri: str) -> str:
    """Validate S3 URI format."""
    if not S3ArchiveHandler.is_s3_uri(uri):
        raise ValueError(
            f"Invalid S3 URI: {uri}. Must start with 's3://' "
            "(e.g., s3://bucket-name/path/to/archive.tar.gz)"
        )
    try:
        bucket, key = S3ArchiveHandler.parse_s3_uri(uri)
        if not bucket or not key:
            raise ValueError(f"Invalid S3 URI: {uri}")
    except ValueError as e:
        raise ValueError(f"Invalid S3 URI: {uri} - {e}")
    return uri


def main():
    """Main entry point."""
    parser = argparse.ArgumentParser(
        description="De-identify DICOM archives in S3 buckets",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )

    # Required arguments
    parser.add_argument(
        "--recipe",
        required=True,
        help="Path to de-identification recipe (YAML file)",
    )
    parser.add_argument(
        "--input",
        required=True,
        help="Input path (S3 URI like s3://bucket/archive.tar.gz or local archive path)",
    )
    parser.add_argument(
        "--output",
        required=True,
        help="Output path (S3 URI like s3://bucket/output.tar.gz or local directory)",
    )

    # Optional archive options
    parser.add_argument(
        "--preserve-format",
        action="store_true",
        default=True,
        help="Preserve original archive format on output (default: True)",
    )
    parser.add_argument(
        "--no-preserve-format",
        action="store_false",
        dest="preserve_format",
        help="Extract to uncompressed format on output",
    )
    parser.add_argument(
        "--lookup-table",
        help="Path to TSV lookup table for PatientID/PatientName replacement",
    )
    parser.add_argument(
        "--replace-path-ids",
        action="store_true",
        help="Replace patient IDs in file paths with lookup IDs (requires --lookup-table)",
    )

    # Optional processing options
    parser.add_argument(
        "--enable-ocr",
        action="store_true",
        default=True,
        help="Enable OCR for pixel-level redaction (default: enabled)",
    )
    parser.add_argument(
        "--no-ocr",
        action="store_false",
        dest="enable_ocr",
        help="Disable OCR for faster processing",
    )
    parser.add_argument(
        "--use-gpu",
        action="store_true",
        help="Use GPU for OCR (requires compatible GPU and CUDA)",
    )
    parser.add_argument(
        "--compression",
        choices=["none", "jpeg", "jpeg2000", "rle"],
        help="Compression method for output DICOM files",
    )
    parser.add_argument(
        "--mark-pii",
        action="store_true",
        help="Mark PII with boxes instead of redacting (for review)",
    )
    parser.add_argument(
        "--pii-output",
        help="Export detected PII to CSV file",
    )
    parser.add_argument(
        "--custom-pii-patterns",
        help="Path to JSON file with custom regex PII patterns",
    )

    # AWS options
    parser.add_argument(
        "--aws-key",
        dest="aws_access_key_id",
        help="AWS access key ID (optional, uses default credentials if not provided)",
    )
    parser.add_argument(
        "--aws-secret",
        dest="aws_secret_access_key",
        help="AWS secret access key (optional)",
    )
    parser.add_argument(
        "--aws-region",
        default="us-east-1",
        help="AWS region (default: us-east-1)",
    )

    # Optional audit/logging
    parser.add_argument(
        "--audit-dir",
        help="Directory to write audit logs (default: ./audit)",
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Enable verbose logging",
    )

    args = parser.parse_args()

    # Setup logging
    setup_logging(args.verbose)
    logger = logging.getLogger("s3_archive_processing")

    try:
        # Validate inputs
        logger.info("Validating inputs...")
        recipe_path = validate_recipe(args.recipe)
        lookup_table = validate_lookup_table(args.lookup_table) if args.lookup_table else None
        pii_patterns = validate_pii_patterns(args.custom_pii_patterns) if args.custom_pii_patterns else None

        # Check if input is S3 URI or local archive
        is_input_s3 = S3ArchiveHandler.is_s3_uri(args.input)
        if is_input_s3:
            args.input = validate_s3_uri(args.input)

        # Check if output is S3 URI
        is_output_s3 = S3ArchiveHandler.is_s3_uri(args.output)
        if is_output_s3:
            args.output = validate_s3_uri(args.output)

        # Validate archive options
        if args.replace_path_ids and not lookup_table:
            raise ValueError("--replace-path-ids requires --lookup-table")

        logger.info("✓ Inputs validated")

        # Initialize pipeline
        logger.info("Initializing de-identification pipeline...")
        pipeline = BatchPipeline(
            recipe_path=recipe_path,
            enable_ocr=args.enable_ocr,
            use_gpu=args.use_gpu,
            compression=args.compression,
            lookup_table=lookup_table,
            mark_pii_mode=args.mark_pii,
            pii_output_file=args.pii_output,
            custom_pii_patterns=pii_patterns,
            replace_path_ids=args.replace_path_ids,
            preserve_archive_format=args.preserve_format,
            aws_access_key_id=args.aws_access_key_id,
            aws_secret_access_key=args.aws_secret_access_key,
            aws_region=args.aws_region,
        )
        logger.info("✓ Pipeline initialized")

        # Run job
        logger.info(f"Processing {'S3 archive' if is_input_s3 else 'archive'}: {args.input}")
        logger.info(f"Output: {args.output}")

        job = pipeline.run_job(
            input_dir=args.input,
            output_dir=args.output,
            audit_dir=args.audit_dir,
        )

        # Report results
        logger.info("\n" + "=" * 60)
        logger.info("JOB COMPLETED")
        logger.info("=" * 60)
        logger.info(f"Job ID: {job.job_id}")
        logger.info(f"Status: {job.status}")
        logger.info(f"Total files: {job.total_files}")
        logger.info(f"Processed: {job.processed_files}")
        logger.info(f"Failed: {job.failed_files}")

        if job.errors:
            logger.warning(f"\nEncountered {len(job.errors)} errors:")
            for error in job.errors[:5]:  # Show first 5 errors
                logger.warning(f"  - {error}")
            if len(job.errors) > 5:
                logger.warning(f"  ... and {len(job.errors) - 5} more errors")

        if job.status == "completed" and job.failed_files == 0:
            logger.info("\n✓ All files processed successfully")
            if is_output_s3:
                logger.info(f"✓ Results uploaded to S3: {args.output}")
            return 0
        elif job.status == "completed":
            logger.warning(f"\n⚠ Job completed with {job.failed_files} failures")
            return 1
        else:
            logger.error(f"\n✗ Job failed: {job.status}")
            return 1

    except ImportError as e:
        logger.error(f"Import error: {e}")
        if "boto3" in str(e):
            logger.error("boto3 is required for S3 operations. Install with: pip install boto3")
        return 1
    except Exception as e:
        logger.error(f"Error: {e}", exc_info=args.verbose)
        return 1


if __name__ == "__main__":
    sys.exit(main())
