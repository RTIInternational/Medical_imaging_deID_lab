#!/usr/bin/env python3
"""
Archive Processing Example for DEID Lab Pipeline

This example demonstrates how to process DICOM files stored in compressed
archives (ZIP, TAR, TAR.GZ, TAR.BZ2) with optional path-based ID replacement.

Features:
    - Extract DICOM files from archives
    - Process them through the pipeline
    - Re-compress in original format or output uncompressed
    - Replace patient IDs in file paths with lookup IDs (optional)

Usage Examples:

    # Process ZIP archive with original format preservation
    python archive_processing.py --input-archive data.zip --output-archive output.zip \
                                  --recipe recipe.dicom --replace-path-ids

    # Process TAR.GZ and output as uncompressed directory
    python archive_processing.py --input-archive data.tar.gz --output-dir output/ \
                                  --recipe recipe.dicom --no-preserve-format

    # Process archive with lookup table for ID replacement
    python archive_processing.py --input-archive data.zip --output-archive output.zip \
                                  --recipe recipe.dicom --lookup-table mapping.tsv \
                                  --replace-path-ids --enable-ocr
"""

import argparse
import logging
from pathlib import Path
from deid_lab.pipeline.batch import BatchPipeline

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def main():
    parser = argparse.ArgumentParser(
        description="Process DICOM files in compressed archives"
    )
    
    # Input/Output
    parser.add_argument(
        "--input-archive",
        type=str,
        required=True,
        help="Path to input archive (ZIP, TAR, TAR.GZ, TAR.BZ2)"
    )
    parser.add_argument(
        "--output-archive",
        type=str,
        help="Path to output archive (uses same format as input)"
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        help="Path to output directory (for uncompressed output)"
    )
    
    # Recipe and configuration
    parser.add_argument(
        "--recipe",
        type=str,
        required=True,
        help="Path to de-identification recipe"
    )
    parser.add_argument(
        "--lookup-table",
        type=str,
        help="Path to lookup table TSV for PatientID/PatientName replacement"
    )
    parser.add_argument(
        "--custom-pii-patterns",
        type=str,
        help="Path to custom PII patterns JSON file"
    )
    
    # Processing options
    parser.add_argument(
        "--enable-ocr",
        action="store_true",
        default=False,
        help="Enable OCR-based pixel redaction (default: disabled)"
    )
    parser.add_argument(
        "--use-gpu",
        action="store_true",
        default=False,
        help="Use GPU for OCR processing"
    )
    parser.add_argument(
        "--compression",
        type=str,
        choices=["none", "jpeg", "jpeg2000", "rle"],
        default="jpeg2000",
        help="Output compression type (default: jpeg2000)"
    )
    parser.add_argument(
        "--mark-pii",
        action="store_true",
        default=False,
        help="Mark detected PII instead of redacting"
    )
    parser.add_argument(
        "--pii-output",
        type=str,
        help="Path to CSV file for PII export"
    )
    
    # Archive-specific options
    parser.add_argument(
        "--replace-path-ids",
        action="store_true",
        default=False,
        help="Replace patient IDs in file paths with lookup IDs (requires --lookup-table)"
    )
    parser.add_argument(
        "--no-preserve-format",
        action="store_true",
        default=False,
        help="Output as uncompressed directory instead of archive"
    )
    
    args = parser.parse_args()
    
    # Determine output path
    if args.output_archive:
        output_path = args.output_archive
        preserve_format = True
    elif args.output_dir:
        output_path = args.output_dir
        preserve_format = False
    else:
        parser.error("Either --output-archive or --output-dir is required")
    
    # Validate lookup table requirement
    if args.replace_path_ids and not args.lookup_table:
        parser.error("--lookup-table is required when using --replace-path-ids")
    
    # Log configuration
    logger.info("=" * 60)
    logger.info("DEID Lab Archive Processing")
    logger.info("=" * 60)
    logger.info(f"Input archive: {args.input_archive}")
    logger.info(f"Output: {output_path}")
    logger.info(f"  - Preserve format: {preserve_format}")
    logger.info(f"  - Replace path IDs: {args.replace_path_ids}")
    logger.info(f"Recipe: {args.recipe}")
    logger.info(f"OCR enabled: {args.enable_ocr}")
    logger.info(f"Compression: {args.compression}")
    
    try:
        # Create pipeline
        pipeline = BatchPipeline(
            recipe_path=args.recipe,
            enable_ocr=args.enable_ocr,
            use_gpu=args.use_gpu,
            compression=args.compression,
            lookup_table=args.lookup_table,
            mark_pii_mode=args.mark_pii,
            pii_output_file=args.pii_output,
            custom_pii_patterns=args.custom_pii_patterns,
            replace_path_ids=args.replace_path_ids,
            preserve_archive_format=preserve_format,
        )
        
        # Process archive
        logger.info(f"\nProcessing archive: {args.input_archive}")
        result = pipeline.run_job(
            input_dir=args.input_archive,
            output_dir=output_path,
        )
        
        # Report results
        logger.info("\n" + "=" * 60)
        logger.info(f"Processing Complete")
        logger.info("=" * 60)
        logger.info(f"Status: {result.status}")
        logger.info(f"Total files: {result.total_files}")
        logger.info(f"Processed: {result.processed_files}")
        logger.info(f"Failed: {result.failed_files}")
        
        if result.errors:
            logger.warning(f"\nErrors encountered ({len(result.errors)}):")
            for error in result.errors[:5]:  # Show first 5 errors
                logger.warning(f"  - {error}")
        
        logger.info(f"Output written to: {output_path}")
        
        return 0 if result.status == "completed" else 1
        
    except Exception as e:
        logger.error(f"Error processing archive: {e}", exc_info=True)
        return 1


if __name__ == "__main__":
    exit(main())
