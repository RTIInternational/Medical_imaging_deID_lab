#!/usr/bin/env python3
"""
S3 Integration for DEID Lab Pipeline

This module provides utilities for reading DICOM files from Amazon S3 buckets
and writing de-identified results back to S3.

Requirements:
    pip install boto3

Usage:
    # Download from S3, process, upload results
    python s3_integration.py --input-bucket my-input-bucket --input-prefix dicom/raw/ \
                             --output-bucket my-output-bucket --output-prefix dicom/deid/ \
                             --recipe recipe.dicom --enable-ocr

Environment Variables:
    AWS_ACCESS_KEY_ID: AWS access key
    AWS_SECRET_ACCESS_KEY: AWS secret key
    AWS_DEFAULT_REGION: AWS region (default: us-east-1)
"""

import os
import sys
import tempfile
import shutil
from pathlib import Path
from typing import List, Optional
import argparse
import logging

try:
    import boto3
    from botocore.exceptions import ClientError, NoCredentialsError
except ImportError:
    print("ERROR: boto3 not installed. Run: pip install boto3")
    sys.exit(1)

# Import the pipeline
sys.path.insert(0, str(Path(__file__).parent.parent))
from deid_lab.pipeline.batch import BatchPipeline

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


class S3Handler:
    """Handle S3 operations for DICOM files."""
    
    def __init__(self, region: str = 'us-east-1'):
        """
        Initialize S3 client.
        
        Args:
            region: AWS region name
        """
        try:
            self.s3_client = boto3.client('s3', region_name=region)
            self.s3_resource = boto3.resource('s3', region_name=region)
            logger.info(f"S3 client initialized for region: {region}")
        except NoCredentialsError:
            logger.error("AWS credentials not found. Set AWS_ACCESS_KEY_ID and AWS_SECRET_ACCESS_KEY")
            raise
    
    def download_files(self, bucket: str, prefix: str, local_dir: Path, 
                       extensions: tuple = ('.dcm', '.dicom')) -> List[Path]:
        """
        Download files from S3 bucket to local directory.
        
        Args:
            bucket: S3 bucket name
            prefix: S3 prefix (folder path)
            local_dir: Local directory to download files to
            extensions: Tuple of file extensions to download
            
        Returns:
            List of downloaded file paths
        """
        local_dir = Path(local_dir)
        local_dir.mkdir(parents=True, exist_ok=True)
        downloaded_files = []
        
        try:
            bucket_obj = self.s3_resource.Bucket(bucket)
            objects = bucket_obj.objects.filter(Prefix=prefix)
            
            for obj in objects:
                # Skip directories
                if obj.key.endswith('/'):
                    continue
                
                # Check extension
                if not obj.key.lower().endswith(extensions):
                    continue
                
                # Preserve directory structure
                relative_path = Path(obj.key).relative_to(prefix) if prefix else Path(obj.key)
                local_path = local_dir / relative_path
                local_path.parent.mkdir(parents=True, exist_ok=True)
                
                logger.info(f"Downloading: s3://{bucket}/{obj.key} -> {local_path}")
                bucket_obj.download_file(obj.key, str(local_path))
                downloaded_files.append(local_path)
            
            logger.info(f"Downloaded {len(downloaded_files)} files from s3://{bucket}/{prefix}")
            return downloaded_files
            
        except ClientError as e:
            logger.error(f"Error downloading from S3: {e}")
            raise
    
    def upload_directory(self, local_dir: Path, bucket: str, prefix: str) -> int:
        """
        Upload directory to S3 bucket.
        
        Args:
            local_dir: Local directory to upload
            bucket: S3 bucket name
            prefix: S3 prefix (folder path)
            
        Returns:
            Number of files uploaded
        """
        local_dir = Path(local_dir)
        uploaded_count = 0
        
        try:
            for local_path in local_dir.rglob('*'):
                if local_path.is_file():
                    # Calculate S3 key preserving directory structure
                    relative_path = local_path.relative_to(local_dir)
                    s3_key = f"{prefix.rstrip('/')}/{relative_path}".replace('\\', '/')
                    
                    logger.info(f"Uploading: {local_path} -> s3://{bucket}/{s3_key}")
                    self.s3_client.upload_file(str(local_path), bucket, s3_key)
                    uploaded_count += 1
            
            logger.info(f"Uploaded {uploaded_count} files to s3://{bucket}/{prefix}")
            return uploaded_count
            
        except ClientError as e:
            logger.error(f"Error uploading to S3: {e}")
            raise
    
    def download_file(self, bucket: str, key: str, local_path: Path) -> Path:
        """Download a single file from S3."""
        local_path = Path(local_path)
        local_path.parent.mkdir(parents=True, exist_ok=True)
        
        logger.info(f"Downloading: s3://{bucket}/{key} -> {local_path}")
        self.s3_client.download_file(bucket, key, str(local_path))
        return local_path
    
    def upload_file(self, local_path: Path, bucket: str, key: str) -> None:
        """Upload a single file to S3."""
        logger.info(f"Uploading: {local_path} -> s3://{bucket}/{key}")
        self.s3_client.upload_file(str(local_path), bucket, key)


def run_pipeline_with_s3(
    input_bucket: str,
    input_prefix: str,
    output_bucket: str,
    output_prefix: str,
    recipe_path: str,
    enable_ocr: bool = False,
    compression: Optional[str] = None,
    region: str = 'us-east-1',
    cleanup_temp: bool = True
) -> dict:
    """
    Run de-identification pipeline with S3 input/output.
    
    Args:
        input_bucket: S3 bucket containing input DICOM files
        input_prefix: S3 prefix for input files
        output_bucket: S3 bucket for output files
        output_prefix: S3 prefix for output files
        recipe_path: Path to de-identification recipe (local file or S3 URI)
        enable_ocr: Enable OCR for burned-in text detection
        compression: Compression type ('jpeg2000', 'rle', 'jpeg', 'none')
        region: AWS region
        cleanup_temp: Whether to clean up temporary directories after completion
        
    Returns:
        Dictionary with processing statistics
    """
    s3_handler = S3Handler(region=region)
    temp_base = Path(tempfile.mkdtemp(prefix='deid_s3_'))
    
    try:
        # Create temporary directories
        temp_input = temp_base / 'input'
        temp_output = temp_base / 'output'
        temp_input.mkdir(parents=True, exist_ok=True)
        temp_output.mkdir(parents=True, exist_ok=True)
        
        # Download recipe if it's an S3 URI
        if recipe_path.startswith('s3://'):
            parts = recipe_path.replace('s3://', '').split('/', 1)
            recipe_bucket = parts[0]
            recipe_key = parts[1]
            local_recipe = temp_base / 'recipe.dicom'
            s3_handler.download_file(recipe_bucket, recipe_key, local_recipe)
            recipe_path = str(local_recipe)
        
        # Download input files from S3
        logger.info(f"Downloading files from s3://{input_bucket}/{input_prefix}")
        downloaded_files = s3_handler.download_files(input_bucket, input_prefix, temp_input)
        
        if not downloaded_files:
            logger.warning("No files downloaded from S3")
            return {'files_processed': 0, 'files_uploaded': 0}
        
        # Run de-identification pipeline
        logger.info(f"Processing {len(downloaded_files)} files with DEID pipeline")
        pipeline = BatchPipeline(
            recipe_path=recipe_path,
            input_dir=str(temp_input),
            output_dir=str(temp_output),
            enable_ocr=enable_ocr,
            compression=compression
        )
        pipeline.run()
        
        # Upload results to S3
        logger.info(f"Uploading results to s3://{output_bucket}/{output_prefix}")
        uploaded_count = s3_handler.upload_directory(temp_output, output_bucket, output_prefix)
        
        return {
            'files_downloaded': len(downloaded_files),
            'files_processed': len(downloaded_files),
            'files_uploaded': uploaded_count,
            'input_location': f's3://{input_bucket}/{input_prefix}',
            'output_location': f's3://{output_bucket}/{output_prefix}'
        }
        
    finally:
        # Clean up temporary directories
        if cleanup_temp:
            logger.info(f"Cleaning up temporary directory: {temp_base}")
            shutil.rmtree(temp_base, ignore_errors=True)
        else:
            logger.info(f"Temporary files retained at: {temp_base}")


def main():
    """CLI entry point."""
    parser = argparse.ArgumentParser(
        description='Run DEID Lab pipeline with S3 input/output',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__
    )
    
    parser.add_argument('--input-bucket', required=True, help='S3 bucket for input files')
    parser.add_argument('--input-prefix', default='', help='S3 prefix for input files')
    parser.add_argument('--output-bucket', required=True, help='S3 bucket for output files')
    parser.add_argument('--output-prefix', default='', help='S3 prefix for output files')
    parser.add_argument('--recipe', required=True, help='Path to recipe file (local or s3://...)')
    parser.add_argument('--enable-ocr', action='store_true', help='Enable OCR for burned-in text')
    parser.add_argument('--compression', choices=['jpeg2000', 'rle', 'jpeg', 'none'], 
                        help='Compression type for output DICOM files')
    parser.add_argument('--region', default='us-east-1', help='AWS region (default: us-east-1)')
    parser.add_argument('--keep-temp', action='store_true', 
                        help='Keep temporary files after processing')
    
    args = parser.parse_args()
    
    try:
        result = run_pipeline_with_s3(
            input_bucket=args.input_bucket,
            input_prefix=args.input_prefix,
            output_bucket=args.output_bucket,
            output_prefix=args.output_prefix,
            recipe_path=args.recipe,
            enable_ocr=args.enable_ocr,
            compression=args.compression,
            region=args.region,
            cleanup_temp=not args.keep_temp
        )
        
        logger.info("Processing complete!")
        logger.info(f"Files downloaded: {result['files_downloaded']}")
        logger.info(f"Files processed: {result['files_processed']}")
        logger.info(f"Files uploaded: {result['files_uploaded']}")
        logger.info(f"Output location: {result['output_location']}")
        
    except Exception as e:
        logger.error(f"Pipeline failed: {e}", exc_info=True)
        sys.exit(1)


if __name__ == '__main__':
    main()
