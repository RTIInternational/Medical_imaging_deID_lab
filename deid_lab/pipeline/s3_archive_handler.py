"""S3 archive handling for DEID Lab Pipeline.

Handles downloading archives from S3, processing them, and uploading results back to S3.
Integrates with local ArchiveHandler for archive processing.

Features:
    - Download archives from S3 buckets
    - Process using local ArchiveHandler
    - Upload processed results back to S3
    - Support for path-based ID replacement
    - Configurable output archive format
    - Credentials from environment, config, or explicit parameters
"""

import os
import logging
import tempfile
import shutil
from pathlib import Path
from typing import Optional, Dict, Callable
from urllib.parse import urlparse

try:
    import boto3
    from botocore.exceptions import ClientError, NoCredentialsError
    HAS_BOTO3 = True
except ImportError:
    boto3 = None
    ClientError = Exception
    NoCredentialsError = Exception
    HAS_BOTO3 = False

from deid_lab.pipeline.archive_handler import ArchiveHandler, ArchiveFormat

logger = logging.getLogger(__name__)


class S3ArchiveHandler:
    """Handle S3-based archive operations with local processing."""

    def __init__(
        self,
        aws_access_key_id: Optional[str] = None,
        aws_secret_access_key: Optional[str] = None,
        aws_region: str = "us-east-1",
    ):
        """
        Initialize S3 archive handler.

        Args:
            aws_access_key_id: AWS access key ID. If None, uses environment or IAM role
            aws_secret_access_key: AWS secret access key. If None, uses environment or IAM role
            aws_region: AWS region (default: us-east-1)

        Raises:
            ImportError: If boto3 is not installed
            NoCredentialsError: If AWS credentials cannot be found
        """
        if not HAS_BOTO3:
            raise ImportError(
                "boto3 is required for S3 archive handling. "
                "Install it with: pip install boto3"
            )

        # Initialize S3 client
        try:
            if aws_access_key_id and aws_secret_access_key:
                self.s3_client = boto3.client(
                    "s3",
                    region_name=aws_region,
                    aws_access_key_id=aws_access_key_id,
                    aws_secret_access_key=aws_secret_access_key,
                )
            else:
                # Use default credential chain (environment, IAM role, etc.)
                self.s3_client = boto3.client("s3", region_name=aws_region)

            # Verify credentials are valid by listing buckets (lightweight operation)
            self.s3_client.list_buckets()
        except NoCredentialsError:
            raise NoCredentialsError(
                "AWS credentials not found. Provide credentials via:\n"
                "1. aws_access_key_id and aws_secret_access_key parameters\n"
                "2. Environment variables: AWS_ACCESS_KEY_ID, AWS_SECRET_ACCESS_KEY\n"
                "3. AWS credential files (~/.aws/credentials)\n"
                "4. IAM role (if running on EC2)"
            )
        except ClientError as e:
            logger.error(f"Failed to initialize S3 client: {e}")
            raise

    @staticmethod
    def parse_s3_uri(s3_uri: str) -> tuple:
        """
        Parse S3 URI into bucket and key.

        Args:
            s3_uri: S3 URI in format s3://bucket/path/to/object

        Returns:
            Tuple of (bucket, key)

        Raises:
            ValueError: If URI is not a valid S3 URI
        """
        if not s3_uri.startswith("s3://"):
            raise ValueError(f"Invalid S3 URI: {s3_uri}. Must start with 's3://'")

        parsed = urlparse(s3_uri)
        bucket = parsed.netloc
        key = parsed.path.lstrip("/")

        if not bucket or not key:
            raise ValueError(f"Invalid S3 URI: {s3_uri}. Must be s3://bucket/key")

        return bucket, key

    @staticmethod
    def is_s3_uri(path: str) -> bool:
        """
        Check if path is an S3 URI.

        Args:
            path: Path to check

        Returns:
            True if path is an S3 URI (s3://...)
        """
        return isinstance(path, str) and path.startswith("s3://")

    def download_archive(self, s3_uri: str, local_path: str) -> None:
        """
        Download archive from S3.

        Args:
            s3_uri: S3 URI of the archive
            local_path: Local path to save the archive

        Raises:
            ValueError: If S3 URI is invalid
            ClientError: If S3 download fails
        """
        bucket, key = self.parse_s3_uri(s3_uri)

        try:
            logger.info(f"Downloading {s3_uri} to {local_path}")
            self.s3_client.download_file(bucket, key, local_path)
            logger.info(f"Successfully downloaded {s3_uri}")
        except ClientError as e:
            if e.response["Error"]["Code"] == "NoSuchKey":
                raise FileNotFoundError(f"Object not found in S3: {s3_uri}")
            else:
                raise

    def upload_archive(self, local_path: str, s3_uri: str) -> None:
        """
        Upload processed archive to S3.

        Args:
            local_path: Local path to the processed archive
            s3_uri: S3 URI destination

        Raises:
            ValueError: If S3 URI is invalid
            ClientError: If S3 upload fails
        """
        if not os.path.exists(local_path):
            raise FileNotFoundError(f"Local file not found: {local_path}")

        bucket, key = self.parse_s3_uri(s3_uri)

        try:
            logger.info(f"Uploading {local_path} to {s3_uri}")
            self.s3_client.upload_file(local_path, bucket, key)
            logger.info(f"Successfully uploaded to {s3_uri}")
        except ClientError as e:
            logger.error(f"Failed to upload to S3: {e}")
            raise

    def process_archive(
        self,
        input_s3_uri: str,
        output_s3_uri: str,
        callback: Optional[Callable] = None,
        replace_path_ids: bool = False,
        lookup_table_dict: Optional[Dict[str, str]] = None,
        preserve_archive_format: bool = True,
        temp_dir: Optional[str] = None,
    ) -> Dict:
        """
        Download archive from S3, process it, and upload results back to S3.

        This method orchestrates the complete S3 archive processing pipeline:
        1. Download archive from S3
        2. Extract archive
        3. Process files with callback function
        4. Optionally replace IDs in paths
        5. Re-compress archive
        6. Upload results to S3
        7. Clean up temporary files

        Args:
            input_s3_uri: S3 URI of input archive (e.g., s3://bucket/path/archive.tar.gz)
            output_s3_uri: S3 URI for output archive (e.g., s3://bucket/path/processed.tar.gz)
            callback: Function to call on extracted files. Signature: callback(file_path: str) -> None
            replace_path_ids: If True, replace patient IDs in paths using lookup table
            lookup_table_dict: Dictionary mapping original IDs to replacement IDs
            preserve_archive_format: If True, output in same format as input; if False, output uncompressed
            temp_dir: Optional base temporary directory. If None, uses system temp.

        Returns:
            Dictionary with processing results:
                - input_archive: Input S3 URI
                - output_archive: Output S3 URI
                - extracted_files: Number of files extracted
                - processed_files: Number of files processed
                - archive_format: Original archive format
                - output_format: Output archive format
                - path_ids_replaced: Number of path components replaced (if replace_path_ids=True)

        Raises:
            ValueError: If S3 URIs are invalid or archive format is unsupported
            FileNotFoundError: If input archive not found in S3
            ClientError: If S3 operations fail
        """
        temp_base = None
        local_input_archive = None
        local_output_archive = None

        try:
            # Create temporary directories
            if temp_dir:
                os.makedirs(temp_dir, exist_ok=True)
                temp_base = tempfile.mkdtemp(dir=temp_dir)
            else:
                temp_base = tempfile.mkdtemp()

            # Download archive from S3
            local_input_archive = os.path.join(temp_base, "input_archive")
            self.download_archive(input_s3_uri, local_input_archive)

            # Detect archive format
            archive_format = ArchiveHandler.detect_archive_format(local_input_archive)
            if archive_format == ArchiveFormat.UNKNOWN:
                raise ValueError(f"Unknown archive format for: {input_s3_uri}")

            # Use ArchiveHandler to process the archive
            processed_dir = os.path.join(temp_base, "processed")
            os.makedirs(processed_dir, exist_ok=True)

            result = ArchiveHandler.process_archive(
                input_archive=local_input_archive,
                output_directory=processed_dir,
                callback=callback,
                replace_path_ids=replace_path_ids,
                lookup_table_dict=lookup_table_dict,
                preserve_archive_format=preserve_archive_format,
            )

            # Determine output archive path
            if preserve_archive_format:
                # Get extension from input archive
                input_ext = self._get_archive_extension(archive_format)
                local_output_archive = os.path.join(temp_base, f"output{input_ext}")
                
                # Re-compress to original format
                ArchiveHandler.compress_to_archive(
                    processed_dir,
                    local_output_archive,
                    target_format=archive_format,
                )
            else:
                # Just use the directory as output - needs to be compressed to upload
                local_output_archive = os.path.join(temp_base, "output.tar.gz")
                ArchiveHandler.compress_to_archive(
                    processed_dir,
                    local_output_archive,
                    target_format=ArchiveFormat.TAR_GZ,
                )

            # Upload results to S3
            self.upload_archive(local_output_archive, output_s3_uri)

            # Return processing results
            return {
                "input_archive": input_s3_uri,
                "output_archive": output_s3_uri,
                "extracted_files": result.get("extracted_files", 0),
                "processed_files": result.get("processed_files", 0),
                "archive_format": archive_format.value,
                "output_format": archive_format.value if preserve_archive_format else "tar.gz",
                "path_ids_replaced": result.get("path_ids_replaced", 0),
            }

        except Exception as e:
            logger.error(f"Error processing S3 archive: {e}")
            raise
        finally:
            # Clean up temporary files
            if temp_base and os.path.exists(temp_base):
                shutil.rmtree(temp_base, ignore_errors=True)
                logger.debug(f"Cleaned up temporary directory: {temp_base}")

    @staticmethod
    def _get_archive_extension(archive_format: ArchiveFormat) -> str:
        """
        Get file extension for archive format.

        Args:
            archive_format: ArchiveFormat enum value

        Returns:
            File extension string (e.g., '.tar.gz')
        """
        extensions = {
            ArchiveFormat.ZIP: ".zip",
            ArchiveFormat.TAR: ".tar",
            ArchiveFormat.TAR_GZ: ".tar.gz",
            ArchiveFormat.TAR_BZ2: ".tar.bz2",
        }
        return extensions.get(archive_format, ".tar.gz")
