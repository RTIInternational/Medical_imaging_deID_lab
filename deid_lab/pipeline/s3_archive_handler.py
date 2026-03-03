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
from dataclasses import dataclass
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



@dataclass
class S3Config:
    """Configuration for S3 connection."""
    aws_access_key_id: Optional[str] = None
    aws_secret_access_key: Optional[str] = None
    aws_session_token: Optional[str] = None
    region_name: str = "us-east-1"
    
    def to_dict(self) -> Dict:
        """Convert to boto3 session kwargs."""
        kwargs = {"region_name": self.region_name}
        if self.aws_access_key_id:
            kwargs["aws_access_key_id"] = self.aws_access_key_id
        if self.aws_secret_access_key:
            kwargs["aws_secret_access_key"] = self.aws_secret_access_key
        if self.aws_session_token:
            kwargs["aws_session_token"] = self.aws_session_token
        return kwargs


class S3ArchiveProcessor:
    """Process DICOM archives from S3 with DEID Lab pipeline."""

    def __init__(
        self,
        aws_access_key_id: Optional[str] = None,
        aws_secret_access_key: Optional[str] = None,
        aws_session_token: Optional[str] = None,
        region_name: str = "us-east-1",
        temp_dir: Optional[str] = None,
    ):
        """Initialize S3 archive processor.

        Args:
            aws_access_key_id: AWS access key ID. Uses environment variable
                if not provided.
            aws_secret_access_key: AWS secret access key. Uses environment
                variable if not provided.
            aws_session_token: Optional session token for temporary credentials.
            region_name: AWS region. Defaults to us-east-1.
            temp_dir: Temporary directory for downloads and processing.
                Uses system temp if not specified.
        """
        self.config = S3Config(
            aws_access_key_id=aws_access_key_id,
            aws_secret_access_key=aws_secret_access_key,
            aws_session_token=aws_session_token,
            region_name=region_name,
        )
        self.temp_dir = temp_dir or tempfile.gettempdir()
        self.archive_handler = ArchiveHandler()
        self._s3_client = None
        self._session = None

    @property
    def s3_client(self):
        """Lazy-load S3 client."""
        if self._s3_client is None:
            try:
                session = boto3.Session(**self.config.to_dict())
                self._s3_client = session.client("s3", region_name=self.config.region_name)
                logger.info(f"Connected to S3 in region: {self.config.region_name}")
            except NoCredentialsError:
                raise RuntimeError(
                    "AWS credentials not found. Please configure credentials via "
                    "environment variables (AWS_ACCESS_KEY_ID, AWS_SECRET_ACCESS_KEY) "
                    "or AWS credential files (~/.aws/credentials)."
                )
        return self._s3_client

    def download_archive(
        self,
        bucket: str,
        key: str,
        local_path: Optional[str] = None,
    ) -> str:
        """Download archive from S3.

        Args:
            bucket: S3 bucket name.
            key: S3 object key (path) of the archive.
            local_path: Local file path to save to. If not specified, uses
                temp directory with original filename.

        Returns:
            Path to the downloaded archive file.

        Raises:
            RuntimeError: If download fails.
        """
        try:
            if not local_path:
                filename = Path(key).name
                local_path = os.path.join(self.temp_dir, filename)

            logger.info(f"Downloading s3://{bucket}/{key} to {local_path}")

            os.makedirs(os.path.dirname(local_path), exist_ok=True)

            self.s3_client.download_file(bucket, key, local_path)
            logger.info(f"Successfully downloaded archive to {local_path}")
            return local_path

        except ClientError as e:
            error_code = e.response.get("Error", {}).get("Code")
            if error_code == "NoSuchKey":
                raise RuntimeError(f"Archive not found in S3: s3://{bucket}/{key}")
            elif error_code == "NoSuchBucket":
                raise RuntimeError(f"S3 bucket not found: {bucket}")
            else:
                raise RuntimeError(f"Failed to download S3 archive: {e}")
        except Exception as e:
            raise RuntimeError(f"Unexpected error downloading archive: {e}")

    def upload_archive(
        self,
        local_path: str,
        bucket: str,
        key: str,
        metadata: Optional[Dict[str, str]] = None,
    ) -> str:
        """Upload processed archive to S3.

        Args:
            local_path: Local path to the archive file to upload.
            bucket: Target S3 bucket name.
            key: Target S3 object key (path).
            metadata: Additional metadata to attach to the S3 object.

        Returns:
            S3 URI of the uploaded archive (s3://bucket/key).

        Raises:
            RuntimeError: If upload fails.
        """
        try:
            if not os.path.exists(local_path):
                raise RuntimeError(f"Local archive file not found: {local_path}")

            logger.info(f"Uploading {local_path} to s3://{bucket}/{key}")

            extra_args = {}
            if metadata:
                extra_args["Metadata"] = metadata

            self.s3_client.upload_file(local_path, bucket, key, ExtraArgs=extra_args if extra_args else None)
            logger.info(f"Successfully uploaded archive to s3://{bucket}/{key}")

            return f"s3://{bucket}/{key}"

        except ClientError as e:
            error_code = e.response.get("Error", {}).get("Code")
            if error_code == "NoSuchBucket":
                raise RuntimeError(f"S3 bucket not found: {bucket}")
            else:
                raise RuntimeError(f"Failed to upload archive to S3: {e}")
        except Exception as e:
            raise RuntimeError(f"Unexpected error uploading archive: {e}")

    def process_and_sync(
        self,
        input_bucket: str,
        input_key: str,
        output_bucket: str,
        output_key: str,
        recipe_path: str,
        replace_path_ids: Optional[str] = None,
        preserve_archive_format: bool = True,
        dicom_check: bool = True,
        verbose: bool = False,
        progress_callback: Optional[Callable[[str], None]] = None,
    ) -> Dict:
        """Download archive from S3, process it, and upload results.

        This is the main workflow method that orchestrates:
        1. Download archive from input S3 location
        2. Process DICOM files in archive using DEID Lab pipeline
        3. Upload results to output S3 location

        Args:
            input_bucket: S3 bucket containing input archive.
            input_key: S3 key (path) to input archive.
            output_bucket: S3 bucket for output archive.
            output_key: S3 key (path) for output archive.
            recipe_path: Path to DICOM de-identification recipe file.
            replace_path_ids: Optional path to CSV file with ID replacements
                in format: original_path,new_id
            preserve_archive_format: Whether to preserve original archive format.
                If False, outputs uncompressed tar. Defaults to True.
            dicom_check: Whether to validate DICOM files. Defaults to True.
            verbose: Enable verbose logging. Defaults to False.
            progress_callback: Optional function to call with progress messages.

        Returns:
            Dictionary with processing results containing:
                - input_archive: Path to downloaded archive
                - output_archive: Path to result archive
                - s3_output_uri: S3 URI of uploaded archive
                - files_processed: Number of files processed
                - processing_time: Time taken for processing
                - status: 'success' or 'failed'

        Raises:
            RuntimeError: If any step fails.
        """
        work_dir = None
        try:
            def _log(msg):
                logger.info(msg)
                if progress_callback:
                    progress_callback(msg)

            _log(f"Starting S3 archive processing")
            _log(f"Input: s3://{input_bucket}/{input_key}")
            _log(f"Output: s3://{output_bucket}/{output_key}")

            work_dir = tempfile.mkdtemp(prefix="deid_s3_", dir=self.temp_dir)
            _log(f"Using working directory: {work_dir}")

            _log("Step 1: Downloading archive from S3...")
            input_archive = self.download_archive(input_bucket, input_key)
            _log(f" Archive downloaded: {input_archive}")

            _log("Step 2: Preparing pipeline...")
            if not os.path.exists(recipe_path):
                raise RuntimeError(f"Recipe file not found: {recipe_path}")

            _log("Step 3: Processing DICOM files...")
            output_archive = os.path.join(work_dir, "output.zip")

            pipeline_kwargs = {
                "input_type": "archive",
                "replace_path_ids": replace_path_ids,
                "preserve_archive_format": preserve_archive_format,
                "dicom_check": dicom_check,
                "verbose": verbose,
            }

            pipeline = BatchPipeline(recipe_path)
            job = ProcessingJob(
                input_path=input_archive,
                output_path=output_archive,
                **pipeline_kwargs
            )
            job_result = pipeline.run_job(job)

            _log(f" Processing complete. Files processed: {job_result.files_processed}")

            _log("Step 4: Uploading results to S3...")
            s3_uri = self.upload_archive(output_archive, output_bucket, output_key)
            _log(f" Results uploaded: {s3_uri}")

            result = {
                "status": "success",
                "input_archive": input_archive,
                "output_archive": output_archive,
                "s3_output_uri": s3_uri,
                "files_processed": job_result.files_processed,
                "processing_time": job_result.processing_time,
            }

            _log(" S3 archive processing complete!")
            return result

        except Exception as e:
            logger.error(f"S3 archive processing failed: {e}")
            raise

        finally:
            if work_dir and os.path.exists(work_dir):
                try:
                    shutil.rmtree(work_dir)
                    logger.debug(f"Cleaned up working directory: {work_dir}")
                except Exception as e:
                    logger.warning(f"Failed to cleanup working directory: {e}")

    def batch_process(
        self,
        archive_list: List[Dict],
        recipe_path: str,
        replace_path_ids: Optional[str] = None,
        preserve_archive_format: bool = True,
        dicom_check: bool = True,
        verbose: bool = False,
    ) -> List[Dict]:
        """Process multiple archives from S3.

        Args:
            archive_list: List of dictionaries with keys:
                - input_bucket: Source S3 bucket
                - input_key: Source S3 key
                - output_bucket: Destination S3 bucket
                - output_key: Destination S3 key
            recipe_path: Path to DICOM de-identification recipe file.
            replace_path_ids: Optional path to CSV file with ID replacements.
            preserve_archive_format: Whether to preserve original archive format.
            dicom_check: Whether to validate DICOM files.
            verbose: Enable verbose logging.

        Returns:
            List of results for each archive, with same structure as
            process_and_sync return value.
        """
        results = []
        for i, archive_config in enumerate(archive_list, 1):
            logger.info(f"Processing archive {i}/{len(archive_list)}")
            try:
                result = self.process_and_sync(
                    input_bucket=archive_config["input_bucket"],
                    input_key=archive_config["input_key"],
                    output_bucket=archive_config["output_bucket"],
                    output_key=archive_config["output_key"],
                    recipe_path=recipe_path,
                    replace_path_ids=replace_path_ids,
                    preserve_archive_format=preserve_archive_format,
                    dicom_check=dicom_check,
                    verbose=verbose,
                )
                results.append(result)
            except Exception as e:
                logger.error(f"Failed to process archive {i}: {e}")
                results.append({
                    "status": "failed",
                    "error": str(e),
                    "input_key": archive_config["input_key"],
                })

        return results

    def cleanup_temp_files(self) -> None:
        """Clean up temporary files created during processing."""
        try:
            logger.debug(f"Cleaning up temporary files in {self.temp_dir}")
            if "deid_s3_" in self.temp_dir:
                shutil.rmtree(self.temp_dir)
        except Exception as e:
            logger.warning(f"Failed to cleanup temp files: {e}")
