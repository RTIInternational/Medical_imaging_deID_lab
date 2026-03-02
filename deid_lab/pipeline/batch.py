"""Pipeline orchestration for batch de-identification."""
import logging
import os
import uuid
from datetime import datetime
from pathlib import Path
from typing import List, Optional, Dict
from tqdm import tqdm

from deid_lab.recipe.parser import RecipeParser
from deid_lab.types import Recipe, JobMetadata, FileAuditLog
from deid_lab.processors.dicom import DICOMProcessor
from deid_lab.processors.nifti import NIfTIProcessor
from deid_lab.audit.logger import AuditLogger, ReportGenerator
from deid_lab.pipeline.archive_handler import ArchiveHandler, ArchiveFormat

try:
    from deid_lab.pipeline.s3_archive_handler import S3ArchiveHandler
    HAS_S3 = True
except ImportError:
    HAS_S3 = False

logger = logging.getLogger(__name__)


class BatchPipeline:
    """Orchestrate batch de-identification jobs."""

    SUPPORTED_FORMATS = {
        ".dcm": "dicom",
        ".dicom": "dicom",
        ".nii": "nifti",
        ".nii.gz": "nifti",
    }

    def __init__(
        self,
        recipe_path: str,
        enable_ocr: bool = True,
        use_gpu: bool = False,
        compression: Optional[str] = None,
        lookup_table: Optional[str] = None,
        mark_pii_mode: bool = False,
        pii_output_file: Optional[str] = None,
        custom_pii_patterns: Optional[str] = None,
        replace_path_ids: bool = False,
        preserve_archive_format: bool = True,
        aws_access_key_id: Optional[str] = None,
        aws_secret_access_key: Optional[str] = None,
        aws_region: str = "us-east-1",
    ):
        """
        Initialize batch pipeline.

        Args:
            recipe_path: Path to de-identification recipe
            enable_ocr: Enable OCR-based pixel redaction
            use_gpu: Use GPU for OCR
            compression: Compression method ('none', 'jpeg', 'jpeg2000', 'rle')
            lookup_table: Path to lookup table TSV file for PatientID/PatientName replacement
            mark_pii_mode: If True, mark PII with boxes instead of redacting
            pii_output_file: If provided, export detected PII to CSV file
            custom_pii_patterns: Path to JSON file containing custom regex PII patterns
            replace_path_ids: If True, replace patient IDs in file paths with lookup IDs
            preserve_archive_format: If True, output archives in same format as input; if False, output uncompressed
            aws_access_key_id: AWS access key ID for S3 operations (optional, uses default credential chain if not provided)
            aws_secret_access_key: AWS secret access key for S3 operations (optional)
            aws_region: AWS region for S3 operations (default: us-east-1)
        """
        self.recipe_path = recipe_path
        self.enable_ocr = enable_ocr
        self.use_gpu = use_gpu
        self.compression = compression
        self.lookup_table = lookup_table
        self.mark_pii_mode = mark_pii_mode
        self.pii_output_file = pii_output_file
        self.custom_pii_patterns = custom_pii_patterns
        self.replace_path_ids = replace_path_ids
        self.preserve_archive_format = preserve_archive_format
        
        # Load lookup table for path replacement
        self.lookup_table_dict: Dict[str, str] = {}
        if lookup_table:
            self._load_lookup_table(lookup_table)

        # Parse recipe
        parser = RecipeParser()
        self.recipe = parser.parse(recipe_path)

        # Initialize processors
        self.dicom_processor = DICOMProcessor(
            self.recipe,
            enable_ocr=enable_ocr,
            use_gpu=use_gpu,
            compression=compression,
            lookup_table=lookup_table,
            mark_pii_mode=mark_pii_mode,
            custom_pii_patterns=custom_pii_patterns,
        )
        self.nifti_processor = NIfTIProcessor(self.recipe)
        
        # Initialize S3 handler if credentials provided or boto3 available
        self.s3_handler: Optional[S3ArchiveHandler] = None
        if HAS_S3:
            try:
                self.s3_handler = S3ArchiveHandler(
                    aws_access_key_id=aws_access_key_id,
                    aws_secret_access_key=aws_secret_access_key,
                    aws_region=aws_region,
                )
                logger.info("✓ S3 handler initialized - S3 archive processing available")
            except Exception as e:
                logger.warning(f"S3 handler initialization failed: {e}. S3 archive processing will not be available.")
                self.s3_handler = None
        else:
            logger.warning("boto3 not installed - S3 archive processing unavailable. Install with: pip install boto3")
    
    def _load_lookup_table(self, lookup_table_path: str):
        """Load lookup table from TSV file for path replacement.
        
        Args:
            lookup_table_path: Path to TSV file with PatientID and LookupID columns
        """
        try:
            with open(lookup_table_path, 'r', encoding='utf-8') as f:
                lines = f.readlines()
            
            # Skip header line
            if len(lines) < 2:
                logger.warning(f"Lookup table {lookup_table_path} is empty or has no data rows")
                return
            
            for line in lines[1:]:  # Skip header
                line = line.strip()
                if not line:
                    continue
                    
                parts = line.split('\t')
                if len(parts) >= 2:
                    patient_id = parts[0].strip()
                    lookup_id = parts[1].strip()
                    self.lookup_table_dict[patient_id] = lookup_id
            
            logger.warning(f"✓ Loaded {len(self.lookup_table_dict)} entries from lookup table for path replacement")
            
        except Exception as e:
            logger.error(f"Error loading lookup table {lookup_table_path}: {e}")
            raise

    def run_job(
        self,
        input_dir: str,
        output_dir: str,
        audit_dir: Optional[str] = None,
    ) -> JobMetadata:
        """
        Run a batch de-identification job.

        Args:
            input_dir: Directory containing input files, path to archive file, or S3 URI (s3://bucket/key)
            output_dir: Directory to write de-identified files, archive output path, or S3 URI
            audit_dir: Directory to write audit logs (default: {output_dir}/audit)

        Returns:
            JobMetadata with results
        """
        # Check if input is an S3 URI
        if HAS_S3 and S3ArchiveHandler.is_s3_uri(input_dir):
            if not self.s3_handler:
                raise RuntimeError("S3 handler not initialized. Check boto3 installation and AWS credentials.")
            return self._run_s3_archive_job(input_dir, output_dir, audit_dir)
        # Check if input is a local archive file
        elif ArchiveHandler.is_archive(input_dir):
            return self._run_archive_job(input_dir, output_dir, audit_dir)
        else:
            return self._run_directory_job(input_dir, output_dir, audit_dir)

    def _run_archive_job(
        self,
        archive_path: str,
        output_path: str,
        audit_dir: Optional[str] = None,
    ) -> JobMetadata:
        """
        Run job on files within an archive.

        Args:
            archive_path: Path to ZIP or TAR archive
            output_path: Path to output archive or directory
            audit_dir: Directory to write audit logs

        Returns:
            JobMetadata with results
        """
        from deid_lab.pipeline.archive_handler import ArchiveHandler
        
        job_id = str(uuid.uuid4())[:8]
        
        # Create job metadata
        job = JobMetadata(
            job_id=job_id,
            created_at=datetime.now(),
            recipe_path=self.recipe_path,
            input_dir=archive_path,
            output_dir=output_path,
            status="running",
        )
        
        try:
            logger.info(f"Job {job_id}: Processing archive {archive_path}")
            
            # Create callback for archive processor
            def archive_processor(input_dir: str, output_dir: str):
                """Process files extracted from archive."""
                # Discover files in extracted archive
                input_files = self._discover_files(input_dir)
                job.total_files = len(input_files)
                
                if not input_files:
                    logger.warning(f"No supported files found in archive {archive_path}")
                    return
                
                # Set up audit directory
                if audit_dir:
                    os.makedirs(audit_dir, exist_ok=True)
                audit_logger = AuditLogger(audit_dir or output_dir)
                
                # Process each file
                for input_file_path in tqdm(input_files, desc=f"Job {job_id}"):
                    try:
                        audit = self._process_single_file(
                            input_file_path, input_dir, output_dir
                        )
                        if audit_dir:
                            audit_logger.log_file(audit)
                        
                        if audit.success:
                            job.processed_files += 1
                        else:
                            job.failed_files += 1
                            job.errors.extend(audit.errors)
                    except Exception as e:
                        logger.error(f"Error processing {input_file_path}: {e}")
                        job.failed_files += 1
                        job.errors.append(str(e))
            
            # Process archive
            archive_handler = ArchiveHandler()
            archive_handler.process_archive(
                archive_path=archive_path,
                output_path=output_path,
                processor_callback=archive_processor,
                preserve_format=self.preserve_archive_format,
                replace_path_ids=self.replace_path_ids,
                lookup_table_dict=self.lookup_table_dict,
            )
            
            job.status = "completed"
            logger.info(f"Job {job_id}: Archive processing complete")
            
        except Exception as e:
            logger.error(f"Job {job_id} failed: {e}")
            job.status = "failed"
            job.errors.append(str(e))
        
        return job

    def _run_s3_archive_job(
        self,
        input_s3_uri: str,
        output_s3_uri: str,
        audit_dir: Optional[str] = None,
    ) -> JobMetadata:
        """
        Run job on archive stored in S3.

        Args:
            input_s3_uri: S3 URI of input archive (e.g., s3://bucket/path/archive.tar.gz)
            output_s3_uri: S3 URI of output archive (e.g., s3://bucket/path/processed.tar.gz)
            audit_dir: Directory to write audit logs (if None, logs not saved)

        Returns:
            JobMetadata with results
        """
        job_id = str(uuid.uuid4())[:8]
        
        # Create job metadata
        job = JobMetadata(
            job_id=job_id,
            created_at=datetime.now(),
            recipe_path=self.recipe_path,
            input_dir=input_s3_uri,
            output_dir=output_s3_uri,
            status="running",
        )
        
        try:
            logger.info(f"Job {job_id}: Processing S3 archive {input_s3_uri}")
            
            # Create callback for archive processor
            def s3_archive_processor(input_dir: str, output_dir: str):
                """Process files extracted from S3 archive."""
                # Discover files in extracted archive
                input_files = self._discover_files(input_dir)
                job.total_files = len(input_files)
                
                if not input_files:
                    logger.warning(f"No supported files found in S3 archive {input_s3_uri}")
                    return
                
                # Set up audit directory
                if audit_dir:
                    os.makedirs(audit_dir, exist_ok=True)
                audit_logger = AuditLogger(audit_dir) if audit_dir else None
                
                # Process each file
                for input_file_path in tqdm(input_files, desc=f"Job {job_id}"):
                    try:
                        audit = self._process_single_file(
                            input_file_path, input_dir, output_dir
                        )
                        if audit_logger:
                            audit_logger.log_file(audit)
                        
                        if audit.success:
                            job.processed_files += 1
                        else:
                            job.failed_files += 1
                            job.errors.extend(audit.errors)
                    except Exception as e:
                        logger.error(f"Error processing {input_file_path}: {e}")
                        job.failed_files += 1
                        job.errors.append(str(e))
                
                # Log job if audit directory exists
                if audit_logger:
                    audit_logger.log_job(job)
            
            # Process archive via S3 handler
            s3_result = self.s3_handler.process_archive(
                input_s3_uri=input_s3_uri,
                output_s3_uri=output_s3_uri,
                callback=s3_archive_processor,
                replace_path_ids=self.replace_path_ids,
                lookup_table_dict=self.lookup_table_dict,
                preserve_archive_format=self.preserve_archive_format,
            )
            
            # Update job with S3 result details
            job.processed_files = s3_result.get("processed_files", 0)
            job.status = "completed"
            logger.info(
                f"Job {job_id}: S3 archive processing complete. "
                f"Processed {job.processed_files}/{job.total_files} files. "
                f"Output: {output_s3_uri}"
            )
            
        except Exception as e:
            logger.error(f"Job {job_id} failed: {e}")
            job.status = "failed"
            job.errors.append(str(e))
        
        return job

    def _run_directory_job(
        self,
        input_dir: str,
        output_dir: str,
        audit_dir: Optional[str] = None,
    ) -> JobMetadata:
        """
        Run a batch de-identification job on a directory.

        Args:
            input_dir: Directory containing input files
            output_dir: Directory to write de-identified files
            audit_dir: Directory to write audit logs (default: {output_dir}/audit)

        Returns:
            JobMetadata with results
        """
        # Setup
        job_id = str(uuid.uuid4())[:8]
        if audit_dir is None:
            audit_dir = os.path.join(output_dir, "audit")

        Path(output_dir).mkdir(parents=True, exist_ok=True)
        Path(audit_dir).mkdir(parents=True, exist_ok=True)

        # Create job metadata
        job = JobMetadata(
            job_id=job_id,
            created_at=datetime.now(),
            recipe_path=self.recipe_path,
            input_dir=input_dir,
            output_dir=output_dir,
            status="running",
        )

        audit_logger = AuditLogger(audit_dir)

        try:
            # Discover input files
            input_files = self._discover_files(input_dir)
            job.total_files = len(input_files)

            if not input_files:
                logger.warning(f"No supported files found in {input_dir}")
                job.status = "completed"
                return job

            logger.info(f"Job {job_id}: Processing {job.total_files} files")

            # Process each file
            for input_path in tqdm(input_files, desc=f"Job {job_id}"):
                try:
                    audit = self._process_single_file(
                        input_path, input_dir, output_dir
                    )
                    audit_logger.log_file(audit)

                    if audit.success:
                        job.processed_files += 1
                    else:
                        job.failed_files += 1
                        job.errors.extend(audit.errors)

                except Exception as e:
                    logger.error(f"Error processing {input_path}: {e}")
                    job.failed_files += 1
                    job.errors.append(str(e))

            job.status = "completed"
            audit_logger.log_job(job)

            # Generate report
            self._generate_job_report(audit_dir, job_id)
            
            # Export detected PII if marking mode is enabled
            if self.mark_pii_mode and self.pii_output_file:
                self._export_detected_pii(audit_dir, self.pii_output_file)

        except Exception as e:
            logger.error(f"Job {job_id} failed: {e}")
            job.status = "failed"
            job.errors.append(str(e))
            audit_logger.log_job(job)

        return job

    def run(
        self,
        input_path: str = "./input",
        output_path: str = "./output",
        audit_dir: Optional[str] = None,
    ) -> JobMetadata:
        """
        Convenience method to run jobs (wraps run_job).
        
        Args:
            input_path: Directory or archive file to process
            output_path: Directory or archive file for output
            audit_dir: Directory for audit logs
            
        Returns:
            JobMetadata with results
        """
        return self.run_job(input_path, output_path, audit_dir)

    def _discover_files(self, input_dir: str) -> List[str]:
        """Discover supported input files in directory."""
        files = []

        for root, dirs, filenames in os.walk(input_dir):
            for filename in filenames:
                file_path = os.path.join(root, filename)
                ext = Path(filename).suffix.lower()

                # Check for .nii.gz
                if filename.endswith(".nii.gz"):
                    files.append(file_path)
                elif ext in self.SUPPORTED_FORMATS:
                    files.append(file_path)

        return files
    
    def _replace_ids_in_path(self, relative_path: str) -> str:
        """Replace IDs in file path with lookup IDs.
        
        Iterates through each component of the path and replaces any that match
        keys in the lookup table with their corresponding lookup IDs.
        
        Args:
            relative_path: Relative path like 'folder/12345/file.dcm'
        
        Returns:
            Path with IDs replaced like 'folder/XXXXX/file.dcm'
        """
        path_parts = relative_path.split(os.sep)
        replaced_parts = []
        
        for part in path_parts:
            # Check if this part is a key in the lookup table
            if part in self.lookup_table_dict:
                lookup_id = self.lookup_table_dict[part]
                replaced_parts.append(lookup_id)
                logger.debug(f"Replaced path component '{part}' with '{lookup_id}'")
            else:
                replaced_parts.append(part)
        
        return os.sep.join(replaced_parts)

    def _process_single_file(
        self, input_path: str, input_root: str, output_dir: str
    ) -> FileAuditLog:
        """Process a single file."""
        relative_path = os.path.relpath(input_path, start=input_root)
        
        # Replace IDs in path using lookup table
        if self.lookup_table_dict:
            relative_path = self._replace_ids_in_path(relative_path)
        
        output_path = os.path.normpath(os.path.join(output_dir, relative_path))

        # Ensure output directory structure
        os.makedirs(os.path.dirname(output_path), exist_ok=True)

        # Determine file type
        if input_path.endswith(".nii.gz"):
            file_type = "nifti"
        else:
            ext = Path(input_path).suffix.lower()
            file_type = self.SUPPORTED_FORMATS.get(ext, "unknown")

        # Process
        if file_type == "dicom":
            audit = self.dicom_processor.process_file(input_path, output_path)
        elif file_type == "nifti":
            audit = self.nifti_processor.process_file(input_path, output_path)
        else:
            logger.warning(f"Unsupported file type: {input_path}")
            audit = FileAuditLog(
                file_path=input_path,
                file_type="unknown",
                input_hash="",
                output_hash="",
                errors=["Unsupported file type"],
                success=False,
            )

        return audit

    def _generate_job_report(self, audit_dir: str, job_id: str):
        """Generate job report."""
        report_gen = ReportGenerator(audit_dir)

        # CSV report
        csv_path = os.path.join(audit_dir, f"{job_id}_report.csv")
        report_gen.generate_csv_report(csv_path)

        # Summary
        summary = report_gen.generate_summary()
        logger.info(f"Job {job_id} summary: {summary}")

    def _export_detected_pii(self, audit_dir: str, output_file: str):
        """Export all detected PII to a CSV file.
        
        Args:
            audit_dir: Directory containing audit.jsonl file
            output_file: Path to output CSV file
        """
        import json
        import csv
        
        audit_jsonl = os.path.join(audit_dir, "audit.jsonl")
        if not os.path.exists(audit_jsonl):
            logger.warning(f"Audit file not found: {audit_jsonl}")
            return
        
        pii_records = []
        
        try:
            with open(audit_jsonl, 'r') as f:
                for line in f:
                    try:
                        entry = json.loads(line)
                        if entry.get('detected_pii'):
                            for pii in entry['detected_pii']:
                                record = {
                                    'filename': os.path.basename(entry.get('file_path', 'unknown')),
                                    'filepath': entry.get('file_path', ''),
                                    'frame': pii.get('frame', 0),
                                    'pii_type': pii.get('pii_type', 'unknown'),
                                    'detected_text': pii.get('text', ''),
                                    'x': pii.get('x', ''),
                                    'y': pii.get('y', ''),
                                    'width': pii.get('width', ''),
                                    'height': pii.get('height', ''),
                                }
                                pii_records.append(record)
                    except json.JSONDecodeError:
                        continue
            
            # Write to CSV
            if pii_records:
                output_dir = os.path.dirname(output_file)
                if output_dir:
                    os.makedirs(output_dir, exist_ok=True)

                with open(output_file, 'w', newline='', encoding='utf-8') as f:
                    fieldnames = ['filename', 'filepath', 'frame', 'pii_type', 'detected_text', 'x', 'y', 'width', 'height']
                    writer = csv.DictWriter(f, fieldnames=fieldnames)
                    writer.writeheader()
                    writer.writerows(pii_records)
                
                logger.info(f"✓ Exported {len(pii_records)} detected PII entries to {output_file}")
            else:
                logger.info("No PII detected in any files")
                
        except Exception as e:
            logger.error(f"Error exporting detected PII: {e}")

