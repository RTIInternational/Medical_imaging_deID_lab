"""Pipeline orchestration for batch de-identification."""
from __future__ import annotations

import logging
import os
import queue
import threading
import tempfile
import shutil
import uuid
from concurrent.futures import ThreadPoolExecutor, as_completed, Future
from dataclasses import dataclass
from typing import BinaryIO, Dict, List, Optional, Union
from datetime import datetime
from pathlib import Path

import pydicom

from deid_lab.recipe.parser import RecipeParser
from deid_lab.types import FillColor, JobMetadata, FileAuditLog
from deid_lab.ids import require_usable_table, resolve_ids, rewrite_for
from deid_lab.observer import RunProgress, resolve as resolve_observer
from deid_lab.processors.dicom import DICOMProcessor
from deid_lab.processors.nifti import NIfTIProcessor
from deid_lab.audit.logger import AuditLogger, ReportGenerator
from deid_lab.pipeline.archive_handler import ArchiveHandler, ArchiveFormat
from deid_lab.utils.dicom_detection import is_dicom_file as _is_dicom_file_util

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
        ".ima": "dicom",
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
        detect_all_text: bool = False,
        bounding_box_rules: Optional[str] = None,
        ocr_all_frames: bool = False,
        smart_frame_sampling: bool = False,
        smart_sampling_config: Optional[dict] = None,
        match_patient_tags: bool = False,
        fuzzy_lookup: bool = False,
        skip_unmatched: bool = False,
        replace_header_ids: bool = True,
        enhanced_small_text: bool = False,
        ocr_enhanced_config: Optional[dict] = None,
        use_gliner: bool = True,
        use_builtin_patterns: bool = True,
        fill_color: FillColor = FillColor.WHITE,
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
            replace_path_ids: If True, replace patient IDs in file paths with
                lookup IDs.  Independent of replace_header_ids: either can be
                set without the other, and neither affects whether a file is
                matched or skipped.  See deid_lab.ids.
            replace_header_ids: If True (the default, and the previous
                behaviour), write the lookup value into PatientID and
                PatientName on a match.  With both this and replace_path_ids
                False the table is a cohort filter only -- matching and
                skip_unmatched still apply, no ID is rewritten.
            preserve_archive_format: If True, output archives in same format as input; if False, output uncompressed
            aws_access_key_id: AWS access key ID for S3 operations (optional, uses default credential chain if not provided)
            aws_secret_access_key: AWS secret access key for S3 operations (optional)
            aws_region: AWS region for S3 operations (default: us-east-1)
            enhanced_small_text: Request the two-pass small-text OCR path for
                burned-in text near the OCR resolution floor (~10px tall).
                Requires ocr_enhanced_config as well -- either argument alone
                leaves the standard path in place and logs a warning.
            ocr_enhanced_config: Settings for the enhanced path. See
                deid_lab.redaction.ocr_pii.TESTED_SMALL_TEXT_CONFIG for a
                calibrated set.
            use_gliner: Load and use GLiNER for PII detection. False gives a
                purely regex-driven run and skips the model load entirely.
            use_builtin_patterns: Use the built-in regex set. False relies
                solely on custom_pii_patterns.
            fill_color: Redaction box colour -- FillColor.WHITE (default,
                matching previous behaviour) or FillColor.BLACK. Resolved per
                image, so it renders correctly on MONOCHROME1, MONOCHROME2,
                RGB and YBR at any dtype and BitsStored.
            detect_all_text: If True, record ALL OCR-detected text (not just PII)
                in audit logs and CSV exports.  Works in both scan and redact modes.
            fuzzy_lookup: If True, enable partial/substring matching when
                looking up PatientID against the lookup table.  Also applies
                to path component replacement when replace_path_ids is True.
            skip_unmatched: If True, skip files whose PatientID is not
                found in the lookup table.  Skipped files will not be
                pixel-processed or written to output.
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
        self.detect_all_text = detect_all_text
        self.ocr_all_frames = ocr_all_frames
        self.smart_frame_sampling = smart_frame_sampling
        self.smart_sampling_config = smart_sampling_config
        self.bounding_box_rules = bounding_box_rules
        self.fuzzy_lookup = fuzzy_lookup
        self.skip_unmatched = skip_unmatched
        self.replace_header_ids = replace_header_ids
        
        # Load lookup table for path replacement
        self.lookup_table_dict: Dict[str, str] = {}
        if lookup_table:
            self._load_lookup_table(lookup_table)
            # A supplied-but-empty table would otherwise be indistinguishable
            # from no table, and every ID would pass through unblinded.
            require_usable_table(self.lookup_table_dict, lookup_table)

        # Parse recipe
        parser = RecipeParser()
        self.recipe = parser.parse(recipe_path)

        # Initialize processors
        self.dicom_processor = DICOMProcessor(
            self.recipe,
            enable_ocr=enable_ocr,
            use_gpu=use_gpu,
            compression=compression,
            # Always the parsed dict, never the path: require_usable_table
            # guarantees it is non-empty whenever a table was supplied, so the
            # old fallback that had the processor re-read the same file is
            # unreachable.
            lookup_table_dict=self.lookup_table_dict or None,
            mark_pii_mode=mark_pii_mode,
            custom_pii_patterns=custom_pii_patterns,
            detect_all_text=detect_all_text,
            ocr_all_frames=ocr_all_frames,
            smart_frame_sampling=smart_frame_sampling,
            smart_sampling_config=smart_sampling_config,
            match_patient_tags=match_patient_tags,
            bounding_box_rules_path=bounding_box_rules,
            fuzzy_lookup=fuzzy_lookup,
            skip_unmatched=skip_unmatched,
            replace_header_ids=replace_header_ids,
            enhanced_small_text=enhanced_small_text,
            ocr_enhanced_config=ocr_enhanced_config,
            use_gliner=use_gliner,
            use_builtin_patterns=use_builtin_patterns,
            fill_color=fill_color,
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
        """Load lookup table from a CSV or TSV file for path replacement.

        Auto-detects the delimiter. Uses the first column as the original
        PatientID and the second column as the replacement/lookup ID.

        Args:
            lookup_table_path: Path to CSV or TSV file (header row required).
        """
        import csv as _csv

        try:
            with open(lookup_table_path, 'r', encoding='utf-8-sig') as f:
                sample = f.read(4096)

            try:
                dialect = _csv.Sniffer().sniff(sample, delimiters='\t,;|')
            except _csv.Error:
                dialect = None

            with open(lookup_table_path, 'r', encoding='utf-8-sig', newline='') as f:
                if dialect:
                    reader = _csv.DictReader(f, dialect=dialect)
                else:
                    delimiter = '\t' if '\t' in sample else ','
                    reader = _csv.DictReader(f, delimiter=delimiter)

                fieldnames = reader.fieldnames or []
                if len(fieldnames) < 2:
                    logger.warning(
                        f"Lookup table {lookup_table_path} has fewer than 2 columns"
                    )
                    return

                id_col = fieldnames[0]
                mapped_col = fieldnames[1]

                logger.info(
                    f"Lookup table (path replacement): using '{id_col}' -> '{mapped_col}'"
                )

                for row in reader:
                    patient_id = (row.get(id_col) or "").strip()
                    lookup_id = (row.get(mapped_col) or "").strip()
                    if patient_id:
                        self.lookup_table_dict[patient_id] = lookup_id

            logger.info(
                f"✓ Loaded {len(self.lookup_table_dict)} entries from lookup table for path replacement"
            )

        except Exception as e:
            logger.error(f"Error loading lookup table {lookup_table_path}: {e}")
            raise

    def run_job(
        self,
        input_dir: str,
        output_dir: str,
        audit_dir: Optional[str] = None,
        observer: Optional[object] = None,
    ) -> JobMetadata:
        """
        Run a batch de-identification job.

        Args:
            input_dir: Directory containing input files, path to archive file, or S3 URI (s3://bucket/key)
            output_dir: Directory to write de-identified files, archive output path, or S3 URI
            audit_dir: Directory to write audit logs (default: {output_dir}/audit)
            observer: Anything implementing
                :class:`deid_lab.observer.RunObserver`, told as the run
                proceeds.  ``None`` keeps the terminal progress bar this
                method has always shown; pass
                :class:`~deid_lab.observer.NullObserver` for silence.
                Whatever is passed is wrapped so that a renderer which
                raises cannot fail the job.

        Returns:
            JobMetadata with results
        """
        # Not normalised here: each job method does it, because they are also
        # reachable directly and one resolution per path is easier to reason
        # about than two that happen to be idempotent.
        # Check if input is an S3 URI
        if HAS_S3 and S3ArchiveHandler.is_s3_uri(input_dir):
            if not self.s3_handler:
                raise RuntimeError("S3 handler not initialized. Check boto3 installation and AWS credentials.")
            return self._run_s3_archive_job(input_dir, output_dir, audit_dir,
                                            observer)
        # Check if input is a local archive file
        elif ArchiveHandler.is_archive(input_dir):
            return self._run_archive_job(input_dir, output_dir, audit_dir,
                                         observer)
        else:
            return self._run_directory_job(input_dir, output_dir, audit_dir,
                                           observer)

    def _run_archive_job(
        self,
        archive_path: str,
        output_path: str,
        audit_dir: Optional[str] = None,
        observer: Optional[object] = None,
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
        # Normalised here rather than trusting run_job:
        # the archive handlers call back into these and
        # tests drive them directly. resolve() is idempotent.
        watcher = resolve_observer(observer)
        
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
                progress = RunProgress(watcher, input_files,
                                       label=f"Job {job_id}")
                try:
                    for _i, input_file_path in progress:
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
                            progress.done(success=audit.success)
                        except Exception as e:
                            logger.error(
                                f"Error processing {input_file_path}: {e}")
                            job.failed_files += 1
                            job.errors.append(str(e))
                            progress.done(success=False)
                finally:
                    progress.finish()
            
            # Process archive
            archive_handler = ArchiveHandler()
            archive_handler.process_archive(
                archive_path=archive_path,
                output_path=output_path,
                processor_callback=archive_processor,
                preserve_format=self.preserve_archive_format,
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
        observer: Optional[object] = None,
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
        # Normalised here rather than trusting run_job:
        # the archive handlers call back into these and
        # tests drive them directly. resolve() is idempotent.
        watcher = resolve_observer(observer)
        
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
                progress = RunProgress(watcher, input_files,
                                       label=f"Job {job_id}")
                try:
                    for _i, input_file_path in progress:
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
                            progress.done(success=audit.success)
                        except Exception as e:
                            logger.error(
                                f"Error processing {input_file_path}: {e}")
                            job.failed_files += 1
                            job.errors.append(str(e))
                            progress.done(success=False)
                finally:
                    progress.finish()
                
                # Log job if audit directory exists
                if audit_logger:
                    audit_logger.log_job(job)
            
            # Process archive via S3 handler
            s3_result = self.s3_handler.process_archive(
                input_s3_uri=input_s3_uri,
                output_s3_uri=output_s3_uri,
                callback=s3_archive_processor,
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
        observer: Optional[object] = None,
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
        # Normalised here rather than trusting run_job:
        # the archive handlers call back into these and
        # tests drive them directly. resolve() is idempotent.
        watcher = resolve_observer(observer)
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
            progress = RunProgress(watcher, input_files,
                                   label=f"Job {job_id}")
            try:
                for _i, input_path in progress:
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
                        progress.done(success=audit.success)

                    except Exception as e:
                        logger.error(f"Error processing {input_path}: {e}")
                        job.failed_files += 1
                        job.errors.append(str(e))
                        progress.done(success=False)
            finally:
                progress.finish()

            job.status = "completed"
            audit_logger.log_job(job)

            # Generate report
            self._generate_job_report(audit_dir, job_id)
            
            # Export detected PII / text to CSV
            if self.pii_output_file:
                self._export_detected_pii(
                    audit_dir, self.pii_output_file, include_all_text=self.detect_all_text
                )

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
                # NIfTI files
                if filename.endswith(".nii.gz"):
                    files.append(file_path)
                elif Path(filename).suffix.lower() == ".nii":
                    files.append(file_path)
                # DICOM files (extension, UID-style name, or magic bytes)
                elif _is_dicom_file_util(file_path, probe_content=True):
                    files.append(file_path)
        return files
    
    @staticmethod
    def _peek_patient_id(source: Union[str, BinaryIO]) -> Optional[str]:
        """Read just the PatientID, without decoding pixels.

        The output location depends on the ID, and the ID is only knowable by
        opening the file -- so one of the two has to happen first.  This is
        the cheap half: ``stop_before_pixels`` means the header alone is read,
        and the result feeds the same pure resolver the processor uses, so
        both arrive at the same decision without either being plumbed into the
        other.

        *source* is a local path or an already-open binary stream.  The stream
        form is what lets the S3 surface reuse this: there the bytes are
        already in memory, so ``BytesIO(data)`` peeks without a second GET and
        without either surface growing its own copy of the reasoning above.

        Returns None when the file cannot be read at all, leaving resolution
        to fall back on the path.  The processor reads the file properly a
        moment later and reports the real failure.
        """
        try:
            dcm = pydicom.dcmread(
                source,
                force=True,
                stop_before_pixels=True,
                specific_tags=["PatientID"],
            )
        except Exception as e:
            logger.debug("Could not peek PatientID in %s: %s", source, e)
            return None
        value = getattr(dcm, "PatientID", None)
        return str(value) if value else None

    def _process_single_file(
        self, input_path: str, input_root: str, output_dir: str
    ) -> FileAuditLog:
        """Process a single file."""
        relative_path = os.path.relpath(input_path, start=input_root)

        # Determine file type
        if input_path.endswith(".nii.gz"):
            file_type = "nifti"
        else:
            ext = Path(input_path).suffix.lower()
            file_type = self.SUPPORTED_FORMATS.get(ext)
            if file_type is None:
                # Check if it's a DICOM file by name pattern or magic bytes
                if _is_dicom_file_util(input_path, probe_content=True):
                    file_type = "dicom"
                else:
                    file_type = "unknown"

        # Resolve the patient ID before choosing where the output goes, so a
        # header/path disagreement lands the file under the header's blinded
        # ID rather than under the folder that named someone else.  Only DICOM
        # has a header to consult; for anything else the path is all there is,
        # which is what the old code assumed for every file.
        header_id = (
            self._peek_patient_id(input_path) if file_type == "dicom" else None
        )
        resolution = resolve_ids(
            header_id,
            relative_path,
            self.lookup_table_dict,
            fuzzy=self.fuzzy_lookup,
            replace_header_ids=self.replace_header_ids,
            replace_path_ids=self.replace_path_ids,
            skip_unmatched=self.skip_unmatched,
        )
        relative_path = rewrite_for(
            resolution, relative_path, self.lookup_table_dict,
            fuzzy=self.fuzzy_lookup,
        )
        output_path = os.path.normpath(os.path.join(output_dir, relative_path))

        # Ensure output directory structure, unless nothing will be written
        # there.  Skips now include whole-run cases -- rule 0, and rule 7 --
        # and pre-creating the tree for those leaves an output directory full
        # of empty folders that looks like a successful run.
        if not resolution.skip:
            parent = os.path.dirname(output_path)
            if parent:
                os.makedirs(parent, exist_ok=True)

        # Process.  The processor is handed the *input* relative path, not the
        # rewritten one, so that it resolves the same ID this method did.
        if file_type == "dicom":
            audit = self.dicom_processor.process_file(
                input_path, output_path,
                source_path=os.path.relpath(input_path, start=input_root),
            )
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

        self._warn_on_resolution_divergence(resolution, audit, output_path)
        return audit

    @staticmethod
    def _warn_on_resolution_divergence(
        resolution, audit: FileAuditLog, output_path: str
    ) -> None:
        """Check that the peek and the processor reached the same decision.

        They resolve the same pure function over the same table and the same
        source path, so they agree unless the peek could not read the header
        the processor then read -- a file whose PatientID sits past whatever
        made the peek give up.  When that happens the output was *placed* by
        one decision and the header *blinded* by another, which is worth a
        line in the log because nothing else would show it.

        Not an error: the file is de-identified either way, and the processor's
        decision is the authoritative one for the header.  What can be wrong is
        the folder it landed in.
        """
        recorded = (audit.id_resolution or {}).get("rule")
        if not recorded or recorded == resolution.rule.name:
            return
        logger.warning(
            "ID resolution disagreed for %s: the output path was chosen by "
            "rule %s but the header was decided by rule %s. The file is at "
            "%s; its folder may not match its blinded ID.",
            audit.file_path, resolution.rule.name, recorded, output_path,
        )

    def process_dicom_bytes(
        self,
        data: bytes,
        file_label: str,
        output_path: str | None = None,
        *,
        source_path: str | None = None,
    ) -> tuple:
        """Process a single DICOM from raw bytes (e.g. streamed from S3).

        Delegates to ``DICOMProcessor.process_bytes()``.  When
        ``pii_output_file`` is configured, detected text / PII is
        appended to the CSV after each file so that partial results
        survive crashes.

        Args:
            data: Raw DICOM file content.
            file_label: Identifier for audit/logging (e.g. S3 key).
            output_path: Optional path to persist the processed file.
            source_path: Path used for patient-ID resolution -- the path
                relative to the input root or S3 prefix.  Not defaulted from
                *file_label*; see :meth:`DICOMProcessor.process_bytes` for why
                a label must not be read as a path.

        Returns:
            ``(FileAuditLog, bytes | None)``
        """
        audit, output_bytes = self.dicom_processor.process_bytes(
            data, file_label, output_path, source_path=source_path
        )

        # Incrementally append detected text/PII to CSV
        if self.pii_output_file:
            self._append_audit_to_csv(audit)

        return audit, output_bytes

    def _generate_job_report(self, audit_dir: str, job_id: str):
        """Generate job report."""
        report_gen = ReportGenerator(audit_dir)

        # CSV report
        csv_path = os.path.join(audit_dir, f"{job_id}_report.csv")
        report_gen.generate_csv_report(csv_path)

        # Summary
        summary = report_gen.generate_summary()
        logger.info(f"Job {job_id} summary: {summary}")

    def _append_audit_to_csv(self, audit: FileAuditLog):
        """Append detected text/PII from a single audit to the CSV file.

        Creates the file with a header on the first call; subsequent
        calls append rows without rewriting the header.
        """
        import csv

        records: list[dict] = []
        file_basename = os.path.basename(audit.file_path)

        if self.detect_all_text and audit.detected_text:
            for te in audit.detected_text:
                records.append({
                    'filename': file_basename,
                    'filepath': audit.file_path,
                    'frame': te.get('frame', 0),
                    'is_pii': te.get('is_pii', False),
                    'pii_type': te.get('pii_type') or '',
                    'detected_text': te.get('text', ''),
                    'x': te.get('x', ''),
                    'y': te.get('y', ''),
                    'width': te.get('width', ''),
                    'height': te.get('height', ''),
                })
        elif audit.detected_pii:
            for pii in audit.detected_pii:
                records.append({
                    'filename': file_basename,
                    'filepath': audit.file_path,
                    'frame': pii.get('frame', 0),
                    'is_pii': True,
                    'pii_type': pii.get('pii_type', 'unknown'),
                    'detected_text': pii.get('text', ''),
                    'x': pii.get('x', ''),
                    'y': pii.get('y', ''),
                    'width': pii.get('width', ''),
                    'height': pii.get('height', ''),
                })

        if not records:
            return

        fieldnames = [
            'filename', 'filepath', 'frame', 'is_pii',
            'pii_type', 'detected_text', 'x', 'y', 'width', 'height',
        ]

        try:
            write_header = not os.path.exists(self.pii_output_file)
            output_dir = os.path.dirname(self.pii_output_file)
            if output_dir:
                os.makedirs(output_dir, exist_ok=True)

            with open(self.pii_output_file, 'a', newline='', encoding='utf-8') as f:
                writer = csv.DictWriter(f, fieldnames=fieldnames)
                if write_header:
                    writer.writeheader()
                writer.writerows(records)
        except Exception as e:
            logger.warning(f"Could not append to CSV {self.pii_output_file}: {e}")

    def _export_detected_pii(
        self,
        audit_dir: str,
        output_file: str,
        include_all_text: bool = False,
    ):
        """Export detected PII (or all OCR text) to a CSV file.
        
        Args:
            audit_dir: Directory containing audit.jsonl file
            output_file: Path to output CSV file
            include_all_text: If True, export ALL detected text (from the
                ``detected_text`` audit field) instead of only PII.
        """
        import json
        import csv
        
        audit_jsonl = os.path.join(audit_dir, "audit.jsonl")
        if not os.path.exists(audit_jsonl):
            logger.warning(f"Audit file not found: {audit_jsonl}")
            return
        
        records: list[dict] = []
        
        try:
            with open(audit_jsonl, 'r') as f:
                for line in f:
                    try:
                        entry = json.loads(line)
                        file_basename = os.path.basename(entry.get('file_path', 'unknown'))
                        file_path = entry.get('file_path', '')

                        if include_all_text and entry.get('detected_text'):
                            # Export every OCR text box (PII and non-PII)
                            for text_entry in entry['detected_text']:
                                records.append({
                                    'filename': file_basename,
                                    'filepath': file_path,
                                    'frame': text_entry.get('frame', 0),
                                    'is_pii': text_entry.get('is_pii', False),
                                    'pii_type': text_entry.get('pii_type') or '',
                                    'detected_text': text_entry.get('text', ''),
                                    'x': text_entry.get('x', ''),
                                    'y': text_entry.get('y', ''),
                                    'width': text_entry.get('width', ''),
                                    'height': text_entry.get('height', ''),
                                })
                        elif entry.get('detected_pii'):
                            # Export PII-only records
                            for pii in entry['detected_pii']:
                                records.append({
                                    'filename': file_basename,
                                    'filepath': file_path,
                                    'frame': pii.get('frame', 0),
                                    'is_pii': True,
                                    'pii_type': pii.get('pii_type', 'unknown'),
                                    'detected_text': pii.get('text', ''),
                                    'x': pii.get('x', ''),
                                    'y': pii.get('y', ''),
                                    'width': pii.get('width', ''),
                                    'height': pii.get('height', ''),
                                })
                    except json.JSONDecodeError:
                        continue
            
            # Write to CSV
            if records:
                output_dir_path = os.path.dirname(output_file)
                if output_dir_path:
                    os.makedirs(output_dir_path, exist_ok=True)

                fieldnames = [
                    'filename', 'filepath', 'frame', 'is_pii',
                    'pii_type', 'detected_text', 'x', 'y', 'width', 'height',
                ]
                with open(output_file, 'w', newline='', encoding='utf-8') as f:
                    writer = csv.DictWriter(f, fieldnames=fieldnames)
                    writer.writeheader()
                    writer.writerows(records)
                
                label = "text" if include_all_text else "PII"
                logger.info(f"✓ Exported {len(records)} detected {label} entries to {output_file}")
            else:
                logger.info("No text detected in any files")
                
        except Exception as e:
            logger.error(f"Error exporting detected text/PII: {e}")


# ═══════════════════════════════════════════════════════════════════════════════
# PARALLEL S3 PIPELINE — pipeline-parallel archive processing
# ═══════════════════════════════════════════════════════════════════════════════

@dataclass
class ArchiveResult:
    """Result of processing a single S3 archive."""

    input_uri: str
    output_prefix: str = ""
    files_processed: int = 0
    files_uploaded: int = 0
    status: str = "pending"  # pending | downloading | processing | uploading | success | failed
    error: str | None = None
    processing_time_sec: float = 0.0


class ParallelS3Pipeline:
    """Process multiple S3 archives with overlapping I/O and sequential inference.

    Architecture
    ────────────
    Neither GLiNER (PyTorch) nor PaddleOCR (PaddlePaddle) is thread-safe —
    concurrent ``predict_entities()`` or ``ocr()`` calls on the same instance
    corrupt internal state and cause segfaults.

    This class uses **pipeline parallelism** to maximise throughput while
    keeping inference sequential and memory-safe:

    ┌─────────┐  download   ┌──────────┐  process   ┌──────────┐  upload
    │ Archive │ ──────────► │  Ready   │ ─────────► │  Done    │ ────────►  S3
    │  Queue  │  (workers)  │  Queue   │  (main)    │  Queue   │ (workers)
    └─────────┘             └──────────┘            └──────────┘

    * **Download phase** — ``io_workers`` threads download & extract archives
      from S3 concurrently.  Each finished archive is placed on a bounded
      queue so at most ``max_prefetch`` archives sit in memory at once.
    * **Process phase**  — the main thread pulls one archive at a time from
      the ready queue, runs ``BatchPipeline.run_job()`` on it (which uses
      the single shared OCREngine + PIIDetector), then puts the result on
      the upload queue.
    * **Upload phase**   — ``io_workers`` threads upload processed files back
      to S3 concurrently and clean up temp dirs.

    Because download₍ₙ₊₁₎ overlaps with process₍ₙ₎ which overlaps with
    upload₍ₙ₋₁₎, network latency is almost entirely hidden.

    Parameters
    ──────────
    pipeline : BatchPipeline
        A pre-initialised pipeline (models already loaded).
    io_workers : int
        Number of threads for S3 download/upload (default 3).
    max_prefetch : int
        Max archives downloaded ahead of the processing thread (default 2).
    """

    def __init__(
        self,
        pipeline: BatchPipeline,
        io_workers: int = 3,
        max_prefetch: int = 2,
    ):
        self.pipeline = pipeline
        self.io_workers = io_workers
        self.max_prefetch = max_prefetch

        if not pipeline.s3_handler:
            raise RuntimeError(
                "BatchPipeline must have an S3 handler initialised. "
                "Pass aws_access_key_id / aws_secret_access_key when "
                "creating the BatchPipeline, or ensure boto3 + valid "
                "credentials are available."
            )
        self._s3 = pipeline.s3_handler

    # ── public API ──────────────────────────────────────────────────────────

    def process_archives(
        self,
        archive_pairs: list[tuple[str, str]],
        upload_individual_files: bool = True,
        progress: bool = True,
        observer: Optional[object] = None,
    ) -> list[ArchiveResult]:
        """Process multiple S3 archives with overlapping I/O.

        Args:
            archive_pairs:
                List of ``(input_s3_uri, output_s3_prefix)`` tuples.
                *input_s3_uri*  — full S3 URI of the archive
                    (e.g. ``s3://bucket/raw/study_001.zip``).
                *output_s3_prefix* — S3 prefix under which processed files
                    are uploaded (e.g. ``s3://bucket/processed/``).  The
                    archive stem is appended automatically as a sub-folder.
            upload_individual_files:
                If True (default), upload each processed file individually
                under ``output_prefix/archive_name/…``.
                If False, re-archive the output and upload as a single
                archive file.
            progress:
                Show the default terminal progress bar (default True).
                Ignored when *observer* is given.
            observer:
                Anything implementing
                :class:`deid_lab.observer.RunObserver`.  Units here are
                *archives*, not files.

        Returns:
            List of ``ArchiveResult``, one per input archive.
        """
        results: list[ArchiveResult] = []
        ready_q: queue.Queue[_ReadyArchive | None] = queue.Queue(
            maxsize=self.max_prefetch
        )

        # ── Download thread(s) ──────────────────────────────────────────
        download_exc: list[Exception] = []

        def _download_worker():
            """Download + extract archives and enqueue them."""
            try:
                with ThreadPoolExecutor(
                    max_workers=self.io_workers,
                    thread_name_prefix="dl",
                ) as pool:
                    futures: dict[Future, tuple[str, str]] = {}
                    for inp, out in archive_pairs:
                        fut = pool.submit(self._download_and_extract, inp)
                        futures[fut] = (inp, out)

                    for fut in as_completed(futures):
                        inp, out = futures[fut]
                        try:
                            tmp_dir, extract_dir = fut.result()
                            ready_q.put(
                                _ReadyArchive(inp, out, tmp_dir, extract_dir)
                            )
                        except Exception as exc:
                            logger.error("Download failed for %s: %s", inp, exc)
                            ready_q.put(
                                _ReadyArchive(
                                    inp, out, None, None, error=str(exc)
                                )
                            )
            except Exception as exc:
                download_exc.append(exc)
            finally:
                ready_q.put(None)  # sentinel

        dl_thread = threading.Thread(
            target=_download_worker, daemon=True, name="dl-dispatcher"
        )
        dl_thread.start()

        # ── Upload pool ─────────────────────────────────────────────────
        upload_pool = ThreadPoolExecutor(
            max_workers=self.io_workers,
            thread_name_prefix="ul",
        )
        upload_futures: list[Future] = []

        # ── Process loop (main thread — sequential inference) ───────────
        watcher = resolve_observer(observer, label="Archives",
                                   progress=progress)
        watcher.on_run_start(total=len(archive_pairs), label="Archives")
        started = datetime.now()
        finished = failed_count = 0
        try:
            while True:
                item = ready_q.get()
                if item is None:
                    break  # all downloads done

                result = ArchiveResult(input_uri=item.input_uri)
                t0 = datetime.now()

                if item.error:
                    result.status = "failed"
                    result.error = item.error
                    results.append(result)
                    finished += 1
                    failed_count += 1
                    watcher.on_file_done(
                        index=finished, total=len(archive_pairs),
                        path=item.input_uri, success=False)
                    continue

                try:
                    # Phase 2 — sequential inference (main thread)
                    result.status = "processing"
                    output_dir = os.path.join(item.tmp_dir, "processed")
                    job = self.pipeline.run_job(
                        input_dir=item.extract_dir,
                        output_dir=output_dir,
                    )
                    result.files_processed = job.processed_files

                    if job.status == "failed":
                        raise RuntimeError(
                            "; ".join(job.errors) or "pipeline run_job failed"
                        )

                    # Phase 3 — upload in background
                    result.status = "uploading"
                    if upload_individual_files:
                        fut = upload_pool.submit(
                            self._upload_individual_files,
                            output_dir,
                            item.output_prefix,
                            item.input_uri,
                            item.tmp_dir,
                        )
                    else:
                        fut = upload_pool.submit(
                            self._upload_as_archive,
                            output_dir,
                            item.output_prefix,
                            item.input_uri,
                            item.tmp_dir,
                        )
                    upload_futures.append((fut, result))

                except Exception as exc:
                    logger.error(
                        "Processing failed for %s: %s", item.input_uri, exc
                    )
                    result.status = "failed"
                    result.error = str(exc)
                    # clean up temp dir
                    if item.tmp_dir and os.path.exists(item.tmp_dir):
                        shutil.rmtree(item.tmp_dir, ignore_errors=True)
                    results.append(result)

                result.processing_time_sec = (
                    datetime.now() - t0
                ).total_seconds()
                finished += 1
                if result.status == "failed":
                    failed_count += 1
                watcher.on_file_done(
                    index=finished, total=len(archive_pairs),
                    path=item.input_uri, success=result.status != "failed")

        finally:
            watcher.on_finish(
                succeeded=finished - failed_count, failed=failed_count,
                elapsed=(datetime.now() - started).total_seconds())

        # ── Wait for uploads to finish ──────────────────────────────────
        for fut, result in upload_futures:
            try:
                upload_info = fut.result()
                result.files_uploaded = upload_info["files_uploaded"]
                result.output_prefix = upload_info["output_prefix"]
                result.status = "success"
            except Exception as exc:
                logger.error("Upload failed: %s", exc)
                result.status = "failed"
                result.error = str(exc)
            results.append(result)

        upload_pool.shutdown(wait=False)
        dl_thread.join(timeout=5)

        if download_exc:
            logger.error(
                "Download dispatcher raised: %s", download_exc[0]
            )

        return results

    # ── internal helpers ────────────────────────────────────────────────

    def _download_and_extract(
        self, s3_uri: str
    ) -> tuple[str, str]:
        """Download an S3 archive and extract it (runs on I/O thread).

        Returns:
            (tmp_dir, extract_dir) — caller must clean up tmp_dir.
        """
        tmp_dir = tempfile.mkdtemp(prefix="deid_par_")
        archive_filename = Path(s3_uri).name
        local_archive = os.path.join(tmp_dir, archive_filename)

        logger.info("Downloading %s …", s3_uri)
        self._s3.download_archive(s3_uri, local_archive)

        extract_dir = os.path.join(tmp_dir, "extracted")
        ArchiveHandler.extract_archive(local_archive, extract_dir)

        # Remove the downloaded archive to save disk space
        os.remove(local_archive)
        logger.info("Ready: %s (%s)", s3_uri, extract_dir)
        return tmp_dir, extract_dir

    def _upload_individual_files(
        self,
        output_dir: str,
        output_prefix: str,
        input_uri: str,
        tmp_dir: str,
    ) -> dict:
        """Upload each processed file individually to S3 (runs on I/O thread)."""
        archive_name = Path(input_uri).stem
        bucket, base_prefix = self._s3.parse_s3_uri(output_prefix)
        uploaded = 0

        for root, _dirs, files in os.walk(output_dir):
            for fname in files:
                local_file = os.path.join(root, fname)
                rel_path = os.path.relpath(local_file, output_dir)

                # No ID replacement here. _process_single_file already
                # rewrote the path when asked to, so this walk sees the
                # rewritten tree -- and the whole-string str.replace that used
                # to run here rewrote matches inside unrelated components,
                # turning 21/Visit_21/IM21.dcm into
                # BLIND_0001/Visit_BLIND_0001/IMBLIND_0001.dcm and chaining
                # through a table whose values are also keys.

                s3_key = (
                    f"{base_prefix.rstrip('/')}/{archive_name}/"
                    f"{rel_path.replace(os.sep, '/')}"
                )
                self._s3.s3_client.upload_file(local_file, bucket, s3_key)
                uploaded += 1

        out_prefix = f"s3://{bucket}/{base_prefix.rstrip('/')}/{archive_name}/"
        logger.info("Uploaded %d files → %s", uploaded, out_prefix)

        # Cleanup
        if tmp_dir and os.path.exists(tmp_dir):
            shutil.rmtree(tmp_dir, ignore_errors=True)

        return {"files_uploaded": uploaded, "output_prefix": out_prefix}

    def _upload_as_archive(
        self,
        output_dir: str,
        output_prefix: str,
        input_uri: str,
        tmp_dir: str,
    ) -> dict:
        """Re-archive and upload as a single file (runs on I/O thread)."""
        archive_name = Path(input_uri).stem
        bucket, base_prefix = self._s3.parse_s3_uri(output_prefix)

        # Detect original format; default to tar.gz
        orig_fmt = ArchiveHandler.detect_archive_format(input_uri)
        if orig_fmt == ArchiveFormat.UNKNOWN:
            orig_fmt = ArchiveFormat.TAR_GZ

        ext = S3ArchiveHandler._get_archive_extension(orig_fmt)
        archive_path = os.path.join(tmp_dir, f"{archive_name}_processed{ext}")
        ArchiveHandler.compress_to_archive(output_dir, archive_path, orig_fmt)

        s3_key = f"{base_prefix.rstrip('/')}/{archive_name}_processed{ext}"
        self._s3.s3_client.upload_file(archive_path, bucket, s3_key)
        out_prefix = f"s3://{bucket}/{s3_key}"

        file_count = sum(len(fs) for _, _, fs in os.walk(output_dir))
        logger.info("Uploaded archive → %s", out_prefix)

        # Cleanup
        if tmp_dir and os.path.exists(tmp_dir):
            shutil.rmtree(tmp_dir, ignore_errors=True)

        return {"files_uploaded": file_count, "output_prefix": out_prefix}


@dataclass
class _ReadyArchive:
    """Internal: an archive that has been downloaded and extracted."""

    input_uri: str
    output_prefix: str
    tmp_dir: str | None
    extract_dir: str | None
    error: str | None = None

