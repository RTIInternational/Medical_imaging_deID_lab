"""Archive handling for DEID Lab Pipeline.

Supports extracting DICOM files from ZIP and TAR archives, processing them,
and re-compressing them in the original format.

Features:
    - Extract files from ZIP and TAR archives
    - Process DICOM files from any nested directory structure
    - Re-compress to original archive format
    - Optional path-based ID replacement using lookup tables
    - Support for both compressed and uncompressed output
"""

from __future__ import annotations

import os
import logging
import sys
import tempfile
import shutil
import zipfile
import tarfile
from enum import Enum

logger = logging.getLogger(__name__)


class ArchiveFormat(Enum):
    """Supported archive formats."""
    ZIP = "zip"
    TAR = "tar"
    TAR_GZ = "tar.gz"
    TAR_BZ2 = "tar.bz2"
    UNKNOWN = "unknown"


class ArchiveHandler:
    """Handle extraction, processing, and compression of archive files."""

    ARCHIVE_EXTENSIONS = {
        '.zip': ArchiveFormat.ZIP,
        '.tar': ArchiveFormat.TAR,
        '.tar.gz': ArchiveFormat.TAR_GZ,
        '.tgz': ArchiveFormat.TAR_GZ,
        '.tar.bz2': ArchiveFormat.TAR_BZ2,
        '.tbz': ArchiveFormat.TAR_BZ2,
        '.tbz2': ArchiveFormat.TAR_BZ2,
    }

    def __init__(self):
        """Initialize archive handler."""
        pass

    @staticmethod
    def detect_archive_format(file_path: str) -> ArchiveFormat:
        """Detect archive format from file extension.
        
        Args:
            file_path: Path to archive file
            
        Returns:
            ArchiveFormat enum value
        """
        file_path = file_path.lower()
        
        # Check for compound extensions first
        for ext, fmt in ArchiveHandler.ARCHIVE_EXTENSIONS.items():
            if file_path.endswith(ext):
                return fmt
        
        return ArchiveFormat.UNKNOWN

    @staticmethod
    def is_archive(file_path: str) -> bool:
        """Check if a file is a supported archive.
        
        Args:
            file_path: Path to file
            
        Returns:
            True if file is a supported archive format
        """
        return ArchiveHandler.detect_archive_format(file_path) != ArchiveFormat.UNKNOWN

    @staticmethod
    def extract_archive(archive_path: str, extract_dir: str) -> bool:
        """Extract archive contents to a directory.
        
        Args:
            archive_path: Path to archive file
            extract_dir: Directory to extract to
            
        Returns:
            True if extraction succeeded
            
        Raises:
            ValueError: If archive format is not supported
            Exception: If extraction fails
        """
        archive_format = ArchiveHandler.detect_archive_format(archive_path)
        
        if archive_format == ArchiveFormat.UNKNOWN:
            raise ValueError(f"Unsupported archive format: {archive_path}")
        
        os.makedirs(extract_dir, exist_ok=True)
        
        try:
            if archive_format == ArchiveFormat.ZIP:
                with zipfile.ZipFile(archive_path, 'r') as archive:
                    archive.extractall(extract_dir)
                logger.info(f"✓ Extracted ZIP archive: {archive_path} → {extract_dir}")
                
            elif archive_format in (ArchiveFormat.TAR, ArchiveFormat.TAR_GZ, ArchiveFormat.TAR_BZ2):
                # Determine mode based on format
                if archive_format == ArchiveFormat.TAR:
                    mode = 'r'
                elif archive_format == ArchiveFormat.TAR_GZ:
                    mode = 'r:gz'
                else:  # TAR_BZ2
                    mode = 'r:bz2'
                
                with tarfile.open(archive_path, mode) as archive:
                    # Use filter='data' on Python 3.11.4+ for security (PEP 706)
                    if sys.version_info >= (3, 11, 4):
                        archive.extractall(extract_dir, filter='data')
                    else:
                        archive.extractall(extract_dir)
                logger.info(f"✓ Extracted TAR archive: {archive_path} → {extract_dir}")
            
            return True
            
        except Exception as e:
            logger.error(f"Error extracting archive {archive_path}: {e}")
            raise

    @staticmethod
    def compress_to_archive(
        source_dir: str,
        output_file: str,
        archive_format: ArchiveFormat,
        compression_level: int = 6
    ) -> bool:
        """Compress a directory to archive format.
        
        Args:
            source_dir: Directory containing files to compress
            output_file: Output archive file path
            archive_format: Target archive format
            compression_level: Compression level (0-9, default 6)
            
        Returns:
            True if compression succeeded
            
        Raises:
            ValueError: If archive format is not supported
            Exception: If compression fails
        """
        if archive_format == ArchiveFormat.UNKNOWN:
            raise ValueError(f"Unsupported archive format: {archive_format}")
        
        os.makedirs(os.path.dirname(output_file), exist_ok=True)
        
        try:
            if archive_format == ArchiveFormat.ZIP:
                with zipfile.ZipFile(output_file, 'w', zipfile.ZIP_DEFLATED, compresslevel=compression_level) as archive:
                    for root, dirs, files in os.walk(source_dir):
                        for file in files:
                            file_path = os.path.join(root, file)
                            arcname = os.path.relpath(file_path, source_dir)
                            archive.write(file_path, arcname)
                logger.info(f"✓ Compressed to ZIP: {output_file}")
                
            elif archive_format == ArchiveFormat.TAR:
                with tarfile.open(output_file, 'w') as archive:
                    archive.add(source_dir, arcname='.')
                logger.info(f"✓ Compressed to TAR: {output_file}")
                
            elif archive_format == ArchiveFormat.TAR_GZ:
                with tarfile.open(output_file, 'w:gz', compresslevel=compression_level) as archive:
                    archive.add(source_dir, arcname='.')
                logger.info(f"✓ Compressed to TAR.GZ: {output_file}")
                
            elif archive_format == ArchiveFormat.TAR_BZ2:
                with tarfile.open(output_file, 'w:bz2', compresslevel=compression_level) as archive:
                    archive.add(source_dir, arcname='.')
                logger.info(f"✓ Compressed to TAR.BZ2: {output_file}")
            
            return True
            
        except Exception as e:
            logger.error(f"Error compressing archive {output_file}: {e}")
            raise

    @staticmethod
    def process_archive(
        archive_path: str,
        output_path: str,
        processor_callback,
        preserve_format: bool = True,
    ) -> bool:
        """Process contents of an archive and save results.
        
        This method:
        1. Extracts the archive to a temporary directory
        2. Calls the processor_callback to process the files
        4. Compresses back to the original format (or uncompressed)
        
        Args:
            archive_path: Path to input archive
            output_path: Path to output archive or directory
            processor_callback: Function(input_dir, output_dir) that processes files
            preserve_format: If True, output in same format as input; if False, output uncompressed
            
        Returns:
            True if processing succeeded
            
        Raises:
            Exception: If any step fails
        """
        archive_format = ArchiveHandler.detect_archive_format(archive_path)
        
        if archive_format == ArchiveFormat.UNKNOWN:
            raise ValueError(f"Unsupported archive format: {archive_path}")
        
        # Create temporary directories for extraction and processing
        temp_extract_dir = tempfile.mkdtemp(prefix='deid_extract_')
        temp_process_dir = tempfile.mkdtemp(prefix='deid_process_')
        
        try:
            # Step 1: Extract archive
            logger.info(f"Extracting archive: {archive_path}")
            ArchiveHandler.extract_archive(archive_path, temp_extract_dir)
            
            # Step 2: Process files through callback
            logger.info("Processing archive contents")
            processor_callback(temp_extract_dir, temp_process_dir)
            
            # Step 3: Prepare output.  Path IDs are *not* replaced here:
            # the callback is BatchPipeline.run_job, whose _process_single_file
            # already resolved each file's ID and wrote it to the rewritten
            # relative path.  Renaming again walked an already-rewritten tree,
            # the same double application the S3 uploader had.
            #
            # It was also the weaker algorithm -- exact directory-name matches
            # only, no fuzzy matching, and no access to the header, so it
            # could not put a conflicting file under the header's blinded ID.
            os.makedirs(os.path.dirname(output_path) if os.path.dirname(output_path) else '.', exist_ok=True)
            
            if preserve_format:
                # Compress back to original format
                logger.info(f"Compressing to original format: {archive_format.value}")
                ArchiveHandler.compress_to_archive(
                    temp_process_dir,
                    output_path,
                    archive_format
                )
            else:
                # Copy uncompressed results
                logger.info("Copying uncompressed results")
                if os.path.exists(output_path):
                    shutil.rmtree(output_path)
                shutil.copytree(temp_process_dir, output_path)
            
            logger.info(f"✓ Archive processing complete: {output_path}")
            return True
            
        finally:
            # Cleanup temporary directories
            if os.path.exists(temp_extract_dir):
                shutil.rmtree(temp_extract_dir)
            if os.path.exists(temp_process_dir):
                shutil.rmtree(temp_process_dir)
