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
from typing import Dict, Optional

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
        replace_path_ids: bool = False,
        lookup_table_dict: Optional[Dict[str, str]] = None,
    ) -> bool:
        """Process contents of an archive and save results.
        
        This method:
        1. Extracts the archive to a temporary directory
        2. Calls the processor_callback to process the files
        3. Optionally replaces IDs in file paths using lookup_table
        4. Compresses back to the original format (or uncompressed)
        
        Args:
            archive_path: Path to input archive
            output_path: Path to output archive or directory
            processor_callback: Function(input_dir, output_dir) that processes files
            preserve_format: If True, output in same format as input; if False, output uncompressed
            replace_path_ids: If True, replace path components with lookup IDs
            lookup_table_dict: Dictionary mapping original IDs to lookup IDs
            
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
            logger.info(f"Processing archive contents")
            processor_callback(temp_extract_dir, temp_process_dir)
            
            # Step 3: Handle path ID replacement if enabled
            if replace_path_ids and lookup_table_dict:
                logger.info(f"Replacing path IDs in processed files")
                temp_process_dir = ArchiveHandler._replace_ids_in_directory(
                    temp_process_dir,
                    lookup_table_dict
                )
            
            # Step 4: Prepare output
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
                logger.info(f"Copying uncompressed results")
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

    @staticmethod
    def _replace_ids_in_directory(
        directory: str,
        lookup_table_dict: Dict[str, str]
    ) -> str:
        """Replace path component IDs in directory structure using lookup table.
        
        Creates a new directory structure with IDs replaced, preserving the
        original directory while returning path to the modified structure.
        
        Args:
            directory: Root directory to process
            lookup_table_dict: Dictionary mapping original IDs to lookup IDs
            
        Returns:
            Path to directory with replaced IDs (same as input if no replacements made)
        """
        if not lookup_table_dict:
            return directory
        
        # Build mapping of old paths to new paths
        replacements = {}
        needs_replacement = False
        
        for root, dirs, files in os.walk(directory):
            # Check directory names
            for dir_name in dirs:
                if dir_name in lookup_table_dict:
                    old_path = os.path.join(root, dir_name)
                    new_dir_name = lookup_table_dict[dir_name]
                    new_path = os.path.join(root, new_dir_name)
                    replacements[old_path] = new_path
                    needs_replacement = True
                    logger.debug(f"Will rename dir: '{dir_name}' → '{new_dir_name}'")
        
        if not needs_replacement:
            logger.debug("No path IDs to replace")
            return directory
        
        # Apply replacements (sort by length descending to handle nested dirs correctly)
        for old_path in sorted(replacements.keys(), key=len, reverse=True):
            new_path = replacements[old_path]
            if os.path.exists(old_path) and old_path != new_path:
                os.makedirs(os.path.dirname(new_path), exist_ok=True)
                shutil.move(old_path, new_path)
                logger.debug(f"Renamed: {old_path} → {new_path}")
        
        logger.info(f"✓ Replaced {len(replacements)} path components with lookup IDs")
        return directory
