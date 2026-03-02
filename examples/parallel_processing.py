#!/usr/bin/env python3
"""
Parallel Processing for DEID Lab Pipeline

This module enables parallel processing of DICOM files using multiprocessing
or pathos for improved performance when processing large datasets.

Requirements:
    pip install pathos  # Recommended for better serialization
    # OR use built-in multiprocessing (no install needed)

Usage Examples:

    # Process multiple directories in parallel (multiprocessing)
    python parallel_processing.py --input-dirs dir1 dir2 dir3 --output-base ./output \
                                   --recipe recipe.dicom --workers 4

    # Process files in batches using pathos
    python parallel_processing.py --input-dir ./large_dataset --output-dir ./output \
                                   --recipe recipe.dicom --workers 8 --batch-size 100 \
                                   --use-pathos

    # Parallel processing with S3
    python parallel_processing.py --s3-mode --input-bucket my-bucket \
                                   --input-prefixes folder1/ folder2/ folder3/ \
                                   --output-bucket output-bucket --workers 3
"""

import os
import sys
import time
import argparse
import logging
from pathlib import Path
from typing import List, Optional, Tuple, Dict
from dataclasses import dataclass
from concurrent.futures import ProcessPoolExecutor, as_completed
import multiprocessing as mp

# Try to import pathos for better serialization support
try:
    from pathos.multiprocessing import ProcessingPool as PathosPool
    PATHOS_AVAILABLE = True
except ImportError:
    PATHOS_AVAILABLE = False

# Import pipeline components
sys.path.insert(0, str(Path(__file__).parent.parent))
from deid_lab.pipeline.batch import BatchPipeline

logging.basicConfig(level=logging.INFO, format='%(asctime)s - [%(processName)s] - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


@dataclass
class ProcessingJob:
    """Configuration for a single processing job."""
    job_id: int
    input_path: Path
    output_path: Path
    recipe_path: Path
    enable_ocr: bool = False
    compression: Optional[str] = None
    custom_pii_patterns: Optional[str] = None
    pii_output_file: Optional[str] = None
    # Archive-specific parameters
    lookup_table: Optional[str] = None
    replace_path_ids: bool = False
    preserve_archive_format: bool = True


def process_single_job(job: ProcessingJob) -> Dict:
    """
    Process a single job (used as worker function).
    
    Args:
        job: ProcessingJob configuration
        
    Returns:
        Dictionary with processing result
    """
    start_time = time.time()
    
    try:
        logger.info(f"Job {job.job_id}: Starting processing")
        logger.info(f"  Input:  {job.input_path}")
        logger.info(f"  Output: {job.output_path}")
        
        # Ensure output directory/parent exists
        job.output_path.parent.mkdir(parents=True, exist_ok=True)
        
        # Run pipeline
        pipeline = BatchPipeline(
            recipe_path=str(job.recipe_path),
            enable_ocr=job.enable_ocr,
            compression=job.compression,
            custom_pii_patterns=job.custom_pii_patterns,
            pii_output_file=job.pii_output_file,
            lookup_table=job.lookup_table,
            replace_path_ids=job.replace_path_ids,
            preserve_archive_format=job.preserve_archive_format
        )
        
        result = pipeline.run_job(
            input_dir=str(job.input_path),
            output_dir=str(job.output_path)
        )
        
        elapsed = time.time() - start_time
        logger.info(f"Job {job.job_id}: Completed in {elapsed:.2f}s - {result.processed_files} files processed")
        
        return {
            'job_id': job.job_id,
            'success': result.status == 'completed',
            'elapsed_time': elapsed,
            'files_processed': result.processed_files,
            'files_failed': result.failed_files,
            'input_path': str(job.input_path),
            'output_path': str(job.output_path),
            'error': None
        }
        
    except Exception as e:
        elapsed = time.time() - start_time
        logger.error(f"Job {job.job_id}: Failed with error: {e}", exc_info=True)
        
        return {
            'job_id': job.job_id,
            'success': False,
            'elapsed_time': elapsed,
            'files_processed': 0,
            'files_failed': 0,
            'input_path': str(job.input_path),
            'output_path': str(job.output_path),
            'error': str(e)
        }


def process_directory_batches(
    input_dir: Path,
    output_dir: Path,
    recipe_path: Path,
    batch_size: int,
    enable_ocr: bool = False,
    compression: Optional[str] = None,
    file_extensions: Tuple[str, ...] = ('.dcm', '.dicom')
) -> List[ProcessingJob]:
    """
    Split directory into batches for parallel processing.
    
    Args:
        input_dir: Input directory containing DICOM files
        output_dir: Output directory for processed files
        recipe_path: Path to de-identification recipe
        batch_size: Number of files per batch
        enable_ocr: Enable OCR
        compression: Compression type
        file_extensions: File extensions to process
        
    Returns:
        List of ProcessingJob objects
    """
    # Find all DICOM files
    all_files = []
    for ext in file_extensions:
        all_files.extend(input_dir.rglob(f'*{ext}'))
    
    logger.info(f"Found {len(all_files)} files to process")
    
    # Create batches
    jobs = []
    for i in range(0, len(all_files), batch_size):
        batch_files = all_files[i:i + batch_size]
        batch_id = i // batch_size
        
        # Create temporary batch directory
        batch_input = output_dir / f'_temp_batch_{batch_id}_input'
        batch_output = output_dir / f'batch_{batch_id}'
        batch_input.mkdir(parents=True, exist_ok=True)
        
        # Create symlinks or copy files to batch directory
        for file_path in batch_files:
            relative_path = file_path.relative_to(input_dir)
            link_path = batch_input / relative_path
            link_path.parent.mkdir(parents=True, exist_ok=True)
            
            try:
                # Try symlink first (faster)
                if not link_path.exists():
                    link_path.symlink_to(file_path)
            except (OSError, NotImplementedError):
                # Fall back to copy if symlink not supported
                import shutil
                shutil.copy2(file_path, link_path)
        
        job = ProcessingJob(
            job_id=batch_id,
            input_path=batch_input,
            output_path=batch_output,
            recipe_path=recipe_path,
            enable_ocr=enable_ocr,
            compression=compression
        )
        jobs.append(job)
    
    logger.info(f"Created {len(jobs)} batches of size {batch_size}")
    return jobs


def run_parallel_multiprocessing(
    jobs: List[ProcessingJob],
    num_workers: int
) -> List[Dict]:
    """
    Run jobs in parallel using ProcessPoolExecutor.
    
    Args:
        jobs: List of ProcessingJob objects
        num_workers: Number of parallel workers
        
    Returns:
        List of result dictionaries
    """
    logger.info(f"Starting parallel processing with {num_workers} workers (multiprocessing)")
    
    results = []
    with ProcessPoolExecutor(max_workers=num_workers) as executor:
        # Submit all jobs
        future_to_job = {executor.submit(process_single_job, job): job for job in jobs}
        
        # Collect results as they complete
        for future in as_completed(future_to_job):
            result = future.result()
            results.append(result)
            
            if result['success']:
                logger.info(f"Completed job {result['job_id']} successfully")
            else:
                logger.error(f"Job {result['job_id']} failed: {result['error']}")
    
    return results


def run_parallel_pathos(
    jobs: List[ProcessingJob],
    num_workers: int
) -> List[Dict]:
    """
    Run jobs in parallel using pathos (better for complex objects).
    
    Args:
        jobs: List of ProcessingJob objects
        num_workers: Number of parallel workers
        
    Returns:
        List of result dictionaries
    """
    if not PATHOS_AVAILABLE:
        raise ImportError("pathos not installed. Run: pip install pathos")
    
    logger.info(f"Starting parallel processing with {num_workers} workers (pathos)")
    
    with PathosPool(nodes=num_workers) as pool:
        results = pool.map(process_single_job, jobs)
    
    return results


def print_summary(results: List[Dict], start_time: float):
    """Print processing summary."""
    total_time = time.time() - start_time
    successful = sum(1 for r in results if r['success'])
    failed = len(results) - successful
    
    print("\n" + "="*70)
    print("PARALLEL PROCESSING SUMMARY")
    print("="*70)
    print(f"Total jobs:        {len(results)}")
    print(f"Successful:        {successful}")
    print(f"Failed:            {failed}")
    print(f"Total time:        {total_time:.2f}s")
    print(f"Average per job:   {total_time/len(results):.2f}s")
    print("="*70)
    
    if failed > 0:
        print("\nFailed jobs:")
        for r in results:
            if not r['success']:
                print(f"  Job {r['job_id']}: {r['error']}")


def main():
    """CLI entry point."""
    parser = argparse.ArgumentParser(
        description='Parallel processing for DEID Lab pipeline',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__
    )
    
    # Input/output configuration
    input_group = parser.add_mutually_exclusive_group(required=True)
    input_group.add_argument('--input-dirs', nargs='+', help='Multiple input directories to process in parallel')
    input_group.add_argument('--input-dir', help='Single input directory to split into batches')
    
    parser.add_argument('--output-dir', help='Output directory (for --input-dir mode)')
    parser.add_argument('--output-base', help='Base output directory (for --input-dirs mode)')
    parser.add_argument('--recipe', required=True, help='Path to de-identification recipe')
    
    # Parallel processing options
    parser.add_argument('--workers', type=int, default=mp.cpu_count(), 
                        help=f'Number of parallel workers (default: {mp.cpu_count()})')
    parser.add_argument('--batch-size', type=int, default=50,
                        help='Files per batch when using --input-dir (default: 50)')
    parser.add_argument('--use-pathos', action='store_true',
                        help='Use pathos instead of multiprocessing')
    
    # Pipeline options
    parser.add_argument('--enable-ocr', action='store_true', help='Enable OCR for burned-in text')
    parser.add_argument('--compression', choices=['jpeg2000', 'rle', 'jpeg', 'none'],
                        help='Compression type for output files')
    parser.add_argument('--custom-pii-patterns', help='Path to custom PII patterns JSON')
    
    args = parser.parse_args()
    
    # Validate arguments
    if args.input_dirs and not args.output_base:
        parser.error("--output-base required when using --input-dirs")
    if args.input_dir and not args.output_dir:
        parser.error("--output-dir required when using --input-dir")
    
    recipe_path = Path(args.recipe)
    if not recipe_path.exists():
        logger.error(f"Recipe file not found: {recipe_path}")
        sys.exit(1)
    
    start_time = time.time()
    jobs = []
    
    # Build job list
    if args.input_dirs:
        # Multiple directories - one job per directory
        output_base = Path(args.output_base)
        for i, input_dir_str in enumerate(args.input_dirs):
            input_dir = Path(input_dir_str)
            if not input_dir.exists():
                logger.warning(f"Input directory not found: {input_dir}")
                continue
            
            output_dir = output_base / input_dir.name
            job = ProcessingJob(
                job_id=i,
                input_path=input_dir,
                output_path=output_dir,
                recipe_path=recipe_path,
                enable_ocr=args.enable_ocr,
                compression=args.compression,
                custom_pii_patterns=args.custom_pii_patterns
            )
            jobs.append(job)
    
    else:
        # Single directory - split into batches
        input_dir = Path(args.input_dir)
        output_dir = Path(args.output_dir)
        
        if not input_dir.exists():
            logger.error(f"Input directory not found: {input_dir}")
            sys.exit(1)
        
        jobs = process_directory_batches(
            input_dir=input_dir,
            output_dir=output_dir,
            recipe_path=recipe_path,
            batch_size=args.batch_size,
            enable_ocr=args.enable_ocr,
            compression=args.compression
        )
    
    if not jobs:
        logger.error("No jobs to process")
        sys.exit(1)
    
    # Run parallel processing
    try:
        if args.use_pathos:
            results = run_parallel_pathos(jobs, args.workers)
        else:
            results = run_parallel_multiprocessing(jobs, args.workers)
        
        # Print summary
        print_summary(results, start_time)
        
        # Exit with error code if any jobs failed
        failed_count = sum(1 for r in results if not r['success'])
        sys.exit(1 if failed_count > 0 else 0)
        
    except Exception as e:
        logger.error(f"Parallel processing failed: {e}", exc_info=True)
        sys.exit(1)


if __name__ == '__main__':
    main()
