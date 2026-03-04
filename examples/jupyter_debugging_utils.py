"""
Jupyter-specific solutions for capturing full pipeline output and debugging.

These approaches work inside Jupyter notebooks to ensure no output is lost.
"""

# ============================================================
# SOLUTION 1: CAPTURE ALL STDOUT/STDERR TO FILE
# ============================================================
# Add this at the top of your Jupyter notebook cell

import sys
import os
from pathlib import Path
from io import StringIO

def setup_logging_to_file(output_dir: str = "./pipeline_logs"):
    """
    Set up dual logging: both console AND file.
    
    Args:
        output_dir: Directory to store log file
    """
    os.makedirs(output_dir, exist_ok=True)
    log_file = Path(output_dir) / "pipeline_output.log"
    
    class DualWriter:
        """Write to both console and file."""
        def __init__(self, file_path, terminal):
            self.terminal = terminal
            self.log = open(file_path, 'a', encoding='utf-8')
        
        def write(self, message):
            self.terminal.write(message)
            self.log.write(message)
            self.log.flush()
        
        def flush(self):
            self.terminal.flush()
            self.log.flush()
        
        def close(self):
            self.log.close()
        
        def isatty(self):
            return hasattr(self.terminal, 'isatty') and self.terminal.isatty()
        
        @property
        def encoding(self):
            return getattr(self.terminal, 'encoding', 'utf-8')
    
    # Save original streams (guard against re-running)
    if not hasattr(sys, '_original_stdout'):
        sys._original_stdout = sys.stdout
    if not hasattr(sys, '_original_stderr'):
        sys._original_stderr = sys.stderr
    
    # Redirect stdout and stderr (always from originals to prevent nesting)
    sys.stdout = DualWriter(log_file, sys._original_stdout)
    sys.stderr = DualWriter(log_file, sys._original_stderr)
    
    print(f"✓ Logging initialized. Output will be saved to: {log_file}")
    return log_file


# ============================================================
# SOLUTION 2: USE PYTHON LOGGING WITH FILE HANDLER
# ============================================================
# More robust approach using logging module

import logging

def setup_detailed_logging(output_dir: str = "./pipeline_logs", level=logging.DEBUG):
    """
    Set up Python logging to write to both console and file.
    
    Args:
        output_dir: Directory to store log file
        level: Logging level (DEBUG, INFO, WARNING, ERROR)
    """
    os.makedirs(output_dir, exist_ok=True)
    
    # Create logger
    logger = logging.getLogger('deid_lab')
    logger.setLevel(level)
    
    # Remove existing handlers to avoid duplicates
    for handler in logger.handlers[:]:
        logger.removeHandler(handler)
    
    # File handler (detailed)
    log_file = Path(output_dir) / "pipeline_debug.log"
    file_handler = logging.FileHandler(log_file, encoding='utf-8')
    file_handler.setLevel(logging.DEBUG)
    file_formatter = logging.Formatter(
        '%(asctime)s - %(name)s - %(levelname)s - %(message)s'
    )
    file_handler.setFormatter(file_formatter)
    
    # Console handler (less verbose)
    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setLevel(logging.INFO)
    console_formatter = logging.Formatter('%(levelname)s: %(message)s')
    console_handler.setFormatter(console_formatter)
    
    # Add handlers
    logger.addHandler(file_handler)
    logger.addHandler(console_handler)
    
    print(f"✓ Detailed logging set up. Log file: {log_file}")
    return log_file, logger


# ============================================================
# SOLUTION 3: CAPTURE PIPELINE EXCEPTIONS WITH CONTEXT
# ============================================================
# Wrap pipeline run with exception handling that saves details

import traceback
import json
from datetime import datetime

def run_pipeline_with_full_capture(pipeline, input_dir, output_dir, log_dir="./pipeline_logs"):
    """
    Run pipeline and capture ALL errors with full context.
    
    Args:
        pipeline: BatchPipeline instance
        input_dir: Input directory or S3 URI
        output_dir: Output directory or S3 URI
        log_dir: Directory to save error details
    """
    os.makedirs(log_dir, exist_ok=True)
    
    error_log_file = Path(log_dir) / "errors_detailed.jsonl"
    
    try:
        print(f"\n{'='*80}")
        print(f"PIPELINE RUN STARTING")
        print(f"{'='*80}")
        print(f"Input:  {input_dir}")
        print(f"Output: {output_dir}")
        print(f"Time:   {datetime.now().isoformat()}")
        print(f"{'='*80}\n")
        
        # Run the actual pipeline
        result = pipeline.run_job(
            input_dir=input_dir,
            output_dir=output_dir
        )
        
        print(f"\n{'='*80}")
        print(f"PIPELINE RUN COMPLETED")
        print(f"{'='*80}")
        print(f"Status:  {result.status}")
        print(f"Files:   {result.processed_files} processed, {result.failed_files} failed")
        print(f"Time:    {datetime.now().isoformat()}")
        print(f"{'='*80}\n")
        
        return result
    
    except Exception as e:
        # Capture full exception details
        error_details = {
            "timestamp": datetime.now().isoformat(),
            "error_type": type(e).__name__,
            "error_message": str(e),
            "traceback": traceback.format_exc(),
            "input_dir": input_dir,
            "output_dir": output_dir,
        }
        
        # Write to file
        with open(error_log_file, 'a', encoding='utf-8') as f:
            f.write(json.dumps(error_details) + "\n")
        
        print(f"\n{'='*80}")
        print(f"PIPELINE RUN FAILED WITH EXCEPTION")
        print(f"{'='*80}")
        print(f"Error Type: {error_details['error_type']}")
        print(f"Error Message: {error_details['error_message']}")
        print(f"\nFull Traceback:")
        print(error_details['traceback'])
        print(f"\nError details saved to: {error_log_file}")
        print(f"{'='*80}\n")
        
        raise


# ============================================================
# SOLUTION 4: REAL-TIME PROGRESS MONITORING
# ============================================================
# Monitor system resources and pipeline progress during run

import psutil
import time
from datetime import datetime

def monitor_pipeline_execution(pipeline, input_dir, output_dir, log_dir="./pipeline_logs", check_interval=5):
    """
    Monitor pipeline execution with real-time system resource tracking.
    
    Args:
        pipeline: BatchPipeline instance
        input_dir: Input directory or S3 URI
        output_dir: Output directory or S3 URI
        log_dir: Directory to save monitoring data
        check_interval: Seconds between resource checks
    """
    import threading
    
    os.makedirs(log_dir, exist_ok=True)
    monitor_log = Path(log_dir) / "resource_monitoring.jsonl"
    stop_monitoring = threading.Event()
    
    def monitor_resources():
        """Background thread to monitor CPU, memory, disk."""
        while not stop_monitoring.is_set():
            try:
                resource_info = {
                    "timestamp": datetime.now().isoformat(),
                    "cpu_percent": psutil.cpu_percent(interval=1),
                    "memory_percent": psutil.virtual_memory().percent,
                    "memory_available_gb": round(psutil.virtual_memory().available / (1024**3), 2),
                    "disk_usage_percent": psutil.disk_usage('/').percent,
                }
                
                with open(monitor_log, 'a', encoding='utf-8') as f:
                    f.write(json.dumps(resource_info) + "\n")
            except Exception:
                pass  # Don't let monitoring errors crash the pipeline
            
            time.sleep(check_interval)
    
    try:
        # Start monitoring thread
        monitor_thread = threading.Thread(target=monitor_resources, daemon=True)
        monitor_thread.start()
        
        print(f"✓ Resource monitoring started (saving to {monitor_log})")
        
        # Run pipeline
        result = run_pipeline_with_full_capture(pipeline, input_dir, output_dir, log_dir)
        
        return result
    
    finally:
        stop_monitoring.set()
        print(f"✓ Resource monitoring stopped")


# ============================================================
# EXAMPLE USAGE IN JUPYTER NOTEBOOK
# ============================================================
"""
# Cell 1: Set up logging
setup_logging_to_file("./pipeline_logs")

# Cell 2: Import and run pipeline
from deid_lab.pipeline.batch import BatchPipeline

pipeline = BatchPipeline(
    recipe_path='./recipe.dicom',
    enable_ocr=True,
    compression='jpeg2000',
)

# Cell 3: Run with full capture and monitoring
result = monitor_pipeline_execution(
    pipeline,
    input_dir='s3://my-bucket/raw-data/',
    output_dir='s3://my-bucket/processed/',
    log_dir='./pipeline_logs',
    check_interval=5
)

# Cell 4: View errors (if any)
from pathlib import Path
import json

error_log = Path('./pipeline_logs/errors_detailed.jsonl')
if error_log.exists():
    print("ERRORS FOUND:")
    with open(error_log) as f:
        for line in f:
            error = json.loads(line)
            print(f"\\nTime: {error['timestamp']}")
            print(f"Type: {error['error_type']}")
            print(f"Message: {error['error_message']}")
            print(f"\\nTraceback:\\n{error['traceback']}")
else:
    print("✓ No errors recorded")
"""
