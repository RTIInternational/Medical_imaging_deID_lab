# Cloud and Parallel Processing Guide

This guide covers advanced usage patterns for running the DEID Lab pipeline in cloud environments with parallel processing.

## Table of Contents

1. [S3 Integration](#s3-integration)
2. [Parallel Processing](#parallel-processing)
3. [Jupyter Notebook Usage](#jupyter-notebook-usage)
4. [AWS Setup](#aws-setup)
5. [Performance Tuning](#performance-tuning)

---

## S3 Integration

### Prerequisites

```bash
pip install boto3
```

### AWS Credentials Setup

Set environment variables:

```bash
export AWS_ACCESS_KEY_ID="your-access-key"
export AWS_SECRET_ACCESS_KEY="your-secret-key"
export AWS_DEFAULT_REGION="us-east-1"
```

Or use AWS CLI configuration:

```bash
aws configure
```

### Basic Usage

#### Command Line

```bash
python examples/s3_integration.py \
    --input-bucket my-dicom-input \
    --input-prefix raw/batch1/ \
    --output-bucket my-dicom-output \
    --output-prefix deid/batch1/ \
    --recipe recipes/my_recipe.dicom \
    --enable-ocr \
    --compression jpeg2000
```

#### Python Script

```python
from examples.s3_integration import run_pipeline_with_s3

result = run_pipeline_with_s3(
    input_bucket='my-dicom-input',
    input_prefix='raw/batch1/',
    output_bucket='my-dicom-output',
    output_prefix='deid/batch1/',
    recipe_path='recipes/my_recipe.dicom',
    enable_ocr=True,
    compression='jpeg2000',
    region='us-east-1'
)

print(f"Processed {result['files_processed']} files")
print(f"Output location: {result['output_location']}")
```

### S3 URI Format

You can also use S3 URIs for the recipe file:

```bash
python examples/s3_integration.py \
    --input-bucket my-dicom-input \
    --input-prefix raw/ \
    --output-bucket my-dicom-output \
    --output-prefix deid/ \
    --recipe s3://my-recipes-bucket/standard_recipe.dicom \
    --enable-ocr
```

---

## Parallel Processing

### Prerequisites

```bash
# Option 1: Use built-in multiprocessing (no install needed)

# Option 2: Use pathos for better serialization (recommended)
pip install pathos
```

### Processing Multiple Directories

Process multiple input directories in parallel (one worker per directory):

```bash
python examples/parallel_processing.py \
    --input-dirs /data/batch1 /data/batch2 /data/batch3 \
    --output-base /output \
    --recipe recipes/my_recipe.dicom \
    --workers 3 \
    --enable-ocr
```

### Processing Large Datasets in Batches

Split a large directory into batches and process in parallel:

```bash
python examples/parallel_processing.py \
    --input-dir /data/large_dataset \
    --output-dir /output/large_dataset \
    --recipe recipes/my_recipe.dicom \
    --workers 8 \
    --batch-size 100 \
    --enable-ocr \
    --compression jpeg2000
```

### Using Pathos

For better compatibility with complex objects:

```bash
python examples/parallel_processing.py \
    --input-dirs /data/batch1 /data/batch2 \
    --output-base /output \
    --recipe recipes/my_recipe.dicom \
    --workers 4 \
    --use-pathos \
    --enable-ocr
```

### Python API

```python
from pathlib import Path
from examples.parallel_processing import ProcessingJob, run_parallel_multiprocessing

# Define jobs
jobs = [
    ProcessingJob(
        job_id=1,
        input_path=Path('/data/batch1'),
        output_path=Path('/output/batch1'),
        recipe_path=Path('recipe.dicom'),
        enable_ocr=True,
        compression='jpeg2000'
    ),
    ProcessingJob(
        job_id=2,
        input_path=Path('/data/batch2'),
        output_path=Path('/output/batch2'),
        recipe_path=Path('recipe.dicom'),
        enable_ocr=True,
        compression='jpeg2000'
    ),
]

# Run in parallel
results = run_parallel_multiprocessing(jobs, num_workers=2)

# Check results
for result in results:
    if result['success']:
        print(f"Job {result['job_id']}: Success in {result['elapsed_time']:.2f}s")
    else:
        print(f"Job {result['job_id']}: Failed - {result['error']}")
```

---

## Jupyter Notebook Usage

### Installation in Notebook

```python
# Install from GitHub
import subprocess
import sys
import getpass
import urllib.parse

username = "your-github-username"
token = getpass.getpass("GitHub PAT: ").strip()
token_enc = urllib.parse.quote(token, safe="")

url = f"git+https://{username}:{token_enc}@github.com/rti-international/Zixin-agentic-ai-test.git#subdirectory=deid_lab"
subprocess.run([sys.executable, "-m", "pip", "install", url], check=True)
```

### Basic Pipeline Usage

```python
from deid_lab.pipeline.batch import BatchPipeline

# Configure pipeline
pipeline = BatchPipeline(
    recipe_path='./recipe.dicom',
    input_dir='./input',
    output_dir='./output',
    enable_ocr=True,
    compression='jpeg2000'
)

# Run processing
pipeline.run()
```

### S3 Integration in Notebook

```python
from examples.s3_integration import run_pipeline_with_s3

result = run_pipeline_with_s3(
    input_bucket='my-input-bucket',
    input_prefix='dicom/raw/',
    output_bucket='my-output-bucket',
    output_prefix='dicom/deid/',
    recipe_path='./my_recipe.dicom',
    enable_ocr=True,
    region='us-east-1'
)

print(f"Files processed: {result['files_processed']}")
print(f"Output: {result['output_location']}")
```

### Parallel Processing in Notebook

```python
from pathlib import Path
from examples.parallel_processing import ProcessingJob, run_parallel_multiprocessing

# Define batches
jobs = [
    ProcessingJob(
        job_id=i,
        input_path=Path(f's3_downloads/batch_{i}'),
        output_path=Path(f'output/batch_{i}'),
        recipe_path=Path('recipe.dicom'),
        enable_ocr=True
    )
    for i in range(4)
]

# Run parallel processing
results = run_parallel_multiprocessing(jobs, num_workers=4)

# Summary
successful = sum(1 for r in results if r['success'])
print(f"Completed: {successful}/{len(results)}")
```

---

## AWS Setup

### IAM Permissions

Create an IAM policy with S3 permissions:

```json
{
  "Version": "2012-10-17",
  "Statement": [
    {
      "Effect": "Allow",
      "Action": [
        "s3:GetObject",
        "s3:PutObject",
        "s3:ListBucket"
      ],
      "Resource": [
        "arn:aws:s3:::my-input-bucket/*",
        "arn:aws:s3:::my-output-bucket/*",
        "arn:aws:s3:::my-input-bucket",
        "arn:aws:s3:::my-output-bucket"
      ]
    }
  ]
}
```

### EC2/ECS Usage

When running on EC2 or ECS, use IAM roles instead of access keys:

```python
# No credentials needed - uses instance profile
from examples.s3_integration import S3Handler

s3 = S3Handler(region='us-east-1')
s3.download_files('my-bucket', 'prefix/', '/local/path')
```

### SageMaker Notebook Instances

SageMaker notebooks have built-in AWS credentials:

```python
import sagemaker

session = sagemaker.Session()
bucket = session.default_bucket()
prefix = 'dicom-deid'

# Use default bucket
from examples.s3_integration import run_pipeline_with_s3

result = run_pipeline_with_s3(
    input_bucket=bucket,
    input_prefix=f'{prefix}/input/',
    output_bucket=bucket,
    output_prefix=f'{prefix}/output/',
    recipe_path='./recipe.dicom',
    enable_ocr=True
)
```

---

## Performance Tuning

### Optimal Worker Count

**Rule of thumb**: `num_workers = num_cores - 1` or `num_cores`

```python
import multiprocessing as mp
optimal_workers = mp.cpu_count()
```

For I/O-bound tasks (S3 downloads), you can use more workers than cores:

```bash
--workers 16  # Even on an 8-core machine
```

### Batch Size Tuning

- **Small files (<1 MB)**: Use larger batches (100-500 files)
- **Large files (>10 MB)**: Use smaller batches (10-50 files)
- **With OCR enabled**: Reduce batch size (OCR is CPU-intensive)

```bash
# Large DICOM files with OCR
python examples/parallel_processing.py \
    --input-dir /data/large \
    --output-dir /output \
    --recipe recipe.dicom \
    --workers 4 \
    --batch-size 20 \
    --enable-ocr
```

### Memory Considerations

Monitor memory usage:

```python
import psutil

# Check available memory before starting
available_gb = psutil.virtual_memory().available / (1024**3)
print(f"Available memory: {available_gb:.2f} GB")

# Estimate: ~500MB per worker for large DICOM files with OCR
max_workers = int(available_gb / 0.5)
```

### Compression Impact

Different compression types have different processing speeds:

- **None**: Fastest, largest files
- **RLE**: Fast compression, good for images
- **JPEG**: Medium speed, lossy
- **JPEG2000**: Slowest, best compression, lossless option available

```bash
# Fast processing, no compression
--compression none

# Balanced
--compression rle

# Best compression (slowest)
--compression jpeg2000
```

---

## Example Workflows

### Workflow 1: Large S3 Dataset with Parallel Processing

```bash
# 1. Download from S3 in parallel batches
# 2. Process locally with parallel workers
# 3. Upload results back to S3

python examples/parallel_processing.py \
    --input-dir s3://my-bucket/large-dataset/ \
    --output-dir ./output \
    --recipe recipe.dicom \
    --workers 8 \
    --batch-size 100 \
    --enable-ocr \
    --compression jpeg2000
```

### Workflow 2: Multiple S3 Prefixes in Parallel

```python
from examples.s3_integration import run_pipeline_with_s3
from concurrent.futures import ThreadPoolExecutor

prefixes = ['batch1/', 'batch2/', 'batch3/', 'batch4/']

def process_prefix(prefix):
    return run_pipeline_with_s3(
        input_bucket='my-input-bucket',
        input_prefix=prefix,
        output_bucket='my-output-bucket',
        output_prefix=prefix,
        recipe_path='recipe.dicom',
        enable_ocr=True
    )

# Process all prefixes in parallel
with ThreadPoolExecutor(max_workers=4) as executor:
    results = list(executor.map(process_prefix, prefixes))

print(f"Total files processed: {sum(r['files_processed'] for r in results)}")
```

### Workflow 3: Jupyter Notebook with Progress Tracking

```python
from tqdm.notebook import tqdm
from examples.parallel_processing import ProcessingJob, process_single_job
import multiprocessing as mp

jobs = [...]  # Your job list

# Process with progress bar
with mp.Pool(4) as pool:
    results = list(tqdm(
        pool.imap(process_single_job, jobs),
        total=len(jobs),
        desc="Processing batches"
    ))
```

---

## Troubleshooting

### S3 Credential Issues

```python
# Test S3 connection
import boto3
s3 = boto3.client('s3')
try:
    s3.list_buckets()
    print("S3 credentials working!")
except Exception as e:
    print(f"S3 error: {e}")
```

### Multiprocessing on Windows

Windows requires `if __name__ == '__main__':` guard:

```python
if __name__ == '__main__':
    # Your parallel processing code here
    run_parallel_multiprocessing(jobs, num_workers=4)
```

### Out of Memory Errors

Reduce workers or batch size:

```bash
# Reduce workers
--workers 2

# Reduce batch size
--batch-size 25
```

### Pathos Import Errors

Install pathos:

```bash
pip install pathos
```

Or use standard multiprocessing:

```bash
# Don't use --use-pathos flag
python examples/parallel_processing.py --input-dirs ... --workers 4
```

---

## See Also

- [Main README](../README.md)
- [Quickstart Guide](../QUICKSTART.md)
- [Custom PII Patterns](../README.md#custom-regex-pii-patterns)
