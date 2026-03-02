# Cloud and Parallel Processing Guide

This guide covers advanced usage patterns for running the DEID Lab pipeline in cloud environments with parallel processing.

## Table of Contents

1. [S3 Integration](#s3-integration)
2. [Pipeline Configuration](#pipeline-configuration-before-running-on-cloud)
3. [Lookup Table Configuration](#lookup-table-configuration)
4. [Custom PII Patterns Configuration](#custom-pii-patterns-configuration)
5. [Parallel Processing](#parallel-processing)
6. [Jupyter Notebook Usage](#jupyter-notebook-usage)
7. [AWS Setup](#aws-setup)
8. [Performance Tuning](#performance-tuning)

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

---

## Pipeline Configuration Before Running on Cloud

Before processing DICOM files from S3, configure all pipeline options including lookup tables, custom PII patterns, and processing settings.

### Full Configuration Example

```python
from deid_lab.pipeline.batch import BatchPipeline

# ============================================================
# COMPREHENSIVE PIPELINE CONFIGURATION
# ============================================================

# Basic paths
RECIPE_PATH = './my_recipe.dicom'
INPUT_DIR = './input'
OUTPUT_DIR = './output'

# OCR and GPU settings
ENABLE_OCR = True  # Enable OCR-based pixel redaction
USE_GPU = False    # Use GPU for OCR (requires CUDA)

# Compression: "none" | "jpeg" | "jpeg2000" | "rle"
COMPRESSION = "jpeg2000"

# ============================================================
# LOOKUP TABLE CONFIGURATION
# ============================================================
# Lookup tables enable:
# 1. PatientID/PatientName replacement in DICOM headers
# 2. Path-based ID replacement (e.g., /data/PATIENT001/... → /data/LOOKUP001/...)

LOOKUP_TABLE_PATH = './config/lookup_table.tsv'

# Create lookup table (TSV format with two columns):
# PatientID    LookupID
# PATIENT001   ANON001
# PATIENT002   ANON002

import pandas as pd
lookup_df = pd.DataFrame({
    'PatientID': ['PATIENT001', 'PATIENT002', 'PATIENT003'],
    'LookupID': ['ANON001', 'ANON002', 'ANON003']
})
lookup_df.to_csv(LOOKUP_TABLE_PATH, sep='\t', index=False)

# ============================================================
# CUSTOM PII PATTERNS CONFIGURATION
# ============================================================
# Define site-specific PII patterns (JSON format)

import json

custom_patterns = {
    "MEDICAL_RECORD_NUMBER": r"MRN[0-9]{7}",
    "STUDY_ID": r"STUDY-[A-Z]{2}-[0-9]{4}",
    "SITE_ID": r"SITE[0-9]{3}",
    "DATE_MDY": r"[0-9]{2}/[0-9]{2}/[0-9]{4}",
    "PROTOCOL_NUMBER": r"PROTO-[0-9]{5}"
}

CUSTOM_PII_PATTERNS_PATH = './config/custom_pii_patterns.json'
with open(CUSTOM_PII_PATTERNS_PATH, 'w') as f:
    json.dump(custom_patterns, f, indent=2)

# ============================================================
# PII DETECTION MODE
# ============================================================
# False = Redact detected PII
# True = Draw boxes around detected PII (for validation)
MARK_PII_MODE = False

# Export detected PII to CSV for review
PII_OUTPUT_CSV = './output/detected_pii.csv'

# ============================================================
# CREATE PIPELINE INSTANCE
# ============================================================
pipeline = BatchPipeline(
    recipe_path=RECIPE_PATH,
    enable_ocr=ENABLE_OCR,
    use_gpu=USE_GPU,
    compression=COMPRESSION,
    lookup_table=LOOKUP_TABLE_PATH,
    custom_pii_patterns=CUSTOM_PII_PATTERNS_PATH,
    mark_pii_mode=MARK_PII_MODE,
    pii_output_file=PII_OUTPUT_CSV,
)

print("✓ Pipeline configured with:")
print(f"  - Lookup table: {LOOKUP_TABLE_PATH}")
print(f"  - Custom PII patterns: {CUSTOM_PII_PATTERNS_PATH}")
print(f"  - Compression: {COMPRESSION}")
print(f"  - OCR enabled: {ENABLE_OCR}")
```

### Upload Configuration Files to S3

```python
from examples.s3_integration import S3Handler

s3 = S3Handler(region='us-east-1')

# Upload lookup table to S3
s3.upload_file(
    local_path='./config/lookup_table.tsv',
    bucket='my-config-bucket',
    key='config/lookup_table.tsv'
)

# Upload custom PII patterns to S3
s3.upload_file(
    local_path='./config/custom_pii_patterns.json',
    bucket='my-config-bucket',
    key='config/custom_pii_patterns.json'
)

# Upload recipe to S3
s3.upload_file(
    local_path='./my_recipe.dicom',
    bucket='my-config-bucket',
    key='recipes/my_recipe.dicom'
)

print("✓ Configuration files uploaded to S3")
```

---

### Basic S3 Usage (Simple Configuration)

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

#### Python Script with Full Configuration

```python
from examples.s3_integration import run_pipeline_with_s3

result = run_pipeline_with_s3(
    # S3 locations
    input_bucket='my-dicom-input',
    input_prefix='raw/batch1/',
    output_bucket='my-dicom-output',
    output_prefix='deid/batch1/',
    
    # Recipe (local path or S3 URI)
    recipe_path='./my_recipe.dicom',  # or 's3://my-config-bucket/recipes/recipe.dicom'
    
    # Processing options
    enable_ocr=True,
    use_gpu=False,
    compression='jpeg2000',
    
    # Lookup table (local path or S3 URI)
    lookup_table='./config/lookup_table.tsv',  # or 's3://my-config-bucket/config/lookup_table.tsv'
    
    # Custom PII patterns (local path or S3 URI)
    custom_pii_patterns='./config/custom_pii_patterns.json',  # or 's3://bucket/config/patterns.json'
    
    # PII detection mode
    mark_pii_mode=False,  # True = mark with boxes, False = redact
    pii_output_file='./detected_pii.csv',  # Export PII detections to CSV
    
    # AWS region
    region='us-east-1'
)

print(f"Processed {result['files_processed']} files")
print(f"Output location: {result['output_location']}")
print(f"PII detections: {result.get('pii_detections', 0)}")
print(f"Lookup mappings: {result.get('lookup_mappings', 0)}")
```

### S3 URI Format

You can reference S3 files directly:

```bash
python examples/s3_integration.py \
    --input-bucket my-dicom-input \
    --input-prefix raw/ \
    --output-bucket my-dicom-output \
    --output-prefix deid/ \
    --recipe s3://my-config-bucket/recipes/standard_recipe.dicom \
    --lookup-table s3://my-config-bucket/config/lookup_table.tsv \
    --custom-pii-patterns s3://my-config-bucket/config/custom_patterns.json \
    --enable-ocr \
    --compression jpeg2000
```

---

## Lookup Table Configuration

Lookup tables enable **reversible de-identification** by mapping original patient identifiers to anonymized identifiers. This is essential when you need to maintain the ability to identify which anonymized records correspond to specific patients.

### Understanding Lookup Tables

A lookup table is a tab-separated values (TSV) file with two columns:

```
PatientID    LookupID
PATIENT001   ANON001
PATIENT002   ANON002
PATIENT003   ANON003
```

**Key features:**
- **PatientID**: Original identifier from the DICOM header (PatientID or PatientName field)
- **LookupID**: Anonymized replacement identifier (convention: ANON + zero-padded number)
- **Header replacement**: All occurrences in DICOM headers are replaced
- **Path-based replacement**: Can also replace IDs in directory paths (e.g., `/data/PATIENT001/` → `/data/ANON001/`)

### Creating a Lookup Table

#### Method 1: From Existing Patient List (Recommended)

```python
import pandas as pd

# If you have a list of patient identifiers
patient_ids = ['PATIENT001', 'PATIENT002', 'PATIENT003', 'PATIENT004', 'PATIENT005']

# Create anonymized mappings with zero-padded format
lookup_data = {
    'PatientID': patient_ids,
    'LookupID': [f'ANON{i+1:05d}' for i in range(len(patient_ids))]  # ANON00001, ANON00002, ...
}

lookup_df = pd.DataFrame(lookup_data)

# Save as TSV (tab-separated values - important!)
lookup_path = './config/lookup_table.tsv'
lookup_df.to_csv(lookup_path, sep='\t', index=False)

print(lookup_df)
# PatientID    LookupID
# PATIENT001   ANON00001
# PATIENT002   ANON00002
# ...
```

#### Method 2: Extract from DICOM Files

```python
import os
import pydicom
import pandas as pd

# Scan all DICOM files to extract unique patient IDs
dicom_dir = './input'
unique_patients = set()

for root, dirs, files in os.walk(dicom_dir):
    for file in files:
        if file.endswith('.dcm'):
            try:
                dcm = pydicom.dcmread(os.path.join(root, file))
                # Extract unique patient ID
                patient_id = dcm.get('PatientID', 'UNKNOWN')
                unique_patients.add(str(patient_id))
            except Exception as e:
                print(f"Error reading {file}: {e}")

# Create lookup table
patient_ids = sorted(list(unique_patients))
lookup_data = {
    'PatientID': patient_ids,
    'LookupID': [f'ANON{i+1:05d}' for i in range(len(patient_ids))]
}

lookup_df = pd.DataFrame(lookup_data)
lookup_path = './config/lookup_table.tsv'
lookup_df.to_csv(lookup_path, sep='\t', index=False)

print(f"Created lookup table for {len(patient_ids)} unique patients")
```

#### Method 3: Manual Creation with Custom Numbering

```python
import pandas as pd

# Manual mapping if you need specific ID assignments
lookup_data = {
    'PatientID': ['PATIENT-2024-001', 'PATIENT-2024-002', 'PATIENT-2024-003'],
    'LookupID': ['RANDOMID-7FA291', 'RANDOMID-3BC847', 'RANDOMID-9ED621']
}

lookup_df = pd.DataFrame(lookup_data)
lookup_df.to_csv('./config/lookup_table.tsv', sep='\t', index=False)
```

### Using Lookup Tables in Local Pipeline

```python
from deid_lab.pipeline.batch import BatchPipeline

pipeline = BatchPipeline(
    recipe_path='./my_recipe.dicom',
    enable_ocr=True,
    compression='jpeg2000',
    lookup_table='./config/lookup_table.tsv'  # Reference the lookup table
)

results = pipeline.run(
    input_path='./dicom_input',
    output_path='./dicom_output'
)

print(f"Processed {len(results)} files")
print(f"ID mappings applied: {len(pd.read_csv('./config/lookup_table.tsv', sep='\t'))}")
```

### Using Lookup Tables with S3

When processing files from S3, you can reference the lookup table as a local path or S3 URI:

```python
from examples.s3_integration import run_pipeline_with_s3

# Option 1: Local lookup table
result = run_pipeline_with_s3(
    input_bucket='my-dicom-input',
    input_prefix='raw/',
    output_bucket='my-dicom-output',
    output_prefix='deid/',
    recipe_path='./my_recipe.dicom',
    lookup_table='./config/lookup_table.tsv',  # Local file
    enable_ocr=True,
    region='us-east-1'
)

# Option 2: S3 lookup table (shared across multiple S3 jobs)
result = run_pipeline_with_s3(
    input_bucket='my-dicom-input',
    input_prefix='raw/',
    output_bucket='my-dicom-output',
    output_prefix='deid/',
    recipe_path='s3://my-config-bucket/recipes/my_recipe.dicom',
    lookup_table='s3://my-config-bucket/config/lookup_table.tsv',  # S3 file
    enable_ocr=True,
    region='us-east-1'
)
```

### Best Practices

1. **Naming Convention**: Use consistent zero-padded format (ANON00001, ANON00002, etc.)
   
2. **Security**: Keep lookup tables encrypted and stored securely
   ```bash
   # Encrypt before uploading to S3
   gpg --encrypt --recipient your-key-id lookup_table.tsv
   
   # Upload encrypted file
   aws s3 cp lookup_table.tsv.gpg s3://my-config-bucket/config/
   ```

3. **Versioning**: Include version numbers in filename
   ```
   lookup_table_v1.tsv
   lookup_table_v2.tsv
   ```
   
4. **Backup**: Keep backups in secure location
   ```bash
   # Create backup
   cp lookup_table.tsv lookup_table_backup_2024-01-15.tsv
   ```

5. **Validation**: Verify lookup table integrity before processing
   ```python
   import pandas as pd
   
   lookup_df = pd.read_csv('./config/lookup_table.tsv', sep='\t')
   
   # Check for duplicates
   if lookup_df.duplicated(subset=['PatientID']).any():
       print("ERROR: Duplicate PatientIDs found!")
   
   if lookup_df.duplicated(subset=['LookupID']).any():
       print("ERROR: Duplicate LookupIDs found!")
   
   print(f"✓ Valid lookup table: {len(lookup_df)} mappings")
   ```

### Complete Lookup Table Workflow

```python
import pandas as pd
from examples.s3_integration import S3Handler, run_pipeline_with_s3

# ============================================================
# STEP 1: Extract patient IDs from DICOM files
# ============================================================
import os
import pydicom

dicom_dir = './input'
unique_patients = set()

for root, dirs, files in os.walk(dicom_dir):
    for file in files:
        if file.endswith('.dcm'):
            dcm = pydicom.dcmread(os.path.join(root, file))
            unique_patients.add(str(dcm.get('PatientID', 'UNKNOWN')))

print(f"Found {len(unique_patients)} unique patients")

# ============================================================
# STEP 2: Create lookup table
# ============================================================
patient_ids = sorted(list(unique_patients))
lookup_data = {
    'PatientID': patient_ids,
    'LookupID': [f'ANON{i+1:06d}' for i in range(len(patient_ids))]
}

lookup_df = pd.DataFrame(lookup_data)
lookup_path = './config/lookup_table.tsv'
lookup_df.to_csv(lookup_path, sep='\t', index=False)

print(f"✓ Created lookup table: {lookup_path}")

# ============================================================
# STEP 3: Upload to S3 (optional, for shared access)
# ============================================================
s3 = S3Handler(region='us-east-1')

s3.upload_file(
    local_path=lookup_path,
    bucket='my-config-bucket',
    key='config/lookup_table.tsv'
)

print("✓ Uploaded to S3: s3://my-config-bucket/config/lookup_table.tsv")

# ============================================================
# STEP 4: Process with lookup table
# ============================================================
result = run_pipeline_with_s3(
    input_bucket='my-dicom-input',
    input_prefix='batch1/',
    output_bucket='my-dicom-output',
    output_prefix='deid_batch1/',
    recipe_path='./my_recipe.dicom',
    lookup_table='s3://my-config-bucket/config/lookup_table.tsv',
    enable_ocr=True,
    region='us-east-1'
)

print(f"✓ Processed {result['files_processed']} files with lookup table")

# ============================================================
# STEP 5: Review mapping results
# ============================================================
print("\nPatient ID Mappings:")
print(lookup_df.to_string(index=False))
```

---

## Custom PII Patterns Configuration

Beyond the standard DICOM headers and pixel-based PII (names, dates, medical record numbers), your data may contain site-specific or study-specific identifiers. Custom PII patterns allow you to define regex-based patterns for these identifiers.

### Understanding Custom PII Patterns

A custom patterns file is a JSON object mapping pattern names to regular expressions:

```json
{
    "MEDICAL_RECORD_NUMBER": "MRN[0-9]{7}",
    "STUDY_ID": "STUDY-[A-Z]{2}-[0-9]{4}",
    "SITE_ID": "SITE[0-9]{3}"
}
```

The pipeline will:
1. Scan all text content (DICOM headers, pixel text)
2. Apply each regex pattern to find matches
3. Redact or mark matches based on `mark_pii_mode` setting
4. Export matches to CSV if `pii_output_file` is specified

### Creating Custom PII Patterns

#### Step 1: Define Patterns

```python
import json
import re

# Define your site-specific patterns
custom_patterns = {
    # Medical record numbers: MRN followed by 7 digits
    "MEDICAL_RECORD_NUMBER": r"MRN[0-9]{7}",
    
    # Study identifiers: STUDY-XX-XXXX format
    "STUDY_ID": r"STUDY-[A-Z]{2}-[0-9]{4}",
    
    # Site identifiers: SITE followed by 3 digits
    "SITE_ID": r"SITE[0-9]{3}",
    
    # Protocol numbers: PROTO-5 digits
    "PROTOCOL_NUMBER": r"PROTO-[0-9]{5}",
    
    # Phone numbers: XXX-XXX-XXXX
    "PHONE_NUMBER": r"[0-9]{3}-[0-9]{3}-[0-9]{4}",
    
    # Email addresses
    "EMAIL": r"[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}",
    
    # Dates in MM/DD/YYYY format
    "DATE_MMDDYYYY": r"[0-9]{2}/[0-9]{2}/[0-9]{4}",
}

# Save to JSON file
pattern_path = './config/custom_pii_patterns.json'
with open(pattern_path, 'w') as f:
    json.dump(custom_patterns, f, indent=2)

print(f"✓ Created patterns file: {pattern_path}")
```

#### Step 2: Test Your Patterns

```python
import re
import json

# Load patterns
with open('./config/custom_pii_patterns.json', 'r') as f:
    patterns = json.load(f)

# Test data
test_text = """
Patient Study: STUDY-AB-1234
Primary Clinic Site: SITE001
Medical Record: MRN1234567
Contact: john.doe@hospital.org or 555-123-4567
Date of Visit: 01/15/2024
Protocol: PROTO-12345
"""

print("Testing custom PII patterns:\n")

for pattern_name, regex_pattern in patterns.items():
    matches = re.findall(regex_pattern, test_text)
    if matches:
        print(f"✓ {pattern_name}:")
        for match in matches:
            print(f"  - {match}")
```

**Output:**
```
Testing custom PII patterns:

✓ STUDY_ID:
  - STUDY-AB-1234
✓ SITE_ID:
  - SITE001
✓ MEDICAL_RECORD_NUMBER:
  - MRN1234567
✓ EMAIL:
  - john.doe@hospital.org
✓ PHONE_NUMBER:
  - 555-123-4567
✓ DATE_MMDDYYYY:
  - 01/15/2024
✓ PROTOCOL_NUMBER:
  - PROTO-12345
```

### Using Custom Patterns in Pipeline

#### Local Processing

```python
from deid_lab.pipeline.batch import BatchPipeline

pipeline = BatchPipeline(
    recipe_path='./my_recipe.dicom',
    enable_ocr=True,
    compression='jpeg2000',
    custom_pii_patterns='./config/custom_pii_patterns.json',
    mark_pii_mode=False,  # Redact detected patterns
    pii_output_file='./output/detected_pii.csv'  # Export findings
)

results = pipeline.run(
    input_path='./dicom_input',
    output_path='./dicom_output'
)

# Review detected PII
import pandas as pd
pii_csv = pd.read_csv('./output/detected_pii.csv')
print(pii_csv.head(10))
```

#### S3 Processing

```python
from examples.s3_integration import run_pipeline_with_s3

result = run_pipeline_with_s3(
    input_bucket='my-dicom-input',
    input_prefix='study1/',
    output_bucket='my-dicom-output',
    output_prefix='study1_deid/',
    recipe_path='./my_recipe.dicom',
    custom_pii_patterns='s3://my-config-bucket/config/custom_pii_patterns.json',
    enable_ocr=True,
    mark_pii_mode=False,  # Redact patterns
    pii_output_file='./study1_detected_pii.csv',
    region='us-east-1'
)

# Review results
import pandas as pd
pii_df = pd.read_csv('./study1_detected_pii.csv')
print(f"Detected {len(pii_df)} PII occurrences across patterns:")
print(pii_df.groupby('pattern_name')['filename'].count())
```

### Advanced Pattern Examples

```python
{
    # Hospital-specific patterns
    "HOSPITAL_ACCESSION": r"ACC[0-9]{8}H",
    "RADIOLOGIST_ID": r"RAD[0-9]{5}",
    
    # Multi-digit codes
    "TREATMENT_CODE": r"TRX-[0-9]{6}",
    "DEPARTMENT_CODE": r"DEPT-[A-Z]{1,3}",
    
    # Date variations
    "DATE_DDMMYYYY": r"[0-9]{2}-[0-9]{2}-[0-9]{4}",
    "DATE_YYYYMMDD": r"[0-9]{4}[0-9]{2}[0-9]{2}",
    
    # Medical terms frequently used as identifiers
    "PATHOLOGY_ID": r"PATH-[A-Z]{2}[0-9]{6}",
    "LAB_SPECIMEN_ID": r"SPEC[0-9]{7}",
    
    # IP addresses (if present in text)
    "IP_ADDRESS": r"[0-9]{1,3}\.[0-9]{1,3}\.[0-9]{1,3}\.[0-9]{1,3}",
    
    # URL patterns
    "URL": r"https?://[^\s]+",
}
```

### Best Practices for Custom Patterns

1. **Start Specific**: Begin with narrow, specific patterns to reduce false positives
   ```python
   # Better: Specific format
   "MEDICAL_RECORD_NUMBER": r"MRN[0-9]{7}"
   
   # Avoid: Too broad
   "NUMBERS": r"[0-9]+"
   ```

2. **Test Thoroughly**: Always test patterns against sample data
   ```python
   import re
   
   regex = r"MRN[0-9]{7}"
   test_cases = [
       ("MRN1234567", True),      # Should match
       ("MRN123456", False),      # Should NOT match (too short)
       ("MRNA234567", False),     # Should NOT match (has letter)
       ("MRN 1234567", False),    # Should NOT match (has space)
   ]
   
   for text, expected in test_cases:
       match = bool(re.search(regex, text))
       status = "✓" if match == expected else "✗"
       print(f"{status} '{text}': {'match' if match else 'no match'}")
   ```

3. **Document Patterns**: Include comments explaining each pattern
   ```python
   patterns = {
       # Hospital Identifiers
       "MRN": r"MRN[0-9]{7}",  # Medical Record Number: MRN + 7 digits
       "STUDY_ID": r"STUDY-[A-Z]{2}-[0-9]{4}",  # Study code: STUDY-XX-XXXX
       
       # Dates
       "DATE_MMDDYYYY": r"[0-9]{2}/[0-9]{2}/[0-9]{4}",  # MM/DD/YYYY format
   }
   ```

4. **Handle Edge Cases**: Consider variations
   ```python
   # Pattern that handles optional spaces
   "MRN_FLEXIBLE": r"MRN\s*[0-9]{7}"  # MRN1234567 or "MRN 1234567"
   ```

5. **Version Control**: Track pattern changes
   ```
   custom_pii_patterns_v1.json
   custom_pii_patterns_v2.json  # Added PHONE_NUMBER pattern
   custom_pii_patterns_v3.json  # Added EMAIL pattern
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

### Basic Pipeline Usage with Full Configuration

```python
from deid_lab.pipeline.batch import BatchPipeline
import pandas as pd
import json

# ============================================================
# CONFIGURE PIPELINE WITH ALL OPTIONS
# ============================================================

# Create lookup table (if you have patient identifiers to anonymize)
patients = ['PATIENT001', 'PATIENT002', 'PATIENT003']
lookup_df = pd.DataFrame({
    'PatientID': patients,
    'LookupID': [f'ANON{i+1:05d}' for i in range(len(patients))]
})
lookup_df.to_csv('./config/lookup_table.tsv', sep='\t', index=False)

# Create custom PII patterns (if you have site-specific identifiers)
custom_patterns = {
    "MEDICAL_RECORD_NUMBER": r"MRN[0-9]{7}",
    "STUDY_ID": r"STUDY-[A-Z]{2}-[0-9]{4}",
    "SITE_ID": r"SITE[0-9]{3}"
}
with open('./config/custom_pii_patterns.json', 'w') as f:
    json.dump(custom_patterns, f)

# Instantiate pipeline with full configuration
pipeline = BatchPipeline(
    recipe_path='./recipe.dicom',
    enable_ocr=True,
    use_gpu=False,
    compression='jpeg2000',
    lookup_table='./config/lookup_table.tsv',        # For PatientID replacement
    custom_pii_patterns='./config/custom_pii_patterns.json',  # For site-specific PII
    mark_pii_mode=False,                              # False = redact, True = mark boxes
    pii_output_file='./output/detected_pii.csv'       # Export PII findings
)

# Run processing
results = pipeline.run(
    input_path='./dicom_input',
    output_path='./dicom_output'
)

print(f"✓ Processed {len(results)} files")

# Review results
import pandas as pd
pii_csv = pd.read_csv('./output/detected_pii.csv')
print(f"✓ Detected PII: {len(pii_csv)} occurrences")
print(pii_csv.groupby('pattern_name')['filename'].count())
```

### S3 Integration in Notebook with Full Configuration

```python
from examples.s3_integration import run_pipeline_with_s3
import pandas as pd
import json

# ============================================================
# LOAD OR CREATE CONFIGURATION FILES
# ============================================================

# Lookup table (local or S3 URI)
lookup_table_path = './config/lookup_table.tsv'
# Option: lookup_table_path = 's3://my-config-bucket/config/lookup_table.tsv'

# Custom PII patterns (local or S3 URI)
patterns_path = './config/custom_pii_patterns.json'
# Option: patterns_path = 's3://my-config-bucket/config/custom_patterns.json'

# ============================================================
# PROCESS S3 DATA WITH FULL CONFIGURATION
# ============================================================

result = run_pipeline_with_s3(
    input_bucket='my-input-bucket',
    input_prefix='dicom/raw/',
    output_bucket='my-output-bucket',
    output_prefix='dicom/deid/',
    recipe_path='./recipe.dicom',  # or 's3://config-bucket/recipes/recipe.dicom'
    enable_ocr=True,
    use_gpu=False,
    compression='jpeg2000',
    lookup_table=lookup_table_path,        # Include lookup table mapping
    custom_pii_patterns=patterns_path,     # Include custom PII patterns
    mark_pii_mode=False,                   # Redact detected PII
    pii_output_file='./s3_detected_pii.csv',  # Export findings
    region='us-east-1'
)

print(f"✓ Processed {result['files_processed']} files")
print(f"✓ Output: {result['output_location']}")
print(f"✓ PII detections: {result.get('pii_detections', 0)}")

# Review PII findings
import pandas as pd
pii_df = pd.read_csv('./s3_detected_pii.csv')
print("\nPII Summary by Pattern:")
print(pii_df.groupby('pattern_name')['filename'].count())
```

### Parallel Processing in Notebook with Full Configuration

```python
from pathlib import Path
from examples.parallel_processing import ProcessingJob, run_parallel_multiprocessing
import pandas as pd
import json

# ============================================================
# CONFIGURATION (SHARED ACROSS ALL JOBS)
# ============================================================

# Create shared lookup table
patients = ['PATIENT001', 'PATIENT002', 'PATIENT003']
lookup_df = pd.DataFrame({
    'PatientID': patients,
    'LookupID': [f'ANON{i+1:05d}' for i in range(len(patients))]
})
lookup_path = './config/lookup_table.tsv'
lookup_df.to_csv(lookup_path, sep='\t', index=False)

# Create shared custom patterns
custom_patterns = {
    "MRN": r"MRN[0-9]{7}",
    "STUDY_ID": r"STUDY-[A-Z]{2}-[0-9]{4}"
}
patterns_path = './config/custom_pii_patterns.json'
with open(patterns_path, 'w') as f:
    json.dump(custom_patterns, f)

# ============================================================
# CREATE PARALLEL JOBS WITH FULL CONFIGURATION
# ============================================================

jobs = [
    ProcessingJob(
        job_id=0,
        input_path=Path('./data/batch_0'),
        output_path=Path('./output/batch_0'),
        recipe_path=Path('./recipe.dicom'),
        enable_ocr=True,
        use_gpu=False,
        compression='jpeg2000',
        lookup_table=lookup_path,           # Shared across jobs
        custom_pii_patterns=patterns_path,  # Shared across jobs
        mark_pii_mode=False,
        pii_output_file='./output/batch_0_pii.csv'  # Per-job PII output
    ),
    ProcessingJob(
        job_id=1,
        input_path=Path('./data/batch_1'),
        output_path=Path('./output/batch_1'),
        recipe_path=Path('./recipe.dicom'),
        enable_ocr=True,
        use_gpu=False,
        compression='jpeg2000',
        lookup_table=lookup_path,
        custom_pii_patterns=patterns_path,
        mark_pii_mode=False,
        pii_output_file='./output/batch_1_pii.csv'
    ),
    ProcessingJob(
        job_id=2,
        input_path=Path('./data/batch_2'),
        output_path=Path('./output/batch_2'),
        recipe_path=Path('./recipe.dicom'),
        enable_ocr=True,
        use_gpu=False,
        compression='jpeg2000',
        lookup_table=lookup_path,
        custom_pii_patterns=patterns_path,
        mark_pii_mode=False,
        pii_output_file='./output/batch_2_pii.csv'
    ),
]

# ============================================================
# EXECUTE PARALLEL PROCESSING
# ============================================================

results = run_parallel_multiprocessing(jobs, num_workers=3)

# Summary
successful = sum(1 for r in results if r['success'])
print(f"✓ Completed: {successful}/{len(results)} jobs")

# Aggregate PII findings
all_pii = []
for i in range(len(jobs)):
    try:
        pii_df = pd.read_csv(f'./output/batch_{i}_pii.csv')
        all_pii.append(pii_df)
    except:
        pass

if all_pii:
    combined_pii = pd.concat(all_pii, ignore_index=True)
    print(f"\n✓ Total PII detections: {len(combined_pii)}")
    print(combined_pii.groupby('pattern_name')['filename'].count())
```

### Parallel S3 Processing in Notebook

```python
from pathlib import Path
from examples.s3_integration import S3Handler, run_pipeline_with_s3
from concurrent.futures import ThreadPoolExecutor
import pandas as pd

# ============================================================
# UPLOAD CONFIGURATION FILES TO S3
# ============================================================

s3 = S3Handler(region='us-east-1')

# Upload lookup table
s3.upload_file(
    local_path='./config/lookup_table.tsv',
    bucket='my-config-bucket',
    key='config/lookup_table.tsv'
)

# Upload patterns
s3.upload_file(
    local_path='./config/custom_pii_patterns.json',
    bucket='my-config-bucket',
    key='config/custom_patterns.json'
)

print("✓ Configuration files uploaded to S3")

# ============================================================
# PROCESS MULTIPLE S3 PREFIXES IN PARALLEL
# ============================================================

prefixes = ['study1/', 'study2/', 'study3/']

def process_study(prefix):
    """Process a single study prefix"""
    return run_pipeline_with_s3(
        input_bucket='my-input-bucket',
        input_prefix=prefix,
        output_bucket='my-output-bucket',
        output_prefix=f'deid/{prefix}',
        recipe_path='./recipe.dicom',
        lookup_table='s3://my-config-bucket/config/lookup_table.tsv',
        custom_pii_patterns='s3://my-config-bucket/config/custom_patterns.json',
        enable_ocr=True,
        compression='jpeg2000',
        mark_pii_mode=False,
        pii_output_file=f'./pii_results_{prefix.replace("/", "")}.csv',
        region='us-east-1'
    )

# Execute in parallel
with ThreadPoolExecutor(max_workers=3) as executor:
    results = list(executor.map(process_study, prefixes))

# Summary
total_files = sum(r['files_processed'] for r in results)
print(f"✓ Total files processed: {total_files}")
print(f"✓ Processed {len(results)} studies in parallel")
```

### Progress Tracking in Notebook

```python
from tqdm.notebook import tqdm
from examples.parallel_processing import ProcessingJob, run_parallel_multiprocessing

# Create jobs with configuration
jobs = [...]  # Your job list

# Process with progress bar
results = []
for job in tqdm(jobs, desc="Processing batches"):
    # Or use multiprocessing with progress tracking:
    result = run_parallel_multiprocessing([job], num_workers=1)
    results.extend(result)

print(f"✓ Completed {len(results)} jobs")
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
