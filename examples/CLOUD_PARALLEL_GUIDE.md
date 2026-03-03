# Cloud and Parallel Processing Guide

This guide covers advanced usage patterns for running the DEID Lab pipeline in cloud environments with parallel processing.

## Table of Contents

1. [S3 Integration](#s3-integration)
2. [Pipeline Configuration](#pipeline-configuration-before-running-on-cloud)
3. [Lookup Table Configuration](#lookup-table-configuration)
4. [Custom PII Patterns Configuration](#custom-pii-patterns-configuration)
5. [Archive Processing](#archive-processing-zip-tar)
6. [S3 Archive Processing](#s3-archive-processing)
7. [Parallel Processing](#parallel-processing)
8. [Jupyter Notebook Usage](#jupyter-notebook-usage)
9. [AWS Setup](#aws-setup)
10. [Performance Tuning](#performance-tuning)

---

## S3 Integration

### Prerequisites

All required dependencies (including `boto3` for S3, `paddlepaddle` for OCR, and `pylibjpeg` libraries for JPEG2000 compression) are automatically installed with the package.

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

## Archive Processing (ZIP/TAR)

Process DICOM files stored in compressed archives with optional path-based ID replacement.

### Supported Archive Formats

| Format | Extension | Use Case |
|--------|-----------|----------|
| ZIP | `.zip` | Cross-platform compatibility, moderate compression |
| TAR | `.tar` | No compression, fastest extraction |
| TAR.GZ | `.tar.gz`, `.tgz` | Excellent for Unix/Linux, good compression ratio |
| TAR.BZ2 | `.tar.bz2`, `.tbz`, `.tbz2` | Maximum compression, slower processing |

### Key Features

- **Extract from archives**: Automatically extracts DICOM files from archives
- **Process normally**: Applies full de-identification pipeline (OCR, redaction, etc.)
- **Format preservation**: Output in same format as input or as uncompressed directory
- **Path ID replacement**: Optional replacement of patient IDs in directory paths using lookup tables
- **Nested support**: Handles any nested directory structure inside archives

### Basic Archive Processing

#### Command Line

```bash
# Process ZIP archive and output as ZIP
python examples/archive_processing.py \
    --input-archive data.zip \
    --output-archive output.zip \
    --recipe recipe.dicom \
    --enable-ocr \
    --compression jpeg2000

# Process TAR.GZ and output uncompressed
python examples/archive_processing.py \
    --input-archive data.tar.gz \
    --output-dir ./output_directory \
    --recipe recipe.dicom \
    --no-preserve-format

# Process archive with path ID replacement
python examples/archive_processing.py \
    --input-archive archive_with_patient_ids.zip \
    --output-archive anonymized_archive.zip \
    --recipe recipe.dicom \
    --lookup-table lookup_table.tsv \
    --replace-path-ids \
    --enable-ocr
```

#### Python API

```python
from deid_lab.pipeline.batch import BatchPipeline

# Simple archive processing (preserve format)
pipeline = BatchPipeline(
    recipe_path='./recipe.dicom',
    enable_ocr=True,
    compression='jpeg2000',
    preserve_archive_format=True,  # Keep as ZIP
)

result = pipeline.run_job(
    input_dir='./data.zip',
    output_dir='./output.zip'
)

print(f"Processed {result.processed_files} files")
```

### Archive Processing with Path ID Replacement

Replace patient IDs found in directory paths with anonymized IDs from lookup table.

Example transformation:
```
Input:  /PATIENT001/study/image.dcm
Output: /ANON001/study/image.dcm
```

#### Setup

```python
import pandas as pd
from deid_lab.pipeline.batch import BatchPipeline

# Create lookup table
lookup_data = {
    'PatientID': ['PATIENT001', 'PATIENT002', 'PATIENT003'],
    'LookupID': ['ANON001', 'ANON002', 'ANON003']
}
lookup_df = pd.DataFrame(lookup_data)
lookup_df.to_csv('./config/lookup_table.tsv', sep='\t', index=False)

# Create pipeline with path replacement enabled
pipeline = BatchPipeline(
    recipe_path='./recipe.dicom',
    enable_ocr=True,
    compression='jpeg2000',
    lookup_table='./config/lookup_table.tsv',
    replace_path_ids=True,  # Enable path-based ID replacement
    preserve_archive_format=True,
)

# Process archive
result = pipeline.run_job(
    input_dir='./archive_with_patient_ids.zip',
    output_dir='./anonymized_archive.zip'
)

print(f"✓ Processed {result.processed_files} files")
print(f"✓ Replaced IDs in directory paths")
```

### Output Format Options

#### Option 1: Preserve Archive Format (Recommended)

Outputs in the same format as the input. Ideal for storage and sharing.

```python
pipeline = BatchPipeline(
    recipe_path='./recipe.dicom',
    preserve_archive_format=True,  # Keep original format
)

# Process ZIP → outputs ZIP
result = pipeline.run_job(
    input_dir='./data.zip',
    output_dir='./output.zip'
)

# Process TAR.GZ → outputs TAR.GZ
result = pipeline.run_job(
    input_dir='./data.tar.gz',
    output_dir='./output.tar.gz'
)
```

#### Option 2: Uncompressed Output

Outputs as an uncompressed directory. Useful for post-processing or when compression is handled separately.

```python
pipeline = BatchPipeline(
    recipe_path='./recipe.dicom',
    preserve_archive_format=False,  # Output as directory
)

# Process ZIP → outputs directory
result = pipeline.run_job(
    input_dir='./data.zip',
    output_dir='./output_directory/'
)
```

### Archive Format Detection

Automatically detect and process different archive formats:

```python
from deid_lab.pipeline.archive_handler import ArchiveHandler

# Detect format
fmt = ArchiveHandler.detect_archive_format('data.tar.gz')
print(fmt)  # ArchiveFormat.TAR_GZ

# Check if file is supported
if ArchiveHandler.is_archive('myfile.zip'):
    print("Supported archive format")
else:
    print("Unsupported format")
```

### Processing Multiple Archives

Process several archives in a loop, preserving each format:

```python
from pathlib import Path
from deid_lab.pipeline.batch import BatchPipeline
from deid_lab.pipeline.archive_handler import ArchiveHandler

archive_files = [
    './data/study_01.zip',
    './data/study_02.tar.gz',
    './data/study_03.tar.bz2',
]

pipeline = BatchPipeline(
    recipe_path='./recipe.dicom',
    enable_ocr=True,
    lookup_table='./config/lookup_table.tsv',
    replace_path_ids=True,
    preserve_archive_format=True,
)

results = []
for archive_file in archive_files:
    fmt = ArchiveHandler.detect_archive_format(archive_file)
    print(f"Processing {Path(archive_file).name} ({fmt.value})")
    
    # Generate output with same extension
    output_file = Path('./output') / Path(archive_file).name
    
    result = pipeline.run_job(
        input_dir=archive_file,
        output_dir=str(output_file)
    )
    
    results.append({
        'input': archive_file,
        'format': fmt.value,
        'files': result.processed_files,
        'success': result.status == 'completed'
    })

# Print summary
for r in results:
    status = "✓" if r['success'] else "✗"
    print(f"{status} {Path(r['input']).name:25} ({r['format']:8}) {r['files']:3} files")
```

### Archive Processing with Custom PII Patterns

Combine archive processing with custom PII pattern detection:

```python
from deid_lab.pipeline.batch import BatchPipeline

pipeline = BatchPipeline(
    recipe_path='./recipe.dicom',
    enable_ocr=True,
    compression='jpeg2000',
    lookup_table='./config/lookup_table.tsv',
    custom_pii_patterns='./config/custom_pii_patterns.json',  # Site-specific patterns
    replace_path_ids=True,
    pii_output_file='./output/detected_pii.csv',  # Export findings
    preserve_archive_format=True,
)

result = pipeline.run_job(
    input_dir='./archive.zip',
    output_dir='./output_archive.zip'
)

# Review PII detections
import pandas as pd
pii_df = pd.read_csv('./output/detected_pii.csv')
print(f"Detected PII patterns:")
print(pii_df.groupby('pattern_name')['filename'].count())
```

### Best Practices

1. **Disk Space Planning**
   - Archives are extracted to temporary directories
   - Need space for: extraction + processing + compression
   - Monitor for archives >10GB

2. **Format Selection**
   - **ZIP**: Best for general use, good cross-platform support
   - **TAR.GZ**: Preferred for Unix/Linux, excellent compression
   - **TAR.BZ2**: Best compression, but slower on large files
   - **TAR**: Fastest for extraction if compression not needed

3. **Path ID Replacement**
   - Only works with IDs exactly matching lookup table keys
   - Case-sensitive matching
   - Replaces complete path components only
   - Example: `PATIENT001` replaces, but `PATIENT001_suffix` does not

4. **Error Handling**
   - Non-DICOM files in archives are preserved as-is
   - Processing continues even if some files fail
   - Check result status and error count

5. **Large Archives**
   - Consider splitting very large archives (>20GB)
   - Process in batches to manage memory
   - Use `preserve_archive_format=False` for faster processing if re-compression can be done later

### Troubleshooting Archive Processing

| Issue | Solution |
|-------|----------|
| Archive not recognized | Check file extension matches supported formats (zip, tar, tar.gz, tar.bz2) |
| Disk space errors | Ensure temporary directory has sufficient space; archives need ~2x their size as free space |
| Path ID not replaced | Verify lookup table keys match path component names exactly (case-sensitive) |
| Slow processing on TAR.BZ2 | Consider using TAR.GZ instead; BZ2 is slower but higher compression |
| Memory errors on large archives | Reduce OCR processing or split archive into smaller parts |

---

## S3 Archive Processing

Process DICOM archives stored in AWS S3 buckets. Support for all archive formats (ZIP, TAR, TAR.GZ, TAR.BZ2) with optional path-based ID replacement.

### Prerequisites

```bash
pip install boto3
```

### S3 Authentication Setup

Configure AWS credentials for S3 access:

```bash
# Option 1: Environment variables
export AWS_ACCESS_KEY_ID="your-access-key"
export AWS_SECRET_ACCESS_KEY="your-secret-key"
export AWS_DEFAULT_REGION="us-east-1"

# Option 2: AWS CLI configuration
aws configure

# Option 3: IAM role (if running on EC2)
# No configuration needed - automatically picks up role credentials
```

### Verify S3 Access

Before processing, verify you can connect to S3:

```python
import boto3

s3_client = boto3.client('s3')
response = s3_client.list_buckets()
print(f"Available buckets: {[b['Name'] for b in response['Buckets']]}")
```

### Basic S3 Archive Processing

#### Command Line

```bash
# Process archive from S3, save to S3 (preserve format)
python examples/s3_archive_processing.py \
    --recipe recipe.dicom \
    --input s3://my-bucket/input/dicom_archive.tar.gz \
    --output s3://my-bucket/output/deidentified.tar.gz \
    --enable-ocr

# Process with path ID replacement
python examples/s3_archive_processing.py \
    --recipe recipe.dicom \
    --input s3://my-bucket/raw/archive_with_ids.zip \
    --output s3://my-bucket/processed/anonymized.zip \
    --lookup-table config/lookup_table.tsv \
    --replace-path-ids

# With GPU acceleration
python examples/s3_archive_processing.py \
    --recipe recipe.dicom \
    --input s3://my-bucket/input/archive.tar.gz \
    --output s3://my-bucket/output/processed.tar.gz \
    --enable-ocr \
    --use-gpu

# Extract to local directory (S3 input only)
python examples/s3_archive_processing.py \
    --recipe recipe.dicom \
    --input s3://my-bucket/archives/data.tar.gz \
    --output ./local_output_dir \
    --no-preserve-format

# Using explicit AWS credentials
python examples/s3_archive_processing.py \
    --recipe recipe.dicom \
    --input s3://my-bucket/archives/data.zip \
    --output s3://my-bucket/results/processed.zip \
    --aws-key YOUR_ACCESS_KEY \
    --aws-secret YOUR_SECRET_KEY \
    --aws-region us-west-2
```

#### Python API

```python
from deid_lab.pipeline.batch import BatchPipeline

# Simple S3 archive processing
pipeline = BatchPipeline(
    recipe_path='./recipe.dicom',
    enable_ocr=True,
    compression='jpeg2000',
    preserve_archive_format=True,  # Maintain ZIP/TAR format
    aws_access_key_id='your-key',         # Optional, uses defaults if not provided
    aws_secret_access_key='your-secret',  # Optional
    aws_region='us-east-1'                # Default region
)

result = pipeline.run_job(
    input_dir='s3://my-bucket/input/archive.tar.gz',
    output_dir='s3://my-bucket/output/processed.tar.gz'
)

print(f"✓ Processed {result.processed_files} files")
print(f"✓ Output: s3://my-bucket/output/processed.tar.gz")
```

### S3 Archive Processing with Path ID Replacement

Replace patient IDs in S3-stored archive paths with anonymized IDs:

```python
import pandas as pd
from deid_lab.pipeline.batch import BatchPipeline

# Create lookup table
lookup_data = {
    'PatientID': ['PATIENT001', 'PATIENT002', 'PATIENT003'],
    'LookupID': ['ANON001', 'ANON002', 'ANON003']
}
lookup_df = pd.DataFrame(lookup_data)
lookup_df.to_csv('./config/lookup_table.tsv', sep='\t', index=False)

# Initialize pipeline with path ID replacement
pipeline = BatchPipeline(
    recipe_path='./recipe.dicom',
    enable_ocr=True,
    compression='jpeg2000',
    lookup_table='./config/lookup_table.tsv',
    replace_path_ids=True,  # Enable path-based ID replacement
    preserve_archive_format=True,
)

# Process S3 archive
result = pipeline.run_job(
    input_dir='s3://my-bucket/raw_data/PATIENT001_study.zip',
    output_dir='s3://my-bucket/anonymized/ANON001_study.zip'
)

print(f"✓ Processed {result.processed_files} files")
print(f"✓ Path IDs replaced from lookup table")
```

### Multi-Format S3 Archive Processing

Process different archive formats stored in S3:

```python
from deid_lab.pipeline.batch import BatchPipeline
from pathlib import Path

# S3 objects in different formats
s3_archives = [
    ('s3://my-bucket/archives/study_01.zip', 's3://my-bucket/output/study_01.zip'),
    ('s3://my-bucket/archives/study_02.tar.gz', 's3://my-bucket/output/study_02.tar.gz'),
    ('s3://my-bucket/archives/study_03.tar.bz2', 's3://my-bucket/output/study_03.tar.bz2'),
]

pipeline = BatchPipeline(
    recipe_path='./recipe.dicom',
    enable_ocr=True,
    lookup_table='./config/lookup_table.tsv',
    replace_path_ids=True,
    preserve_archive_format=True,  # Each output maintains its original format
)

results = []
for input_uri, output_uri in s3_archives:
    print(f"Processing: {input_uri}")
    
    result = pipeline.run_job(
        input_dir=input_uri,
        output_dir=output_uri
    )
    
    results.append({
        'input': input_uri,
        'output': output_uri,
        'files': result.processed_files,
        'success': result.status == 'completed'
    })

# Summary
for r in results:
    status = "✓" if r['success'] else "✗"
    print(f"{status} {Path(r['input']).name:30} → {Path(r['output']).name:30} ({r['files']} files)")
```

### Cost Optimization for S3 Processing

#### Regional Transfer Minimization

Process data where it's stored to minimize cross-region transfer costs:

```python
from deid_lab.pipeline.batch import BatchPipeline

# Use S3 data in same region as code to avoid high-cost transfers
pipeline = BatchPipeline(
    recipe_path='./recipe.dicom',
    enable_ocr=True,
    aws_region='us-west-2',  # Match your S3 bucket region
)

# Process in same region
result = pipeline.run_job(
    input_dir='s3://us-west-2-bucket/archives/data.tar.gz',
    output_dir='s3://us-west-2-bucket/output/processed.tar.gz'
)
```

#### Archive Format Selection for Cost

Choose archive formats based on data transfer costs:

```python
# Cost-optimal download: TAR.GZ (good compression, fast decompression)
# Use for: Frequent downloads to local processing
# Example: s3://bucket/archives/large_dataset.tar.gz

# Cost-optimal storage: TAR.BZ2 (best compression)
# Use for: Archive long-term storage
# Example: s3://bucket/archives/historical_data.tar.bz2
# Trade-off: Slower decompression, saves storage costs

# Cost-optimal for S3 operations: ZIP
# Use for: S3-to-S3 processing, cross-region transfers
# Example: s3://bucket/archives/daily_batch.zip
# Reason: Balanced compression and processing speed
```

#### Batch Processing for Large Datasets

Process multiple archives in a single pipeline initialization to reduce costs:

```python
from deid_lab.pipeline.batch import BatchPipeline

# Initialize pipeline once
pipeline = BatchPipeline(
    recipe_path='./recipe.dicom',
    enable_ocr=True,
)

# Process multiple S3 archives reusing the same pipeline
archives = [
    f's3://my-bucket/archives/batch_{i:03d}.tar.gz'
    for i in range(1, 101)  # 100 archives
]

for archive_s3_uri in archives:
    # Generate output URI based on input
    output_uri = archive_s3_uri.replace(
        's3://my-bucket/archives/',
        's3://my-bucket/processed/'
    )
    
    result = pipeline.run_job(
        input_dir=archive_s3_uri,
        output_dir=output_uri
    )
    
    print(f"Processed {result.processed_files} files → {output_uri}")
```

### Error Handling and Troubleshooting for S3

#### Common Issues and Solutions

| Issue | Cause | Solution |
|-------|-------|----------|
| `NoCredentialsError` | Missing AWS credentials | Set `AWS_ACCESS_KEY_ID` and `AWS_SECRET_ACCESS_KEY` environment variables or run `aws configure` |
| `NoSuchKey` | S3 object doesn't exist | Verify S3 URI is correct: `s3://bucket-name/full/path/to/archive.tar.gz` |
| `AccessDenied` | Insufficient S3 permissions | Ensure IAM user/role has `s3:GetObject`, `s3:PutObject` permissions |
| `Slow processing` | High network latency | Process data in same region; use local processing if bandwidth is limited |
| `Pipeline hangs` | Network issues | Check AWS region configuration; verify S3 endpoint accessibility |

#### Validate S3 Configuration

Test your S3 setup before processing large archives:

```python
from deid_lab.pipeline.s3_archive_handler import S3ArchiveHandler

try:
    handler = S3ArchiveHandler(
        aws_region='us-east-1'
    )
    print("✓ S3 credentials valid")
    print("✓ S3 handler initialized successfully")
except Exception as e:
    print(f"✗ S3 initialization failed: {e}")
    print("Check AWS credentials and permissions")
```

#### Monitor Download/Upload Progress

```python
from deid_lab.pipeline.batch import BatchPipeline
import logging

# Enable debug logging to see S3 operations
logging.basicConfig(level=logging.DEBUG)
logger = logging.getLogger('deid_lab.pipeline.s3_archive_handler')

pipeline = BatchPipeline(
    recipe_path='./recipe.dicom',
    enable_ocr=True,
)

result = pipeline.run_job(
    input_dir='s3://my-bucket/archives/large_file.tar.gz',
    output_dir='s3://my-bucket/output/processed.tar.gz'
)
# Debug logs show download/upload progress and S3 operations
```

### S3 Archive Processing Best Practices

1. **Credential Management**
   - Never hardcode credentials in code
   - Use environment variables or IAM roles
   - Rotate credentials regularly
   - Use least-privilege IAM policies

2. **Archive Format Selection**
   - ZIP: Best for cross-platform, mixed formats
   - TAR.GZ: Optimal for Unix/Linux, good balance
   - TAR.BZ2: Maximum compression, slower
   - TAR: Fastest, no compression

3. **Bucket Organization**
   ```
   s3://my-bucket/
   ├── raw/           # Original DICOM archives
   ├── processing/    # Temporary processing files
   ├── output/        # De-identified archives
   ├── config/        # Lookup tables, recipes, patterns
   └── logs/          # Audit logs
   ```

4. **Path ID Replacement Considerations**
   - Lookup table must be available (local or S3)
   - Keys are case-sensitive
   - Only exact path component matches are replaced
   - Test with sample data before full processing

5. **Monitoring and Logging**
   - Enable CloudWatch logging for S3 operations
   - Set `--audit-dir local_directory` to save audit logs
   - Monitor S3 bucket size and cost
   - Track processing status with job IDs

6. **Performance Tuning**
   - Process multiple archives in sequence for cost efficiency
   - Use `preserve_archive_format=True` for S3-to-S3 processing
   - Consider local processing for very large archives (>50GB)
   - Use `no-ocr` for faster processing if OCR not needed

7. **Security Considerations**
   - Enable S3 server-side encryption (SSE-S3 or SSE-KMS)
   - Restrict bucket access with bucket policies
   - Enable S3 versioning for audit trail
   - Use VPC endpoints to avoid internet traffic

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

## Parallel Archive Processing

Process multiple compressed archives (ZIP/TAR) in parallel, both locally and from S3 buckets.

### Prerequisites

```bash
# For parallel processing
pip install pathos  # Optional but recommended

# For S3 archive processing
pip install boto3
```

### Parallel Processing of Local Archives

Process multiple local archive files in parallel:

#### Using Python API

```python
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor, as_completed
from deid_lab.pipeline.batch import BatchPipeline
from tqdm import tqdm

# ============================================================
# PARALLEL PROCESSING OF LOCAL ZIP/TAR ARCHIVES
# ============================================================

# List of local archive files to process
archive_files = [
    './data/archives/study_2024_01.zip',
    './data/archives/study_2024_02.tar.gz',
    './data/archives/study_2024_03.tar.bz2',
    './data/archives/study_2024_04.tar',
    './data/archives/study_2024_05.zip',
]

def process_archive(archive_path):
    """Process a single archive file."""
    from pathlib import Path
    
    # Generate output filename
    input_name = Path(archive_path).stem  # study_2024_01 from study_2024_01.zip
    output_name = f"{input_name}_deid{Path(archive_path).suffix}"
    output_path = f'./output/archives/{output_name}'
    
    # Create pipeline
    pipeline = BatchPipeline(
        recipe_path='./recipe.dicom',
        enable_ocr=True,
        compression='jpeg2000',
        lookup_table='./config/lookup_table.tsv',
        replace_path_ids=True,
        preserve_archive_format=True,  # Preserve original format (ZIP/TAR/etc.)
    )
    
    try:
        # Process the archive
        result = pipeline.run_job(
            input_dir=archive_path,
            output_dir=output_path
        )
        
        return {
            'input': archive_path,
            'output': output_path,
            'files_processed': result.processed_files,
            'status': 'success',
            'error': None
        }
    except Exception as e:
        return {
            'input': archive_path,
            'output': output_path,
            'files_processed': 0,
            'status': 'failed',
            'error': str(e)
        }

# Process archives in parallel (4 workers)
with ProcessPoolExecutor(max_workers=4) as executor:
    # Submit all jobs
    futures = {executor.submit(process_archive, archive): archive for archive in archive_files}
    
    # Collect results with progress bar
    results = []
    for future in tqdm(as_completed(futures), total=len(archive_files), desc="Processing archives"):
        result = future.result()
        results.append(result)

# Print summary
print(f"\n{'=' * 70}")
print("PARALLEL ARCHIVE PROCESSING SUMMARY")
print(f"{'=' * 70}")
total_files = sum(r['files_processed'] for r in results if r['status'] == 'success')
successful = sum(1 for r in results if r['status'] == 'success')

print(f"Archives processed: {successful}/{len(results)}")
print(f"Total files processed: {total_files}")

for r in results:
    status_symbol = "✓" if r['status'] == 'success' else "✗"
    filename = Path(r['input']).name
    print(f"{status_symbol} {filename:30} → {r['files_processed']:4} files")
```

#### Using ThreadPoolExecutor (I/O-bound)

For I/O-bound archive operations, use ThreadPoolExecutor for better performance:

```python
from concurrent.futures import ThreadPoolExecutor
from tqdm import tqdm

# Process archives with thread pool (better for I/O)
with ThreadPoolExecutor(max_workers=8) as executor:
    futures = {executor.submit(process_archive, archive): archive for archive in archive_files}
    
    results = []
    for future in tqdm(as_completed(futures), total=len(archive_files)):
        results.append(future.result())

print(f"Processed {len(results)} archives in parallel")
```

### Parallel Processing of S3 Archives

Process multiple archives stored in S3 buckets in parallel:

#### Python Example

```python
from concurrent.futures import ThreadPoolExecutor, as_completed
from deid_lab.pipeline.batch import BatchPipeline
from tqdm import tqdm

# ============================================================
# PARALLEL PROCESSING OF S3 ZIP/TAR ARCHIVES
# ============================================================

# List of S3 archive URIs
s3_archives = [
    's3://my-bucket/raw-archives/study_001.zip',
    's3://my-bucket/raw-archives/study_002.tar.gz',
    's3://my-bucket/raw-archives/study_003.tar.bz2',
    's3://my-bucket/raw-archives/study_004.zip',
    's3://my-bucket/raw-archives/study_005.tar.gz',
]

def process_s3_archive(s3_input_uri):
    """Process a single S3 archive."""
    from pathlib import Path
    
    # Generate output S3 URI
    filename = Path(s3_input_uri).name
    output_filename = filename.replace('.zip', '_deid.zip').replace('.tar.gz', '_deid.tar.gz')
    s3_output_uri = f's3://my-bucket/processed-archives/{output_filename}'
    
    # Create pipeline with AWS credentials
    pipeline = BatchPipeline(
        recipe_path='./recipe.dicom',
        enable_ocr=True,
        compression='jpeg2000',
        lookup_table='s3://my-bucket/config/lookup_table.tsv',  # Can use S3 URIs
        custom_pii_patterns='s3://my-bucket/config/custom_pii_patterns.json',
        replace_path_ids=True,
        preserve_archive_format=True,
        aws_region='us-east-1'
    )
    
    try:
        # Process S3 archive: download → extract → process → compress → upload
        result = pipeline.run_job(
            input_dir=s3_input_uri,
            output_dir=s3_output_uri
        )
        
        return {
            'input': s3_input_uri,
            'output': s3_output_uri,
            'files_processed': result.processed_files,
            'status': 'success',
            'error': None
        }
    except Exception as e:
        return {
            'input': s3_input_uri,
            'output': s3_output_uri,
            'files_processed': 0,
            'status': 'failed',
            'error': str(e)
        }

# Process S3 archives in parallel (use ThreadPoolExecutor for I/O-bound S3 operations)
with ThreadPoolExecutor(max_workers=6) as executor:
    futures = {executor.submit(process_s3_archive, s3_uri): s3_uri for s3_uri in s3_archives}
    
    results = []
    for future in tqdm(as_completed(futures), total=len(s3_archives), desc="Processing S3 archives"):
        result = future.result()
        results.append(result)

# Print summary
print(f"\n{'=' * 70}")
print("PARALLEL S3 ARCHIVE PROCESSING SUMMARY")
print(f"{'=' * 70}")
successful = sum(1 for r in results if r['status'] == 'success')
total_files = sum(r['files_processed'] for r in results if r['status'] == 'success')

print(f"S3 archives processed: {successful}/{len(results)}")
print(f"Total files processed: {total_files}")

for r in results:
    status_symbol = "✓" if r['status'] == 'success' else "✗"
    filename = r['input'].split('/')[-1]
    print(f"{status_symbol} {filename:30} → {r['files_processed']:4} files")
```

### Mixed Local and S3 Archive Processing

Process a mix of local and S3 archives in a single pipeline:

```python
from concurrent.futures import ThreadPoolExecutor
from deid_lab.pipeline.batch import BatchPipeline

# Mixed sources: local and S3
mixed_archives = [
    # Local archives
    ('./data/local_study_01.zip', './output/local_study_01_deid.zip'),
    ('./data/local_study_02.tar.gz', './output/local_study_02_deid.tar.gz'),
    
    # S3 archives
    ('s3://my-bucket/raw/s3_study_01.zip', 's3://my-bucket/processed/s3_study_01_deid.zip'),
    ('s3://my-bucket/raw/s3_study_02.tar.gz', 's3://my-bucket/processed/s3_study_02_deid.tar.gz'),
]

def process_mixed_archive(input_path, output_path):
    """Process archive from local or S3."""
    pipeline = BatchPipeline(
        recipe_path='./recipe.dicom',
        enable_ocr=True,
        compression='jpeg2000',
        lookup_table='./config/lookup_table.tsv',
        replace_path_ids=True,
        preserve_archive_format=True,
        aws_region='us-east-1'
    )
    
    result = pipeline.run_job(
        input_dir=input_path,
        output_dir=output_path
    )
    
    return {
        'input': input_path,
        'output': output_path,
        'files': result.processed_files,
        'source': 's3' if input_path.startswith('s3://') else 'local'
    }

# Process in parallel (ThreadPoolExecutor handles both local and S3 I/O)
with ThreadPoolExecutor(max_workers=4) as executor:
    futures = [executor.submit(process_mixed_archive, inp, out) for inp, out in mixed_archives]
    results = [f.result() for f in futures]

# Group by source
print("\nLocal archives processed:")
for r in [x for x in results if x['source'] == 'local']:
    print(f"  ✓ {Path(r['input']).name:30} → {r['files']} files")

print("\nS3 archives processed:")
for r in [x for x in results if x['source'] == 's3']:
    print(f"  ✓ {r['input'].split('/')[-1]:30} → {r['files']} files")
```

### Using CLI Script for Parallel Archive Processing

Use the `s3_archive_processing.py` CLI script in parallel:

```bash
#!/bin/bash

# Define list of S3 archives
declare -a archives=(
    "s3://my-bucket/raw/study_001.zip"
    "s3://my-bucket/raw/study_002.tar.gz"
    "s3://my-bucket/raw/study_003.tar.bz2"
)

# Process archives in parallel using GNU parallel
parallel -j 4 python examples/s3_archive_processing.py \
    --recipe ./recipe.dicom \
    --input {} \
    --output {=s/raw/processed/=} \
    --enable-ocr \
    --compression jpeg2000 \
    --lookup-table ./config/lookup_table.tsv \
    --replace-path-ids \
    --preserve-archive-format \
    ::: "${archives[@]}"
```

Or with xargs on Unix/Linux:

```bash
# List of S3 archives (one per line)
cat archives.txt
# s3://my-bucket/raw/study_001.zip
# s3://my-bucket/raw/study_002.tar.gz
# s3://my-bucket/raw/study_003.tar.bz2

# Process in parallel (4 concurrent jobs)
cat archives.txt | xargs -P 4 -I {} python examples/s3_archive_processing.py \
    --recipe ./recipe.dicom \
    --input {} \
    --output {}_deid \
    --enable-ocr \
    --compression jpeg2000
```

### Parallel Archive Processing Best Practices

#### 1. Worker Count Optimization

```python
import multiprocessing as mp
import psutil

# For local archives (CPU-intensive due to compression)
# Rule: num_cores - 1
cpu_count = mp.cpu_count()
local_workers = max(1, cpu_count - 1)

# For S3 archives (I/O-bound due to network)
# Rule: 2x to 4x num_cores
s3_workers = cpu_count * 2

print(f"Recommended workers:")
print(f"  Local archives: {local_workers}")
print(f"  S3 archives: {s3_workers}")
```

#### 2. Memory Management

```python
import psutil

# Estimate memory requirements
# Typical: 500MB-1GB per worker for archive processing
available_gb = psutil.virtual_memory().available / (1024**3)
max_workers = int(available_gb / 1.0)  # 1GB per worker

print(f"Available memory: {available_gb:.2f} GB")
print(f"Safe max workers: {max_workers}")
```

#### 3. Error Handling

```python
def process_archive_safe(archive_path):
    """Process archive with error handling."""
    try:
        return process_archive(archive_path)
    except Exception as e:
        import logging
        logging.error(f"Failed to process {archive_path}: {e}")
        return {
            'input': archive_path,
            'status': 'failed',
            'error': str(e),
            'files_processed': 0
        }

# Use in parallel processing
with ThreadPoolExecutor(max_workers=4) as executor:
    results = list(executor.map(process_archive_safe, archive_files))
```

#### 4. Progress Monitoring

```python
from tqdm import tqdm
from concurrent.futures import ThreadPoolExecutor, as_completed

def process_with_progress(archives):
    """Process archives with detailed progress tracking."""
    with ThreadPoolExecutor(max_workers=4) as executor:
        # Submit all tasks
        futures = {
            executor.submit(process_archive, arch): arch 
            for arch in archives
        }
        
        # Track progress
        results = []
        with tqdm(total=len(archives), desc="Archives") as pbar:
            for future in as_completed(futures):
                result = future.result()
                results.append(result)
                
                # Update progress bar with details
                arch_name = Path(futures[future]).name
                files = result.get('files_processed', 0)
                pbar.set_postfix_str(f"{arch_name}: {files} files")
                pbar.update(1)
        
        return results

results = process_with_progress(archive_files)
```

#### 5. Batch Processing for Large Archive Lists

```python
def batch_process_archives(archives, batch_size=10, max_workers=4):
    """Process archives in batches to manage resources."""
    all_results = []
    
    # Process in batches
    for i in range(0, len(archives), batch_size):
        batch = archives[i:i + batch_size]
        print(f"\nProcessing batch {i//batch_size + 1}/{(len(archives)-1)//batch_size + 1}")
        
        with ProcessPoolExecutor(max_workers=max_workers) as executor:
            batch_results = list(executor.map(process_archive, batch))
            all_results.extend(batch_results)
        
        # Optional: pause between batches
        import time
        time.sleep(1)
    
    return all_results

# Process 100 archives in batches of 10
archives = [f'./data/archive_{i:03d}.zip' for i in range(100)]
results = batch_process_archives(archives, batch_size=10, max_workers=4)
```

### Performance Comparison

| Configuration | Worker Type | Workers | Archives/Hour | Best For |
|---------------|-------------|---------|---------------|----------|
| Local ZIP | ProcessPool | 4 | ~240 | CPU cores available |
| Local TAR.GZ | ProcessPool | 4 | ~180 | CPU + compression |
| S3 ZIP | ThreadPool | 8 | ~320 | I/O bound, good bandwidth |
| S3 TAR.GZ | ThreadPool | 6 | ~250 | I/O bound, compression overhead |
| Mixed (Local + S3) | ThreadPool | 6 | ~280 | Hybrid workloads |

*Based on typical 100 DICOM files per archive, 5MB average file size, with OCR enabled*

### Troubleshooting Parallel Archive Processing

| Issue | Cause | Solution |
|-------|-------|----------|
| High memory usage | Too many parallel workers | Reduce `max_workers` to 2-4 |
| Slow S3 processing | Network bottleneck | Use ThreadPool with 2x-4x cores; check network speed |
| Archive extraction errors | Corrupted or unsupported format | Validate archive integrity before processing |
| Failed S3 uploads | Insufficient permissions | Verify S3 write permissions and bucket policies |
| Process hangs | Deadlock or resource contention | Use ProcessPoolExecutor for CPU-bound, ThreadPoolExecutor for I/O |
| Inconsistent results | Race conditions | Ensure each archive outputs to unique location |

### S3 Archives to Individual Files (No Re-archiving)

Extract and process files from S3 archives, then upload each processed file individually to S3 while preserving directory structure:

```python
import os
import tempfile
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed
from deid_lab.pipeline.batch import BatchPipeline
from deid_lab.pipeline.s3_archive_handler import S3ArchiveHandler
from deid_lab.pipeline.archive_handler import ArchiveHandler
from tqdm import tqdm

# ============================================================
# S3 ARCHIVE → INDIVIDUAL S3 FILES (NO RE-ARCHIVING)
# ============================================================
# Process archives from S3 and upload files individually,
# preserving directory structure under archive name folder

def process_s3_archive_to_files(s3_input_uri, s3_output_prefix, aws_region='us-east-1'):
    """
    Download S3 archive, process files, upload individually to S3.
    
    Args:
        s3_input_uri: S3 URI of input archive (e.g., s3://bucket/raw/study_001.zip)
        s3_output_prefix: S3 prefix for output files (e.g., s3://bucket/processed/)
        aws_region: AWS region
        
    Returns:
        Processing result dictionary
    """
    # Initialize handlers
    s3_handler = S3ArchiveHandler(aws_region=aws_region)
    archive_handler = ArchiveHandler()
    
    # Get archive name for use as parent folder
    archive_name = Path(s3_input_uri).stem  # e.g., "study_001" from "study_001.zip"
    archive_filename = Path(s3_input_uri).name  # e.g., "study_001.zip" (preserve extension)
    
    # Create temporary directories
    with tempfile.TemporaryDirectory() as temp_dir:
        # Download archive (preserve extension for format detection)
        local_archive = os.path.join(temp_dir, archive_filename)
        s3_handler.download_archive(s3_input_uri, local_archive)
        
        # Extract archive
        extracted_dir = os.path.join(temp_dir, "extracted")
        archive_handler.extract_archive(local_archive, extracted_dir)
        
        # Process files
        output_dir = os.path.join(temp_dir, "processed")
        pipeline = BatchPipeline(
            recipe_path='./recipe.dicom',
            enable_ocr=True,
            compression='jpeg2000',
            lookup_table='./config/lookup_table.tsv',
            replace_path_ids=True,  # Replace IDs in filenames/paths
            preserve_archive_format=False,  # Output individual files
            aws_region=aws_region
        )
        
        result = pipeline.run_job(
            input_dir=extracted_dir,
            output_dir=output_dir
        )
        
        # Upload processed files individually to S3
        uploaded_files = []
        for root, dirs, files in os.walk(output_dir):
            for filename in files:
                local_file = os.path.join(root, filename)
                
                # Preserve directory structure relative to output_dir
                rel_path = os.path.relpath(local_file, output_dir)
                
                # Replace IDs in path if lookup table was used
                if pipeline.lookup_table_dict and pipeline.replace_path_ids:
                    for old_id, new_id in pipeline.lookup_table_dict.items():
                        rel_path = rel_path.replace(old_id, new_id)
                
                # Build S3 key: output_prefix/archive_name/relative_path
                # e.g., s3://bucket/processed/study_001/PATIENT001/series1/image1.dcm
                s3_key = f"{s3_output_prefix.rstrip('/')}/{archive_name}/{rel_path.replace(os.sep, '/')}"
                
                # Upload file
                s3_uri = f"s3://{s3_output_prefix.split('//')[1].split('/')[0]}/{'/'.join(s3_key.split('/')[1:])}" if s3_key.startswith('s3://bucket/') else s3_key
                
                # Properly construct S3 URI
                bucket, _ = s3_handler.parse_s3_uri(s3_output_prefix)
                key_path = '/'.join([p for p in [
                    s3_output_prefix.split(bucket + '/')[1] if bucket in s3_output_prefix else '',
                    archive_name,
                    rel_path.replace(os.sep, '/')
                ] if p])
                
                s3_uri = f"s3://{bucket}/{key_path}"
                s3_handler.upload_archive(local_file, s3_uri)  # Reusing upload method for individual files
                uploaded_files.append(s3_uri)
        
        return {
            'input': s3_input_uri,
            'output_prefix': f"{s3_output_prefix}/{archive_name}/",
            'files_processed': result.processed_files,
            'files_uploaded': len(uploaded_files),
            'status': 'success',
            'error': None
        }

# List of S3 archives to process
s3_archives = [
    's3://my-bucket/raw-archives/study_001.tar.gz',
    's3://my-bucket/raw-archives/study_002.zip',
    's3://my-bucket/raw-archives/study_003.tar.bz2',
]

# S3 output location (individual files will be organized under archive name)
s3_output_prefix = 's3://my-bucket/processed-files/'

# Process archives in parallel
print("Processing S3 archives and uploading individual files...")
with ThreadPoolExecutor(max_workers=4) as executor:
    futures = {
        executor.submit(process_s3_archive_to_files, s3_uri, s3_output_prefix): s3_uri
        for s3_uri in s3_archives
    }
    
    results = []
    for future in tqdm(as_completed(futures), total=len(s3_archives), desc="Archives"):
        try:
            result = future.result()
            results.append(result)
        except Exception as e:
            s3_uri = futures[future]
            results.append({
                'input': s3_uri,
                'output_prefix': '',
                'files_processed': 0,
                'files_uploaded': 0,
                'status': 'failed',
                'error': str(e)
            })

# Print summary
print(f"\n{'=' * 80}")
print("S3 ARCHIVE → INDIVIDUAL FILES PROCESSING SUMMARY")
print(f"{'=' * 80}")
successful = sum(1 for r in results if r['status'] == 'success')
total_files = sum(r['files_processed'] for r in results if r['status'] == 'success')
total_uploaded = sum(r['files_uploaded'] for r in results if r['status'] == 'success')

print(f"Archives processed: {successful}/{len(results)}")
print(f"Total DICOM files processed: {total_files}")
print(f"Total files uploaded to S3: {total_uploaded}\n")

for r in results:
    status_symbol = "✓" if r['status'] == 'success' else "✗"
    archive_name = r['input'].split('/')[-1]
    if r['status'] == 'success':
        print(f"{status_symbol} {archive_name:40} → {r['files_uploaded']:4} files uploaded to {r['output_prefix']}")
    else:
        print(f"{status_symbol} {archive_name:40} → Failed: {r['error']}")
```

#### Simpler Approach Using Pipeline Directly

For a more integrated approach where the pipeline handles both processing and S3 upload:

```python
from concurrent.futures import ThreadPoolExecutor
from deid_lab.pipeline.batch import BatchPipeline
from deid_lab.pipeline.s3_archive_handler import S3ArchiveHandler
import tempfile
import os

def process_archive_extract_to_s3(s3_archive_uri, s3_output_prefix):
    """Process S3 archive and upload files individually."""
    with tempfile.TemporaryDirectory() as temp_dir:
        # Download and extract (preserve extension for format detection)
        s3_handler = S3ArchiveHandler(aws_region='us-east-1')
        archive_filename = Path(s3_archive_uri).name  # Preserve extension
        local_archive = os.path.join(temp_dir, archive_filename)
        s3_handler.download_archive(s3_archive_uri, local_archive)
        
        # Extract locally
        from deid_lab.pipeline.archive_handler import ArchiveHandler
        archive_handler = ArchiveHandler()
        extract_dir = os.path.join(temp_dir, 'extracted')
        archive_handler.extract_archive(local_archive, extract_dir)
        
        # Process and upload to S3 output location
        # Use archive name as folder in S3
        archive_name = Path(s3_archive_uri).stem
        s3_output_uri = f"{s3_output_prefix.rstrip('/')}/{archive_name}/"
        
        pipeline = BatchPipeline(
            recipe_path='./recipe.dicom',
            enable_ocr=True,
            compression='jpeg2000',
            lookup_table='./config/lookup_table.tsv',
            replace_path_ids=True,
            preserve_archive_format=False,  # Output individual files
            aws_region='us-east-1'
        )
        
        # Process files
        output_dir = os.path.join(temp_dir, 'processed')
        result = pipeline.run_job(
            input_dir=extract_dir,
            output_dir=output_dir
        )
        
        # Upload each file to S3 maintaining structure
        bucket, base_key = s3_handler.parse_s3_uri(s3_output_uri)
        for root, _, files in os.walk(output_dir):
            for file in files:
                local_path = os.path.join(root, file)
                rel_path = os.path.relpath(local_path, output_dir)
                s3_key = f"{base_key}{rel_path.replace(os.sep, '/')}"
                s3_handler.s3_client.upload_file(local_path, bucket, s3_key)
        
        return result.processed_files

# Process multiple archives
archives = ['s3://bucket/raw/study1.zip', 's3://bucket/raw/study2.tar.gz']
output_prefix = 's3://bucket/processed/'

with ThreadPoolExecutor(max_workers=4) as executor:
    results = list(executor.map(
        lambda uri: process_archive_extract_to_s3(uri, output_prefix),
        archives
    ))

print(f"Processed {sum(results)} files from {len(archives)} archives")
```

#### Output Structure Example

When processing `s3://my-bucket/raw/study_001.tar.gz` with output prefix `s3://my-bucket/processed/`:

```
Input archive structure:
  study_001.tar.gz
    └── PATIENT001/
        ├── series_001/
        │   ├── image001.dcm
        │   └── image002.dcm
        └── series_002/
            └── image001.dcm

Output S3 structure (with replace_path_ids=True, PATIENT001→ANON001):
  s3://my-bucket/processed/study_001/
    └── ANON001/
        ├── series_001/
        │   ├── image001.dcm
        │   └── image002.dcm
        └── series_002/
            └── image001.dcm
```

#### Performance Notes

- **ThreadPoolExecutor recommended**: File uploads to S3 are I/O-bound
- **Workers**: Use 4-8 workers for optimal throughput
- **Memory**: Each worker needs ~1-2GB depending on archive size
- **Network**: Upload speed directly impacts performance; ensure sufficient bandwidth
- **Batch uploads**: For very large numbers of files, consider batching uploads or using S3 multipart upload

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
