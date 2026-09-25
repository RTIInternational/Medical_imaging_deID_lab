# DEID Lab: Quick Start Guide

## Installation

### 1. Clone or Navigate to the Project

```bash
cd deid_lab
```

### 2. Create Virtual Environment

```bash
python -m venv venv

# Activate (Windows)
venv\Scripts\activate

# Activate (macOS/Linux)
source venv/bin/activate
```

### 3. Install Package

```bash
pip install -e ".[dev]"
```

This installs the package with all dependencies:
- `pydicom` - DICOM file handling
- `nibabel` - NIfTI file handling
- `paddleocr` - Optical character recognition
- `gliner` - Named entity recognition for PII
- Plus development tools

### 4. Verify Installation

```bash
deid-lab --version
# Output: deid-lab, version 0.1.0

# Or run quick start example
python examples/quickstart.py
```

## The notebook

**[`examples/configure_and_run.ipynb`](examples/configure_and_run.ipynb) is
the source of truth for how a run is configured.** One cell holds every
setting; the rest of the notebook reads that cell and nothing else.

It works in the order you actually want: group the batch by layout from one
cheap header read per file, review the headers, review the pixels on a sample
of each layout with every detection drawn on the frame, and only then run the
whole batch. The sample is read by the same OCR engine and classifier the run
will use, so what you look at is what will happen.

```bash
pip install -e ".[notebook]"
jupyter notebook examples/configure_and_run.ipynb
```

⚠️ **Its outputs are PHI** — original tag values, and pictures of burned-in
patient banners. Clear all outputs before saving the file, and point
`REVIEW_DIR` outside any git repository.

Every notebook under `examples/archive/` is retired. Each carried its own copy
of the pipeline and they had drifted from each other and from the library.

## Basic Usage

### Command Line

```bash
# De-identify a directory of DICOM/NIfTI files
deid-lab run \
  --recipe recipes/example_recipe.dicom \
  --input ./input_files \
  --output ./output_files

# Check help for all options
deid-lab run --help
```

### Options

| Option | Description | Default |
|--------|-------------|---------|
| `--recipe` | Path to recipe file (required) | - |
| `--input` | Input directory (required) | - |
| `--output` | Output directory (required) | - |
| `--audit` | Audit log directory | `{output}/audit` |
| `--enable-ocr` / `--no-ocr` | Enable OCR-based text detection | enabled |
| `--use-gpu` / `--no-gpu` | Use GPU for OCR | disabled (CPU) |

### Python API

```python
from deid_lab.pipeline.batch import BatchPipeline

# Initialize
pipeline = BatchPipeline(
    recipe_path="recipes/example_recipe.dicom",
    enable_ocr=True,
    use_gpu=False
)

# Run
job = pipeline.run_job(
    input_dir="./input_files",
    output_dir="./output_files"
)

# Results
print(f"Job {job.job_id}: {job.processed_files}/{job.total_files} processed")
print(f"Status: {job.status}")
```

## Working with Recipes

### Recipe File Structure

Recipe files use the DICOM de-identification format with three sections:

```
%filter whitelist    # Images to KEEP
LABEL Name
  contains TAG VALUE

%filter blacklist    # Images to EXCLUDE
LABEL Name
  contains TAG VALUE

%header              # Metadata actions
BLANK TAG_NAME
REPLACE TAG_NAME func:set_year
```

### Filter Types

- **Whitelist**: Images to process (keep)
- **Graylist**: Images flagged for review
- **Blacklist**: Images to reject

### Predicates

Use these to match image properties:
- `contains ManufacturerModelName LightSpeed`
- `missing ImageType || empty ImageType`
- `equals Rows 512`

### Actions

Transform metadata:
- `BLANK PatientName` - Remove field
- `REPLACE PatientBirthDate func:set_year` - Scrub dates to year
- `REMOVE contains:^50.{6}$` - Regex-based tag removal

### Example Recipe

```
%filter whitelist

LABEL Clinical CT Scans
  contains Modality CT
  + empty BurnedInAnnotation

%filter blacklist

LABEL Manual Screen Captures
  contains ImageType SAVE
  + contains BurnedInAnnotation YES

%header

BLANK PatientName
BLANK PatientID
BLANK ReferringPhysicianName
REPLACE PatientBirthDate func:set_year
REPLACE StudyDate func:set_year
```

## Output and Audit Logs

### Directory Structure

```
output_files/
├── file1.dcm
├── file2.nii.gz
├── file2.json
└── audit/
    ├── audit.jsonl       # Detailed per-file logs
    ├── job.json          # Job metadata
    └── {job_id}_report.csv  # Summary report
```

### Audit Log Example (JSONL)

```json
{
  "file_path": "/input/scan.dcm",
  "file_type": "dicom",
  "input_hash": "abc123...",
  "output_hash": "def456...",
  "tags_blanked": ["PatientName", "PatientID"],
  "tags_replaced": {"PatientBirthDate": "1960"},
  "pixel_regions_redacted": [
    {"x": 100, "y": 50, "width": 200, "height": 30}
  ],
  "processing_time_sec": 2.34,
  "success": true
}
```

### Generate Reports

```bash
# Create CSV report from audit logs
deid-lab report \
  --audit-dir ./output_files/audit \
  --output report.csv
```

### See Also: Custom PII Regex Workflow

- Custom regex documentation: [README → Custom Regex PII Patterns](../README.md#custom-regex-pii-patterns)
- Configuration notebook: [examples/configure_and_run.ipynb](examples/configure_and_run.ipynb) — the supported way to set `custom_pii_patterns` alongside everything else
- Toggle-based Python example: [examples/archive/pipeline_all_features_toggle.py](examples/archive/pipeline_all_features_toggle.py) — **retired**; its block of module-level toggles is what `RunConfig` replaced
- Pattern template generator: [examples/generate_custom_pii_patterns_template.py](examples/generate_custom_pii_patterns_template.py)
- Starter pattern files:
  - [examples/custom_pii_patterns.example.json](examples/custom_pii_patterns.example.json)
  - [examples/custom_pii_patterns.generated.json](examples/custom_pii_patterns.generated.json)

## Performance Tips

### Disable OCR for Faster Processing

OCR can be slow (~2-5s per image). For metadata-only de-identification:

```bash
deid-lab redact --recipe ... --input ... --output ... --no-ocr
```

Processing time drops to ~100ms per file.

### Batch Processing Large Datasets

For large batches:
1. Disable OCR for metadata-only de-identification
2. Use CPU (GPU memory overhead not worth it for large batches)
3. Process in parallel using job scripts

```bash
# Example: Process multiple directories in parallel
for dir in input_batch_1 input_batch_2 input_batch_3; do
  deid-lab run --recipe ... --input $dir --output output_$dir --no-ocr &
done
wait
```

## Troubleshooting

### PaddleOCR Downloads Take Long Time

PaddleOCR downloads ~200MB model on first run. To pre-download:

```python
from paddleocr import PaddleOCR
ocr = PaddleOCR(lang="en")  # Downloads model
```

Or disable OCR for first run, enable later.

### Memory Issues

If running out of memory:
1. Disable OCR (reduces memory significantly)
2. Process in smaller batches
3. Use `--no-gpu` (GPU memory can be limited)

### Import Errors

Reinstall package:

```bash
pip install --force-reinstall -e .
```

### DICOM Files Not Recognized

Ensure files have `.dcm` or `.dicom` extension. For NIfTI, use `.nii` or `.nii.gz`.

## Next Steps

1. **Review Example Recipe**: See `recipes/example_recipe.dicom`
2. **Create Custom Recipe**: Modify example for your institution
3. **Test on Sample Data**: Create test DICOM/NIfTI files
4. **Run Pipeline**: Process your files
5. **Review Audit Logs**: Verify de-identification results

## Support

For issues or questions:

1. Check the main [README](../README.md)
2. Review recipes in `recipes/` directory
3. Check test files in `tests/`
4. Run help commands:
   ```bash
   deid-lab --help
   deid-lab run --help
   deid-lab report --help
   ```

## Architecture Overview

The project has these main modules:

- **recipe/**: Recipe parsing and rule evaluation
- **processors/**: DICOM and NIfTI file processors
- **redaction/**: PaddleOCR + GLiNER for text detection and PII redaction
- **pipeline/**: Batch job orchestration
- **audit/**: Logging and reporting
- **cli.py**: Command-line interface

For development, see main README for setup instructions.
