# DEID Lab: Medical Imaging De-identification Virtual Lab

A comprehensive toolkit for de-identifying DICOM and NIfTI medical imaging files following customizable recipe-based rules, inspired by research from Prof. James Zou (Stanford).

## Features

- **Multi-Format Support**: DICOM and NIfTI/BIDS file de-identification
- **Recipe-Based Rules**: Pydicom-compatible recipe format for flexible de-identification policies
- **Metadata De-identification**: 
  - BLANK: Remove sensitive fields
  - REPLACE: Transform dates and values
  - REMOVE: Regex-based tag removal
- **Burned-in Text Detection**: 
  - PaddleOCR for optical character recognition
  - GLiNER for PII entity detection
  - Intelligent pixel redaction (white/black rectangle masking)
- **Batch Processing**: Process entire directories of imaging files
- **Audit Logging**: Comprehensive JSONL audit logs with full provenance
- **Reporting**: CSV reports and summary statistics

## Installation

### Prerequisites

- Python 3.9+
- pip or conda

### Install from Source

```bash
# Clone or navigate to repository
cd deid_lab

# Install in development mode
pip install -e .

# For development, install with extras
pip install -e ".[dev]"
```

### Install Dependencies

The package automatically installs required dependencies:
- `pydicom` - DICOM file handling
- `nibabel` - NIfTI file handling
- `paddleocr` - Optical character recognition
- `gliner` - Named entity recognition for PII
- `opencv-python` - Image processing
- `click` - CLI framework
- `pydantic` - Data validation

## Quick Start

### Basic Usage

```bash
# Run de-identification pipeline
deid-lab run \
  --recipe recipes/my_recipe.dicom \
  --input ./input_files \
  --output ./output_files \
  --enable-ocr
```

### With Options

```bash
# Disable OCR for faster processing
deid-lab run \
  --recipe recipes/my_recipe.dicom \
  --input ./input_files \
  --output ./output_files \
  --no-ocr

# Use custom audit directory
deid-lab run \
  --recipe recipes/my_recipe.dicom \
  --input ./input_files \
  --output ./output_files \
  --audit ./custom_audit_dir
```

### Custom Regex PII Patterns

Use custom regex patterns to detect site-specific IDs or date formats that GLiNER might miss.

Quick navigation: [QUICKSTART → Custom PII Regex Workflow](QUICKSTART.md#see-also-custom-pii-regex-workflow)

#### 1) Generate a template JSON

```bash
# Interactive template generation
python examples/generate_custom_pii_patterns_template.py

# Non-interactive generation
python examples/generate_custom_pii_patterns_template.py \
  --types SITE_SPECIFIC_ID ALT_DATE_YYYYMMDD ACCESSION_CODE \
  --output examples/custom_pii_patterns.generated.json
```

#### 2) Edit pattern file format

```json
{
  "SITE_SPECIFIC_ID": "\\b[A-Z]{2}-\\d{4}-[A-Z]{3}\\b",
  "ALT_DATE_YYYYMMDD": "\\b(?:19|20)\\d{2}(?:0[1-9]|1[0-2])(?:0[1-9]|[12]\\d|3[01])\\b"
}
```

#### 3) Run pipeline with custom patterns

```bash
deid-lab run \
  --recipe recipes/my_recipe.dicom \
  --input ./input_files \
  --output ./output_files \
  --enable-ocr \
  --custom-pii-patterns examples/custom_pii_patterns.generated.json
```

Optional with PII marking + CSV export:

```bash
deid-lab run \
  --recipe recipes/my_recipe.dicom \
  --input ./input_files \
  --output ./output_files \
  --enable-ocr \
  --mark-pii \
  --pii-output detected_pii.csv \
  --custom-pii-patterns examples/custom_pii_patterns.generated.json
```

`detected_pii.csv` includes: `filename`, `filepath`, `frame`, `pii_type`, `detected_text`, `x`, `y`, `width`, `height`.

### Generate Reports

```bash
# Generate CSV audit report
deid-lab report \
  --audit-dir ./output_files/audit \
  --output report.csv
```

## Recipe File Format

Recipe files follow the pydicom de-identification format:

```
%filter whitelist

LABEL CT Scans to Keep
  contains Modality CT
  + contains ManufacturerModelName LightSpeed

%filter blacklist

LABEL Burned-in Text
  contains ImageType SAVE
  + contains BurnedInAnnotation YES

%header

BLANK PatientName
BLANK PatientID
REPLACE PatientBirthDate func:set_year
REMOVE contains:^50.{6}$
```

### Filter Types

- **whitelist**: Images to process (preserve)
- **graylist**: Images flagged for review
- **blacklist**: Images to reject (exclude)

### Predicates

- `contains TAG VALUE` - Tag value contains substring
- `missing TAG` - Tag is missing
- `empty TAG` - Tag is empty or blank
- `equals TAG VALUE` - Exact match (supports `|` for alternatives)

### Actions

- `BLANK TAG` - Clear the tag
- `REPLACE TAG func:set_year` - Scrub date to year only
- `REMOVE contains:REGEX` - Remove tags matching regex pattern

## Output

### Directory Structure

```
output_files/
├── file1.dcm          # De-identified DICOM
├── file2.nii.gz       # De-identified NIfTI
├── file2.json         # De-identified BIDS sidecar
└── audit/
    ├── audit.jsonl    # Detailed per-file logs (JSONL)
    ├── job.json       # Job metadata
    └── {job_id}_report.csv  # CSV summary report
```

### Audit Log Format

Each file processed generates a log entry (JSONL):

```json
{
  "file_path": "/input/scan.dcm",
  "file_type": "dicom",
  "input_hash": "abc123...",
  "output_hash": "def456...",
  "applied_rules": ["CT Scans to Keep"],
  "tags_blanked": ["PatientName", "PatientID"],
  "tags_replaced": {"PatientBirthDate": "1960"},
  "tags_removed": ["(5011, 1001)"],
  "pixel_regions_redacted": [
    {"x": 100, "y": 50, "width": 200, "height": 30}
  ],
  "processing_time_sec": 2.34,
  "errors": [],
  "success": true
}
```

## Architecture

### Core Modules

- **`recipe/`**: Recipe parsing and rule evaluation
  - `parser.py`: Pydicom recipe format parser
  - `engine.py`: Rule matching engine

- **`processors/`**: Medical file processors
  - `dicom.py`: DICOM de-identification
  - `nifti.py`: NIfTI/BIDS de-identification

- **`redaction/`**: Pixel-level redaction
  - `ocr_pii.py`: PaddleOCR + GLiNER integration

- **`pipeline/`**: Batch coordination
  - `batch.py`: Job orchestration

- **`audit/`**: Logging and reporting
  - `logger.py`: JSONL audit logging, CSV report generation

## Usage Examples

### Python API

```python
from deid_lab.pipeline.batch import BatchPipeline

# Initialize pipeline
pipeline = BatchPipeline(
    recipe_path="recipes/my_recipe.dicom",
    enable_ocr=True,
  use_gpu=False,
  custom_pii_patterns="examples/custom_pii_patterns.generated.json"
)

# Run job
job = pipeline.run_job(
    input_dir="/path/to/input",
    output_dir="/path/to/output"
)

print(f"Job {job.job_id}: {job.processed_files}/{job.total_files} successful")
```

### With Custom Audit Directory

```python
job = pipeline.run_job(
    input_dir="/path/to/input",
    output_dir="/path/to/output",
    audit_dir="/path/to/audit"
)
```

## NIfTI De-identification

For NIfTI files with BIDS sidecars:

**Removed fields**: PatientName, PatientID, PatientBirthDate, InstitutionName, etc.

**Preserved fields**: PatientSex, PatientAge, PatientWeight, PatientSize

**Kept**: All non-identifying acquisition parameters (TE/TR, voxel sizes, etc.)

## Packaging and Distribution

### Install via pip

```bash
pip install deid-lab
```

For editable local development:

```bash
pip install -e .
```

### Build PyPI artifacts (wheel + sdist)

```bash
python -m pip install --upgrade build twine
python -m build
python -m twine check dist/*
```

### Publish to PyPI

```bash
# TestPyPI first (recommended)
python -m twine upload --repository testpypi dist/*

# Production PyPI
python -m twine upload dist/*
```

### Install via conda

```bash
# After publishing to your conda channel
conda install -c <your-channel> deid-lab
```

### Build conda package locally

A conda recipe is provided in `conda-recipe/`.

```bash
conda install -n base -c conda-forge conda-build
conda build conda-recipe
```

After local build, install the generated package from your local conda-bld output:

```bash
conda install --use-local deid-lab
```

### Create a conda environment for development

```bash
conda env create -f environment.yml
conda activate deid-lab-dev
```

## Continuous Integration / Continuous Deployment

The repository includes GitHub Actions workflows for automated testing and publishing.

### Automated CI Testing

The CI workflow (`.github/workflows/ci.yml`) runs on every push and pull request:

- **Multi-OS Testing**: Tests on Ubuntu, Windows, and macOS
- **Multi-Python Testing**: Tests on Python 3.9, 3.10, 3.11, and 3.12
- **Code Quality Checks**: Linting (ruff), formatting (black), type checking (mypy)
- **Test Suite**: Runs pytest with coverage reporting
- **Build Validation**: Verifies package builds correctly and can be installed

### Automated PyPI Publishing

The PyPI workflow (`.github/workflows/publish-pypi.yml`) publishes to PyPI when you push a version tag:

```bash
# Create and push a version tag
git tag v0.1.0
git push origin v0.1.0
```

**Setup Requirements**:
1. **Trusted Publisher (Recommended)**: Configure PyPI trusted publishing in your repository settings
  - Go to PyPI → Account Settings → Publishing → Add a new publisher
  - Enter: `<username>/<repo>`, workflow `publish-pypi.yml`, environment name (optional)

2. **API Token (Alternative)**: Add `PYPI_API_TOKEN` secret to your GitHub repository
  - Generate token at PyPI → Account Settings → API tokens
  - Add to GitHub: Settings → Secrets → New repository secret
  - Uncomment the `password:` line in the workflow file

### Automated Conda Publishing

The Conda workflow (`.github/workflows/publish-conda.yml`) builds conda packages on version tags:

**Setup Requirements**:
1. Create an Anaconda Cloud account at https://anaconda.org
2. Generate API token: Account Settings → Access → Create Token
3. Add `ANACONDA_TOKEN` secret to GitHub repository
4. Packages are uploaded to your Anaconda Cloud channel

### Manual Publishing

For manual control, disable automated publishing and use command-line tools:

```bash
# PyPI manual publish
python -m build
python -m twine upload dist/*

# Conda manual publish
conda build conda-recipe
anaconda upload $(conda build conda-recipe --output)
```

## Troubleshooting

### PaddleOCR Download Issues

PaddleOCR downloads models on first run (~200MB). To pre-download:

```python
from paddleocr import PaddleOCR
ocr = PaddleOCR(lang="en")
```

### Memory Usage

For large batches, disable OCR or run on GPU:

```bash
deid-lab run --recipe ... --input ... --output ... --no-ocr
```

### Performance

- CPU OCR: ~2-5 sec per image
- Disable OCR for metadata-only de-identification: ~100ms per file

## Development

### Running Tests

```bash
pytest tests/
```

### Formatting and Linting

```bash
black deid_lab/
isort deid_lab/
flake8 deid_lab/
mypy deid_lab/
```

## Citation

If you use DEID Lab for research, please cite:

```bibtex
@software{deidlab2026,
  title={DEID Lab: Medical Imaging De-identification Virtual Lab},
  author={Research Triangle Institute},
  year={2026},
  url={https://github.com/RTI/deid_lab}
}
```

## License

MIT License - See LICENSE file for details

## References

- James Zou's research: [Link to Stanford work]
- DICOM Standard: https://www.dicomstandard.org/
- PaddleOCR: https://github.com/PaddlePaddle/PaddleOCR
- GLiNER: https://github.com/urchade/gliner
- BIDS Standard: https://bids-standard.github.io/

## Support

For issues, questions, or contributions, please open an issue on GitHub.
