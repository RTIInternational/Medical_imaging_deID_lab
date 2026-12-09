# DEID Lab: Medical Imaging De-identification Virtual Lab

A comprehensive toolkit for de-identifying DICOM and NIfTI medical imaging files following customizable recipe-based rules, inspired by research from Prof. James Zou (Stanford).

**Author:** Zixin Nie, RTI International

This project is associated with the [NHLBI BioData Catalyst® (BDC)](https://biodatacatalyst.nhlbi.nih.gov/) ecosystem, developed by the National Heart, Lung, and Blood Institute (NHLBI). See [Acknowledgements](#acknowledgements).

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
- `tqdm` - Progress bars
- `pypdfium2>=5.7,<6` - PDF rendering, text layer, annotations and forms (PDF review)
- `pypdf>=6.19,<7` - PDF metadata (XMP and the full document information) (PDF review)
- `cryptography>=3.1` - what `pypdf` decrypts AES-encrypted PDFs with (PDF review)

#### Installing the PDF review in the secure environment

Install it straight from this repository, pinned to the commit you have
validated, into a **new** virtual environment beside any copy you already
have. The existing copy and its environment are not touched, and keep
working:

```bash
python -m venv deid-lab-pdf
deid-lab-pdf\Scripts\activate          # on Linux or macOS: source deid-lab-pdf/bin/activate
pip install "deid-lab @ git+https://github.com/RTIInternational/Medical_imaging_deID_lab.git@<commit>"
```

`<commit>` is the full commit SHA. A branch name would install whatever the
branch holds on the day; the SHA installs exactly what was tested. The three
PDF packages above are ordinary runtime dependencies in `pyproject.toml`,
so they install with everything else, from PyPI. Use plain `pip install`,
which compiles every package as it installs (see the warnings below).

⚠️ **Moving an existing environment to another commit needs
`--force-reinstall --no-deps`.** The version number does not change between
commits, so pip treats an installed `deid-lab` as already satisfied and keeps
it — measured with pip 24.0 and 26.3, with or without `--upgrade`. Every run
prints the commit it is running (see `deid_lab_commit` below), which is how
to check.

Then, in this order:

1. **A dry run.** It opens and counts every PDF, prints the preflight
   checks, loads no model and writes no ledger:
   `deid-lab pdf-review --input <folder> --review-dir <review folder>`.
2. **A first real run, limited.** A few documents, the first pages of each:
   `deid-lab pdf-review --input <folder> --review-dir <review folder> --run --max-files 5 --max-pages-per-document 2`.
   A document cut short is recorded as never clean.
3. **The full run:**
   `deid-lab pdf-review --input <folder> --review-dir <review folder> --run --write-page-images`.
   A run that stops can be finished with `--resume <run_id>`.

**What holds PHI.** Everything written under `--review-dir`: the six
ledgers, the audit, the page images and, while a run is going, its work
folder. It stays in the secure environment, in a local folder outside every
git checkout (a run is refused inside one) and outside cloud-synced folders.
**What can be sent back** is what the command prints: counts, check IDs,
the run ID and the names of the files the run wrote. It never prints a
path, an input file name or anything read from a document. Nothing from
inside the review folder leaves.

⚠️ **Known, and not ours:** importing PaddleOCR (paddle) prints one warning
line that contains the virtual environment's path, and so does a
`huggingface_hub` deprecation warning when GLiNER loads. On Python 3.12,
PaddleOCR's own source also has an invalid escape sequence, and a copy that
was never compiled prints a `SyntaxWarning` naming its file when it is
first imported (on every run, if `PYTHONDONTWRITEBYTECODE` is set).
`pip install` compiles at install time, so this one does not appear; an
installer that skips that step (`uv pip install`, by default) brings it
back. All of these come from the libraries,
before any document is read, and name only the environment; the review's
own output never carries a path.

## Quick Start

```bash
# Scan local files for PII (produces CSV, no redacted files)
deid-lab scan --recipe recipes/my_recipe.dicom --input ./input_files

# Redact PII from local files
deid-lab redact --recipe recipes/my_recipe.dicom --input ./input_files --output ./output_files

# Generate audit report
deid-lab report --audit-dir ./output_files/audit --output report.csv
```

### The notebook

**[`examples/configure_and_run.ipynb`](examples/configure_and_run.ipynb) is the
source of truth for how a run is configured.** There is exactly one
configuration cell; everything below it reads that cell and nothing else.

Before it writes anything, it looks: groups the batch by layout from one cheap
header read per file, reviews what the recipe's tags actually hold, and renders
a sample of OCR findings for your eye — using the *same* engine and classifier
the run will use, not a second configuration of them. Then it stops, so you can
decide whether the settings are right.

Header work and pixel work are separate axes, and either can be switched off:
`header_mode` is `off` / `review` / `redact`, `pixel_mode` is `off` / `review` /
`mark` / `redact`, and `pixel_scope` chooses `pii` or `all_text` for whichever
is in force.

Every setting in the notebook has a command-line equivalent, and that is a
tested property rather than an intention — a pipeline setting added without one
fails the suite. So the notebook is a convenience, not a capability.

> ⚠️ **Its outputs are PHI.** The header review prints original tag values; the
> pixel review displays pictures of burned-in patient banners and lists what OCR
> read off them. **Clear all outputs before saving the file**, and keep
> `REVIEW_DIR` outside any git repository — the notebook refuses to proceed
> otherwise.
>
> **A clean pixel review does not mean there is no PHI.** Text the OCR never
> read is indistinguishable, in a report, from text that is not there.

Everything in `examples/archive/` is retired and unsupported: each of those
notebooks carried its own copy of the pipeline and they had drifted apart from
each other and from the library.

## CLI Reference

The CLI provides four commands: **`scan`**, **`redact`** and **`report`** for
DICOM, and **`pdf-review`** for PDFs.

### Commands

| Command | Purpose |
|---------|---------|
| `deid-lab scan` | Detect PII / text without redacting. Outputs a CSV. |
| `deid-lab redact` | De-identify files and write redacted output. |
| `deid-lab report` | Generate an audit report from existing logs. |
| `deid-lab pdf-review` | Review PDFs for PII: a dry run by default, the review with `--run`. See [PDF review](#pdf-review). |

> **Note:** The legacy `deid-lab run` command still works but is deprecated. Use `scan` or `redact` instead.

---

### `deid-lab scan`

Scan for PII and/or all OCR-detected text. Produces a CSV of detections. No redacted files are written unless `--output` is explicitly provided (in which case marked-up DICOM files with PII boxes are saved).

```
deid-lab scan [OPTIONS]
```

### `deid-lab redact`

De-identify files by redacting detected PII in pixel data and scrubbing DICOM headers per the recipe. Requires `--output`.

```
deid-lab redact [OPTIONS]
```

### Shared Options (scan & redact)

Both commands accept the full set of options below. Copy and configure as needed:

```bash
deid-lab scan \
  --recipe recipes/my_recipe.dicom \
  --input ./input_files \
  --output ./output_scan \
  --audit ./audit_logs \
  --enable-ocr \
  --no-gpu \
  --compression none \
  --detect-all-text \
  --pii-output detected_text.csv \
  --lookup-table ./lookup_ids.tsv \
  --custom-pii-patterns ./custom_patterns.json \
  --start-index 0 \
  --max-files 100 \
  --file-indices "217,273,367" \
  --path-filter SER00168 \
  --path-filter IMG00021 \
  --require-all-filters \
  --preserve-archive-format \
  --log-dir ./run_logs \
  --exclude-dir deID \
  --aws-access-key-id "$AWS_ACCESS_KEY_ID" \
  --aws-secret-access-key "$AWS_SECRET_ACCESS_KEY" \
  --aws-region us-east-1
```

#### Option Reference

| Option | Type | Default | Required | Description |
|--------|------|---------|----------|-------------|
| `--recipe PATH` | Path | — | **Yes** | Path to the de-identification recipe file. |
| `--input PATH_OR_URI` | String | — | **Yes** | Local directory **or** S3 URI (e.g. `s3://bucket/prefix/`). |
| `--output PATH_OR_URI` | String | — | **redact: Yes** / scan: No | Local directory or S3 URI for output files. For scan, optional (saves marked-up DICOM if provided). |
| `--audit DIR` | Path | `{output}/audit` | No | Directory for JSONL audit logs. |
| `--enable-ocr` / `--no-ocr` | Flag | `--enable-ocr` | No | Enable or disable OCR-based pixel scanning. |
| `--use-gpu` / `--no-gpu` | Flag | `--no-gpu` | No | Use GPU for OCR inference. |
| `--compression` | Choice | `none` | No | Output DICOM compression: `none`, `jpeg`, `jpeg2000`, `rle`. A file whose pixels are rewritten or compressed is written as Explicit VR Little Endian (or the chosen compression), a big-endian input included; a file left untouched keeps its transfer syntax. |
| `--detect-all-text` / `--pii-only` | Flag | `--pii-only` | No | Log **all** OCR-detected text in CSV vs only PII matches. |
| `--pii-output FILE` | Path | auto (scan) | No | CSV path for detected text/PII. Scan mode auto-generates if omitted. |
| `--lookup-table FILE` | Path | — | No | TSV lookup table for PatientID/PatientName replacement. |
| `--custom-pii-patterns FILE` | Path | — | No | JSON file with custom regex patterns for PII detection. |
| `--start-index N` | Int | `0` | No | First file index to process (0-based). |
| `--max-files N` | Int | all | No | Maximum number of files to process. |
| `--file-indices "I,J,K"` | String | — | No | Comma-separated explicit file indices (overrides `--start-index`/`--max-files`). |
| `--path-filter TERM` | String | — | No | Keep only paths containing this term. Repeatable for multiple filters. |
| `--require-all-filters` / `--require-any-filter` | Flag | `--require-all-filters` | No | Require **all** path filters to match vs **any**. |
| `--preserve-archive-format` / `--no-preserve-archive-format` | Flag | `--preserve-archive-format` | No | Preserve original archive format on output. |
| `--log-dir DIR` | Path | — | No | Directory for per-run structured logs (debug log + errors JSONL). |
| `--exclude-dir SEGMENT` | String | — | No | Skip S3 keys or local paths containing this segment. |
| `--aws-access-key-id KEY` | String | env `AWS_ACCESS_KEY_ID` | No | AWS credential (or use environment variable). |
| `--aws-secret-access-key KEY` | String | env `AWS_SECRET_ACCESS_KEY` | No | AWS credential (or use environment variable). |
| `--aws-region REGION` | String | `us-east-1` | No | AWS region for S3 operations. |

#### The four capability axes

Each axis says *what to do*, independently of which subcommand you typed. Where
an older flag covers the same ground, the axis wins and the older flag is
derived from it — so setting both is not a conflict, it is redundancy.

| Option | Choices | Default | Description |
|--------|---------|---------|-------------|
| `--header-mode` | `off`, `review`, `redact` | `redact` | What to do to the header. ⚠️ `review` **changes nothing and records the recipe's tag values — those are PHI**. |
| `--pixel-mode` | `off`, `review`, `mark`, `redact` | from the subcommand | What to do with text found in the pixels. `mark` outlines it and leaves the image legible; `redact` obscures it; `review` reports it and touches nothing. |
| `--pixel-scope` | `pii`, `all_text` | `pii` | Which text `--pixel-mode` applies to. Supersedes `--detect-all-text`. |
| `--frame-sampling` | `first_frame`, `all_frames`, `smart` | `first_frame` | Which frames of a multi-frame image to OCR. Supersedes `--ocr-all-frames` and `--smart-frame-sampling`, which were never independent. |

#### Detection and redaction

| Option | Type | Default | Description |
|--------|------|---------|-------------|
| `--use-gliner` / `--no-gliner` | Flag | `--use-gliner` | Use the GLiNER model to classify OCR text. The regex patterns run after it. |
| `--use-builtin-patterns` / `--no-builtin-patterns` | Flag | `--use-builtin-patterns` | Seed the PII pattern dictionary with the built-in example set. There is **one** dictionary — these are defaults in it, not a separate class. Turn off for ultrasound, where the examples over-match measurements. |
| `--torch-threads N` | Integer | `6` | Threads GLiNER may use. Set again before every classification, because each OCR call leaves torch at one thread. Changes speed only, never which text is found. Preflight refuses less than 1; the count is logged once per run. |
| `--gliner-labels LABELS` | Comma-separated text | the 27 built-in labels | What GLiNER is asked to find in OCR'd DICOM text, e.g. `--gliner-labels "name,date,date of birth"`; spaces around each label are dropped. The defaults are `name`, `address`, `social security number`, `phone number`, `email address`, `medical record number`, `vehicle identification number`, `vin`, `license plate number`, `url`, `ip address`, `health plan id`, `insurance id`, `account id`, `certificate number`, `license number`, `date`, `date of birth`, `zip code`, `postal code`, `zip`, `id`, `city`, `state`, `country`, `province`, `nationality`. DICOM only — `pdf-review` always uses these 27. Preflight refuses an empty list and a blank or repeated label; the label count is logged once per run. (`RunConfig.gliner_labels`) |
| `--gliner-threshold T` | Number | `0.5` | GLiNER's score threshold for DICOM text, above 0 and at most 1. Lower finds more, and more that is not PII. DICOM only, as above; preflight refuses anything outside the range, and the value is logged once per run. (`RunConfig.gliner_threshold`) |
| `--header-gliner` / `--no-header-gliner` | Flag | `--no-header-gliner` | Scan the free text left in the header **after the recipe** with GLiNER — the same labels and threshold as above — and replace each entity with its label in brackets: `John Smith came to the office on 12/11/2026` becomes `[name] came to the office on [date]`. Other occurrences of the same text in the value go too; where two entities overlap the longer wins. Only the 294 tags of [`deid_lab/data/header_scan_tags.csv`](deid_lab/data/header_scan_tags.csv) are read (DICOM PS3.15 2026e Table E.1-1: the Clean Descriptors Option, the Basic Profile's free-text identifying attributes, and 37 more), top level only — no sequence items, no private tags. A value with no finding is left exactly as read; each value of a multi-valued tag is read on its own; UN only if it decodes as text and is at most 10,000 bytes; one GLiNER call per file. A masked value longer than its VR allows (SH 16, LO 64, ST 1,024, LT 10,240) is cut to the limit. Under `--header-mode review` the findings are recorded and nothing is changed. The audit's `header_gliner` records tags, labels and counts — never the text. ⚠️ **`PatientID` and `PatientName` are never scanned**: the ID lookup writes the masked ID into exactly those two. DICOM only. (`RunConfig.header_gliner`) |
| `--header-gliner-add-tags TAGS` | Comma-separated tags | — | Tags to scan beyond the list, each a keyword, `(gggg,eeee)` or `ggggeeee`; a repeating group is written `ggXX`, e.g. `(60XX,0022)`. A comma inside parentheses belongs to the tag. Preflight refuses `PatientID` and `PatientName` in any form, an unknown keyword, a private tag and a tag whose VR is not free text (check 27); the processor refuses the same. (`RunConfig.header_gliner_add_tags`) |
| `--header-gliner-skip-tags TAGS` | Comma-separated tags | — | Listed tags not to scan, in the same forms. A skip wins over an add. Preflight refuses what is not a tag (check 28), and warns when either list is given with the scan off, or the scan is on with `--header-mode off` (check 29). (`RunConfig.header_gliner_skip_tags`) |
| `--match-patient-tags` / `--no-match-patient-tags` | Flag | `--no-match-patient-tags` | Fuzzy-match OCR text against the file's original `PatientName` / `PatientID`. A box is flagged when the whole box, or any one word of it, matches a part of the name or the ID — so `MOCK TEST` is caught for `MOCK TEST^JOHN`. Labels sharing a word with the name (`TEST PATTERN`) are redacted too. |
| `--enhanced-small-text` / `--no-enhanced-small-text` | Flag | `--no-enhanced-small-text` | Slower OCR pass that finds smaller text. |
| `--ocr-enhanced-config JSON` | Inline JSON | — | Tuning for the enhanced pass. Ignored unless `--enhanced-small-text`. |
| `--ocr-all-frames` / `--ocr-first-frame` | Flag | `--ocr-first-frame` | Legacy spelling of `--frame-sampling`. |
| `--smart-frame-sampling` / `--no-smart-frame-sampling` | Flag | `--no-smart-frame-sampling` | Legacy spelling of `--frame-sampling smart`. |
| `--smart-sampling-config JSON` | Inline JSON | — | Tuning for smart sampling, e.g. `'{"pre_transition_frames": 1}'`. |
| `--bounding-box-rules FILE` | Path | — | JSON file of fixed bounding boxes, applied by DICOM tag. The supported backstop when OCR is not enough. |
| `--fill-color` | `black`, `white` | `white` | Colour redaction boxes are filled with, resolved into each image's own pixel space — so it is 0 on MONOCHROME1, where 0 *is* white. |

Both JSON options take **inline JSON, not a file path**: a command that reads a
second file is not self-contained, and being able to paste one command is the
point.

#### Identity resolution

| Option | Type | Default | Description |
|--------|------|---------|-------------|
| `--replace-header-ids` / `--no-replace-header-ids` | Flag | `--replace-header-ids` | Rewrite `PatientID` in the header from the lookup table. |
| `--replace-path-ids` / `--no-replace-path-ids` | Flag | `--no-replace-path-ids` | Rewrite the patient ID in **output paths** from the lookup table. Independent of the header: replacing one is not replacing the other. |
| `--fuzzy-lookup` / `--no-fuzzy-lookup` | Flag | `--no-fuzzy-lookup` | Partial/substring matching for lookup-table `PatientID` replacement. |
| `--skip-unmatched` / `--no-skip-unmatched` | Flag | `--no-skip-unmatched` | Skip files whose `PatientID` is not in the lookup table. ⚠️ With no lookup table supplied this skips **every file**. |
| `--uid-lookup TAG=FILE` | Repeatable | — (no UIDs masked) | Mask one UID tag from its own lookup table, one table per tag: `--uid-lookup StudyInstanceUID=study_uids.csv --uid-lookup SeriesInstanceUID=series_uids.tsv`. TAG is a keyword or hex (`0020000D`, `(0020,000D)`). The table is CSV or TSV with a header row, then two columns — original UID, masked UID — read like `--lookup-table`. Only tags given a table are touched. A UID with **no row is blanked**, counted in the audit (`uids_blanked`), and the rest of the file processed as normal; it is never skipped for this. The exception is `SOPInstanceUID`: with no row it gets a **newly generated UID** (counted in `uids_generated`): random, so different in every file and every run, unless the **`DEID_UID_SECRET` environment variable** is set. Then the new UID is derived from the original UID and that key (HMAC-SHA512), so the same original gets the same new UID in every file and every run, and without the key it can be neither traced back nor checked against a guessed original. Keep the key out of any config file; preflight notes an unset key and warns on one under 32 characters, and the audit's `uids_generated_from_secret` says which happened. `SOPInstanceUID` takes the file meta's `MediaStorageSOPInstanceUID` with it; a file with no top-level `SOPInstanceUID` keeps its `MediaStorageSOPInstanceUID` as it is. **Top-level elements only** — a UID inside a sequence is not masked. Runs before the recipe, so a recipe `BLANK` of the same tag still wins; `--header-mode review` records what it would do and changes nothing. Preflight refuses a tag that is not a UID attribute, a type UID such as `SOPClassUID` or `TransferSyntaxUID`, an unreadable table, a masked value that is not a valid UID, and an original listed twice with different masked values. `--compression` normally gives every file a fresh `SOPInstanceUID`; a `SOPInstanceUID` masked or generated from its table is kept through compression instead. |

#### Safety and discovery

| Option | Type | Default | Description |
|--------|------|---------|-------------|
| `--strict` / `--no-strict` | Flag | `--no-strict` | Refuse to start when preflight reports any error. The default reports and continues, because several findings are legitimate in context. |
| `--allow-overwrite` / `--no-allow-overwrite` | Flag | `--no-allow-overwrite` | Acknowledge that output replaces input in place. **Required** when `--output` equals `--input`. |
| `--probe-magic` / `--no-probe-magic` | Flag | `--probe-magic` | Range-request unrecognised S3 keys for the `DICM` magic bytes — one 132-byte request per key. Off means extension-less keys are not discovered. |
| `--io-workers N` | Integer | `32` | Concurrent S3 requests for that probe, and the S3 client's connection-pool size. The probe is network-bound — ~40 ms a request, so 480,844 keys take ~40 minutes at 8 and ~10 at 32. Preflight refuses less than 1 and warns above 128, where S3 throttles and a throttled probe reads as "not DICOM". |
| `--mark-pii` / `--redact-pii` | Flag | `--redact-pii` | Legacy spelling of `--pixel-mode mark`. |

---

### `deid-lab report`

Generate a CSV audit report from existing log files.

```bash
deid-lab report \
  --audit-dir ./output_files/audit \
  --output report.csv
```

| Option | Type | Required | Description |
|--------|------|----------|-------------|
| `--audit-dir DIR` | Path | **Yes** | Directory containing `audit.jsonl` log files. |
| `--output FILE` | Path | **Yes** | Output CSV report path. |

Besides the CSV it prints a summary over every run in the directory: files
processed, succeeded and failed; which commit of deid_lab wrote the records —
one line, or one per commit with a warning when the directory mixes runs of
different code (records from before the commit was recorded count as
`unrecorded`):

```text
Code: commit 4148c2b (51 files)
```

then, when `--uid-lookup` changed any UID,
the values masked, blanked and generated per tag; then, when `--header-gliner`
ran on any file, the header scan's totals:

```text
Header scan (GLiNER)
  files scanned        51 (redact 51)
  files with findings  3
  values               80 scanned, 3 with findings, 3 rewritten
  findings by label    name 3
  findings by tag      StudyDescription 3
  values truncated     0
```

Tag keywords, labels and counts only, never a UID or a header value. The
same totals are in `ReportGenerator.generate_summary()` under
`uids_masked` / `uids_blanked` / `uids_generated` and `header_gliner`, and
the files per commit under `commits`.

---

### Usage Examples

#### Scan local directory — detect all text

```bash
deid-lab scan \
  --recipe recipes/my_recipe.dicom \
  --input ./dicoms \
  --detect-all-text
```

#### Scan S3 — specific file indices only

```bash
deid-lab scan \
  --recipe recipes/my_recipe.dicom \
  --input s3://my-bucket/studies/ \
  --file-indices "217,273,367" \
  --detect-all-text \
  --pii-output pii_results.csv
```

#### Scan with path filters

```bash
deid-lab scan \
  --recipe recipes/my_recipe.dicom \
  --input ./dicoms \
  --path-filter SER00168 \
  --path-filter IMG00021 \
  --require-all-filters
```

#### Redact local files — first 100 only, with JPEG2000 compression

```bash
deid-lab redact \
  --recipe recipes/my_recipe.dicom \
  --input ./dicoms \
  --output ./output_redacted \
  --max-files 100 \
  --compression jpeg2000
```

#### Redact from S3 to S3 — with structured logging

```bash
deid-lab redact \
  --recipe recipes/my_recipe.dicom \
  --input s3://my-bucket/raw/prefix/ \
  --output s3://my-bucket/deID/output/ \
  --exclude-dir deID \
  --log-dir ./run_logs \
  --aws-region us-east-1
```

#### Redact with lookup table and custom PII patterns

```bash
deid-lab redact \
  --recipe recipes/my_recipe.dicom \
  --input ./dicoms \
  --output ./output_redacted \
  --lookup-table ./patient_lookup.tsv \
  --custom-pii-patterns ./custom_patterns.json \
  --detect-all-text \
  --pii-output detections.csv
```

#### Disable OCR for header-only de-identification

```bash
deid-lab redact \
  --recipe recipes/my_recipe.dicom \
  --input ./dicoms \
  --output ./output_fast \
  --no-ocr
```

### Custom Regex PII Patterns

Use custom regex patterns to detect site-specific IDs or date formats that GLiNER might miss.

#### 1) Generate a template JSON

```bash
python examples/generate_custom_pii_patterns_template.py \
  --types SITE_SPECIFIC_ID ALT_DATE_YYYYMMDD ACCESSION_CODE \
  --output examples/custom_pii_patterns.generated.json
```

#### 2) Edit the pattern file

```json
{
  "SITE_SPECIFIC_ID": "\\b[A-Z]{2}-\\d{4}-[A-Z]{3}\\b",
  "ALT_DATE_YYYYMMDD": "\\b(?:19|20)\\d{2}(?:0[1-9]|1[0-2])(?:0[1-9]|[12]\\d|3[01])\\b"
}
```

#### 3) Run with custom patterns

```bash
deid-lab scan \
  --recipe recipes/my_recipe.dicom \
  --input ./input_files \
  --custom-pii-patterns examples/custom_pii_patterns.generated.json \
  --detect-all-text \
  --pii-output detected_pii.csv
```

The CSV includes: `filename`, `filepath`, `frame`, `is_pii`, `pii_type`, `detected_text`, `x`, `y`, `width`, `height`.

### What the built-in patterns do not cover

The built-in patterns are deliberately narrow. Widened to catch every format,
they would also redact measurements and labels in batches that never needed
it. Two kinds of burned-in text are handled per batch instead:

- **A batch's own date and ID formats, and its OCR quirks.** The built-in
  patterns do not match dates written with numbers only and no leading zeros
  (`4/5/1966`, `4-5-66`), SSNs written with spaces (`123 45 6789`), or OCR
  reading letters for digits (`04/O5/1966`, `l23-45-6789`), and GLiNER does
  not reliably catch them either. Write a pattern for the forms a batch
  actually shows and pass it with `--custom-pii-patterns`.
- **A field that OCR reads as separate pieces.** Each OCR box is classified on
  its own. A date of birth read as three boxes, `04`, `20` and `1996`, matches
  nothing, and a pattern for bare two-digit numbers would also blank every
  measurement on the screen. When a layout keeps PHI in a fixed place, cover
  it with `--bounding-box-rules`. `tools/inspect_batch.py` groups a batch by
  layout and proposes boxes; `tools/check_box_rules.py` shows where a rule's
  boxes land on sample files before you rely on them.

Patterns and bounding boxes are written for each batch. The examples in this
repository show the format; they are not a starting point for production.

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
    ├── 20260928_094310_dcb2d9a0_audit.jsonl   # per-file records
    ├── 20260928_094310_dcb2d9a0_job.json      # job metadata
    ├── 20260928_094310_dcb2d9a0_report.csv    # CSV summary
    └── 20260928_101502_7f31ab04_audit.jsonl   # a second run, alongside
```

**Every file a run writes carries that run's identifier**, `YYYYMMDD_HHMMSS_`
plus eight hex digits. Time first so the names sort chronologically; the short
id because two runs can start in the same second.

This is not cosmetic. `job.json` was opened with mode `w`, so a second run into
one audit directory overwrote the first's job record while its per-file records
accumulated underneath — the directory described one run and held two.

Unstamped files from before this are still read. They sort first and their rows
carry an empty `run_id`.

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
  "detected_text": [],
  "detected_pii": [],
  "transitions_dropped": [],
  "uids_masked": {"StudyInstanceUID": 1},
  "uids_blanked": {},
  "uids_generated": {},
  "uids_generated_from_secret": false,
  "uid_lookup_review": {},
  "id_resolution": {
    "rule": "header_matched",
    "original_id": "PT001234",
    "blinded_id": "BLIND_0001",
    "conflict": false
  },
  "processing_time_sec": 2.34,
  "errors": [],
  "success": true,
  "deid_lab_commit": "4148c2b57795ff7afb14fa34c2ed36d77d684279"
}
```

`deid_lab_commit` is the commit of deid_lab that wrote the record: read from
what pip recorded when it installed from git, or from the git checkout the
package runs from; `null` when neither says. The job record
(`<run>_job.json`) carries the same under `code_version`, with how it was
found (`pip-vcs`, `git-checkout` or `unknown`) and, for a checkout, whether
the package's files differ from that commit (`modified`). It is on every
line because the job record is written when a run ends, so a run killed
mid-batch leaves none. The run's first line prints it too:
`DEID Lab v0.1.0 (commit 4148c2b)  —  mode: redact`. Never the repository
URL, which can carry a token.

⚠️ **`detected_pii` holds the burned-in text the run exists to remove.** An
audit directory is patient data. Do not place it inside the output directory
that gets packed into a deliverable archive, and do not commit it.

`transitions_dropped` being non-empty means smart sampling discarded a layout
transition, so some frames were never OCR'd and carry an earlier layout's
boxes. It is a coverage gap, not a statistic.

`uids_masked`, `uids_blanked` and `uids_generated` count, per tag keyword, the
UIDs `--uid-lookup` replaced from a table, the ones it blanked because the
tag's table had no row for them, and the `SOPInstanceUID`s that had no row and
were given a newly generated UID instead — counts only, never a UID.
`uids_generated_from_secret` is `true` when those generated UIDs were
derived from `DEID_UID_SECRET`, and so repeat in every run; never the key.
`uid_lookup_review` is filled under `--header-mode review` instead: `mask`,
`generate`, `blank` or `absent` per tag, with nothing changed. `deid-lab
report`'s summary totals the three counts per tag, and prints them.

`header_gliner` is filled when `--header-gliner` ran (empty otherwise):

```json
"header_gliner": {
  "mode": "redact",
  "values_scanned": 13, "values_with_findings": 1, "values_rewritten": 1,
  "findings": [{"tag": "(0008,1030)", "keyword": "StudyDescription",
                "label": "name", "count": 1}],
  "truncated": [],
  "skipped": {}
}
```

It holds tags, labels and counts, **never** a header value or the text that was
masked. `truncated` lists values cut to their VR's length after masking;
`skipped` counts UN values not read (`un_too_large`, `un_not_text`) and listed
tags whose VR in the file is not free text (`not_free_text_vr`). `deid-lab
report` totals these over every file scanned: files by mode, files with
findings, values scanned / with findings / rewritten, findings by label and by
tag, values truncated and skipped.

### Detected Text / PII Columns

`--pii-output` (and `RunResult.write_csv`) writes one row per detected region:

```detections-columns
filename        name of the file the region was found in
filepath        full path to the input file
frame           frame index, for multi-frame images
is_pii          whether the detector classified it as PII
pii_type        what it was classified as, e.g. DATE_TEXT
detected_text   the text that was read
x               left edge of the region
y               top edge
width
height
```

⚠️ **`detected_text` is the burned-in text the run exists to remove**, so this
file is patient data. Write it outside any checkout —
`deid_lab/utils/output_guard.py` refuses a path inside a git repository for
exactly this reason.

### Report Columns

`deid-lab report` merges every run in the directory into one CSV, in this order:

```report-columns
run_id                         which run produced the row; empty for unstamped files
file_path
file_type
success
processing_time_sec
tags_blanked_count
tags_replaced_count
tags_removed_count
pixel_regions_redacted_count
transitions_dropped_count      non-zero means frames were never OCR'd
id_rule                        which ids.py rule decided this file
id_conflict                    header and folder named different patients
errors
```

### PDF review

A separate pipeline (`deid_lab/pdf/`) reviews PDFs -- loose, in ZIP and tar
archives, and attached inside other PDFs -- with four scans (the page image
by OCR, the text layer, metadata, annotations). It redacts nothing; it
writes what a reviewer reads. Its command line is `deid-lab pdf-review`:

```bash
# a dry run: the preflight and counts -- nothing scanned, no model loaded
deid-lab pdf-review --input /path/to/pdfs --review-dir /secure/review
# the review: the models load, the ledgers and the audit are written
deid-lab pdf-review --input /path/to/pdfs --review-dir /secure/review --run --write-page-images
```

`--review-dir` must be a local folder outside every git checkout (it is
refused inside one) and outside cloud-synced folders: everything written
there is PHI. Every file a run writes is named with its run ID:
`<run_id>_documents.csv`, `<run_id>_pages.csv`, one CSV per scan,
`<run_id>_audit.jsonl` and, with `--write-page-images`, `<run_id>_page_images/`.
The command prints counts, check IDs, the run ID and those file names only --
unlike `scan` and `redact`, it never echoes `--input` or `--review-dir`. While
`--run` goes, a bar on stderr counts pages against the census's total and the
`documents.csv` rows written. Exit status 1 on a preflight error or a refused
resume, else 0.

| Options | What they set |
|---|---|
| `--input`, `--exclude-dir`, `--probe-magic` / `--no-probe-magic`, `--io-workers` | what is read: a local folder or an `s3://` prefix, a substring of the whole path to skip (`--exclude-dir "\review\"` for a review folder under the input), the first-bytes probe on S3, S3 requests in flight |
| `--path-filter` (repeatable), `--require-all-filters` / `--require-any-filter`, `--start-index`, `--max-files`, `--file-indices` | the selection, applied after discovery in that order |
| `--aws-access-key-id`, `--aws-secret-access-key`, `--aws-region`, `--census-s3` / `--no-census-s3` | S3: the keys default to `AWS_ACCESS_KEY_ID` / `AWS_SECRET_ACCESS_KEY`; `--census-s3` counts pages before an S3 run (it reads every object twice) |
| `--review-dir` (required), `--resume <run_id>` | where the review goes; an earlier run to finish |
| `--image-scan` / `--no-image-scan`, `--text-layer-scan` / `--no-text-layer-scan`, `--metadata-scan` / `--no-metadata-scan`, `--annotation-scan` / `--no-annotation-scan` | the four scans. ⚠️ With any one off, no document can be clean |
| `--dpi`, `--detect-all-text` / `--pii-only`, `--lean` / `--no-lean`, `--use-gliner` / `--no-gliner`, `--use-builtin-patterns` / `--no-builtin-patterns`, `--custom-pii-patterns`, `--torch-threads`, `--batch-size`, `--text-batch-size` | how they detect; `--batch-size` is GLiNER's batch for the image scan, `--text-batch-size` for the three text scans |
| `--max-pages-per-document`, `--max-file-bytes` | the limits. A document cut by the page limit is never clean |
| `--write-page-images` / `--no-write-page-images`, `--strict` / `--no-strict` | a PNG of each flagged page; refuse `--run` on any preflight error |
| `--run`, `--count-attachments`, `--ledgers-dry-run` | the command's own: do the review; in a dry run, also count every document's attachments (a second read), or write the six ledgers' headers in a work folder and remove them |

Every default is `PdfReviewConfig`'s, read from the dataclass rather than
restated; the command's own help lists them.

The preflight report is printed before every run. Three errors stop
`--run` whether or not `--strict` is given, because with any of them a
document reported clean means nothing: no PII detector at all
(`no-pii-detector`), a pattern file that fails to load
(`pattern-file-unusable`) and a review folder inside a git checkout
(`review-dir-in-repository`). Any other error stops it only with
`--strict`. A stopped run says which check stopped it.

A run that stopped is finished with `--resume <run_id>` and the same
settings and input: the documents whose `documents.csv` row is whole are
kept, everything else is thrown away and read again, and the ledgers end up
byte-identical to those of a run that never stopped. A change to anything
that affects what is found -- a setting, the pattern file, a library
version, the file list -- is refused and named; a larger page limit is a new
run.

An unexpected error in one document -- a bug, a library failing on one
file -- does not stop the run: that document is an error row with the
reason `unexpected:<exception type>` (the type only, never the message),
what it had written stays, and the pages it did not reach are listed with
`skip_reason` `unexpected`. A ledger refusing a row, or a ledger or the
audit that cannot be written, still stops the run; resume finishes it.

The ledgers are UTF-8 **with a byte-order mark**, so Excel opens them in the
right encoding. ⚠️ **Formula guard:** a text cell that starts with `=`, `+`,
`-`, `@`, a tab or a carriage return is written with a leading `'` --
`=HYPERLINK(...)` read from a document is written `'=HYPERLINK(...)` -- so a
spreadsheet shows it as text and never runs it. Numbers (`-3.5` is a
coordinate), booleans and the run's own codes are never prefixed. Strip the
`'` before matching a cell against the document's own text.

Every setting option is a field of `PdfReviewConfig` (`deid_lab/pdf/config.py`),
and every field has an option -- a tested property, as on the DICOM side; the
same run from Python:

```python
from deid_lab.pdf.config import PdfReviewConfig
from deid_lab.pdf.runner import PdfReviewRunner

cfg = PdfReviewConfig(review_dir="/secure/review", input_path="/path/to/pdfs",
                      write_page_images=True)
runner = PdfReviewRunner(cfg)
plan = runner.select(runner.discover())
census = runner.census(plan)                 # pages counted, no model loaded
print(cfg.validate(census=census).summary())
result = runner.run(plan, census=census)     # the models load here
print(result.counts())
```

#### The PDF review notebook

[`examples/review_pdfs.ipynb`](examples/review_pdfs.ipynb) is the same review
as a notebook, in the shape of `configure_and_run.ipynb`: one configuration
cell naming every field of `PdfReviewConfig` (a test holds it to the
dataclass), the preflight, the plan -- discovery, selection, the census and
what the outcome rules say before a page is scanned -- a stop, the run with
a progress bar, and the outcome and reason counts read back from
`documents.csv`. Page images are not shown inline; their file names are
printed, under the run ID, to be opened in the review folder.

> ⚠️ **The review folder holds PHI**, and so does anything a careless cell
> might print. The notebook's cells print counts, check IDs, the run ID and the
> run's own file names only -- a test runs every cell with the real models and
> checks -- but **Clear all outputs before saving the file** anyway, and keep
> `REVIEW_DIR` outside any git repository and any synced folder. Credentials
> come from the environment.
>
> **A clean document does not mean there is no PHI.** Text no scan could read
> is indistinguishable, in a ledger, from text that is not there.

#### documents.csv

One row per document -- every PDF, every archive's own row, every file
refused or attached -- written after its pages and its attachments' rows.
**Clean means complete with zero findings, and nothing else**; a blank
finding count means that scan did not run. An archive's own row has the
one reason `container`: its members have rows of their own, so the run
counts it under `containers`, not as incomplete -- `incomplete` counts only
documents that were not fully scanned. It is never clean. A file attached
to a PDF that is not a PDF has the one reason `attached_not_pdf`: its name
is scanned, its contents are not (its parent's `not_scanned` lists it under
`attachment_contents`); it is counted under `not_pdf_attachments` and is
never clean. A file that claims to be a PDF -- named `.pdf`, or taken for
one by its first bytes -- and is not one stays an error.

```documents-columns
doc_index                 the document's number in the run (page images use it)
identity                  where it is: path!/member!/attachment -- PHI
kind                      pdf, archive or entry
container                 blank when listed; archive or attachment when inside one
parent_index              the PDF it is attached to (attachments, and what is in them)
depth                     layers around it
source_status             ok, or why it was refused (not_pdf, encrypted_member, ...)
size                      bytes read
sha256                    of the PDF's bytes
open_status               ok, or why it would not open (encrypted, corrupt, ...)
pdf_version
encrypted
form_type                 none, acroform, xfa_full, xfa_foreground
page_count
page_limit                max_pages_per_document, blank for none
pages_in_scope            pages the image and text scans read
pages_image_scanned
pages_text_scanned
pages_skipped_by_limit
page_errors               pages a scan could not read
image_status              ran, partial (page limit), not_run or error
text_status
metadata_status
annotations_status
image_findings            finding rows written to each scan's CSV
text_findings
metadata_findings
annotation_findings
findings_total
pages_with_findings
pages_flagged             pages whose orientation was unsure
pages_ink_no_text         pages with ink and no text read: look at them
gliner_failed             the patterns alone were applied somewhere
scan_errors               scan:kind for each kind of error recorded
xfa_form                  XFA datasets are not read (not blocking)
not_scanned               place:count of what no scan reads
nested_documents          rows that came from its attachments
complete                  every scan read all of it
incomplete_reasons        why not, in a fixed order; container, attached_not_pdf
clean                     complete and zero findings
row_check                 8 hex digits over the other cells: a cut-short row fails
```

#### pages.csv

One row for every page of every document that opened, pages past the page
limit included (`in_scope` False). The image-scan columns are those of
`IMAGE_PAGE_COLUMNS` (`deid_lab/pdf/image_scan.py`) without its timings --
timings live only in the audit, so two runs of the same input write
byte-identical ledgers.

```pages-columns
doc_index
identity
page_number
in_scope                  False past the page limit, or not reached
skip_reason               page_limit, or unexpected (an error stopped the document)
width_pt                  the page as displayed, in points
height_pt
rotate                    /Rotate as pdfium applies it
image_status              ran, not_run or error
image_state               text, ink_no_text, no_text, error or not_scanned
image_clean               read in full with no finding
dpi_requested
dpi_used                  lower when the page was over the pixel cap
det_mode                  whole or tiled
det_side_used
det_reduced
tiles
det_est_mb
rotations_scanned         the rotations read
readings
boxes
empty_readings            ink OCR read as no letter or digit
low_confidence_boxes
merged                    readings merged across rotations
ink_fraction
image_findings
gliner_skipped
gliner_failed
torch_threads
rotation                  the orientation found
orientation_state
margin
flagged                   orientation was unsure
reason
vertical_fraction
text_regions
boxes_recognised
candidates_scored
orientation_scores
early_exit
first_candidate_confidence
scan_rotations
image_error_kind
text_status               ran, not_run or error
text_error_kind
text_lines
text_chars
text_findings
hidden_layer_lines        lines in a layer the page does not show
hidden_layer_unknown_lines
annotation_findings
findings_total
```

## Architecture

### Core Modules

```architecture
deid_lab/cli.py                      the terminal surface, and only a surface
deid_lab/types.py                    enums and dataclasses shared by everything
deid_lab/ids.py                      the seven-rule identity decision table
deid_lab/findings.py                 one shape for every preflight finding
deid_lab/code_version.py             which commit of deid_lab is running
deid_lab/observer.py                 progress as events, not rendering
deid_lab/logging_config.py           levels, handlers, third-party quieting

deid_lab/runner/config.py            RunConfig -- one schema, and validate()
deid_lab/runner/runner.py            DeidRunner -- discover, select, run
deid_lab/runner/discovery.py         local and S3 listing, magic-byte probing
deid_lab/runner/processing.py        per-file work and output-key resolution
deid_lab/runner/export.py            detection CSV export

deid_lab/recipe/parser.py            CTP-style recipe format parser
deid_lab/recipe/engine.py            rule matching against a dataset
deid_lab/recipe/conformance.py       preflight checks over a recipe
deid_lab/recipe/replacements.py      REPLACE value implementations
deid_lab/recipe/tag_patterns.py      gggg,eeee tag specs

deid_lab/processors/dicom.py         DICOM de-identification
deid_lab/processors/nifti.py         NIfTI/BIDS de-identification
deid_lab/processors/frames.py        which frames to examine
deid_lab/processors/pixels.py        pixel decode and encode
deid_lab/processors/byte_order.py    big-endian input to little endian
deid_lab/processors/compression.py   output codecs, and the encode lock
deid_lab/processors/detections.py    one shape for detection records
deid_lab/processors/header_gliner.py GLiNER over the header's free text

deid_lab/redaction/ocr_pii.py        PaddleOCR + GLiNER integration
deid_lab/redaction/fill.py           photometric-aware fill resolution
deid_lab/redaction/tag_based_boxes.py  fixed boxes selected by tag

deid_lab/triage/source.py            open a batch, local or S3
deid_lab/triage/survey.py            header survey over a batch
deid_lab/triage/grouping.py          group files by layout
deid_lab/triage/render.py            annotated frame renders
deid_lab/triage/candidates.py        propose bounding boxes from OCR
deid_lab/triage/validate.py          check a rule before trusting it
deid_lab/triage/review.py            one directory per triage pass

deid_lab/pdf/discover.py             PDF review pipeline: what a file is, by signature
deid_lab/pdf/workdir.py              a guarded run folder for temporary files
deid_lab/pdf/containers.py           ZIP and tar walking, within limits
deid_lab/pdf/records.py              one record per document or refusal
deid_lab/pdf/source.py               every PDF in a batch, archives included
deid_lab/pdf/document.py             open a PDF with pdfium and pypdf; error kinds
deid_lab/pdf/pages.py                one check for a list of page numbers
deid_lab/pdf/render.py               one page at a time, under a pixel cap
deid_lab/pdf/geometry.py             render pixels <-> PDF page points
deid_lab/pdf/facts.py                a plain record of each document
deid_lab/pdf/ocr_engines.py          one OCR engine per page size, not per page
deid_lab/pdf/orient.py               which way up each page is, flagged when unsure
deid_lab/pdf/text_layer.py           the text layer as lines, with positions; scan 2
deid_lab/pdf/scan.py                 what every scan returns: rows, errors, counts
deid_lab/pdf/metadata.py             scan 3: information keys, XMP, outline, labels
deid_lab/pdf/annotations.py          scan 4: comments, form fields, attachment names
deid_lab/pdf/coverage.py             the places no scan reads yet, counted
deid_lab/pdf/optional_content.py     which text sits in a layer pdfium hides
deid_lab/pdf/memory.py               a memory budget for text detection: whole or tiled
deid_lab/pdf/config.py               the review's settings, fingerprint and preflight checks
deid_lab/pdf/census.py               pages counted before a run, no model loaded
deid_lab/pdf/outcome.py              scan status and document outcome: when clean is clean
deid_lab/pdf/attachments.py          files attached inside a PDF, as documents of their own
deid_lab/pdf/review_audit.py         the run audit: settings, versions, counts, timings
deid_lab/pdf/ledgers.py              the run's ledgers: documents, pages, one CSV per scan
deid_lab/pdf/page_images.py          a review image of each flagged page, named by number
deid_lab/pdf/runner.py               PdfReviewRunner -- discover, select, census, run
deid_lab/pdf/progress.py             a PDF review's progress events: counts, never names
deid_lab/pdf/resume.py               resume a stopped run by its ID; changes refused, named
deid_lab/pdf/image_scan.py           scan 1: each page image read by OCR, upright

deid_lab/pipeline/batch.py           job orchestration
deid_lab/pipeline/archive_handler.py       local archives
deid_lab/pipeline/s3_archive_handler.py    archives on S3

deid_lab/audit/logger.py             JSONL audit, merged CSV reporting

deid_lab/utils/dicom_detection.py    is this a DICOM?
deid_lab/utils/date_text.py          date criteria, strict and loose
deid_lab/utils/output_guard.py       refuse to write into a git repository
deid_lab/utils/run_stamp.py          one identifier per run

deid_lab/data/header_scan_tags.csv   the header scan's tag list (PS3.15 Table E.1-1)
```

## Usage Examples

### Python API

**`RunConfig` is the supported entry point.** It is the one schema behind the
CLI and the notebook alike, it carries the preflight checks, and it settles the
capability axes before anything is constructed.

```python
from deid_lab.runner.config import RunConfig
from deid_lab.runner.runner import DeidRunner
from deid_lab.types import HeaderMode, PixelMode, PixelScope, FrameSampling

cfg = RunConfig(
    recipe_path="recipes/my_recipe.dicom",
    input_path="/path/to/input",
    output="/path/to/output",
    audit="/path/to/audit",
    header_mode=HeaderMode.REDACT,
    pixel_mode=PixelMode.REDACT,
    pixel_scope=PixelScope.PII,
    frame_sampling=FrameSampling.FIRST_FRAME,
)

# Preflight. Returns a report and never raises; `--strict` is what refuses.
report = cfg.validate()
for finding in report.errors():
    print(finding)

runner = DeidRunner(cfg)
result = runner.run(runner.select(runner.discover()))

print(f"{result.succeeded} succeeded, {result.failed} failed")
print(f"audit: {runner.audit_log.audit_path}")
```

⚠️ **Constructing `BatchPipeline` directly skips `validate()` and the axis
derivation**, and that combination has bitten before. Until 9c's predecessor
fixed it, `BatchPipeline(mark_pii_mode=True)` produced `pixel_mode=REDACT` — a
caller asking to *outline* PII had the pixels destroyed instead, silently, with
the audit truthfully reporting the regions as redacted. Prefer `RunConfig`.

### Generating a report

```python
from deid_lab.audit.logger import ReportGenerator

generator = ReportGenerator("/path/to/audit")
generator.generate_csv_report("report.csv")   # every run in the directory
print(generator.generate_summary())           # `runs` says how many contributed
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
deid-lab redact --recipe ... --input ... --output ... --no-ocr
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
  author={Nie, Zixin},
  organization={RTI International},
  year={2026},
  url={https://github.com/RTIInternational/Medical_imaging_deID_lab}
}
```

## Acknowledgements

The authors wish to acknowledge the contributions of the consortium working on the development of the NHLBI BioData Catalyst® (BDC) ecosystem.

Research conducted using BDC should cite:

> National Heart, Lung, and Blood Institute, National Institutes of Health, U.S. Department of Health and Human Services (2020). The NHLBI BioData Catalyst. Zenodo. https://doi.org/10.5281/zenodo.3822858

The acknowledgement and citation above are BDC's own wording, from its documentation: [Citation and Acknowledgement](https://bdcatalyst.gitbook.io/biodata-catalyst-documentation/community/citation-and-acknowledgement).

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
