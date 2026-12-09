# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

A ten-phase refactor of the 0.1.0 pipeline. Forty defects were found and
thirty-four fixed; the test suite went from 145 to roughly 2,000. Nothing here is
released yet.

### Added

- **`RunConfig` — one configuration schema** behind the CLI, the notebook and
  the Python API, with a `validate()` preflight returning thirty checks as
  a report rather than raising. `--strict` refuses to start on an error.
- **`DeidRunner`** — discovery, selection and processing as three steps.
- **Four capability axes**: `--header-mode`, `--pixel-mode`, `--pixel-scope`
  and `--frame-sampling`. The operator needs seven pixel behaviours and three
  header ones; before this only four were reachable.
- **A batch triage tool** (`deid_lab/triage/`) — group an unseen batch by
  layout, render frames with labelled OCR boxes, and emit paste-ready bounding
  box candidates, so the *OCR or fixed boxes* decision is made per layout with
  the evidence visible.
- **Bounding boxes as a supported backstop**, selected by DICOM tag, for
  layouts OCR cannot be trusted on.
- **One identifier per run.** Every artifact a run writes is named
  `YYYYMMDD_HHMMSS_<8 hex>_…`, and `deid-lab report` merges every run in a
  directory with a `run_id` column.
- **A single configuration notebook**, `examples/configure_and_run.ipynb`,
  holding configuration and display and no logic.
- `deid_lab/ids.py` — identity resolution as a seven-rule decision table, pure
  and therefore testable without a DICOM file.
- Photometric-aware fill resolution, so a white box is white on MONOCHROME1
  and on YBR.
- Progress as events (`deid_lab/observer.py`) rather than rendering, so a
  renderer that raises cannot fail a run.
- **A warning when a selection keeps nothing.** `require_all_filters=True` is
  the default, and with a list of IDs it means "a path containing every ID" —
  none of them. The run reported zero units and nothing said why. The warning
  names that cause, and in the notebook it appears before the models load.
- `BatchSource.from_config(cfg, apply_selection=False)` surveys a whole batch
  before deciding how to narrow it, and `BatchSource.discovered` reports what
  a selection narrowed from, so "8 selected of 5,000" reads differently from
  "8 files".
- `RunPlan.listed` / `.matched` and `BatchSource.listed` / `.matched`: how
  many names were listed under the input and how many `path_filter` kept.
- **`io_workers`** (`--io-workers`, default 32): how many S3 requests run at
  once — the DICOM probe, the notebook's header survey, and the S3 client's
  connection pool, which is sized to match. boto3's default pool is 10, which
  would have capped 32 threads at 10 connections. Preflight rejects values
  below 1 and warns above 128, where S3 starts throttling and a throttled probe
  would count a real DICOM as non-DICOM.
- **Header surveys can be saved and reused.** `survey_headers(...,
  saved=path)` writes the survey as a CSV; `reuse_saved=True` reads it back
  instead of surveying again, but only for exactly the same files in the same
  order and the same tags. Reuse is never the default, because unchanged names
  do not mean unchanged headers — an in-place run rewrites them. The file holds
  original header values, so a path inside a git repository is refused before
  anything is read.
- Survey progress in the log (`survey_progress`): count, rate and time left,
  at most every 15 seconds.
- `OCREngine(det_limit_side_len=, drop_score=, strict=)`, keyword-only and
  off by default, so DICOM behaviour is unchanged. The first stops PaddleOCR
  shrinking a page to 960 px before detecting text, which loses small print on
  a dense scanned form; the second stops it discarding readings below 0.5
  confidence, which is how faint print disappears; `strict=True` raises
  `OCRFailed` when OCR fails instead of returning no text. `TextBox.confidence`
  now carries PaddleOCR's score. Built for the PDF review pipeline.
- `PIIDetector.match_patterns(text)`: the regex patterns alone, now the only
  place the pattern loop lives.
- Discovery is one key lister (`list_keys`) plus a classifier per file type
  (`classify_keys`, `DicomClassifier`), so another file type can reuse the
  listing, `exclude_dir`, `path_filter` and probe-only-what-is-undecided
  without a copy. DICOM results are byte-identical.
- **The PDF review pipeline's foundations** (`deid_lab/pdf/`), a separate,
  review-only pipeline for scanned PDFs. Not yet runnable end to end; this is
  what finds and opens documents:
  - finding PDFs locally, on S3 and inside ZIP and tar archives, including
    nested ones (`discover.py`, `containers.py`, `source.py`). A file is typed
    by its signature, fixed-position ones first, so a ZIP or tar whose first
    member is a PDF is not misread as one PDF. Archives are walked within
    limits — depth 3, 1 GiB per member, 8 GiB per archive, 100,000 entries,
    100:1 compression measured on bytes actually decompressed — and members
    are never extracted by name. Every document and every refusal becomes a
    record, so nothing is dropped silently;
  - a run folder for temporary files under the review directory, never the
    system temp folder, with files closed before deletion (`workdir.py`);
  - opening with pdfium and pypdf, with encrypted, corrupt and
    page-count-mismatch documents recorded as errors, never as clean
    (`document.py`); rendering one page at a time under a 36-megapixel cap
    (`render.py`); one coordinate frame, PDF page points, checked against
    pdfium (`geometry.py`); and a facts record per document (`facts.py`);
  - `tools/pdf_inventory.py` and `tools/pdf_facts.py`, which print counts
    only.
- **PDF review pipeline: orientation, and three of the four scans.** Still not
  runnable end to end (the page-image scan and the runner come next):
  - `pdf/pages.py`: `check_page_numbers`, one check for a page list, used by
    every per-page step. `iter_page_images(pages=)` used to take `[1, 1]`
    (page 1 twice), `[1.7]`, `[True]` and `"12"`; they are now refused. This
    is the hook for a per-document page limit, planned for the runner;
  - page orientation (`pdf/orient.py`, `pdf/ocr_engines.py`): which way up
    each page is, from text detection on a 1024 px thumbnail and recognition
    of the 8 largest boxes at the candidate rotations. An unclear page is
    flagged and scanned at two or four rotations, never guessed. 73 of 74
    text pages of the public corpus are right; the one miss is flagged.
    About 1.9 s a page. `OCREngine` gains `detect_text_regions` and
    `recognize_crops` (recognition without PaddleOCR's turn of tall crops);
    OCR engines are shared between pages of similar size. Boxes on the
    turned page map back to PDF points (`PageGeometry.upright`,
    `box_to_points`);
  - `PIIDetector.find_pii` / `find_pii_many`: every GLiNER entity and every
    pattern match, with offsets, where `detect_pii` returns one label. Text
    longer than GLiNER's 384-word limit — which it drops silently — is read
    in overlapping chunks. A GLiNER failure keeps the pattern matches and is
    recorded. `detect_pii` is unchanged (795 DICOM corpus strings, 0 label
    differences);
  - scan 2, the text layer (`pdf/text_layer.py`): lines rebuilt from
    pdfium's characters, split at gaps wider than 2 em so columns stay
    apart, each finding with its own box. Text in a hidden layer is read;
  - scan 3, metadata (`pdf/metadata.py`): every information key, XMP at
    document and page level, bookmarks and page labels, each marked
    descriptive or technical;
  - scan 4, annotations (`pdf/annotations.py`): comments, authors, form-field
    names, values, defaults, tooltips and options, links, and every
    attachment name, listed whether or not anything is flagged. Form fields
    with no form dictionary are read too;
  - `pdf/coverage.py`: the places no scan reads yet (attachment contents,
    earlier revisions, XFA data, JavaScript, the structure tree, hidden
    layers), counted per document;
  - `tools/pdf_orient.py` and `tools/pdf_text_scans.py`, counts only.
- Tests that load real PaddleOCR or GLiNER are marked `models` and run only
  with `DEID_MODEL_TESTS=1`.
- **PDF review pipeline: ground work for the page-image scan.**
  - A memory budget for text detection (`pdf/memory.py`). Detection
    reserves about 0.62 GB per megapixel and keeps memory for every new
    image size, so every pass now runs on one fixed 2432 × 2432 canvas and
    a page above 6 million pixels is read in overlapping tiles plus one
    reduced overview pass. Memory stays flat across pages; a tiled page
    reads 99% of the whole-page text at about half the peak memory.
    `OCREngine.release_workspace()` frees PaddleOCR's working memory, and
    `recognize_crops` reads at most 6 crops per call, freeing memory after
    each. `available_memory()` and an estimate feed a later preflight check;
  - text-layer rows say whether a line sits in a hidden optional-content
    layer (`pdf/optional_content.py`; `hidden_layer` is true, false or
    blank for unknown). pdfium's text page includes hidden-layer text the
    rendered page never shows. Checked against what pdfium actually draws
    on 35 constructed cases and S11: no disagreements. The not-scanned
    count of hidden layers follows the same rules;
  - `PIIDetector(torch_threads=)` and `find_pii_many(gliner_for=)`.
    PaddleOCR leaves PyTorch on one thread after every call, which slowed
    GLiNER several-fold whenever both ran in one process; the count is now
    set again before every GLiNER batch. `gliner_for` lets a caller send
    only some strings to GLiNER. Both are off by default.
- **PDF review pipeline: scan 1, the page image** (`pdf/image_scan.py`,
  `scan_image`). Each page is rendered, turned upright, read by OCR at
  every rotation orientation asks for, and checked for PII. Text is found
  on the fixed detection canvas and each line is cut along its own
  quadrilateral, so skewed scans read cleanly; crops are read in width
  order. Readings of the same text from two rotations are merged, keeping
  the most confident reading and every finding. A page is `text`,
  `ink_no_text` (marks on the page but nothing readable — never reported
  as clean), `no_text`, `error` or `not_scanned`; readings below 0.5
  confidence are kept. Strings with fewer than 2 letters skip GLiNER
  unless they hold 4 or more digits or a digit–`/`–digit pattern
  (`needs_gliner`). Rows give each box in render pixels and PDF points;
  one page row per page has a fixed column list (`IMAGE_PAGE_COLUMNS`).
  On the public corpus: every planted test item found; 22, 21 and 76 s a
  page for sparse, typewritten and dense pages; peak memory 8.9 GB.
  `tools/pdf_image_scan.py` prints counts only.
- **PDF review pipeline: the runner's first parts** — not yet runnable end
  to end:
  - `PdfReviewConfig` (`pdf/config.py`): every setting, a fingerprint of
    those that change results, and 19 numbered preflight checks, among
    them an output folder inside a git repository or a cloud-synced
    folder, the page limit, and the memory estimate against free memory;
  - the census (`pdf/census.py`): each document opened without models to
    count its pages before a run, for the page-limit warning and a
    run-time estimate with and without the limit;
  - the rules for a scan's status and a document's outcome
    (`pdf/outcome.py`): clean means every scan ran in full with no
    finding, and nothing else;
  - attachments (`pdf/attachments.py`): files attached inside a PDF are
    read as documents of their own, archives included, within the same
    depth and size limits;
  - the run audit (`pdf/review_audit.py`): settings, library versions,
    thread and memory settings and timings, with no path, file name or
    secret;
  - `tools/pdf_review.py`, a dry run that prints the preflight report and
    counts without loading a model.
- **PDF review pipeline: one run, end to end.** `tools/pdf_review.py --run`
  reviews a folder, S3 prefix or archive of PDFs with all four scans.
  - The runner (`pdf/runner.py`, `PdfReviewRunner`): discover, select,
    census, run. The models load once, in `run()`. Pages past
    `max_pages_per_document` get `not_run` rows with the reason
    `page_limit`. Attached PDFs, and PDFs in attached archives, are
    reviewed as documents of their own within one byte budget per listed
    file. Progress is reported as events (`pdf/progress.py`) carrying
    counts only; an observer that raises cannot fail the run.
  - The ledgers (`pdf/ledgers.py`): six CSVs under one run ID, one row per
    document, one per page and one per scan finding. A row that
    contradicts itself is refused rather than written. Each page and
    document row is flushed to disk as it is written. Files are UTF-8 with
    a byte-order mark, and a text cell starting with `=`, `+`, `-`, `@`,
    a tab or a carriage return gets a leading `'`, so a spreadsheet does
    not run it as a formula.
  - Page images (`pdf/page_images.py`) for the pages worth a look: labels
    only, never the detected text. Findings are drawn solid red, the
    other rotation's boxes dashed blue, and text with no finding amber
    under `detect_all_text`; `ink_no_text` pages get an image too.
    `annotate_frame` gains an optional header text, and DICOM's output is
    unchanged byte for byte.
  - Resume (`pdf/resume.py`): a stopped run continues under its own run
    ID, and is refused if a setting, the pattern file or a library version
    has changed. Finished documents are skipped; a cut-off document's rows
    and page images are discarded and the document is done again.
  - The run's peak memory (`peak_commit_bytes()`) is recorded next to the
    preflight's estimate.
  - Acceptance with the real models: every planted test item found, and
    two runs over the synthetic set and two over the 76-page public corpus
    wrote byte-identical ledgers and page images. The corpus took 36 s a
    page.
  - Known issue: on the corpus, peak memory was 13.4 GB against an
    estimate of 9.4 GB. The excess comes from GLiNER in the text-layer,
    metadata and annotation scans.
- **PDF review pipeline: five follow-ups to the first full run.**
  - The text scans' GLiNER batch is now its own setting,
    `text_batch_size` (default 4, `--text-batch-size`), and the memory
    estimate counts it at (batch + 1) × 0.30 GB. The image scan keeps
    `batch_size` 16. On the corpus, batch 4 found the same spans as 16
    and was no slower. The peak was 10.4 GB against an estimate of
    10.9 GB, down from 13.4 GB against 9.4 GB, which closes the known
    issue above.
  - An unexpected exception in one document becomes an error row with
    the reason `unexpected:<exception type>`, never its message, and the
    run goes on. Rows already written stay, and the pages the document
    never reached get `unexpected` rows. A ledger refusal or a failed
    ledger or audit write still stops the run.
  - Three preflight errors stop `--run` with or without `--strict`:
    output folder inside a git repository, an unusable pattern file, and
    no PII detector (`STOPS_EVERY_RUN` in `pdf/config.py`).
    `PdfReviewRunner.run()` refuses the same three itself, before anything
    is written or a model is loaded, so a notebook calling it directly is
    held to what `--run` is (`PreflightRefused`, naming the checks only).
  - An archive's own row has the outcome `container`. Files attached to a
    PDF that are not PDFs are `attached_not_pdf`: never clean, and still
    on the not-scanned list. Neither counts as complete, incomplete,
    clean or an error, and the totals add up as complete + incomplete +
    containers + attached non-PDFs = documents. An attached file named
    .pdf whose content is not a PDF is an error, the same as a listed
    file.
  - `review_audit.memory_estimate` is removed. Check 14, the audit and
    the result all use `PdfReviewConfig.memory_estimate_bytes()`.
- **PDF review pipeline: a command, a notebook and a progress bar.**
  - `deid-lab pdf-review` is the PDF review's command line, and
    `tools/pdf_review.py` is removed. It is a dry run by default -- the
    preflight and counts, no model loaded -- and `--run` does the review.
    Its options are spelled as `scan` and `redact` spell theirs:
    `--input`, `--x` / `--no-x` pairs, the AWS keys from the environment.
    The old tool's `--no-probe` is now `--no-probe-magic` and its
    `--any-filter` is `--require-any-filter`. Every `PdfReviewConfig`
    field has an option, and every default is read from the dataclass; a
    test holds both. It prints counts, check IDs, the run ID and the
    run's own file names, and never echoes `--input` or `--review-dir`.
  - `examples/review_pdfs.ipynb` is the same review as a notebook: one
    configuration cell naming every setting, the preflight, the plan with
    what cannot be clean before a page is scanned, the run, and counts by
    outcome and reason read back from `documents.csv`. It shows no page
    image; it prints their file names. A test runs every cell with the
    real models and checks that nothing printed holds a path, a file name
    of the input or planted PII.
  - `TqdmPdfObserver` (`pdf/progress.py`) draws a terminal bar during a
    run: pages done against the census's page count, and documents.csv
    rows written. Counts only. `--run` and the notebook use it; before
    this a corpus run printed nothing for about 45 minutes.
  - The dry run and the run moved from the tool into `pdf/command.py`, so
    the command and the notebook call the same code.
  - The README covers installing the three PDF packages in a secure
    environment, offline from wheels.
  - Acceptance: on the 76-page public corpus, the command wrote all six
    ledgers and all 73 page images byte-identical to Phase 5's
    reference run. Peak memory was 10.4 GB against an estimate of
    10.9 GB, with the same settings fingerprint. It took 72 s a page
    against the reference's 37, on a machine with 0.7 GB of memory free
    at the start.
- **PDF review pipeline: checked before release.**
  - The README's secure-environment section now installs the package from
    this repository pinned to a commit
    (`pip install "deid-lab @ git+https://…@<commit>"`), into a new
    virtual environment beside any existing copy, replacing the offline
    wheel route. It sets out a dry run, then a run limited with
    `--max-files` and `--max-pages-per-document`, then the full run; what
    holds PHI (everything under `--review-dir`) and what may be sent back
    (the counts and check IDs the command prints). Tests hold each part.
  - `deid-lab scan`, `redact` and `report` no longer import the PDF
    libraries; only `pdf-review` does. `import deid_lab.cli` loads 1,103
    modules instead of 1,268, and `--help` starts about 0.25 s sooner.
  - The full suite now runs on Python 3.10 and 3.12 as well as 3.11.
    On 3.12, PaddleOCR's own source carries an invalid escape sequence, and
    an install that was never compiled prints a `SyntaxWarning` naming the
    file; `pip install` compiles, so it does not. The README says so.
  - Timing: on the 76-page public corpus, the second of two runs took
    35.7 s a page against Phase 5's 37.0, with 4.9 GB of memory free at
    the start. All six ledgers and all 73 page images were byte-identical
    to Phase 5's reference run.
- **`--torch-threads` for `scan` and `redact`** (`RunConfig.torch_threads`,
  default 6), the DICOM counterpart of the PDF review's option. PaddleOCR
  leaves torch at one thread after every OCR call, so GLiNER classified every
  burned-in string on one thread. The count is now set again before each
  classification. Measured on the 30-file corpus, second of two runs each: a
  redact run went from 2,458 s to 855 s (2.9× faster), GLiNER from 2,052 s
  to 535 s across the same 1,402 calls (3.8× faster). All 51 output files
  (1.5 GB) were byte-identical, the detection CSV was identical, and every
  audit field matched except `processing_time_sec`. The count is logged once
  per run, on the line that reports the PII detector's settings. Preflight
  refuses anything but a whole number of 1 or more (check 23).
- **`--gliner-labels` and `--gliner-threshold` for `scan` and `redact`**
  (`RunConfig.gliner_labels`, `RunConfig.gliner_threshold`;
  `PIIDetector(gliner_labels=, gliner_threshold=)`). What GLiNER is asked to
  find in OCR'd DICOM text, and the score it must reach, were written into
  the call; they are now run settings, given on the command line as
  `--gliner-labels "name,date,date of birth"` and `--gliner-threshold 0.4`.
  **The defaults are unchanged** — the same 27 labels at 0.5 — so a run that
  sets neither asks GLiNER exactly what it asked before. **DICOM only**: the
  PDF review keeps the 27 labels and 0.5 and has no such options. Preflight
  refuses an empty label list or a blank, non-string or repeated label
  (check 24) and a threshold that is not a number above 0 and at most 1
  (check 25); the detector refuses the same values when it is built. The
  label count and the threshold are logged once per run, on the PII
  detector's settings line. The configuration notebook writes all 27 labels
  out, one per line, to edit.
- **UID masking from lookup tables, one table per UID tag** (`--uid-lookup
  TAG=FILE`, repeatable; `RunConfig.uid_lookup`, default `{}`). Until now
  nothing remapped `StudyInstanceUID`, `SeriesInstanceUID` or
  `SOPInstanceUID`. Each table is CSV or TSV, original UID then masked UID,
  read by the patient-ID table's parser; TAG is a keyword or hex. Only tags
  given a table are touched, and with none the output is byte-identical. A
  UID with no row is blanked, counted in the audit (`uids_blanked`, beside
  `uids_masked`), and the file processed as normal — never skipped. The
  exception is `SOPInstanceUID`: with no row it gets a newly generated UID
  (`pydicom.uid.generate_uid`), counted in `uids_generated`, because an empty
  one cannot be written as a conformant file. It is random by default, so
  it differs per file and per run. With the `DEID_UID_SECRET` environment
  variable set it is derived from the original UID and that key
  (HMAC-SHA512) instead: the same original gets the same new UID in every
  file and every run, and a compressed rerun is byte-identical. The key is
  read once per processor and never written to a config, audit or log;
  the audit's `uids_generated_from_secret` records whether it was used,
  and preflight check 30 notes an unset key and warns on one under 32
  characters. `SOPInstanceUID` takes `MediaStorageSOPInstanceUID` with it,
  masked or generated, and every file is saved the normal way; a file with
  no top-level `SOPInstanceUID` keeps its `MediaStorageSOPInstanceUID` as is.
  `--compression` keeps a `SOPInstanceUID` masked or generated from its
  table; pydicom's `compress()` would otherwise replace it with a fresh one,
  as it still does for every other compressed file. Top-level
  elements only. Runs before the recipe, so a recipe `BLANK` still wins;
  `--header-mode review` records `mask`/`generate`/`blank`/`absent` per tag
  in `uid_lookup_review` and changes nothing. The UID-lookup preflight
  check (26) refuses a
  tag that is not a UID attribute, a type UID (`SOPClassUID`,
  `TransferSyntaxUID`, any `*ClassUID`, coding-scheme UIDs),
  `MediaStorageSOPInstanceUID` named directly, a missing or empty table, a
  masked value that is not a valid UID, and an original listed twice with
  different masked values; the loader refuses the same. No UID is written to
  the audit or the preflight report.
- **`--header-gliner`, `--header-gliner-add-tags` and
  `--header-gliner-skip-tags` for `scan` and `redact`**
  (`RunConfig.header_gliner`, `.header_gliner_add_tags`,
  `.header_gliner_skip_tags`; default off). The recipe keeps a tag or
  blanks it; it cannot read one, so a surname typed into `StudyDescription`
  survived every run. With the scan on, the free text left in the header
  after the recipe is given to GLiNER — the run's own `gliner_labels` and
  `gliner_threshold`, one batched call per file — and each entity becomes its
  label in brackets: `John Smith came to the office on 12/11/2026` →
  `[name] came to the office on [date]`. The same text elsewhere in the value
  goes too, and of two overlapping entities the longer wins. The tags read
  are an explicit list shipped as `deid_lab/data/header_scan_tags.csv`: 294
  from DICOM PS3.15 2026e Table E.1-1 (the Clean Descriptors Option, the
  Basic Profile's free-text identifying attributes as a backstop to the
  recipe, and 37 found on review), adjusted per run by the two tag options,
  which take a keyword, `(gggg,eeee)` or `ggggeeee`. The pre-AI package read
  every LO/LT/SH/ST/UC/UN/UT element instead; on the test set that was 30
  false positives (software versions read as zip codes, `US` as a country)
  against 3 patient names. Top level only, no private tags. A value with no
  finding is not rewritten, so a run with the scan on and nothing found is
  byte-identical to one with it off; multi-valued tags are read and rewritten
  value by value; UN only when it decodes as text within 10,000 bytes; long
  values are chunked to GLiNER's window. **`PatientID` and `PatientName` are
  never scanned** — the ID lookup writes the masked ID into exactly those
  two — and adding either is refused by preflight (check 27) and by the
  processor. `--header-mode review` records the findings, as a redact run
  would make them after the recipe, and changes nothing. The audit's new
  `header_gliner` field records tags, keywords, labels and counts, never the
  text; a masked value longer than its VR allows is cut to the limit and
  recorded. A GLiNER failure fails the file rather than writing it unscanned.
  Preflight also refuses a bad skip list (check 28) and warns when the
  settings would do nothing (check 29). The configuration notebook sets all
  three and shows the findings.
- **`deid-lab report` prints the header-scan and UID totals.** The summary
  (`ReportGenerator.generate_summary()`) gains `header_gliner`: files
  scanned, by mode; files with findings; values scanned, with findings and
  rewritten; findings by label and by tag; values truncated and skipped —
  over every run in the directory. An audit with the scan off, or written
  before it existed, counts as not scanned. The command printed only the
  file counts; it now also prints the UID values masked, blanked and
  generated per tag, which the summary already held, and the header-scan
  totals, each block only when that feature did something. The configuration
  notebook's report cell prints the same. Tags, labels and counts only.
- **Every run records which commit of deid_lab produced it.** The version
  number is `0.1.0` throughout, so nothing a run wrote said which code wrote
  it. `deid_lab/code_version.py` reads the commit pip recorded when it
  installed from git (`direct_url.json`), or `HEAD` of the git checkout the
  package runs from -- only when git tracks the package's own files there, so
  an environment inside another repository is not described by it. Every
  audit record gains `deid_lab_commit`; the job record gains `code_version`
  (commit, how it was found, and whether a checkout's package files are
  modified); the run banner prints it; the PDF review records it beside the
  library versions but not in the resume fingerprint, so a code update does
  not refuse to resume. `deid-lab report` and the notebook's report cell
  print the commit, and list each with a warning when one directory mixes
  runs of different code. The repository URL is never recorded. Found while
  adding it: pip keeps an installed `deid-lab` whose version is unchanged, so
  moving an environment to a new commit needs `--force-reinstall --no-deps`
  (README).

### Fixed

- **Big-endian input could not be redacted or compressed.** A file in
  Explicit VR Big Endian (retired, still found in older archives) failed
  whenever its pixels were changed or `--compression` was set: the output
  is written little endian, and pydicom will not convert byte order on
  save. Every big-endian file in pydicom's own test data failed (8-, 16-,
  32- and 1-bit). Had the save gone through, compression would have read
  16- and 32-bit pixels byte-swapped. Such a file is now converted first
  (`processors/byte_order.py`): pixels are decoded with the byte order they
  were read with and written little endian, and values held as raw bytes
  -- OW, OL, OF, OD and OV: overlays, lookup tables, float data, an icon
  image, inside sequences too -- are byte-swapped. UN values, whose type is
  unknown, are kept as read, counted and logged. A file left untouched is
  still written big endian, exactly as read.
- **A redacted 1-bit image was written as eight times its frames.**
  pydicom unpacks `BitsAllocated` 1 pixel data to a byte per pixel, and
  every write-back stored those bytes under a header still saying one
  bit, so a box or a redaction on a bit-packed image (a mask, a
  segmentation) gave a file read back as eight times as many frames,
  with nothing matching the source; the run reported success. Decoded
  pixels now go back through one helper (`pixels.write_pixels`), which
  packs 1-bit data again, frames contiguous, as PS3.5 stores them.
- **Redacted colour ultrasound was written as a file nothing could read.**
  pydicom decodes `YBR_FULL_422` and `YBR_FULL` pixels (JPEG or not) to RGB,
  but every place a redacted or decompressed image was written back kept the
  YBR label. For `YBR_FULL_422` the RGB data is a third more than the header
  allows, so pydicom refused the output — in a normal redaction run, every
  redacted ultrasound cine; with `--compression rle`, every ultrasound file,
  redacted or not. For
  `YBR_FULL` the file opened with every colour shifted. White boxes were
  also painted salmon, because the fill colour was worked out for YBR and
  drawn on RGB pixels; RGB stored plane by plane was written back
  scrambled. The header now describes the pixels written
  (`PhotometricInterpretation` RGB, `PlanarConfiguration` 0, as pydicom's
  own `decompress()` sets them), the fill is resolved for RGB, and a file
  whose pixels are not touched keeps its JPEG data and label. The redaction
  boxes were always over the text, so no PHI was left visible.
- **`--match-patient-tags` missed a name OCR read as more than one word.**
  Each part of `PatientName` and the `PatientID` was compared with the whole
  text of an OCR box, and the more of the name a box held, the lower it
  scored: for `MOCK TEST^JOHN`, a box reading `MOCK TEST` scored 0.62 against
  `mock` and 0.62 against `test`, under the 0.75 threshold, so the surname
  stayed on the image. `Patient ID: PT001234` was missed the same way. Each
  word of a box is now compared as well, and a box is flagged if any word
  matches; the whole-box comparison is kept, so nothing it caught is lost
  and its labels are unchanged. Labels that share a word with the name, such
  as `TEST PATTERN` when the surname is TEST, are now redacted too.
- **A PDF review left an empty folder behind on a cloud-synced disk, and a
  resume then failed.** The run removed its work folder, but a sync client
  marks a folder read-only once it has synced it, and Windows refuses to
  remove a read-only folder; the failure was ignored. A resumed run creates
  a folder under the same run ID, so the leftover made it fail with
  `FileExistsError`. A folder is now removed when it is empty, clearing the
  read-only flag only then; one that still holds anything is left as it is.
- **The test suite no longer leaves `detected_text_*.csv` files in the
  folder it runs from.** Six tests ran `scan` without `--pii-output` from
  the repository; they now run in a temporary folder, and a guard fails any
  test that leaves one behind.
- **Two documentation tests imported `tomllib`**, which Python 3.10 lacks,
  so the public CI's 3.10 jobs would have failed. They read
  `pyproject.toml` with a regex, as the CI tests already did.

- **A caller asking to outline PII had the pixels destroyed instead.**
  `BatchPipeline` gave the capability axes concrete defaults and forwarded them
  unconditionally, so the derivation from the older flags never ran — silently,
  with the audit truthfully reporting the regions as redacted.
- **Extension-less DICOMs were skipped**, in directory discovery and in both
  archive-extraction loops. Most files in the target data have no extension.
- **Two patients sharing a filename produced one surviving object** on S3.
- A CTP edge-anchored box, written with negative coordinates, **blanked two
  thirds of the image** while the audit recorded the region as redacted.
- Thirty-one recipe header actions named keywords pydicom could not resolve and
  were skipped in silence; on an affected dataset, 0 of 13 tags were blanked
  before and 13 of 13 after.
- Single-frame grayscale scan mode tripled `PixelData` and produced a corrupt
  file; multi-frame scan reported zero detections for every file while
  reporting success.
- Smart frame sampling dropped real layout transitions, so whole layouts were
  never OCR'd and the run reported success.
- `--audit` was accepted and discarded: the option exited 0 and created
  nothing, not even the directory.
- A date like `05NOV03` — a routine OCR reading with the spaces lost — matched
  no pattern and stayed on the image.
- **An MRN glued to its label was missed.** OCR routinely reads `MRN 22618841`
  as `MRN22618841`, and the MRN pattern required a word boundary that a letter
  next to a digit does not give, so every such reading stayed on the image.
  The pattern now requires only that no digit sits either side. `PATIENT_ID` is
  now checked before `MRN`, so `PT001234` keeps its label; a value like
  `ID: 12345678` is now labelled `PATIENT_ID` rather than `MRN`.
- **A phone number written with a space was missed.** The phone pattern
  allowed `-`, `.` or nothing between groups, so `(919) 555-0155` — the
  usual way to write a US number — and `555 123 4567` matched nothing. A
  single space is now a separator too.
- `18991231` scrubbed to `00000101`, losing the real year.
- **The notebook's review looked at different files from the run.** Its batch
  scan, header review and pixel sample ignored every selection setting, so a
  run narrowed to 8 patients of 5,000 read 5,000 headers, printed 5,000
  patients' original identifiers, and drew its pixel sample from files the
  run would never touch — none of the 8. The review now follows the same
  selection as the run, in the same order.
- **`exclude_dir` did nothing on local input**, for the run or the review,
  though its help text said it skipped local paths. Output written inside its
  own input was picked up and processed again by the next run.
- **Local files were listed in filesystem order**, which differs between
  machines, so `start_index`, `max_files` and `file_indices` could pick
  different files on another machine — and a resumed run resume somewhere
  else. S3 listings were already sorted.
- **A `path_filter` term containing `/` never matched a local Windows path**,
  so anchoring an ID as `"/12/"` — the way to stop `"12"` also matching `112`
  — selected nothing locally.
- **The notebook's last cell failed on its own default configuration.** With
  no audit directory set, the report cell raised, at the end of a completed
  run; and the cell listing failed files read a field that does not exist, so
  it raised exactly when there was a failure to explain.
- **`path_filter` was applied after every name had been probed.** Narrowed
  to a handful of patients, a run against a large S3 prefix logged
  `Probing 480844 unrecognised keys for DICOM magic bytes` — one request
  per key, in the notebook's review and again in the run, for files the
  selection then discarded. The filter now runs as the input is listed, so
  only matching names are probed. The files selected are unchanged.
- **The notebook's batch scan took hours on a large batch.** It read one
  header at a time — one S3 request after another, roughly 4-5 hours for 400K
  files — and its grouping compared each value against every distinct value
  seen so far, so 100K files with 10K distinct study descriptions took 35 s
  to group. Headers are now read 32 at a time in input order, and grouping is
  linear (0.2 s on the same data) with byte-identical output.
- **A GLiNER error skipped the regex patterns.** When the model raised on a
  piece of text, the error was logged and the text reported as containing no
  PII — the MRN, SSN and date patterns, which would have caught it, never ran.
  The patterns now run after a model error.

### Changed

- **The README says what the built-in patterns do not cover**: number-only
  dates, spaced SSNs and OCR letter-for-digit swaps belong in a batch's
  custom patterns, and a field OCR splits into pieces (a date of birth read
  as `04`, `20`, `1996`) belongs in a bounding-box rule. Documentation only;
  detection is unchanged.
- **PaddleOCR no longer prints its settings**, which included model folder
  paths under the user's home folder, each time an OCR engine starts
  (`show_log=False`), and paddle's "No ccache found" import warning, which
  printed the Python environment's path, is filtered. This applies to DICOM
  runs too; their OCR output is unchanged (DICOM corpus: 795 boxes in 32
  files, identical text, positions and confidence).
- **The twelve example notebooks are retired** to `examples/archive/`, with a
  README recording why each one went. They held 181 function definitions and
  20 classes between them; the replacement has none. Logic in a notebook is
  evidence of a backend defect, not code to promote.
- The CLI exposes every pipeline setting. It previously reached 18 of 27, so
  nine were unreachable from a terminal.
- **The API freeze is lifted** and 13 uncalled public symbols were removed,
  including `evaluate_and_draw`, whose docstring named a caller that never
  called it — the gap a photometric fix sat in for three phases.
- CI can fail. The pytest step carried `continue-on-error: true` with the
  comment "Remove this when tests are added"; there were 1,780.
- `requires-python` is `>=3.10`. It claimed `>=3.9`, which could never have
  installed: `pydicom>=3.0.2` itself requires 3.10.
- ⚠️ **Local runs that use `start_index`, `max_files` or `file_indices` now
  count files in sorted order.** An index worked out against the old order
  selects a different file. S3 runs are unaffected.
- ⚠️ **New runtime dependencies:** `pypdfium2`, `pypdf` and `cryptography`,
  for the PDF review pipeline. All three have permissive licences; PyMuPDF
  was not used because it is AGPL.
- The S3 DICOM probe runs 32 requests at once, not 8.
- A header reader that raises no longer ends a survey: that file is recorded
  as unreadable and counted, so one bad object cannot lose hours of reads.
- ⚠️ **Local runs that set `exclude_dir` now exclude those paths.**
- **`/` and `\` mean the same in `path_filter` and `exclude_dir`**, on local
  input and on S3. On S3 the only change is that a value containing `\` now
  matches `/`, where before it matched nothing. `path_filter` still ignores
  case; `exclude_dir` still does not.
- `DeidRunner.discover()` applies the configuration's `path_filter`, and
  `BatchSource.discovered` counts what the positional settings narrowed
  from, after `path_filter`. A `path_filter` that matches nothing is now
  reported as `path_filter matched 0 of N name(s) listed`.

### Removed

- Internal research tooling, its CLI, its memory store and the GitHub issue,
  pull-request and review scaffolding built around it. None of it belonged in
  a published de-identification library and none of it was ever part of a
  release.
- `ParallelS3Pipeline`, 0.1.0's thread-based parallel path. It was exported,
  had no caller and could not be switched on from any surface. Parallelism
  will return as processes: encoding JPEG 2000 from several threads kills the
  interpreter with no traceback, which is what `_ENCODE_LOCK` guards.
- `recipes/cardiology_boxes.json`, which came from a real redaction run.
- `examples/archive/Testing_agentic_ai_deID_lab_scanning_archives.ipynb`,
  which carried saved output from a real scan run, and the three other
  archived `Testing_agentic_ai_deID_lab_*` notebooks for redaction and
  scanning, which named paths in a private workspace.

## [0.1.0] - 2026-03-01

### Added
- Initial release of DEID Lab pipeline
- Recipe-based DICOM/NIfTI de-identification
- PaddleOCR + GLiNER burned-in text detection and removal
- Batch pipeline with audit logging
- CLI interface (`deid_lab.cli`)
- JPEG2000, RLE, JPEG compression support
- S3 integration for cloud workflows
- Parallel processing support (multiprocessing/pathos)
- GitHub Actions CI/CD (testing, PyPI, conda publishing)
- Jupyter notebook examples for cloud deployment
- Dependencies pinned: numpy==1.26.4, numba==0.58.1

[Unreleased]: https://github.com/rti-international/Zixin-agentic-ai-test/compare/v0.1.0...HEAD
[0.1.0]: https://github.com/rti-international/Zixin-agentic-ai-test/releases/tag/v0.1.0
