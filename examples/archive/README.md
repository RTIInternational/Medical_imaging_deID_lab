# Retired examples

Nothing in this directory is supported, and nothing here should be used as a
starting point. It is kept for provenance — several of these scripts are the
origin of behaviour the library now owns, and a few of them are the origin of
defects recorded in `CLAUDE.md`.

**The supported way to configure a run is
[`examples/configure_and_run.ipynb`](../configure_and_run.ipynb), or the
`deid-lab` command line.** Every setting either surface can express, the other
can too; that equivalence is enforced by `tests/test_cli_gap_register.py`.

## The retired notebooks

Twelve were retired together in 7j; eleven are kept here. The twelfth,
`Testing_agentic_ai_deID_lab_scanning_archives.ipynb` (a scan over archives),
was deleted on 2026-11-30. The reason is the same for all of them: **each carried
its own copy of the pipeline**, and the copies had drifted from each other and
from the library. Between them they held **46 violations** of
`tests/test_notebook_thinness.py` — their own S3 listing, their own
parallelism, their own staging, their own logging plumbing — across
**181 function definitions and 20 classes**.

The replacement notebook has **zero of each**. Every one of those 181 was
either duplicated logic or evidence of a backend gap; the gaps are what
phases 4 through 7 closed.

| notebook | what it was |
|---|---|
| `Testing_agentic_ai_deID_lab_redaction_direct_dicom.ipynb` | redaction over a directory |
| `Testing_agentic_ai_deID_lab_redaction_archives.ipynb` | redaction over archives |
| `Testing_agentic_ai_deID_lab_scanning_direct_dicom.ipynb` | scan over a directory |
| `Testing_agentic_ai_deid_lab_pixel_complete.ipynb` | the 188-line config cell with 45 globals that `RunConfig` replaced |
| `cloud_parallel_example.ipynb` | S3 + multiprocessing, on top of `s3_integration.py` and `parallel_processing.py` |
| `dicom_header_review.ipynb` | superseded by `survey_headers` + `values_by_tag`, and by the notebook's header-review step |
| `count_deid_dicoms.ipynb` | its own S3 listing to count objects |
| `inspect_cow_files.ipynb` | one-off inspection of a particular cohort |
| `single_frame_manual_redaction.ipynb` | hand-placed boxes on one frame; `bounding_box_rules` and `tools/check_box_rules.py` are the supported route |
| `jupyter_pipeline_debugging.ipynb` | debugging helpers, on top of `jupyter_debugging_utils.py` |
| `MDS_PDF_scanning.ipynb` | PDF scanning, which this library does not do |

⚠️ **Four of them share a defect that is fixed nowhere in this directory.**
`_list_s3_objects`' predecessors appended probe hits in `as_completed` order,
so the key list depended on which range request returned first — and selection
slices that list **by index**. A resumable "process files 200–400 today"
workflow therefore processed a different 200 every run. The library returns
`sorted(loose)` for exactly this reason.

⚠️ **The scanning notebook says `OUTPUT_DIR = './scan_output'  # temporary;
files are scanned, not saved`.** That comment is the belief **defect #24**
created — `scan --output` really does write marked-up files, and the runner
layer used to discard them. That notebook has its own loop and never
reached that code, but do not read the comment as a statement about the
library.

## Why each script was retired

| file | why |
|---|---|
| `CLOUD_PARALLEL_GUIDE.md` | Documents `s3_integration.py`, `parallel_processing.py` and `s3_archive_processing.py`, all retired below. ⚠️ **Around line 2064 it shows the whole-path `str.replace` over every lookup-table entry** — the algorithm `deid_lab/ids.py` exists to replace, which turns `21/Visit_21/IM21.dcm` into `BLIND_0001/Visit_BLIND_0001/IMBLIND_0001.dcm`. It is one of the five sites that produced that bug. Do not copy it. |
| `s3_integration.py` | Its own `boto3` client, its own listing, its own key rewriting. `DeidRunner` owns discovery and `runner/processing.py` owns the key layout — see the `ids.py` note in `CLAUDE.md` about whole-path `str.replace`. |
| `s3_archive_processing.py` | The same S3 plumbing again, plus an archive loop that `BatchPipeline._process_files_into` now owns. |
| `parallel_processing.py` | Thread and process pools around a library that owns the job loop. ⚠️ Compression is serialised behind `dicom._ENCODE_LOCK` — encoding from several threads killed the interpreter outright. Phase 8's parallelism is process-based for that reason. |
| `archive_processing.py` | Superseded by `deid-lab redact` over an archive input. Cited in `tests/test_observer.py` as one of the call sites that passes no observer and expects a bar; that is still true of the file as it sits here. |
| `pipeline_all_features_toggle.py` | A block of module-level toggles, which is what `RunConfig` replaced. |
| `jupyter_debugging_utils.py` | 293 lines imported by nothing, in this repo or outside it. |

## What is *not* retired

`examples/quickstart.py` and `examples/generate_custom_pii_patterns_template.py`
stay live. Neither reimplements any part of the pipeline.

⚠️ The JSON files under `examples/` are **invented examples**, not starting
points — including `custom_pii_patterns.generated.json`, whose patterns are
double-escaped and therefore match nothing. Rules are a per-batch artifact;
`CLAUDE.md` has the full list.
