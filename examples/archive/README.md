# Retired examples

Nothing in this directory is supported, and nothing here should be used as a
starting point. It is kept for provenance — several of these scripts are the
origin of behaviour the library now owns, and a few of them are the origin of
defects recorded in `CLAUDE.md`.

**The supported way to configure a run is the configuration notebook in
`examples/`, or the `deid-lab` command line.** Every setting either surface can
express, the other can too; that equivalence is enforced by
`tests/test_cli_gap_register.py`.

## Why each one was retired

| file | why |
|---|---|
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
