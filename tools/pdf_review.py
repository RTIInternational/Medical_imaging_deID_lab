"""A PDF review: a dry run by default (preflight and counts), or the review itself with --run.

    python tools/pdf_review.py <input> --review-dir <dir> [options]
    python tools/pdf_review.py <input> --review-dir <dir> --run [options]

``--run`` (5-6) does the review itself with :class:`deid_lab.pdf.runner.PdfReviewRunner`:
the same discovery, selection, census and preflight, then the run -- the
models load once it starts -- writing the six ledgers, the audit and (with
``--write-page-images``) the page images into ``--review-dir``, which is
refused inside a git checkout. It prints the preflight report and the run's
counts and the names of the files it wrote under the run ID -- never a path,
a file name of the input or anything read from a document; while it runs, a\nbar on stderr counts pages and documents (6-2). Three preflight
errors stop the run whether or not ``--strict`` is given -- no PII detector,
a pattern file that fails to load, a review folder inside a git checkout
(:data:`deid_lab.pdf.config.STOPS_EVERY_RUN`: with any of them "clean"
means nothing); any other error stops it only with ``--strict``. Errors are
printed either way, and a stopped run says which check stopped it. Exit
status 1 on a preflight error, else 0.

Without ``--run``:

Builds a :class:`deid_lab.pdf.config.PdfReviewConfig` from the arguments,
runs its preflight checks, lists and selects the PDFs and archives under
``<input>`` (a local folder or an ``s3://`` prefix; credentials come from the
environment, as boto3 finds them), takes the census -- every selected
document opened with pdfium and pypdf to count its pages (on S3 only with
``--census-s3``) -- and prints the preflight report and **counts only** --
never a path, a file name or anything read from a document. Exit status 1
when the preflight has an error, else 0.

``--count-attachments`` also opens every document again and reads its
attached files the way the run will (:mod:`deid_lab.pdf.attachments`):
attached PDFs opened in turn, attached archives walked, within the same
depth and size limits -- and counts them by kind and status, with the places
no scan will read (:func:`deid_lab.pdf.coverage.not_scanned`). Off by
default: it reads every document a second time.

It prints how many columns each of the run's six ledgers has
(:mod:`deid_lab.pdf.ledgers`). ``--ledgers-dry-run`` also writes them --
headers only, under a fresh run ID, the way the run will -- in a work folder
under the review folder, reads each back, and removes the folder: proof the
review folder takes them, with nothing left behind.

It also prints what the run's audit would record about the machine --
library versions read from package metadata, thread settings, the memory
free (:func:`deid_lab.pdf.review_audit.environment`) -- and the keys of the
audit's ``run_start`` record. It writes no audit: an audit in the review
folder is what a resume looks for.

The dry run loads no model and scans nothing.

What each mode does lives in :mod:`deid_lab.pdf.command` (6-1); this file
is the argument parser in front of it.
"""
from __future__ import annotations

import argparse
import sys
from typing import List, Optional

from deid_lab.pdf.command import dry_run, format_counts, review
from deid_lab.pdf.config import PdfReviewConfig
from deid_lab.pdf.progress import TqdmPdfObserver


def _parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("input", help="a local folder or an s3:// prefix")
    p.add_argument("--review-dir", required=True,
                   help="where the review goes: local, outside every checkout")
    p.add_argument("--exclude-dir", default=None)
    p.add_argument("--no-probe", dest="probe_magic", action="store_false",
                   help="on S3, do not read undecided keys' first bytes")
    p.add_argument("--io-workers", type=int, default=32)
    p.add_argument("--path-filter", action="append", default=[],
                   help="keep paths containing this (repeatable)")
    p.add_argument("--any-filter", dest="require_all_filters", action="store_false",
                   help="keep a path matching any --path-filter, not all")
    p.add_argument("--start-index", type=int, default=0)
    p.add_argument("--max-files", type=int, default=None)
    p.add_argument("--file-indices", default=None, help="e.g. 0,3,7")
    p.add_argument("--aws-region", default="us-east-1")
    p.add_argument("--census-s3", action="store_true",
                   help="count pages before an S3 run (reads every object twice)")
    p.add_argument("--resume", default=None, help="the run ID to resume")
    for which in ("image", "text-layer", "metadata", "annotation"):
        p.add_argument(f"--no-{which}-scan", dest=f"{which.replace('-', '_')}_scan",
                       action="store_false")
    p.add_argument("--dpi", type=int, default=200)
    p.add_argument("--detect-all-text", action="store_true")
    p.add_argument("--no-lean", dest="lean", action="store_false")
    p.add_argument("--no-gliner", dest="use_gliner", action="store_false")
    p.add_argument("--no-builtin-patterns", dest="use_builtin_patterns",
                   action="store_false")
    p.add_argument("--custom-pii-patterns", default=None, help="a JSON file of {name: regex}")
    p.add_argument("--torch-threads", type=int, default=6)
    p.add_argument("--batch-size", type=int, default=16,
                   help="GLiNER's batch for the image scan's OCR lines")
    p.add_argument("--text-batch-size", type=int, default=4,
                   help="GLiNER's batch for the text-layer, metadata and annotation scans")
    p.add_argument("--max-pages-per-document", type=int, default=None)
    p.add_argument("--max-file-bytes", type=int, default=None)
    p.add_argument("--write-page-images", action="store_true")
    p.add_argument("--strict", action="store_true")
    # the tool's own options -- not settings of a run
    p.add_argument("--count-attachments", action="store_true",
                   help="also read every document's attachments and count them "
                        "(reads every document a second time)")
    p.add_argument("--ledgers-dry-run", action="store_true",
                   help="also write the six ledgers, headers only, in a work folder under "
                        "the review folder, read them back and remove them")
    p.add_argument("--run", action="store_true",
                   help="do the review: load the models and write the ledgers, the audit "
                        "and the page images into --review-dir (default: a dry run)")
    return p


#: Arguments that are the tool's, not the config's.
_TOOL_OPTIONS = ("count_attachments", "ledgers_dry_run", "run")


def _parse(argv: Optional[List[str]]):
    args = vars(_parser().parse_args(argv))
    options = {name: args.pop(name) for name in _TOOL_OPTIONS}
    args["input_path"] = args.pop("input")
    if args["max_file_bytes"] is None:
        del args["max_file_bytes"]
    return PdfReviewConfig(**args), options


def config_from_args(argv: Optional[List[str]] = None) -> PdfReviewConfig:
    return _parse(argv)[0]


def main(argv: Optional[List[str]] = None) -> int:
    cfg, options = _parse(argv)
    if options["run"]:
        counts = review(cfg, observer=TqdmPdfObserver())
    else:
        counts = dry_run(cfg, attachments=options["count_attachments"],
                         ledgers=options["ledgers_dry_run"])
    print(format_counts(counts))
    return 1 if counts["report"].errors or "refused" in counts else 0


if __name__ == "__main__":
    sys.exit(main())
