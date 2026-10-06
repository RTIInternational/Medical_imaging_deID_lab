"""
Count the PDFs under an input -- and inside its archives -- printing counts only
===============================================================================
Finds and opens everything the PDF review pipeline would, the same way: lists
a local directory or an S3 prefix, nominates PDFs and archives, walks every
archive (nested, within the archive limits) and prints how many records came
out of each kind and status -- PDFs found, archives walked, encrypted members,
symlinks not followed, limits that stopped an archive, 7z/RAR not opened,
keys that could not be read.

It prints COUNTS ONLY. File names are PHI here (a scan is often named after
the patient), so no name, key, member or path is ever printed. Nothing is
OCR'd and no PDF is parsed: a PDF "found" here has only been recognised by
its header. Judging it (encrypted, damaged) is the pipeline's job.

In the secure environment this answers the question that triggers a deferred
decision: do 7z or RAR archives actually exist in the data?

Large S3 objects and archive members are written to a temporary run folder
under REVIEW_DIR while they are examined, and deleted afterwards. REVIEW_DIR
must be outside every git repository and must not be a cloud-synced folder.

Usage:
    python pdf_inventory.py INPUT REVIEW_DIR [--exclude-dir TEXT]
                            [--path-filter TEXT ...] [--any] [--no-probe]
                            [--io-workers N] [--region R]

INPUT is a local directory or s3://bucket/prefix (credentials from the usual
boto3 chain: environment, shared config, instance role).
"""
from __future__ import annotations

import argparse
import sys
from collections import Counter
from typing import Optional, Sequence

from deid_lab.pdf.discover import discover_pdfs
from deid_lab.pdf.source import iter_documents
from deid_lab.pdf.workdir import Payload, WorkDir
from deid_lab.runner.discovery import (
    S3_PROBE_WORKERS,
    S3_SCHEME,
    NameFilter,
    make_s3_client,
    parse_s3_uri,
)
from deid_lab.utils.output_guard import (
    OutputInsideRepositoryError,
    refuse_if_in_git_repo,
)
from deid_lab.utils.run_stamp import new_run_id


def _arguments(argv: Optional[Sequence[str]]) -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        description="Count PDFs and archives under an input; prints counts only.")
    ap.add_argument("input", help="a local directory or s3://bucket/prefix")
    ap.add_argument("review_dir", help="review output folder, outside any git repository")
    ap.add_argument("--exclude-dir", default=None,
                    help="skip keys containing this text (separators unified)")
    ap.add_argument("--path-filter", action="append", default=[],
                    help="keep keys containing this text; repeatable")
    ap.add_argument("--any", action="store_true",
                    help="a key needs only one --path-filter term, not all")
    ap.add_argument("--no-probe", action="store_true",
                    help="S3: decide by name only, no 1 KB range requests")
    ap.add_argument("--io-workers", type=int, default=S3_PROBE_WORKERS)
    ap.add_argument("--region", default=None)
    return ap.parse_args(argv)


def _print_counts(title: str, counts: Counter) -> None:
    print(title)
    if not counts:
        print("  (none)")
    for name in sorted(counts):
        print(f"  {name:<34} {counts[name]:>8}")


def _check_work_folder(work: WorkDir) -> bool:
    """Write, read back and delete one file in the run folder.

    A run spills large objects there and must be able to delete them again;
    a synced or scanned folder that holds files open shows up here, before
    any PHI is written.
    """
    with Payload(path=work.spill(b"%PDF-probe"), work=work) as probe:
        readable = probe.head(5) == b"%PDF-"
    return readable and not work.failures


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = _arguments(argv)
    try:
        refuse_if_in_git_repo(args.review_dir, what="PDF review output")
    except OutputInsideRepositoryError as exc:
        sys.exit(str(exc))

    with WorkDir(args.review_dir, new_run_id()) as work:
        print(f"work folder check: {'ok' if _check_work_folder(work) else 'FAILED'}")
        _inventory(args, work)
        left = len(work.failures)
    if left:
        print(f"WARNING: {left} temporary file(s) could not be deleted; "
              f"they are cleared at the next start")
    return 0


def _inventory(args: argparse.Namespace, work: WorkDir) -> None:
    name_filter = NameFilter(args.path_filter, require_all=not args.any)
    client = None
    if args.input.startswith(S3_SCHEME):
        bucket, prefix = parse_s3_uri(args.input)
        client = make_s3_client(region=args.region,
                                max_pool_connections=args.io_workers)
        found = discover_pdfs(prefix, bucket=bucket, s3_client=client,
                              exclude_dir=args.exclude_dir,
                              name_filter=name_filter,
                              probe=not args.no_probe,
                              io_workers=args.io_workers)
    else:
        found = discover_pdfs(args.input, exclude_dir=args.exclude_dir,
                              name_filter=name_filter)

    print(f"keys listed {found.listed}, matched {found.matched}, "
          f"not PDF or archive {len(found.unrecognised)}")
    _print_counts("listed keys by kind:", Counter(kind for _key, kind in found.units))

    records: Counter = Counter()
    unsafe = incomplete = 0
    for item in iter_documents(found, work=work, s3_client=client):
        record = item.record
        records[f"{record.kind} {record.status}"] += 1
        unsafe += record.unsafe_name
        incomplete += not record.complete
    _print_counts("records by kind and status:", records)
    print(f"records with an unsafe member name: {unsafe}")
    print(f"records marked incomplete: {incomplete}")


if __name__ == "__main__":
    sys.exit(main())
