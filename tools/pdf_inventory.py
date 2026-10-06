"""
Count the PDFs under an input, without reading any of them
==========================================================
Lists a local directory or an S3 prefix the way the PDF review pipeline will,
and prints how many keys were found of each kind -- PDF, archive, unsupported
(7z, RAR), unreadable -- and how many were not ours.

It prints COUNTS ONLY. File names are PHI here (a scan is often named after
the patient), so no name, key or path is ever printed.

In the secure environment this answers the question that triggers a deferred
decision: do 7z or RAR archives actually exist in the data?

Usage:
    python pdf_inventory.py INPUT REVIEW_DIR [--exclude-dir TEXT]
                            [--path-filter TEXT ...] [--any] [--no-probe]

INPUT is a local directory or s3://bucket/prefix. REVIEW_DIR is where the
pipeline's review output will go; it must be outside every git repository.
"""
from __future__ import annotations

import argparse
import sys
from collections import Counter
from typing import Optional, Sequence

from deid_lab.pdf.containers import ArchiveBudget, ArchiveLimits, walk
from deid_lab.pdf.discover import ARCHIVE, discover_pdfs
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
    for name in sorted(counts):
        print(f"  {name:<24} {counts[name]:>8}")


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
        return _inventory(args, work)


def _walk_local_archives(found, work: WorkDir) -> Counter:
    """Every member record of every local archive, counted by kind and
    status. S3 archives are counted once 2a-4 downloads them."""
    counts: Counter = Counter()
    for key, kind in found.units:
        if kind != ARCHIVE or found.bucket is not None:
            continue
        source = Payload(path=key)
        for item in walk(source, [key], [0], ArchiveBudget(ArchiveLimits()), work):
            counts[f"{item.record.kind} {item.record.status}"] += 1
            if item.payload is not None:
                item.payload.close()
    return counts


def _inventory(args: argparse.Namespace, work: WorkDir) -> int:
    name_filter = NameFilter(args.path_filter, require_all=not args.any)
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

    print(f"listed {found.listed}, matched {found.matched}, "
          f"not PDF or archive {len(found.unrecognised)}")
    _print_counts("listed keys by kind:", Counter(kind for _key, kind in found.units))
    _print_counts("archive records by kind and status:",
                  _walk_local_archives(found, work))
    return 0


if __name__ == "__main__":
    sys.exit(main())
