"""From an input location to the three things a triage pass needs.

Phase 7i-a. 7h moved the triage *pass* into the package and left the
*sourcing* behind: forty lines in ``tools/inspect_batch.py`` that turned a
local directory or an ``s3://`` prefix into the names to look at, a cheap
header reader for grouping, and a full loader for the files actually sampled.

That is the one piece a notebook cannot do without and cannot inline. Building
the S3 half by hand means ``import boto3`` in a cell, which
``tests/test_notebook_thinness.py`` fails as ``imports:boto3`` -- and rightly,
since it is how every notebook in this repo ended up with its own listing, its
own probe order and its own key rewriting. So the notebook could not be thin
until this existed.

Three things, because they are fetched differently and a caller needs them at
different moments::

    src = open_batch("s3://bucket/prefix/")
    groups = group_by_layout(src.names, reader=src.header_reader)   # cheap
    review = review_batch(groups, src.load, engine, detector)       # sampled

⚠️ **``header_reader`` and ``load`` are not interchangeable.** On S3 the
reader uses range requests -- 4 KB for most files -- while ``load`` pulls the
whole object. Grouping a batch of multi-frame ultrasound through ``load``
downloads hundreds of gigabytes to read a few tags. The split is the whole
reason :mod:`deid_lab.triage.survey` exists; see **defect #22** there.

⚠️ **Nothing here prints.** The counts a driver wants to report -- archives
found, keys skipped as non-DICOM -- are fields on :class:`BatchSource`, so a
terminal tool and a notebook cell can each say it their own way. Same rule as
:mod:`deid_lab.triage.review`.

⚠️ **Read-only.** This opens an input; it never writes one.
"""
from __future__ import annotations

import dataclasses
import logging
import os
from dataclasses import dataclass
from io import BytesIO
from typing import Callable, Optional, Tuple

import pydicom
from pydicom.dataset import Dataset

from deid_lab.runner.discovery import (
    S3_SCHEME,
    NameFilter,
    discover_local_files,
    list_s3_objects,
    make_s3_client,
    parse_s3_uri,
)
from deid_lab.runner.runner import RunPlan
from deid_lab.triage.survey import local_header_reader, s3_header_reader
from deid_lab.utils.dicom_detection import S3_PROBE_WORKERS

logger = logging.getLogger(__name__)

__all__ = ["BatchSource", "open_batch"]


@dataclass(frozen=True)
class BatchSource:
    """An opened batch: what is in it, and the two ways to read a file.

    ``names`` are paths for a local input and keys for an S3 one; both
    ``header_reader`` and ``load`` accept whichever kind this source holds, so
    a caller never has to know which it got.
    """

    names: Tuple[str, ...]
    header_reader: Callable[[str], Optional[Dataset]]
    load: Callable[[str], Dataset]
    label: str
    #: Archives found alongside. **Not opened** -- triage looks at loose files;
    #: reported so that "the batch is empty" and "the batch is forty zips" stay
    #: different answers.
    archives: Tuple[str, ...] = ()
    #: Keys that survived name-based detection and the magic-byte probe and
    #: were discarded. Zero for a local input. The count is the point: without
    #: it a wrong prefix and an empty one look identical.
    skipped: int = 0
    is_s3: bool = False
    bucket: Optional[str] = None
    prefix: Optional[str] = None
    #: Loose files and archives discovery found **before** the positional
    #: settings -- ``start_index``, ``max_files``, ``file_indices`` --
    #: narrowed them. Set by :meth:`from_config`; ``None`` from
    #: :func:`open_batch`, which selects nothing. The count is the point, as
    #: with ``skipped``: "8 files" and "8 selected of 5,000" are different
    #: facts, and a filter that matched the wrong thing looks like a small
    #: prefix without it.
    discovered: Optional[int] = None
    discovered_archives: Optional[int] = None
    #: Names listed under the input (after ``exclude_dir``), and how many
    #: ``path_filter`` kept. Since defect #35 the filter is applied at
    #: listing, before anything is probed, so this pair -- not
    #: ``discovered`` -- is where its narrowing shows. ``matched`` is
    #: ``None`` when no filter was applied.
    listed: Optional[int] = None
    matched: Optional[int] = None
    #: Concurrent requests this source was opened for: the probe's thread
    #: count and, when the source built its own client, that client's pool
    #: size. Carried so the header survey can run with the **same** number
    #: -- ``survey_headers(..., workers=src.io_workers)`` -- since
    #: ``header_reader`` shares the client, and more survey threads than the
    #: pool has connections only queue.
    io_workers: int = S3_PROBE_WORKERS

    @classmethod
    def from_config(cls, cfg, *, s3_client=None,
                    apply_selection: bool = True) -> "BatchSource":
        """Open the input a :class:`~deid_lab.runner.config.RunConfig` names,
        narrowed to **the files that run will process, in the same order**.

        The form a notebook uses: one config cell already answers every
        question below, and re-typing five of its fields into ``open_batch``
        is how two sources of one fact start.

        ⚠️ **Defect #30.** This forwarded the input, credentials,
        ``exclude_dir`` and ``probe_magic``, and none of the five selection
        settings. So the notebook's batch scan, header review and pixel
        sample all looked at the whole input while the run processed the
        selection: with ``path_filter`` narrowed to 8 of 5,000 patients, the
        review read 5,000 headers, printed 5,000 patients' original IDs, and
        sampled **none of the 8**. It now applies
        :meth:`~deid_lab.runner.config.RunConfig.selection` through
        :meth:`~deid_lab.runner.runner.RunPlan.filter` -- the same call
        ``DeidRunner.select`` makes -- so the two cannot disagree. Order is
        part of that: ``start_index`` and ``file_indices`` are positions,
        which is why #31's sorted local discovery had to land first.

        ⚠️ **Defect #35.** ``path_filter`` is applied at listing, as
        ``DeidRunner.discover`` applies it, so a name it would discard is
        never probed. Before, the review probed every unrecognised key under
        the prefix -- 480,844 range requests for a handful of patients --
        and then the run did it again.

        ``io_workers`` is forwarded too, so the review probes at the run's
        speed. Dropping it would not fail anything -- the review would just
        take four times as long at the library default of the past.

        Args:
            apply_selection: ``False`` returns the whole batch, for looking at
                it before deciding how to narrow it -- probing every name,
                which is that option's cost. ``discovered`` and ``matched``
                are then ``None``, since nothing was selected.
        """
        sel = cfg.selection()
        src = open_batch(
            cfg.input_path,
            s3_client=s3_client,
            aws_region=cfg.aws_region,
            aws_access_key_id=cfg.aws_access_key_id,
            aws_secret_access_key=cfg.aws_secret_access_key,
            exclude_dir=cfg.exclude_dir,
            probe_magic=cfg.probe_magic,
            name_filter=(NameFilter(sel["terms"], sel["require_all"])
                         if apply_selection else None),
            io_workers=cfg.io_workers,
        )
        if not apply_selection:
            return src
        plan = RunPlan(dicom=src.names, archives=src.archives,
                       skipped=src.skipped).filter(**sel)
        return dataclasses.replace(
            src, names=plan.dicom, archives=plan.archives,
            discovered=len(src.names), discovered_archives=len(src.archives))

    def __len__(self) -> int:
        return len(self.names)


def open_batch(
    where: str,
    *,
    s3_client=None,
    aws_region: Optional[str] = "us-east-1",
    aws_access_key_id: Optional[str] = None,
    aws_secret_access_key: Optional[str] = None,
    exclude_dir: Optional[str] = None,
    probe_magic: bool = True,
    name_filter: Optional[NameFilter] = None,
    io_workers: int = S3_PROBE_WORKERS,
) -> BatchSource:
    """Open *where* -- a local directory or an ``s3://bucket/prefix/`` -- for triage.

    Discovery goes through the library's own, so extension-less DICOMs are
    found exactly the way a real run finds them. That matters more than it
    sounds: ``IMG00412123`` matches no extension and is the dominant filename
    form in this data, so a hand-rolled ``glob("*.dcm")`` sees none of it.

    *s3_client* is injectable, for a caller holding an assumed-role session or
    a custom endpoint, and for tests under ``moto``. One is built from the
    credentials otherwise.

    **Names are sorted**, both branches. A triage pass gets repeated and
    compared with the one before, and callers select by index -- an order that
    depends on which range request returned first makes "sample three from
    each layout" pick different files every run. Both discovery functions
    sort, so this branch does not sort again: ``list_s3_objects`` since Phase
    0b, ``discover_local_files`` since defect #31. Before #31 this module
    sorted its own copy and the run did not, so the two listed a local batch
    in different orders and index selection picked different files in each.
    One sort, in discovery, is what keeps them the same list.

    *name_filter* is ``path_filter`` applied at listing (defect #35): the
    names it rejects are never probed. ``None`` keeps every name; the batch
    still reports ``listed`` either way.

    *io_workers* is the magic-byte probe's thread count and, when no client
    is injected, the built client's connection pool size; it is kept on the
    returned source as ``io_workers``. :meth:`BatchSource.from_config` passes
    ``RunConfig.io_workers``.

    Raises ``NotADirectoryError`` for a local path that is not a directory.
    ``os.walk`` yields nothing for a path that does not exist, so without this
    a typo reads as **an empty batch** -- a clean report over zero files, which
    is the failure mode this whole package is written against.
    """
    where = str(where)
    names = name_filter if name_filter is not None else NameFilter()
    if where.startswith(S3_SCHEME):
        src = _open_s3(
            where,
            s3_client=s3_client,
            aws_region=aws_region,
            aws_access_key_id=aws_access_key_id,
            aws_secret_access_key=aws_secret_access_key,
            exclude_dir=exclude_dir,
            probe_magic=probe_magic,
            name_filter=names,
            io_workers=io_workers,
        )
    else:
        src = _open_local(where, exclude_dir=exclude_dir, name_filter=names)
    return dataclasses.replace(
        src, listed=names.listed,
        matched=names.matched if names.terms else None,
        io_workers=io_workers)


# ───────────────────────────────────────────────────────────────────────────
def _open_local(where: str, *, exclude_dir: Optional[str] = None,
                name_filter: Optional[NameFilter] = None) -> BatchSource:
    if not os.path.isdir(where):
        raise NotADirectoryError(
            f"Local input is not a directory: {where!r}. Pass a directory or "
            f"an {S3_SCHEME}bucket/prefix/ URI."
        )
    # Defect #32: exclude_dir used to reach only the S3 branch.
    dicom, archives = discover_local_files(where, exclude_dir=exclude_dir,
                                           name_filter=name_filter)
    logger.info("Opened %s: %d DICOM file(s), %d archive(s)",
                where, len(dicom), len(archives))
    return BatchSource(
        names=tuple(dicom),
        header_reader=local_header_reader(),
        load=_local_loader(),
        label=where,
        archives=tuple(archives),
    )


def _open_s3(
    uri: str,
    *,
    s3_client,
    aws_region: Optional[str],
    aws_access_key_id: Optional[str],
    aws_secret_access_key: Optional[str],
    exclude_dir: Optional[str],
    probe_magic: bool,
    name_filter: Optional[NameFilter] = None,
    io_workers: int = S3_PROBE_WORKERS,
) -> BatchSource:
    bucket, prefix = parse_s3_uri(uri)
    # ⚠️ Pool sized to the worker count: the probe and the header survey both
    # share this one client across that many threads, and botocore's default
    # pool of 10 would make the rest queue. An injected client is the
    # caller's, pool included.
    client = s3_client or make_s3_client(
        region=aws_region,
        access_key=aws_access_key_id,
        secret_key=aws_secret_access_key,
        max_pool_connections=io_workers,
    )
    loose, archives, skipped = list_s3_objects(
        bucket, prefix, exclude_dir, client, probe_magic=probe_magic,
        name_filter=name_filter, probe_workers=io_workers)
    logger.info("Opened %s: %d key(s), %d archive(s), %d skipped as non-DICOM",
                uri, len(loose), len(archives), skipped)
    return BatchSource(
        names=tuple(sorted(loose)),
        header_reader=s3_header_reader(client, bucket),
        load=_s3_loader(client, bucket),
        label=uri,
        archives=tuple(sorted(archives)),
        skipped=skipped,
        is_s3=True,
        bucket=bucket,
        prefix=prefix,
    )


# ───────────────────────────────────────────────────────────────────────────
# Loaders. Whole-object reads, for the files a sample actually opens.
# ───────────────────────────────────────────────────────────────────────────
def _local_loader() -> Callable[[str], Dataset]:
    def load(path: str) -> Dataset:
        return pydicom.dcmread(str(path), force=True)

    return load


def _s3_loader(client, bucket: str) -> Callable[[str], Dataset]:
    """Pull a whole object and parse it.

    ``force=True`` matches every other read in this package: a file with no
    preamble is still a file worth looking at, and the caller decides what to
    make of a parse that yields nothing. ⚠️ It also means this **never raises
    on rubbish** -- eighteen bytes of ASCII come back as a ``FileDataset``
    with one nonsense element -- so a caller must not read a successful return
    as "this is DICOM". Sampling reaches ``pixel_array``, which does raise,
    and ``review_batch`` catches that separately for exactly this reason.
    """

    def load(key: str) -> Dataset:
        body = client.get_object(Bucket=bucket, Key=key)["Body"].read()
        return pydicom.dcmread(BytesIO(body), force=True)

    return load
