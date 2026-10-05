"""Finding the files a run will process, and narrowing them to a selection.

Lifted out of ``cli.py`` in Phase 4f so the runner does not have to import
from a command-line surface that Phase 7 deletes. The bodies are unchanged --
they carry four phases of detail that a retype would quietly lose, so they
were moved by AST span rather than transcribed.

PDF pipeline 1c split the two discovery functions into one key lister
(:func:`list_keys`) and a classifier per file type (:class:`KeyClassifier`,
:class:`DicomClassifier`); the functions keep their signatures and results.
"""
from __future__ import annotations

import logging
import os
from dataclasses import dataclass
from typing import (
    Dict, List, Mapping, NamedTuple, Optional, Protocol, Sequence, Tuple,
)

from deid_lab.utils.dicom_detection import (
    S3_PROBE_WORKERS,
    is_dicom_file as _is_dicom_file_util,
    probe_s3_keys,
)

logger = logging.getLogger(__name__)

#: Archive extensions recognised on both surfaces.
ARCHIVE_EXTENSIONS = {".zip", ".tar", ".tar.gz", ".tgz", ".tar.bz2", ".tbz",
                      ".tbz2"}

#: The scheme this package understands for remote input.
S3_SCHEME = "s3://"


def parse_s3_uri(uri: str) -> Tuple[str, str]:
    """Split ``s3://bucket/prefix/`` into ``("bucket", "prefix/")``.

    One place, because there were two and they disagreed. ``DeidRunner``
    used ``uri.replace("s3://", "").split("/", 1)``, which strips the scheme
    **wherever it occurs** -- an S3 key may contain any UTF-8, so a key with
    ``s3://`` inside it came back mangled. Latent rather than observed, but
    the correct spelling costs nothing.

    An empty prefix is returned for a bare bucket, which is how both callers
    already treated it.
    """
    if not uri.startswith(S3_SCHEME):
        raise ValueError(f"Not an s3:// URI: {uri!r}")
    bucket, _, prefix = uri[len(S3_SCHEME):].partition("/")
    return bucket, prefix


def make_s3_client(
    *,
    region: Optional[str] = None,
    access_key: Optional[str] = None,
    secret_key: Optional[str] = None,
    max_pool_connections: Optional[int] = None,
):
    """Build a boto3 S3 client. The **only** place this package constructs one.

    ``boto3`` is imported inside the function so that a local run never pays
    for it -- and so that every other module here can keep taking a client as
    a parameter, which is what lets their tests run without moto (see
    :func:`deid_lab.utils.dicom_detection.probe_s3_keys`).

    Empty strings are normalised to ``None`` so that an unset credential falls
    through to boto3's own resolution -- environment, shared config, instance
    role -- rather than being sent as a literal empty key.

    *max_pool_connections* sizes the client's HTTP connection pool. ⚠️ One
    client is shared by every thread of the magic-byte probe, and botocore's
    pool defaults to **10**: with ``io_workers=32`` the other 22 threads wait
    for a socket, and urllib3 logs "Connection pool is full, discarding
    connection" for the ones it opens anyway. So a caller building a client
    from a ``RunConfig`` passes ``io_workers`` here. ``None`` leaves
    botocore's default, so a caller that does not ask gets the client it
    always got.
    """
    import boto3

    config = None
    if max_pool_connections is not None:
        from botocore.config import Config

        config = Config(max_pool_connections=max_pool_connections)
    return boto3.client(
        "s3",
        region_name=region or None,
        aws_access_key_id=access_key or None,
        aws_secret_access_key=secret_key or None,
        config=config,
    )


def is_dicom_file(filepath: str) -> bool:
    """Check whether *filepath* is a DICOM file.

    Uses the shared detection utility which checks extensions, UID-style
    names, and DICM magic bytes.

    Takes a **path**, not a bare filename.  The magic-byte probe has to open
    the file, so a basename is only correct when it happens to sit in the
    working directory -- which is bug #1: every extension-less DICOM was
    dropped from discovery because the probe opened the wrong path and the
    resulting ``OSError`` reads as "not DICOM".
    """
    return _is_dicom_file_util(filepath, probe_content=True)


def is_archive_file(filename: str) -> bool:
    fl = filename.lower()
    return any(fl.endswith(ext) for ext in ARCHIVE_EXTENSIONS)


def _unify_separators(text: str) -> str:
    """``\\`` as ``/``, so a path term means the same on every platform.

    ⚠️ **The one rule for path matching (#32, #33): ``/`` and ``\\`` are the
    same character in ``path_filter`` and ``exclude_dir``, on local input and
    on S3.** A local path is written with the platform's separator and an S3
    key never is, so without this a term's meaning depended on where it ran:
    ``"/12/"`` selected the folder on S3 and **nothing at all** on Windows.
    Unify, never strip -- ``"/aaa/"`` must still mean the folder ``aaa`` and
    not ``xaaa``, which is what the separator is there to say.
    """
    return text.replace("\\", "/")


def path_is_excluded(path: str, exclude_dir: Optional[str]) -> bool:
    """Does *exclude_dir* exclude this *path* or S3 key?

    A **case-sensitive substring test against the whole path**, with
    separators unified (see :func:`_unify_separators`). Used by both
    discovery functions and by preflight check #6 (``self-excluding-prefix``)
    -- which must use the same test, or a value that excludes the whole input
    under this matcher but not under a raw ``in`` would pass preflight and
    then report an empty batch, the failure that check exists to prevent.

    Case-sensitive, unlike ``path_filter``. That difference predates this and
    is kept: S3 keys are case-sensitive, and an exclusion that removes more
    than it names is the more dangerous way to be wrong.
    """
    if not exclude_dir:
        return False
    return _unify_separators(exclude_dir) in _unify_separators(path)


def require_all_hint(terms: Sequence[str], require_all: bool) -> str:
    """The likeliest reason a ``path_filter`` kept nothing, or ``""``.

    The default ``require_all_filters=True`` turns a list of eight IDs into
    "a path containing all eight", which is none of them. Shared by the two
    warnings that can report it -- :class:`NameFilter`'s at listing and
    ``RunPlan.filter``'s at selection -- so they give the same advice.
    """
    if require_all and len(tuple(terms)) > 1:
        return (" -- with require_all_filters=True a path must contain "
                "every term; for a list of IDs set require_all_filters=False")
    return ""


class NameFilter:
    """``path_filter`` as a test on one name, counting what it was shown.

    ⚠️ **Defect #35.** Discovery classified every name under the input --
    one magic-byte range request per unrecognised S3 key, one file opened per
    unrecognised local path -- and ``path_filter`` ran afterwards. Narrowed
    to a handful of patients, a run logged ``Probing 480844 unrecognised
    keys``, in the notebook's review and again in the run, for files the
    selection discarded a moment later.

    ``path_filter`` looks at the name alone and the probe decides each name
    on its own, so filtering first selects **exactly the same files** while
    probing only those that can be kept. Both discovery functions apply this
    after ``exclude_dir`` and before classifying. ``RunPlan.filter`` still
    applies the terms again, which changes nothing for a plan built this way
    and keeps it correct for one built any other way. The positional
    settings count *DICOMs*, so they need the probe's answer and stay in
    ``RunPlan.filter``.

    ``listed`` and ``matched`` are the counts a caller reports -- "6 of
    480,900 listed" -- since the unmatched names are now never classified
    and "selected from N DICOMs" can no longer be known without the cost
    this removes.
    """

    def __init__(self, terms: Sequence[str] = (), require_all: bool = True):
        self.terms = tuple(terms)
        self.require_all = require_all
        self._unified = [_unify_separators(t).lower() for t in self.terms]
        self.listed = 0
        self.matched = 0

    def __call__(self, path: str) -> bool:
        self.listed += 1
        if self._unified:
            text = _unify_separators(path).lower()
            test = all if self.require_all else any
            if not test(t in text for t in self._unified):
                return False
        self.matched += 1
        return True

    def report(self, where: str) -> None:
        """Say what the filter did: INFO normally, WARNING if it kept nothing
        of something -- the plan reaching ``RunPlan.filter`` is then empty,
        and that method's own warning cannot fire."""
        if not self.terms:
            return
        if self.listed and not self.matched:
            logger.warning(
                "path_filter matched 0 of %d name(s) listed under %s%s",
                self.listed, where,
                require_all_hint(self.terms, self.require_all))
        else:
            logger.info("path_filter matched %d of %d name(s) listed under %s",
                        self.matched, self.listed, where)


# ─────────────────────────────────────── listing, then classifying (1c) ──
# Discovery is two steps. :func:`list_keys` walks or paginates, skips S3
# folder markers, applies ``exclude_dir`` and then ``path_filter``, and
# decides nothing about what a file *is*. A :class:`KeyClassifier` -- one per
# file type -- then decides, through :func:`classify_keys`. The two DICOM
# wrappers below are built on them; a PDF pipeline plugs in its own
# classifier and gets the walk, the #32/#33 exclusion and the #35
# filter-before-probe ordering without a second copy of any of them.
#
# Everything stays in this module: a separate one would import NameFilter
# from here while these wrappers imported it back, and tests monkeypatch
# ``discovery.is_dicom_file`` and ``discovery.os.walk`` by this module's name.

#: Kinds :class:`DicomClassifier` assigns.
DICOM = "dicom"
ARCHIVE = "archive"


class ListedKey(NamedTuple):
    """One listed file: *key* is the local path or S3 key **exactly as
    listed**, *name* its basename -- what name-based checks look at."""

    key: str
    name: str


@dataclass(frozen=True)
class KeyListing:
    """What :func:`list_keys` found, in listing order.

    *listed* counts the names that survived ``exclude_dir`` -- the ones
    offered to the name filter -- and *matched* those the filter kept (equal
    to *listed* with no filter). *label* is where the listing was made,
    ``s3://bucket/prefix`` or the local root; *bucket* is ``None`` locally.
    """

    keys: Tuple[ListedKey, ...]
    listed: int
    matched: int
    label: str
    bucket: Optional[str] = None


def list_keys(
    root: str,
    *,
    bucket: Optional[str] = None,
    s3_client=None,
    exclude_dir: Optional[str] = None,
    name_filter: Optional[NameFilter] = None,
) -> KeyListing:
    """List every file under *root* -- a local directory, or with *bucket*
    an S3 prefix -- that *exclude_dir* and *name_filter* let through.

    ⚠️ **The only walk and the only S3 pagination in this module** (a
    structural test holds them here; ``BatchPipeline._discover_files`` is a
    separate, older walker with no sort and no *exclude_dir*). In this
    order, which each took a defect to get right:

    1. S3 folder markers (keys ending ``/``) are skipped, never counted.
    2. *exclude_dir* (#32, #33 -- see :func:`path_is_excluded`).
    3. *name_filter* (#35) -- so an excluded name is never offered to it,
       and an unmatched one is never classified, opened or probed.

    It opens no file and requests no object: what a key *is* is a
    :class:`KeyClassifier`'s question. It knows no file types -- not even
    archives, whose check is per type (a PDF classifier must look for
    ``%PDF-`` before trying archive formats).

    Keys come back exactly as listed: ``os.walk`` order joined with
    ``os.path.join`` locally (callers sort), listing order on S3, and never
    with separators unified -- that is for matching only.

    *name_filter* reports once, after the whole listing, under the label.
    """
    if bucket is not None and s3_client is None:
        raise ValueError("an S3 listing needs s3_client")
    keys: List[ListedKey] = []
    listed = 0

    def offer(key: str, name: str) -> None:
        nonlocal listed
        if path_is_excluded(key, exclude_dir):
            return
        listed += 1
        if name_filter is not None and not name_filter(key):
            return
        keys.append(ListedKey(key, name))

    if bucket is None:
        label = root
        for dirpath, _dirs, files in os.walk(root):
            for fname in files:
                offer(os.path.join(dirpath, fname), fname)
    else:
        label = f"s3://{bucket}/{root}"
        paginator = s3_client.get_paginator("list_objects_v2")
        for page in paginator.paginate(Bucket=bucket, Prefix=root):
            for obj in page.get("Contents", []):
                key = obj["Key"]
                if key.endswith("/"):
                    continue
                offer(key, os.path.basename(key))

    if name_filter is not None:
        name_filter.report(label)
    return KeyListing(tuple(keys), listed, len(keys), label, bucket)


class KeyClassifier(Protocol):
    """Decides what kind of file a listed key is -- one per file type.

    Each method returns a kind (``"dicom"``, ``"archive"``, ...) or ``None``
    for "not mine / cannot tell"; the kinds are the classifier's own, and
    archive recognition belongs here because its place in the order is
    per type. Structural, like ``RunObserver``: anything with these three
    methods is one.
    """

    def classify_local(self, key: ListedKey) -> Optional[str]:
        """A local file: name first, and it may open the file."""
        ...

    def classify_name(self, key: ListedKey) -> Optional[str]:
        """An S3 key, by its name alone -- no I/O, local or remote. The
        object is not on disk, so opening ``key.name`` would read whatever
        local file shares the basename."""
        ...

    def probe_s3(self, s3_client, bucket: str, keys: List[str], *,
                 max_workers: int) -> Mapping[str, str]:
        """The keys :meth:`classify_name` left undecided, in **one** batched
        call: return ``{key: kind}`` for those recognised by content."""
        ...


@dataclass(frozen=True)
class Classified:
    """Every listed key, once: *found* by kind and *unrecognised*, each in
    listing order. Together they partition the listing."""

    found: Mapping[str, Tuple[str, ...]]
    unrecognised: Tuple[str, ...]

    def of(self, kind: str) -> Tuple[str, ...]:
        """The keys classified as *kind*; empty if none were."""
        return self.found.get(kind, ())


def classify_keys(
    listing: KeyListing,
    classifier: KeyClassifier,
    *,
    s3_client=None,
    probe: bool = True,
    probe_workers: int = S3_PROBE_WORKERS,
) -> Classified:
    """Classify each key of *listing* exactly once with *classifier*.

    Locally, :meth:`~KeyClassifier.classify_local` per key. On S3,
    :meth:`~KeyClassifier.classify_name` per key, then the keys it left
    undecided go to :meth:`~KeyClassifier.probe_s3` in one call, in listing
    order, with ``max_workers=probe_workers`` -- and not at all if *probe* is
    off or nothing is undecided. A probed key the classifier does not claim
    is unrecognised.
    """
    kinds: Dict[str, Optional[str]] = {}
    if listing.bucket is None:
        for item in listing.keys:
            kinds[item.key] = classifier.classify_local(item)
    else:
        undecided: List[str] = []
        for item in listing.keys:
            kind = classifier.classify_name(item)
            kinds[item.key] = kind
            if kind is None:
                undecided.append(item.key)
        if probe and undecided:
            if s3_client is None:
                # probe_s3_keys reads a failing request as "not DICOM", so a
                # missing client would be an empty batch rather than an error.
                raise ValueError("probing an S3 listing needs s3_client")
            hits = classifier.probe_s3(s3_client, listing.bucket, undecided,
                                       max_workers=probe_workers)
            for key in undecided:
                kinds[key] = hits.get(key)

    found: Dict[str, List[str]] = {}
    unrecognised: List[str] = []
    for item in listing.keys:
        kind = kinds[item.key]
        if kind is None:
            unrecognised.append(item.key)
        else:
            found.setdefault(kind, []).append(item.key)
    return Classified({k: tuple(v) for k, v in found.items()},
                      tuple(unrecognised))


class DicomClassifier:
    """DICOM and archives, in the order discovery has always used: an
    archive name first, then DICOM.

    Locally, DICOM is :func:`is_dicom_file` -- looked up as this module's
    global at call time, so a test or corpus spy on
    ``discovery.is_dicom_file`` sees every file opened. On S3 the name step
    never touches disk, and the probe is :func:`probe_s3_keys`' 132-byte
    range request per key.
    """

    def classify_local(self, key: ListedKey) -> Optional[str]:
        if is_archive_file(key.name):
            return ARCHIVE
        if is_dicom_file(key.key):
            return DICOM
        return None

    def classify_name(self, key: ListedKey) -> Optional[str]:
        if is_archive_file(key.name):
            return ARCHIVE
        if _is_dicom_file_util(key.name, probe_content=False):
            # Name-based only here: the object is not on disk, so an
            # on-disk probe would read whatever local file shares the
            # basename. The real probe is the range request.
            return DICOM
        return None

    def probe_s3(self, s3_client, bucket: str, keys: List[str], *,
                 max_workers: int) -> Mapping[str, str]:
        logger.info("Probing %d unrecognised keys for DICOM magic bytes",
                    len(keys))
        return dict.fromkeys(
            probe_s3_keys(s3_client, bucket, keys, max_workers=max_workers),
            DICOM)


def discover_local_files(
    root_dir: str, exclude_dir: Optional[str] = None, *,
    name_filter: Optional[NameFilter] = None,
) -> Tuple[List[str], List[str]]:
    """Walk *root_dir* and return ``(dicom_files, archive_files)``, **sorted**.

    ⚠️ **Defect #32.** *exclude_dir* did not exist here, so for a local input
    it did nothing at all -- for the run and for the notebook's review --
    while ``--exclude-dir``'s help said "Skip S3 keys / local paths" and
    preflight check #6 reasoned as though it worked. On the real corpus every
    value tried left all 32 files and both archives in place. The case it
    exists for is output nested under its own input, which a second run then
    discovers and processes again. It is tested **before** the magic-byte
    probe, so an excluded file is never opened. See :func:`path_is_excluded`.

    ⚠️ **Defect #31.** This returned ``os.walk`` order, and that order is the
    filesystem's: a directory's own files come before its subdirectories, and
    on Linux ext4 entries arrive in hash order rather than by name. Selection
    slices this list by index, so ``start_index``, ``max_files`` and
    ``file_indices`` picked files that depended on the machine -- a resumed
    run could resume somewhere else. :func:`list_s3_objects` has sorted for
    exactly this reason since Phase 0b; the local branch never did.

    It also made the run and the notebook's review disagree. The review
    sorted its own copy, so with ``max_files=2`` on a tree holding ``b.dcm``
    beside ``a/``, the run took ``b.dcm, a/y.dcm`` and the review looked at
    ``a/y.dcm, a/z.dcm``. Sorting here, once, fixes every caller -- the run,
    :func:`deid_lab.triage.open_batch` and ``tools/check_box_rules.py``.

    *name_filter* (defect #35) is tested after *exclude_dir* and before the
    probe, so a path ``path_filter`` would discard is never opened. See
    :class:`NameFilter`.

    Since 1c the walk, the exclusion and the filter are :func:`list_keys`'s
    and the archive-then-DICOM decision is :class:`DicomClassifier`'s; this
    is the DICOM view of the two, with the same result.
    """
    listing = list_keys(root_dir, exclude_dir=exclude_dir,
                        name_filter=name_filter)
    found = classify_keys(listing, DicomClassifier())
    return sorted(found.of(DICOM)), sorted(found.of(ARCHIVE))


def list_s3_objects(
    bucket: str,
    prefix: str,
    exclude_dir: Optional[str],
    s3_client,
    probe_magic: bool = True,
    *,
    name_filter: Optional[NameFilter] = None,
    probe_workers: int = S3_PROBE_WORKERS,
) -> Tuple[List[str], List[str], int]:
    """List S3 objects under *prefix* as ``(loose_dicom, archives, skipped)``.

    Name-based detection runs first because it is free.  Whatever it cannot
    classify is then probed with a 132-byte range request per key, which is
    the only way to recognise the extension-less keys that dominate this data.
    Set *probe_magic* to ``False`` to skip that -- worth doing on a prefix
    known to hold many non-DICOM files, since each one costs a request.

    *skipped* is the count of keys that survived both checks and were
    discarded.  Returning it is the point: a listing that hands back two lists
    and no accounting makes a prefix full of unrecognised names look exactly
    like an empty one, so "0 candidate DICOM objects" can mean the prefix is
    wrong, the filter is wrong, or the probe is off, and nothing distinguishes
    them.

    The returned ``loose`` list is **sorted**.  ``_apply_filters_and_selection``
    slices it by index, so a nondeterministic order would make
    ``--start-index`` and ``--file-indices`` select different files on every
    run -- see :func:`deid_lab.utils.dicom_detection.probe_s3_keys`.

    *name_filter* (defect #35) is tested after *exclude_dir* and before
    classification, so a key ``path_filter`` would discard costs no request.
    ``skipped`` then counts only matching keys. See :class:`NameFilter`.

    *probe_workers* is the probe's thread count -- ``RunConfig.io_workers``
    from both surfaces, ``DeidRunner.discover`` and ``open_batch``. The
    probe is network-bound, so this is the cost of discovery: ~40 ms a
    request over 480,844 keys is ~40 minutes at 8 threads and ~10 at 32.
    *s3_client*'s connection pool should be at least this big (see
    :func:`make_s3_client`), or the extra threads only queue.

    Since 1c the pagination, the exclusion and the filter are
    :func:`list_keys`'s, and the name step and probe are
    :class:`DicomClassifier`'s; this is the DICOM view of the two, with the
    same result and the same log lines.
    """
    listing = list_keys(prefix, bucket=bucket, s3_client=s3_client,
                        exclude_dir=exclude_dir, name_filter=name_filter)
    found = classify_keys(listing, DicomClassifier(), s3_client=s3_client,
                          probe=probe_magic, probe_workers=probe_workers)

    skipped = len(found.unrecognised)
    if skipped:
        logger.info("Skipped %d non-DICOM keys under %s", skipped, prefix)

    return sorted(found.of(DICOM)), list(found.of(ARCHIVE)), skipped


def apply_filters_and_selection(
    pool: List[str],
    path_filters: Tuple[str, ...],
    require_all: bool,
    start_index: int,
    max_files: Optional[int],
    file_indices: Optional[str],
) -> List[str]:
    """Apply path filters then index/count limits to a file list.

    Path filters are **case-insensitive substrings with separators unified**
    (see :func:`_unify_separators`). ⚠️ **Defect #33:** the separators were
    not unified, so on a local Windows path ``"/12/"`` -- the anchoring that
    stops ``"12"`` also matching ``112`` and ``1200`` -- selected nothing,
    and every forward-slash term on the real corpus did the same.
    """
    if path_filters:
        # The same test discovery applies before probing (#35), so the two
        # cannot drift apart.
        keep = NameFilter(path_filters, require_all)
        pool = [p for p in pool if keep(p)]

    if file_indices is not None:
        indices = [int(i.strip()) for i in file_indices.split(",") if i.strip()]
        pool = [pool[i] for i in indices if i < len(pool)]
    else:
        end = (start_index + max_files) if max_files else len(pool)
        pool = pool[start_index:end]

    return pool
