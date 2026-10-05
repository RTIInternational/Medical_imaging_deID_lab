"""One cheap header read per file, and the two questions asked of it.

Phase 7g. Before this, :func:`deid_lab.triage.grouping.group_by_layout` took
paths and read them with a local ``dcmread``. Handed S3 *keys* -- which is what
``tools/inspect_batch.py`` did -- every read failed, every field fell back to
``(none)``, and the whole batch collapsed into one group labelled with
nothing::

    12,483 file(s) -> 1 layout(s)

No error, no warning. An operator whose entire workflow is *group, sample,
look* would conclude the batch was homogeneous and sample three arbitrary
files from it. That is **defect #22**, and it passed 6a because the corpus is
local.

Reading is now a *parameter*. A reader turns a name into a ``Dataset`` (or
``None``), and the two reducers below consume rows rather than paths:

    ``group_by_layout``   which layouts are in this batch  -- triage
    ``values_by_tag``     what the recipe's tags hold      -- header review

They are the same pass with different reducers, which is why they live
together: both need "read every header cheaply", and that is the expensive
part on a batch of thousands.

Why a range request, and how wide
---------------------------------
``get_object`` pulls the whole object. Grouping a batch of multi-frame
ultrasound that way downloads hundreds of gigabytes to read a few tags. A
DICOM header is at the front, so a range request is enough.

**4 KB reproduced the full-file grouping on all 34 readable corpus DICOMs**,
against files of 0.9-13 MB. That is ~50 MB rather than ~200 GB on a
12,000-file batch. It is not a guarantee: a header carrying large private
elements before the tags we want will be truncated, so :data:`WIDENING` retries
at larger sizes and finally at the whole object. A file that needs widening
costs one extra request, not a wrong answer.

Measured over the whole corpus through ``moto``: 30 readable DICOMs, **every
one served by the first 4 KB**, producing the same 13 layouts as full local
reads with no per-file field difference.

⚠️ Those files are *examples, not a sample*. The widening exists because 4 KB
is a good first guess, not a proven bound.

⚠️ **An object that is not DICOM costs three requests, not one** -- 4 KB, then
64 KB, then the whole thing, before the reader concludes there is no header.
Eight such files in the corpus accounted for all sixteen extra requests. Filter
with ``probe_magic`` during discovery before surveying a prefix that holds
much else.

At 400,000 files
----------------
The notebook's step 3 over 400K+ S3 objects took **hours**, for two separate
reasons, both fixed here:

- reads were strictly sequential -- one ~40 ms range request at a time, 4-5 h
  of waiting -- so :func:`survey_headers` now keeps :data:`SURVEY_WORKERS`
  in flight, rows still in input order;
- :func:`group_rows` scanned a list per row for each report tag, quadratic
  in the distinct values: 100K rows x 10K ``StudyDescription`` took 35.4 s.

A survey can also be saved (:func:`save_survey`, or ``survey_headers(...,
saved=path)``) and, on request, reused (:func:`load_survey`, or
``reuse_saved=True``) -- but only for exactly the same ordered names and tags,
because a stale one reviews other files than the run processes; and never by
default, because unchanged names do not mean unchanged headers.
"""
from __future__ import annotations

import csv
import hashlib
import json
import logging
import os
import threading
import time
from collections import Counter
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from dataclasses import dataclass, field
from io import BytesIO
from itertools import islice
from pathlib import Path
from typing import Callable, Dict, Iterable, List, Optional, Sequence, Set, Tuple

import pydicom
from pydicom.dataset import Dataset

from deid_lab.triage.grouping import (
    DEFAULT_KEY_TAGS,
    DEFAULT_REPORT_TAGS,
    LayoutGroup,
    LayoutKey,
    MISSING,
    has_header_evidence,
    read_layout_fields,
)
from deid_lab.utils.output_guard import refuse_if_in_git_repo

logger = logging.getLogger(__name__)

#: Bytes to request, in order, until the header parses and yields something.
#: ``None`` means the whole object -- the last resort, and the old behaviour.
WIDENING: Tuple[Optional[int], ...] = (4096, 65536, None)

__all__ = [
    "SURVEY_WORKERS",
    "SurveyRow",
    "WIDENING",
    "dataset_from_bytes",
    "group_rows",
    "load_survey",
    "local_header_reader",
    "s3_header_reader",
    "save_survey",
    "survey_headers",
    "survey_progress",
    "tags_from_recipe",
    "values_by_tag",
    "format_values",
]


# ───────────────────────────────────────────────────────────────────────────
# Readers
# ───────────────────────────────────────────────────────────────────────────
def dataset_from_bytes(data: bytes) -> Optional[Dataset]:
    """Parse a header out of *data*, which may be a truncated prefix.

    Returns ``None`` when nothing usable came back, which the caller reads as
    "try a wider range".
    """
    if not data:
        return None
    try:
        return pydicom.dcmread(BytesIO(data), force=True, stop_before_pixels=True)
    except Exception as exc:                                # noqa: BLE001
        logger.debug("Header parse failed on %d byte(s): %s", len(data), exc)
        return None


def _usable(ds: Optional[Dataset], tags: Sequence[str]) -> bool:
    """Did this parse yield any of the tags we came for?

    The test is deliberately weak -- *any* real tag present. A stricter one
    cannot tell a truncated header from a file that genuinely lacks a tag, and
    widening every file missing ``Manufacturer`` would download the batch. The
    degenerate case is all-absent, and that is what this catches.

    ⚠️ **Derived fields do not count**, which is not a nicety. ``PixelKind``
    and ``FrameKind`` answer ``non-image`` and ``single`` for an *empty*
    dataset, so a 4 KB read that parsed nothing at all still reports two
    fields. Counting those made this return True for every truncated header
    and the widening never fired once -- a test with a padded header is what
    exposed it.
    """
    if ds is None:
        return False
    return has_header_evidence(read_layout_fields(ds, tags=tags))


def local_header_reader() -> Callable[[str], Optional[Dataset]]:
    """Read headers from the filesystem. No range logic; the file is here."""

    def read(name: str) -> Optional[Dataset]:
        try:
            return pydicom.dcmread(str(name), force=True, stop_before_pixels=True)
        except Exception as exc:                            # noqa: BLE001
            logger.debug("Unreadable header for %s: %s", name, exc)
            return None

    return read


class _RequestTally(Counter):
    """A ``Counter`` whose increments are serialised, for many reader threads.

    Still a ``Counter``, because callers already do ``dict(reader.requests)``
    and ``reader.requests[4096]``; reads need no lock.
    """

    def __init__(self, *args, **kwargs) -> None:
        # Arguments passed through: Counter.copy() calls ``type(self)(self)``.
        super().__init__(*args, **kwargs)
        self._lock = threading.Lock()

    def bump(self, key) -> None:
        with self._lock:
            self[key] += 1


def s3_header_reader(
    client,
    bucket: str,
    *,
    tags: Sequence[str] = DEFAULT_KEY_TAGS,
    widening: Sequence[Optional[int]] = WIDENING,
) -> Callable[[str], Optional[Dataset]]:
    """Read headers from S3 by range request, widening only when it has to.

    *client* is a boto3 S3 client. Each returned reader keeps a tally of how
    many requests it made at each size, on ``reader.requests`` -- so a run can
    report what the survey actually cost instead of assuming.

    The reader is called from :func:`survey_headers`' thread pool, so the
    tally is a locked :class:`Counter`. ⚠️ An unlocked one still sums
    correctly under CPython 3.11's GIL, which is exactly why it would pass
    every test and then lose counts on a free-threaded interpreter.
    """
    tally = _RequestTally()

    def read(key: str) -> Optional[Dataset]:
        for size in widening:
            try:
                if size is None:
                    body = client.get_object(Bucket=bucket, Key=key)
                else:
                    body = client.get_object(
                        Bucket=bucket, Key=key, Range=f"bytes=0-{size - 1}")
                data = body["Body"].read()
            except Exception as exc:                        # noqa: BLE001
                logger.debug("Range read failed for %s at %s: %s",
                             key, size, exc)
                tally.bump("failed")
                return None
            tally.bump(size if size is not None else "whole")
            ds = dataset_from_bytes(data)
            if _usable(ds, tags):
                return ds
        # Every width tried and nothing came back. Return the last parse
        # rather than None: a file that really has none of these tags is a
        # legitimate answer, and the caller records it as such.
        return ds

    read.requests = tally                                   # type: ignore[attr-defined]
    return read


# ───────────────────────────────────────────────────────────────────────────
# One pass
# ───────────────────────────────────────────────────────────────────────────
@dataclass
class SurveyRow:
    """One file's header fields, however they were fetched."""

    name: str
    fields: Dict[str, str] = field(default_factory=dict)
    readable: bool = True


#: Header reads in flight at once. Each is one small range request that spends
#: ~40 ms waiting on the network and almost nothing on the CPU, so threads --
#: not processes -- are the right tool and the GIL is not the limit. One at a
#: time, 400K files took 4-5 hours. Pass ``workers=CFG.io_workers`` so the
#: survey and the S3 client's connection pool agree on the number: a pool
#: smaller than this makes the extra threads queue for a connection.
SURVEY_WORKERS = 32

ProgressFn = Callable[[int, int], None]


def _unread(name, tags: Sequence[str]) -> SurveyRow:
    return SurveyRow(name=str(name), fields={tag: MISSING for tag in tags},
                     readable=False)


def _survey_one(name, reader, tags: Sequence[str]):
    """One file's row, and the exception its reader raised, if any.

    Never raises an ``Exception``: on a 400K-file survey one bad reader call
    must cost one row, not the 399,999 already read. ``BaseException`` --
    Ctrl-C -- still propagates, because stopping is the operator's call.
    """
    try:
        ds = reader(name)
        fields = (read_layout_fields(ds, tags=tags) if ds is not None
                  else {tag: MISSING for tag in tags})
    except Exception as exc:                                # noqa: BLE001
        return _unread(name, tags), exc
    return SurveyRow(name=str(name), fields=fields,
                     readable=has_header_evidence(fields)), None


def _guarded(progress: Optional[ProgressFn]) -> Optional[ProgressFn]:
    """*progress*, made unable to fail the survey -- ``SafeObserver``'s rule.

    A callback that raises once is logged at DEBUG and dropped: a closed
    notebook socket raises on every update, and 400K identical tracebacks
    would bury the one warning that matters.
    """
    if progress is None:
        return None
    alive = [True]

    def call(done: int, total: int) -> None:
        if not alive[0]:
            return
        try:
            progress(done, total)
        except Exception as exc:                            # noqa: BLE001
            alive[0] = False
            logger.debug("Survey progress callback raised (%s); progress "
                         "is no longer being reported for this survey", exc)

    return call


def survey_headers(
    names: Iterable[str],
    reader: Callable[[str], Optional[Dataset]],
    *,
    tags: Sequence[str],
    workers: int = SURVEY_WORKERS,
    progress=None,
    saved=None,
    reuse_saved: bool = False,
) -> List[SurveyRow]:
    """Read *tags* from every name, once.

    Both reducers run off the result, because reading is the expensive part
    and asking twice would double it.

    A file that cannot be read yields every field as ``MISSING`` and
    ``readable=False`` -- recorded rather than dropped, because "we could not
    read 300 of these" is the single most important thing a survey can say and
    silently omitting them is how #22 looked like success.

    ⚠️ **``readable`` means "yielded at least one requested field", not "the
    parse returned an object".** ``pydicom.dcmread(force=True)`` does not
    raise on rubbish: eighteen bytes of ASCII come back as a ``FileDataset``
    carrying one nonsense element. Defining readability as ``ds is not None``
    therefore marked every unreadable file readable, and the count this
    function exists to report was always zero. Same test as the one that
    drives range widening, for the same reason.

    *workers* reads run at once (:data:`SURVEY_WORKERS`); ``1`` is the old
    one-at-a-time loop. ⚠️ **``rows[i]`` is ``names[i]`` whatever order the
    reads finish in.** Results are placed by index, not appended as they
    complete -- the grouping, the header review and a saved survey all pair
    rows with names by position. *reader* must be safe to call from several
    threads; both readers here are (boto3 clients are, and the S3 reader's
    tally is locked).

    ⚠️ **A reader that raises no longer ends the survey.** Until the survey
    went concurrent, an exception from *reader* propagated and lost every row
    read so far. Both shipped readers catch internally, so this only changes
    behaviour for a custom one: its failing file is recorded as unreadable,
    counted in the warning below, and the exception type is logged.

    *progress* receives ``(done, total)``: once before the first read, then
    every ``max(1, total // 200)`` files and at the end -- about 200 calls,
    not 400,000. ``None`` means :func:`survey_progress`, a log line at INFO,
    as ``observer=None`` means the default bar in the runner; ``False`` is
    silence. A callback that raises is dropped, never fatal.

    *saved*, a CSV path: the survey is written there when it finishes. It
    is refused if inside a git repository, *before* anything is read.

    ⚠️ **Reuse is opt-in: ``reuse_saved=True``.** Then a saved survey of
    exactly these names in this order and these tags is returned and nothing
    is read (see :func:`load_survey` for why "exactly"). Not the default,
    because the same names can hold different contents -- an in-place
    redaction run rewrites every header and renames nothing, and a reused
    survey would show the pre-redaction values as current. Reuse only when
    the files are known not to have changed since the survey was saved.
    """
    if workers < 1:
        raise ValueError(f"workers must be at least 1, not {workers}")
    if reuse_saved and saved is None:
        raise ValueError("reuse_saved=True needs a saved= path to reuse")
    names = list(names)
    if saved is not None and not reuse_saved:
        # Fails here, not after hours of reading, if the path is unsafe.
        refuse_if_in_git_repo(saved, what="header survey")
    if saved is not None and reuse_saved:
        reused = load_survey(saved, names, tags=tags)
        if reused is not None:
            _warn_unreadable(reused)
            return reused

    if progress is None or progress is True:
        progress = survey_progress()
    report = _guarded(progress or None)
    total = len(names)
    every = max(1, total // 200)
    if report is not None:
        report(0, total)

    rows: List[Optional[SurveyRow]] = [None] * total
    raised: List[BaseException] = []

    def record(index: int, outcome, done: int) -> None:
        rows[index], exc = outcome
        if exc is not None:
            raised.append(exc)
        if report is not None and (done % every == 0 or done == total):
            report(done, total)

    if workers == 1 or total <= 1:
        for index, name in enumerate(names):
            record(index, _survey_one(name, reader, tags), index + 1)
    else:
        _survey_concurrently(names, reader, tags, min(workers, total), record)

    if raised:
        logger.warning(
            "%d file(s) raised inside the header reader (first: %s) and are "
            "recorded as unreadable", len(raised), type(raised[0]).__name__)
    surveyed: List[SurveyRow] = rows                       # type: ignore[assignment]
    _warn_unreadable(surveyed)
    if saved is not None:
        save_survey(surveyed, saved, tags=tags)
    return surveyed


def _survey_concurrently(names, reader, tags, workers: int, record) -> None:
    """Read with *workers* threads, keeping at most ``4 x workers`` queued.

    Not ``pool.map``, for two reasons. It submits every name up front --
    400K futures, each carrying a lock and a condition -- and it yields in
    input order, so one slow read at the head would freeze the progress
    count while the threads behind it carried on. A bounded window, with
    results placed by index, gives order, flat memory and honest progress.
    """
    window = workers * 4
    pending: Dict = {}
    queue = iter(enumerate(names))
    done = 0
    with ThreadPoolExecutor(max_workers=workers,
                            thread_name_prefix="deid-survey") as pool:
        def top_up() -> None:
            for index, name in islice(queue, window - len(pending)):
                pending[pool.submit(_survey_one, name, reader, tags)] = index

        top_up()
        while pending:
            finished, _ = wait(pending, return_when=FIRST_COMPLETED)
            for future in finished:
                done += 1
                record(pending.pop(future), future.result(), done)
            top_up()


def _warn_unreadable(rows: Sequence[SurveyRow]) -> None:
    unreadable = sum(1 for row in rows if not row.readable)
    if unreadable:
        logger.warning(
            "%d of %d file(s) had no readable header; they are grouped "
            "together and counted, not dropped", unreadable, len(rows))


# ───────────────────────────────────────────────────────────────────────────
# Progress, as log lines
# ───────────────────────────────────────────────────────────────────────────
def _duration(seconds: float) -> str:
    seconds = int(round(seconds))
    if seconds < 60:
        return f"{seconds} s"
    if seconds < 3600:
        return f"{seconds // 60} min {seconds % 60} s"
    return f"{seconds // 3600} h {seconds % 3600 // 60:02d} min"


def _time_left(seconds: float) -> str:
    if seconds < 60:
        return f"about {int(round(seconds))} s left"
    if seconds < 3600:
        return f"about {int(round(seconds / 60))} min left"
    minutes = int(round(seconds / 60))
    return f"about {minutes // 60} h {minutes % 60:02d} min left"


class _SurveyProgress:
    """The callable :func:`survey_progress` returns."""

    def __init__(self, label: str, every_seconds: float, clock) -> None:
        self._label = label
        self._every = every_seconds
        self._clock = clock
        self._start: Optional[float] = None
        self._start_done = 0
        self._last: Optional[float] = None

    def __call__(self, done: int, total: int) -> None:
        now = self._clock()
        if self._start is None:
            self._start, self._start_done = now, done
        finished = total > 0 and done >= total
        if (self._last is not None and not finished
                and now - self._last < self._every):
            return
        self._last = now
        logger.info("%s", self._line(done, total, now, finished))

    def _line(self, done: int, total: int, now: float, finished: bool) -> str:
        line = f"{self._label}: {done:,} / {total:,}"
        if total <= 0:
            return line
        line += f" ({100.0 * done / total:.1f}%)"
        elapsed = now - self._start
        moved = done - self._start_done
        if elapsed > 0 and moved > 0:
            rate = moved / elapsed
            line += f", {rate:,.0f}/s" if rate >= 10 else f", {rate:.1f}/s"
            if not finished:
                line += f", {_time_left((total - done) / rate)}"
        if finished:
            line += f", done in {_duration(elapsed)}"
        return line


def survey_progress(
    label: str = "headers",
    *,
    every_seconds: float = 15.0,
    clock: Callable[[], float] = time.monotonic,
) -> ProgressFn:
    """A ready-made *progress* for :func:`survey_headers`: one INFO line.

    ::

        headers: 120,000 / 400,000 (30.0%), 2,400/s, about 2 min left

    Exists so the notebook can pass one without defining a function in a
    cell, which ``test_notebook_thinness.py`` forbids. It **logs, never
    prints** -- this module's rule -- so it shows under
    ``configure_logging(verbosity=1)`` and is silent at the default WARNING.

    Throttled twice: :func:`survey_headers` calls about 200 times over any
    batch, and this logs at most once per *every_seconds* of those, plus the
    first call and the last. 200 lines in eight minutes is a wall nobody
    reads.

    Why not ``observer.py``'s ``TqdmObserver``: the observer protocol is
    per-file events (``on_file_start``/``on_file_done`` with an index and a
    path) driven by the single-threaded ``RunProgress``. Here the events
    arrive from a thread pool and only the count matters, and a tqdm bar is
    output the library writes itself -- the default must stay a log line so
    a caller who asked for quiet gets it. The *rule* is shared, though: like
    ``SafeObserver``, a callback here cannot fail the work it reports on.
    """
    return _SurveyProgress(label, every_seconds, clock)


# ───────────────────────────────────────────────────────────────────────────
# Saving a survey, and refusing a stale one
# ───────────────────────────────────────────────────────────────────────────
#: Bump when the CSV layout changes. A file of another version is resurveyed,
#: never guessed at.
SURVEY_FORMAT_VERSION = 1
_FORMAT = "deid_lab header survey"
_READABLE = {"true": True, "false": False}


def _names_digest(names: Sequence[str]) -> str:
    """SHA-256 of the *ordered* names. JSON-quoted, so no separator is
    ambiguous: S3 allows a newline in a key."""
    digest = hashlib.sha256()
    for name in names:
        digest.update(json.dumps(str(name)).encode("utf-8"))
        digest.update(b"\n")
    return digest.hexdigest()


def save_survey(rows: Sequence[SurveyRow], path, *, tags: Sequence[str]) -> Path:
    """Write *rows* to *path* as CSV, so a later session can skip the survey.

    One row per file: ``name``, ``readable``, then one column per tag. The
    first line is a ``#`` comment holding JSON -- the format version, the
    tags, the file count and a SHA-256 of the ordered names -- which is what
    :func:`load_survey` checks before trusting a single row. One file rather
    than a CSV and a sidecar, because a pair can be copied apart.

    ⚠️ **This is PHI.** The values are original header values. The path is
    refused if it is inside a git repository
    (:func:`~deid_lab.utils.output_guard.refuse_if_in_git_repo`). Returns the
    resolved path.
    """
    target = refuse_if_in_git_repo(path, what="header survey")
    tags = list(dict.fromkeys(tags))
    meta = {
        "format": _FORMAT,
        "version": SURVEY_FORMAT_VERSION,
        "files": len(rows),
        "names_sha256": _names_digest([row.name for row in rows]),
        "tags": tags,
    }
    target.parent.mkdir(parents=True, exist_ok=True)
    with open(target, "w", encoding="utf-8", newline="") as handle:
        handle.write("# " + json.dumps(meta, ensure_ascii=False) + "\n")
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(["name", "readable", *tags])
        for row in rows:
            writer.writerow([row.name, "true" if row.readable else "false",
                             *(row.fields.get(tag, MISSING) for tag in tags)])
    logger.info("Saved a survey of %d file(s) to %s", len(rows), target)
    return target


def load_survey(path, names: Iterable[str], *,
                tags: Sequence[str]) -> Optional[List[SurveyRow]]:
    """The survey saved at *path*, if it is of exactly *names* and *tags*.

    Returns ``None`` -- and logs why -- when the file is absent, of another
    format version, for other tags, for other files, for the same files in
    another order, or damaged. Anything short of an exact match is a survey of
    something else.

    ⚠️ **Why exact, and why order counts.** A stale survey silently reused
    would group, sample and review different files from the ones the run
    will process -- the shape of **defect #30**, where the review looked at
    the whole input and the run at a selection. Names are compared as an
    ordered list, so changing ``start_index`` or ``path_filter`` invalidates
    it, as it must.

    Refuses a path inside a git repository, like :func:`save_survey`. Checked
    here too because loading comes first in a load-or-survey step: refusing
    now costs nothing, refusing at the save costs the survey.
    """
    target = refuse_if_in_git_repo(path, what="header survey")
    names = [str(name) for name in names]
    tags = list(dict.fromkeys(tags))
    if not target.exists():
        logger.info("No saved survey at %s; surveying", target)
        return None

    def stale(why: str, *args) -> None:
        logger.warning("Not reusing the survey at %s: " + why
                       + "; surveying again", target, *args)

    try:
        with open(target, "r", encoding="utf-8", newline="") as handle:
            first = handle.readline()
            meta = json.loads(first[2:]) if first.startswith("# ") else None
            if (not isinstance(meta, dict) or meta.get("format") != _FORMAT
                    or meta.get("version") != SURVEY_FORMAT_VERSION):
                stale("it is not a version-%d survey file", SURVEY_FORMAT_VERSION)
                return None
            if meta.get("tags") != tags:
                stale("it holds different tags (%d saved, %d asked for)",
                      len(meta.get("tags") or ()), len(tags))
                return None
            if (meta.get("files") != len(names)
                    or meta.get("names_sha256") != _names_digest(names)):
                stale("it is a survey of a different file list (%s file(s) "
                      "then, %d now, or the same count in another order)",
                      meta.get("files"), len(names))
                return None
            rows = _read_rows(csv.reader(handle), names, tags)
    except (OSError, ValueError, csv.Error) as exc:
        stale("it could not be read (%s)", type(exc).__name__)
        return None
    if rows is None:
        stale("its rows do not match its header -- damaged or edited")
        return None
    logger.info("Reusing the saved survey of %d file(s) at %s", len(rows), target)
    return rows


def _read_rows(records, names: List[str],
               tags: List[str]) -> Optional[List[SurveyRow]]:
    """Every row, checked against *names* by position, or ``None``.

    The header's hash says which files the survey claims to cover; this
    checks the rows actually do, so a hand-edited or truncated file is
    resurveyed rather than half-trusted.
    """
    if next(records, None) != ["name", "readable", *tags]:
        return None
    rows: List[SurveyRow] = []
    width = 2 + len(tags)
    for record in records:
        index = len(rows)
        if (len(record) != width or index >= len(names)
                or record[0] != names[index] or record[1] not in _READABLE):
            return None
        rows.append(SurveyRow(name=record[0],
                              fields=dict(zip(tags, record[2:])),
                              readable=_READABLE[record[1]]))
    return rows if len(rows) == len(names) else None


# ───────────────────────────────────────────────────────────────────────────
# Reducer: layouts
# ───────────────────────────────────────────────────────────────────────────
def group_rows(
    rows: Sequence[SurveyRow],
    *,
    key_tags: Sequence[str] = DEFAULT_KEY_TAGS,
    report_tags: Sequence[str] = DEFAULT_REPORT_TAGS,
) -> List[LayoutGroup]:
    """Group already-read rows by layout. The body of ``group_by_layout``.

    Kept separate so the read and the grouping are independently testable,
    and so a caller that has already read the headers -- for a header review,
    say -- does not read them again.

    ⚠️ **Distinct values are collected in sets, not lists.** The list version
    asked ``value not in seen`` per row, a scan of every distinct value so far
    -- quadratic in a tag like ``StudyDescription`` that is nearly unique per
    study. Measured: 50K rows x 5K distinct took 8.7 s, 100K x 10K 35.4 s.
    The output is unchanged byte for byte -- each list was sorted at the end
    anyway, so insertion order was never visible -- and a test holds it to a
    verbatim copy of the old algorithm on randomised rows.
    """
    groups: Dict[LayoutKey, LayoutGroup] = {}
    distinct: Dict[LayoutKey, Dict[str, Set[str]]] = {}
    for row in rows:
        key = LayoutKey(tuple((name, row.fields.get(name, MISSING))
                              for name in key_tags))
        group = groups.get(key)
        if group is None:
            group = groups[key] = LayoutGroup(key=key)
            distinct[key] = {}
        group.paths.append(row.name)
        seen = distinct[key]
        for name in report_tags:
            seen.setdefault(name, set()).add(row.fields.get(name, MISSING))

    ordered = sorted(groups.values(), key=lambda g: (-g.size, g.key.label))
    for group in ordered:
        group.paths.sort()
        group.variations = {
            name: sorted(values)
            for name, values in distinct[group.key].items()
            if values != {MISSING}
        }
    logger.info("Grouped %d file(s) into %d layout(s)",
                sum(g.size for g in ordered), len(ordered))
    return ordered


# ───────────────────────────────────────────────────────────────────────────
# Reducer: header review
# ───────────────────────────────────────────────────────────────────────────
def tags_from_recipe(recipe) -> List[str]:
    """Which header tags a review should report, from the recipe itself.

    Takes a parsed ``Recipe`` **or the path to one**, which it parses.

    "The headers we care about" is a question the recipe has already answered:
    every BLANK and REPLACE names one. ``PatientID`` and ``PatientName`` are
    added because the production recipe omits them *deliberately* -- the
    lookup table rewrites them -- and a review that skipped the two tags most
    worth reviewing would be worse than none.

    Asking the recipe rather than keeping a second list is the same choice
    ``_record_header_values`` makes, for the same reason: two lists drift.

    ⚠️ **A path used to be accepted silently and answer wrongly.** The body
    was ``getattr(recipe, "header_actions", [])``, so a string has no header
    actions, the default fires, and the function returns exactly
    ``["PatientID", "PatientName"]`` -- a two-tag review, no error, no
    warning, and a plausible-looking result. ``cfg.recipe_path`` is the
    obvious thing to reach for; accepting it is better than tolerating it,
    and anything that is neither now raises rather than under-reporting.
    """
    if isinstance(recipe, (str, os.PathLike)):
        from deid_lab.recipe.parser import RecipeParser

        recipe = RecipeParser().parse(str(recipe))
    if not hasattr(recipe, "header_actions"):
        raise TypeError(
            f"tags_from_recipe wants a Recipe or a path to one, not "
            f"{type(recipe).__name__}. Without header actions it can only "
            f"report PatientID and PatientName, which would look like an "
            f"answer."
        )
    names = ["PatientID", "PatientName"]
    names += [action.tag_name for action in recipe.header_actions]
    return list(dict.fromkeys(names))


def values_by_tag(
    rows: Sequence[SurveyRow],
    tags: Sequence[str],
) -> Dict[str, Counter]:
    """Distinct values per tag, with counts. The header-review reducer.

    ⚠️ **This is PHI.** These are the original values, which is the point of a
    review. Keep the output inside the secure environment and out of any
    repository -- :func:`deid_lab.utils.output_guard.refuse_if_in_git_repo`
    is what enforces the second part.

    ``MISSING`` is counted like any other value, so "absent on 300 of 400
    files" is visible rather than implied by a short list.
    """
    return {
        tag: Counter(row.fields.get(tag, MISSING) for row in rows)
        for tag in tags
    }


def format_values(values: Dict[str, Counter], *, max_shown: int = 20) -> str:
    """Render :func:`values_by_tag` for a terminal or a notebook cell.

    Truncates per tag rather than overall: a tag with four thousand distinct
    values is exactly the finding worth seeing, and a global cap would hide it
    behind whichever tag happened to come first.
    """
    lines: List[str] = []
    for tag, counter in values.items():
        total = sum(counter.values())
        lines.append(f"{tag}  ({len(counter)} distinct over {total} file(s))")
        for value, count in counter.most_common(max_shown):
            shown = value if value != MISSING else f"{MISSING}  [absent]"
            lines.append(f"    {count:>6}  {shown}")
        if len(counter) > max_shown:
            lines.append(f"    ... {len(counter) - max_shown} more value(s)")
        lines.append("")
    return "\n".join(lines)
