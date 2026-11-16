"""A run folder for the PDF pipeline's temporary files, and the payloads in it.

A large S3 object, a big archive member, a nested archive: each has to sit on
disk while it is read, and **each holds PHI**. The plan review found three
ways that goes wrong, all of them in code this repository already has:

* **The system temp folder.** ``processing.py`` extracts archives there and
  removes them with ``rmtree(ignore_errors=True)``, which can silently leave
  PHI behind on a shared machine.
* **File names.** The source name is PHI too -- a scan is often named after
  the patient -- so a temp file never carries it: names are counters,
  ``000123.bin``.
* **Windows.** pdfium keeps the file open while a document is open, so a
  delete before the close fails and the file stays. The contract is
  therefore *close the document, then delete* -- :class:`Payload` is a
  context manager whose ``close()`` deletes, and the document must be closed
  before leaving its ``with``.

So :class:`WorkDir` lives at ``<review_dir>/.deid_pdf_work/<run_id>/``, under
the review directory that ``refuse_if_in_git_repo`` has already checked --
**before anything is created**. It carries a marker file and an exclusive OS
lock (``msvcrt.locking`` on Windows, ``fcntl.flock`` elsewhere). Deleting
retries three times (0.2, 0.5, 1 s) because OneDrive and pdfium both hold
files open, and a file that still will not go is **recorded**, never ignored.
Cleanup runs from ``__exit__`` in a finally. At startup :func:`clear_stale`
removes leftovers from a crashed run -- only folders that carry our marker
and whose lock nobody holds.

⚠️ The review folder must not be a cloud-synced folder in the secure
environment (operator, 2026-10-06): PHI sits here while a run is going.

Logs carry counts and exception class names only -- never a path, a counter
name or the run ID.
"""
from __future__ import annotations

import io
import logging
import os
import re
import shutil
import stat
import sys
import time
from pathlib import Path
from typing import BinaryIO, List, Optional, Union

from deid_lab.utils.output_guard import refuse_if_in_git_repo

logger = logging.getLogger(__name__)

#: The folder under the review directory that holds one folder per run.
WORK_DIRNAME = ".deid_pdf_work"

#: The file that says "this folder is ours" -- :func:`clear_stale` removes
#: nothing without it -- and its exact content.
MARKER_NAME = "DEID_PDF_WORK"
MARKER_TEXT = (b"deid_lab PDF review: temporary files holding PHI while a run "
               b"is going.\nSafe to delete when no run holds the lock file.\n")
LOCK_NAME = "run.lock"

#: Seconds between attempts to delete a file: three retries after the first.
REMOVE_DELAYS = (0.2, 0.5, 1.0)

#: Bytes copied per read when spilling a stream.
SPILL_CHUNK = 1 << 20

_RUN_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*$")

#: Indirection so tests need not wait.
_sleep = time.sleep

StrPath = Union[str, "os.PathLike[str]"]


class SpillIncomplete(OSError):
    """A stream ended before the size it announced -- a cut-off download."""


# ───────────────────────────────────────────────────────────── locking ──
def _lock(path: Path) -> int:
    """Open *path* and take an exclusive, non-blocking lock on it."""
    fd = os.open(str(path), os.O_RDWR | os.O_CREAT, 0o600)
    try:
        if sys.platform == "win32":
            import msvcrt

            os.lseek(fd, 0, os.SEEK_SET)
            msvcrt.locking(fd, msvcrt.LK_NBLCK, 1)
        else:
            import fcntl

            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        os.close(fd)
        raise
    return fd


def _unlock(fd: int) -> None:
    try:
        if sys.platform == "win32":
            import msvcrt

            os.lseek(fd, 0, os.SEEK_SET)
            msvcrt.locking(fd, msvcrt.LK_UNLCK, 1)
        else:
            import fcntl

            fcntl.flock(fd, fcntl.LOCK_UN)
    finally:
        os.close(fd)


def _is_locked(path: Path) -> bool:
    """Does a live run hold *path*'s lock? A missing lock file is not held."""
    if not path.exists():
        return False
    try:
        fd = _lock(path)
    except OSError:
        return True
    _unlock(fd)
    return False


def _remove_tree(path: Path) -> bool:
    """Delete a folder, retrying like :meth:`WorkDir.remove`; ``False`` if
    anything is left."""
    for delay in (*REMOVE_DELAYS, None):
        try:
            shutil.rmtree(path)
        except FileNotFoundError:
            pass
        except OSError:
            # A read-only folder: rmtree empties it and cannot remove it (7-1b).
            if _remove_empty_folder(path):
                break
            if delay is not None:
                _sleep(delay)
                continue
        break
    return not path.exists()


def _remove_empty_folder(path: Path) -> bool:
    """Remove *path* if it is an empty folder; ``True`` if it is gone.

    ``os.rmdir`` refuses a folder that holds anything, so nothing is lost --
    the work folder still holds other runs' folders while they go.

    ⚠️ Windows also refuses a **read-only** folder (WinError 5), and a cloud
    sync client marks every folder it has synced read-only. A run that outlived a sync
    therefore left its empty run folder behind -- every corpus run since
    Phase 5, and a resume of that run ID then failed with FileExistsError
    (7-1b). An *empty* folder's read-only flag is cleared and the removal
    tried again; a folder that holds anything is left exactly as it is.
    """
    try:
        os.rmdir(path)
        return True
    except FileNotFoundError:
        return True
    except PermissionError:
        if sys.platform != "win32":
            return False
    except OSError:
        return False
    try:
        if not os.stat(path).st_file_attributes & stat.FILE_ATTRIBUTE_READONLY:
            return False
        with os.scandir(path) as entries:
            if next(entries, None) is not None:
                return False
        os.chmod(path, stat.S_IWRITE | stat.S_IREAD)
        os.rmdir(path)
    except FileNotFoundError:
        return True
    except OSError:
        return False
    return True


def clear_stale(review_dir: StrPath) -> int:
    """Remove run folders a crashed run left behind; return how many.

    Only a folder that carries our marker, with its exact content, **and**
    whose lock nobody holds is removed. An unmarked folder may be anyone's;
    a locked one belongs to a run that is still going -- the OS releases the
    lock when a process dies, so a crashed run's folder is unlocked.
    """
    base = Path(review_dir) / WORK_DIRNAME
    if not base.is_dir():
        return 0
    removed = failed = 0
    for entry in sorted(base.iterdir()):
        if entry.is_symlink() or not entry.is_dir():
            continue
        try:
            if (entry / MARKER_NAME).read_bytes() != MARKER_TEXT:
                continue
        except OSError:
            continue
        if _is_locked(entry / LOCK_NAME):
            continue
        if _remove_tree(entry):
            removed += 1
        else:
            failed += 1
    if removed or failed:
        logger.info("Cleared %d stale PDF work folder(s); %d could not be "
                    "removed", removed, failed)
    return removed


# ───────────────────────────────────────────────────────────── WorkDir ──
class WorkDir:
    """The run folder: ``<review_dir>/.deid_pdf_work/<run_id>/``.

    Nothing touches the disk until ``__enter__``, which checks the review
    directory with ``refuse_if_in_git_repo`` first, then clears stale
    folders, then creates this one, locks it and marks it. *run_id* is one
    path component (letters, digits, ``.``, ``_``, ``-``).
    """

    def __init__(self, review_dir: StrPath, run_id: str):
        self.review_dir = review_dir
        self.run_id = run_id
        self.root: Optional[Path] = None
        #: Counter names of files that could not be deleted.
        self.failures: List[str] = []
        self._count = 0
        self._lock_fd: Optional[int] = None
        self._open: List["Payload"] = []

    def __enter__(self) -> "WorkDir":
        review = refuse_if_in_git_repo(self.review_dir, what="PDF work files")
        if not _RUN_ID.match(self.run_id or "") or self.run_id in (".", ".."):
            raise ValueError("run_id must be one path component of letters, "
                             "digits, '.', '_' or '-'")
        clear_stale(review)
        base = review / WORK_DIRNAME
        base.mkdir(parents=True, exist_ok=True)
        root = base / self.run_id
        root.mkdir()
        self.root = root
        try:
            # Lock before marking: a marked folder without a held lock is
            # what clear_stale removes.
            self._lock_fd = _lock(root / LOCK_NAME)
            (root / MARKER_NAME).write_bytes(MARKER_TEXT)
        except BaseException:
            self.cleanup()
            raise
        return self

    def __exit__(self, *_exc) -> None:
        try:
            for payload in list(self._open):
                payload.close()
        finally:
            self.cleanup()

    def _inside(self, path: StrPath) -> Path:
        path = Path(path)
        if self.root is None or path.parent != self.root:
            raise ValueError("not a file of this run folder")
        return path

    def spill(self, source: Union[bytes, bytearray, memoryview, BinaryIO],
              size_hint: Optional[int] = None) -> Path:
        """Write *source* (bytes, or anything with ``read``) to a new
        counter-named file and return its path.

        The name is never derived from the source -- not even from an open
        file's ``.name``, which is its path. With *size_hint*, a stream that
        ends short raises :class:`SpillIncomplete`. On any failure the
        partial file is removed before the error propagates.
        """
        if self.root is None:
            raise RuntimeError("WorkDir is not open")
        self._count += 1
        path = self.root / f"{self._count:06d}.bin"
        written = 0
        try:
            with open(path, "xb") as out:
                if isinstance(source, (bytes, bytearray, memoryview)):
                    out.write(source)
                    written = len(source)
                else:
                    while True:
                        chunk = source.read(SPILL_CHUNK)
                        if not chunk:
                            break
                        out.write(chunk)
                        written += len(chunk)
            if size_hint is not None and written != size_hint:
                raise SpillIncomplete(
                    f"stream ended at {written} of {size_hint} bytes")
        except BaseException:
            self.remove(path)
            raise
        return path

    def remove(self, path: StrPath) -> bool:
        """Delete one file of this run folder, retrying after 0.2, 0.5 and
        1 s. ``False`` -- and the counter name kept in :attr:`failures` --
        if it is still there. A file already gone counts as removed."""
        path = self._inside(path)
        error = ""
        for delay in (*REMOVE_DELAYS, None):
            try:
                os.remove(path)
                return True
            except FileNotFoundError:
                return True
            except OSError as exc:
                error = type(exc).__name__
                if delay is not None:
                    _sleep(delay)
        self.failures.append(path.name)
        logger.warning("A PDF work file could not be deleted after %d "
                       "attempts (%s)", len(REMOVE_DELAYS) + 1, error)
        return False

    def cleanup(self) -> bool:
        """Delete everything this run wrote; ``True`` if nothing is left.

        Idempotent. A file that will not go is recorded; the folder then
        keeps its marker (and loses its lock), so the next start's
        :func:`clear_stale` finishes the job.
        """
        root = self.root
        if root is None:
            return True
        clean = True
        try:
            for entry in sorted(root.iterdir()):
                if entry.name in (MARKER_NAME, LOCK_NAME):
                    continue
                if entry.is_dir() and not entry.is_symlink():
                    clean = _remove_tree(entry) and clean
                else:
                    clean = self.remove(entry) and clean
        finally:
            if self._lock_fd is not None:
                _unlock(self._lock_fd)
                self._lock_fd = None
        if clean:
            for name in (MARKER_NAME, LOCK_NAME):
                clean = self.remove(root / name) and clean
        if clean:
            if _remove_empty_folder(root):
                _remove_empty_folder(root.parent)   # only if no other run is using it
            else:
                logger.warning("The PDF work folder is empty but could not be removed")
        else:
            logger.warning("%d PDF work file(s) could not be removed; the "
                           "folder is cleared at the next start",
                           len(self.failures))
        self.root = None
        return clean and not root.exists()


# ───────────────────────────────────────────────────────────── Payload ──
class Payload:
    """The bytes of one document or archive: in memory, or in a file.

    A context manager. ⚠️ **Contract: close the PDF document before leaving
    the ``with``.** ``close()`` then deletes the file if *work* owns it --
    with the document still open, Windows refuses the delete and the PHI
    file stays (recorded by :meth:`WorkDir.remove`). A payload without
    *work* -- a local input file -- is never deleted.

    After ``close()`` the payload is invalid: :attr:`data`, :attr:`path` and
    :meth:`open` raise ``ValueError``.
    """

    def __init__(self, data: Optional[bytes] = None,
                 path: Optional[StrPath] = None, size: Optional[int] = None,
                 *, work: Optional[WorkDir] = None):
        if (data is None) == (path is None):
            raise ValueError("a Payload holds exactly one of data and path")
        self._data = bytes(data) if data is not None else None
        self._path = Path(path) if path is not None else None
        if size is None:
            size = len(self._data) if self._data is not None else os.path.getsize(self._path)
        self.size = size
        self.closed = False
        self._work = work if self._path is not None else None
        if self._work is not None:
            self._work._open.append(self)

    def _check(self) -> None:
        if self.closed:
            raise ValueError("payload is closed")

    @property
    def data(self) -> Optional[bytes]:
        """The bytes, for an in-memory payload; ``None`` for a file."""
        self._check()
        return self._data

    @property
    def path(self) -> Optional[Path]:
        """The file, for a file payload; ``None`` in memory."""
        self._check()
        return self._path

    def open(self) -> BinaryIO:
        """A fresh binary reader over the bytes; the caller closes it."""
        self._check()
        if self._data is not None:
            return io.BytesIO(self._data)
        return open(self._path, "rb")

    def head(self, n: int) -> bytes:
        """The first *n* bytes."""
        self._check()
        if self._data is not None:
            return self._data[:n]
        with open(self._path, "rb") as fh:
            return fh.read(n)

    def close(self) -> bool:
        """Release the bytes and delete the file *work* owns. Idempotent."""
        if self.closed:
            return True
        self.closed = True
        self._data = None
        work, self._work = self._work, None
        if work is None:
            return True
        if self in work._open:
            work._open.remove(self)
        if work.root is None:
            return True     # the run folder is gone already
        return work.remove(self._path)

    def __enter__(self) -> "Payload":
        return self

    def __exit__(self, *_exc) -> None:
        self.close()
