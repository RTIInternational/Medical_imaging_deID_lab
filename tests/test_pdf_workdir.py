"""The run folder for the PDF pipeline's temporary files (PDF 2a-2).

A large S3 object, a big archive member, a nested archive: each has to sit on
disk while pdfium reads it, and each holds PHI. The plan review found three
ways that goes wrong, all of them in code this repository already has:

* **the system temp folder** -- ``processing.py`` extracts there, and
  ``rmtree(ignore_errors=True)`` can silently leave PHI behind;
* **file names** -- the source name is PHI too (a scan named after the
  patient), so a temp file must never carry it;
* **Windows** -- pdfium keeps the file open, so deleting before closing fails
  and the file stays.

So :class:`WorkDir` lives under the guarded review directory, checked by
``refuse_if_in_git_repo`` before anything is created, with a marker and an
OS lock; files get counter names; deleting retries and records failures;
cleanup runs in a finally; stale folders are cleared only when they carry our
marker and nobody holds their lock.
"""
from __future__ import annotations

import io
import logging
import os
import re
import stat
import sys
import tempfile
from pathlib import Path

import pytest

from deid_lab.pdf import workdir
from deid_lab.pdf.workdir import (
    MARKER_NAME,
    REMOVE_DELAYS,
    WORK_DIRNAME,
    Payload,
    SpillIncomplete,
    WorkDir,
    clear_stale,
)
from deid_lab.utils.output_guard import OutputInsideRepositoryError

COUNTER_NAME = re.compile(r"^\d{6}\.bin$")


@pytest.fixture
def review(tmp_path) -> Path:
    return tmp_path / "review"


@pytest.fixture
def no_sleep(monkeypatch):
    slept = []
    monkeypatch.setattr(workdir, "_sleep", slept.append)
    return slept


def files_under(path: Path) -> list:
    return sorted(p.relative_to(path).as_posix() for p in path.rglob("*"))


# ──────────────────────────────────────────────────────── where it lives ──
class TestWhereTheFolderLives:

    def test_root_is_under_the_review_directory(self, review):
        with WorkDir(review, "run1") as work:
            assert work.root == (review / WORK_DIRNAME / "run1").resolve()
            assert (work.root / MARKER_NAME).is_file()
        assert not (review / WORK_DIRNAME / "run1").exists()

    def test_refuses_inside_a_repository_and_creates_nothing(self, tmp_path):
        repo = tmp_path / "repo"
        (repo / ".git").mkdir(parents=True)
        target = repo / "out" / "review"
        with pytest.raises(OutputInsideRepositoryError):
            with WorkDir(target, "run1"):
                pass
        assert not (repo / "out").exists()
        assert files_under(repo) == [".git"]

    def test_never_the_system_temp_folder(self, review, monkeypatch):
        def refuse(*_a, **_k):
            raise AssertionError("tempfile used")
        for name in ("mkdtemp", "mkstemp", "NamedTemporaryFile", "TemporaryFile",
                     "SpooledTemporaryFile", "TemporaryDirectory", "gettempdir"):
            monkeypatch.setattr(tempfile, name, refuse)
        with WorkDir(review, "run1") as work:
            path = work.spill(b"%PDF-1.7 data")
            assert path.parent == work.root
            assert Path(review).resolve() in path.parents

    @pytest.mark.parametrize("run_id", ["", ".", "..", "a/b", "a\\b", "../up", "C:x"])
    def test_a_run_id_cannot_leave_the_folder(self, review, run_id):
        with pytest.raises(ValueError):
            with WorkDir(review, run_id):
                pass
        assert not (review / WORK_DIRNAME).exists() or not any((review / WORK_DIRNAME).iterdir())

    def test_the_same_run_id_twice_at_once_is_refused(self, review):
        with WorkDir(review, "run1"):
            with pytest.raises(FileExistsError):
                with WorkDir(review, "run1"):
                    pass

    def test_two_runs_side_by_side(self, review):
        with WorkDir(review, "a") as one, WorkDir(review, "b") as two:
            assert one.root != two.root
            assert one.root.is_dir() and two.root.is_dir()


# ──────────────────────────────────────────────────────────── spilling ──
class TestSpill:

    def test_names_are_counters_never_the_source_name(self, review, tmp_path):
        source = tmp_path / "Patient_Smith_John_DOB_1966.pdf"
        source.write_bytes(b"%PDF-1.7 " + b"x" * 5000)
        with WorkDir(review, "run1") as work:
            with open(source, "rb") as fh:
                first = work.spill(fh, source.stat().st_size)
            second = work.spill(io.BytesIO(b"abc"))
            third = work.spill(b"bytes too")
            names = [p.name for p in (first, second, third)]
            assert names == ["000001.bin", "000002.bin", "000003.bin"]
            assert all(COUNTER_NAME.match(n) for n in names)
            assert first.read_bytes() == source.read_bytes()
            assert third.read_bytes() == b"bytes too"
            assert "Smith" not in "".join(files_under(review))

    def test_a_short_read_against_the_size_hint_is_refused_and_removed(self, review):
        with WorkDir(review, "run1") as work:
            with pytest.raises(SpillIncomplete):
                work.spill(io.BytesIO(b"only ten b"), 1000)
            assert [p.name for p in work.root.iterdir()
                    if COUNTER_NAME.match(p.name)] == []

    def test_a_failing_reader_leaves_no_partial_file(self, review):
        class Broken:
            calls = 0

            def read(self, n=-1):
                Broken.calls += 1
                if Broken.calls > 1:
                    raise ConnectionError("reset")
                return b"x" * 100

        with WorkDir(review, "run1") as work:
            with pytest.raises(ConnectionError):
                work.spill(Broken())
            assert not any(COUNTER_NAME.match(p.name) for p in work.root.iterdir())

    def test_spill_outside_the_context_is_an_error(self, review):
        with pytest.raises(RuntimeError):
            WorkDir(review, "run1").spill(b"x")


# ──────────────────────────────────────────────────────────── removing ──
class TestRemove:

    def test_retries_then_succeeds(self, review, no_sleep, monkeypatch):
        real = os.remove
        failures = {"n": 2}

        def flaky(path, *a, **k):
            if failures["n"]:
                failures["n"] -= 1
                raise PermissionError("held open")
            return real(path, *a, **k)

        with WorkDir(review, "run1") as work:
            path = work.spill(b"x")
            monkeypatch.setattr(workdir.os, "remove", flaky)
            assert work.remove(path) is True
            monkeypatch.setattr(workdir.os, "remove", real)
            assert not path.exists()
            assert no_sleep == [0.2, 0.5]
            assert work.failures == []

    def test_three_retries_then_records(self, review, no_sleep, monkeypatch, caplog):
        caplog.set_level(logging.DEBUG, logger="deid_lab")
        real = os.remove

        def stuck(path, *a, **k):
            raise PermissionError(f"held open: {path}")

        with WorkDir(review, "run1") as work:
            path = work.spill(b"x")
            monkeypatch.setattr(workdir.os, "remove", stuck)
            assert work.remove(path) is False
            monkeypatch.setattr(workdir.os, "remove", real)
            assert REMOVE_DELAYS == (0.2, 0.5, 1.0)
            assert no_sleep == [0.2, 0.5, 1.0]
            assert work.failures == ["000001.bin"]
        assert "PermissionError" in caplog.text
        assert str(review) not in caplog.text and "held open" not in caplog.text

    def test_a_missing_file_counts_as_removed(self, review):
        with WorkDir(review, "run1") as work:
            path = work.spill(b"x")
            os.remove(path)
            assert work.remove(path) is True

    def test_refuses_to_remove_anything_outside_the_run_folder(self, review, tmp_path):
        victim = tmp_path / "user_file.pdf"
        victim.write_bytes(b"%PDF-")
        with WorkDir(review, "run1") as work:
            with pytest.raises(ValueError):
                work.remove(victim)
        assert victim.exists()


# ───────────────────────────────────────────────────────────── payload ──
class TestPayload:

    def test_in_memory(self):
        with Payload(data=b"%PDF-1.7") as p:
            assert p.size == 8 and p.data == b"%PDF-1.7" and p.path is None
            assert p.open().read() == b"%PDF-1.7"
            assert p.head(4) == b"%PDF"
        assert p.closed
        with pytest.raises(ValueError):
            p.data
        with pytest.raises(ValueError):
            p.open()

    def test_a_spilled_payload_is_deleted_by_close(self, review):
        with WorkDir(review, "run1") as work:
            path = work.spill(b"%PDF-1.7 x")
            with Payload(path=path, work=work) as p:
                assert p.path == path and p.size == 10 and p.data is None
                assert p.open().read() == b"%PDF-1.7 x"
            assert not path.exists()
            with pytest.raises(ValueError):
                p.path

    def test_a_payload_not_owned_by_a_workdir_is_never_deleted(self, tmp_path):
        original = tmp_path / "original.pdf"
        original.write_bytes(b"%PDF-1.4")
        with Payload(path=original) as p:
            assert p.size == 8
        assert original.exists()

    def test_exactly_one_of_data_and_path(self, tmp_path):
        with pytest.raises(ValueError):
            Payload()
        with pytest.raises(ValueError):
            Payload(data=b"x", path=tmp_path / "x")

    def test_close_before_unlink_with_a_recorder(self, review, monkeypatch):
        """The contract: the document is closed inside the ``with``, and the
        file is deleted only by the payload's own close, after it."""
        events = []
        with WorkDir(review, "run1") as work:
            real_remove = work.remove

            def recording_remove(path):
                events.append(("remove", os.path.basename(path)))
                return real_remove(path)

            monkeypatch.setattr(work, "remove", recording_remove)
            with Payload(path=work.spill(b"%PDF-1.7"), work=work) as p:
                doc = open(p.path, "rb")
                events.append(("opened", None))
                doc.read()
                doc.close()
                events.append(("closed", None))
                assert ("remove", "000001.bin") not in events
            assert events == [("opened", None), ("closed", None),
                              ("remove", "000001.bin")]
            p.close()                                   # twice is harmless
            assert events.count(("remove", "000001.bin")) == 1

    @pytest.mark.skipif(sys.platform != "win32", reason="Windows file locking")
    def test_pdfium_holds_the_file_until_closed(self, review, no_sleep):
        pdfium = pytest.importorskip("pypdfium2")
        from pdf_containers_fixtures import tiny_pdf

        with WorkDir(review, "run1") as work:
            path = work.spill(tiny_pdf())
            doc = pdfium.PdfDocument(str(path))
            assert len(doc) == 1
            assert work.remove(path) is False          # held open: delete fails
            assert path.exists()
            doc.close()
            assert work.remove(path) is True
            assert not path.exists()
            work.failures.clear()


# ───────────────────────────────────────────────────────────── cleanup ──
class TestCleanup:

    def test_cleanup_after_an_exception(self, review):
        with pytest.raises(RuntimeError):
            with WorkDir(review, "run1") as work:
                work.spill(b"x")
                work.spill(b"y")
                root = work.root
                raise RuntimeError("boom")
        assert not root.exists()

    def test_open_payloads_are_closed_at_exit(self, review):
        with WorkDir(review, "run1") as work:
            p = Payload(path=work.spill(b"x"), work=work)
            root = work.root
        assert p.closed
        assert not root.exists()

    def test_cleanup_runs_even_when_closing_a_payload_fails(self, review, monkeypatch):
        with pytest.raises(RuntimeError):
            with WorkDir(review, "run1") as work:
                p = Payload(path=work.spill(b"x"), work=work)
                root = work.root

                def bad_close():
                    raise RuntimeError("close failed")
                monkeypatch.setattr(p, "close", bad_close)
        assert not root.exists()

    def test_a_file_that_cannot_be_deleted_is_recorded_and_the_marker_kept(
            self, review, no_sleep, monkeypatch, caplog):
        caplog.set_level(logging.DEBUG, logger="deid_lab")
        real_remove, real_unlink = os.remove, os.unlink

        def guard(real):
            def inner(path, *a, **k):
                if os.path.basename(os.fspath(path)) == "000001.bin":
                    raise PermissionError("held")
                return real(path, *a, **k)
            return inner

        work = WorkDir(review, "run1")
        with work:
            work.spill(b"kept")
            work.spill(b"gone")
            root = work.root
            monkeypatch.setattr(os, "remove", guard(real_remove))
            monkeypatch.setattr(os, "unlink", guard(real_unlink))
        monkeypatch.setattr(os, "remove", real_remove)
        monkeypatch.setattr(os, "unlink", real_unlink)
        assert work.failures == ["000001.bin"]
        assert (root / "000001.bin").exists()
        assert not (root / "000002.bin").exists()
        assert (root / MARKER_NAME).exists()           # so the next start clears it
        assert "could not be removed" in caplog.text
        assert str(review) not in caplog.text
        assert clear_stale(review) == 1                # and it does
        assert not root.exists()

    @pytest.mark.skipif(sys.platform != "win32", reason="Windows file locking")
    def test_a_file_held_open_is_recorded_not_ignored(self, review, no_sleep):
        work = WorkDir(review, "run1")
        with work:
            held = open(work.spill(b"held"), "rb")
            root = work.root
        try:
            assert work.failures == ["000001.bin"]
            assert (root / MARKER_NAME).exists()
        finally:
            held.close()
        assert clear_stale(review) == 1

    def test_cleanup_is_idempotent(self, review):
        work = WorkDir(review, "run1")
        with work:
            work.spill(b"x")
        assert work.cleanup() is True


# ───────────────────────────────────────── a folder marked read-only (7-1b) ──
def is_read_only(folder: Path) -> bool:
    return bool(os.stat(folder).st_file_attributes & stat.FILE_ATTRIBUTE_READONLY)


def mark_read_only(folder: Path) -> None:
    os.chmod(folder, stat.S_IREAD)
    assert is_read_only(folder)


class SyncedWorkDir(WorkDir):
    """A run folder as a cloud sync client leaves it once it has synced it: the run
    folder and ``.deid_pdf_work`` both read-only (attribute ``R``, which
    Windows' RemoveDirectory refuses with WinError 5). Found 2026-11-16: every
    corpus run since Phase 5 -- 16 of them -- left its empty run folder, and a
    run folder held open for 400 s in a synced folder did the same."""

    def __enter__(self) -> "SyncedWorkDir":
        super().__enter__()
        for folder in (self.root, self.root.parent):
            mark_read_only(folder)
        return self


@pytest.mark.skipif(sys.platform != "win32", reason="Windows' read-only folder attribute")
class TestAFolderMarkedReadOnly:

    def test_the_empty_run_folder_and_the_work_folder_are_removed(self, review):
        with SyncedWorkDir(review, "run1") as work:
            work.remove(work.spill(b"x"))
            root = work.root
        assert not root.exists(), "the empty run folder is left behind"
        assert not (review / WORK_DIRNAME).exists()
        assert work.cleanup() is True

    def test_a_run_folder_that_still_holds_a_file_is_not_removed(self, review, no_sleep):
        work = SyncedWorkDir(review, "run1")
        with work:
            held = open(work.spill(b"held"), "rb")
            root = work.root
        try:
            assert work.failures == ["000001.bin"]
            assert sorted(p.name for p in root.iterdir()) == ["000001.bin", MARKER_NAME,
                                                              workdir.LOCK_NAME]
            assert is_read_only(root), "a folder that is kept is left as it was"
        finally:
            held.close()
            os.chmod(root, stat.S_IWRITE | stat.S_IREAD)

    def test_the_work_folder_stays_while_another_run_uses_it(self, review):
        """Each run removes its own folder, and the work folder only once it
        is empty: the runs still going keep every file, and the folder they
        are in keeps its read-only flag -- nothing kept is changed."""
        base = review / WORK_DIRNAME

        def intact(work):
            return sorted(p.name for p in work.root.iterdir()) == [MARKER_NAME,
                                                                   workdir.LOCK_NAME]

        with SyncedWorkDir(review, "a") as one:
            with SyncedWorkDir(review, "b") as two:
                other = two.root
                with WorkDir(review, "c"):
                    pass
                assert intact(one) and intact(two)
                assert is_read_only(base) and is_read_only(other)
            assert not other.exists() and intact(one)
            assert sorted(p.name for p in base.iterdir()) == ["a"]
            assert is_read_only(base) and is_read_only(one.root)
        assert not base.exists()

    def test_nothing_identifying_is_logged(self, review, caplog):
        caplog.set_level(logging.DEBUG, logger="deid_lab")
        with SyncedWorkDir(review, "Patient_Jane_Doe"):
            pass
        assert "Jane" not in caplog.text and str(review) not in caplog.text

    def test_a_crashed_runs_folder_is_cleared_at_the_next_start(self, review):
        """A process that died left its marked folder, and the sync marked it
        read-only. ``shutil.rmtree`` emptied it -- marker included -- and then
        could not remove it, which left an empty, unmarked folder that
        ``clear_stale`` never looks at again (and that a resume of the run
        then trips on)."""
        stale = review / WORK_DIRNAME / "crashed"
        stale.mkdir(parents=True)
        (stale / MARKER_NAME).write_bytes(workdir.MARKER_TEXT)
        (stale / workdir.LOCK_NAME).write_bytes(b"")
        (stale / "000001.bin").write_bytes(b"left by a process that died")
        for folder in (stale, stale.parent):
            mark_read_only(folder)
        assert clear_stale(review) == 1
        assert not stale.exists()
        assert sorted(p.name for p in (review / WORK_DIRNAME).iterdir()) == []

    def test_a_read_only_folder_that_is_not_ours_is_left_alone(self, review):
        other = review / WORK_DIRNAME / "not_ours"
        other.mkdir(parents=True)
        (other / "000001.bin").write_bytes(b"someone else's")
        for folder in (other, other.parent):
            mark_read_only(folder)
        assert clear_stale(review) == 0
        assert (other / "000001.bin").read_bytes() == b"someone else's"
        assert is_read_only(other)


class TestAnEmptyFolderThatWillNotGo:
    """Whatever the reason, an empty run folder left behind is said -- once,
    by count, never by name."""

    def test_it_is_reported_without_naming_it(self, review, caplog, monkeypatch):
        caplog.set_level(logging.DEBUG, logger="deid_lab")
        monkeypatch.setattr(workdir, "_remove_empty_folder", lambda _path: False)
        work = WorkDir(review, "Patient_Jane_Doe")
        with work:
            root = work.root
        assert root.is_dir() and not any(root.iterdir())
        warnings = [r.getMessage() for r in caplog.records if r.levelno == logging.WARNING]
        assert warnings == ["The PDF work folder is empty but could not be removed"]
        assert "Jane" not in caplog.text and str(review) not in caplog.text
        assert work.failures == []


# ──────────────────────────────────────────────────────── stale folders ──
class TestClearStale:

    def make(self, review, name, *, marker=True):
        folder = review / WORK_DIRNAME / name
        folder.mkdir(parents=True)
        (folder / "000001.bin").write_bytes(b"left behind")
        if marker:
            (folder / MARKER_NAME).write_bytes(workdir.MARKER_TEXT)
        return folder

    def test_marked_unlocked_cleared_unmarked_and_locked_kept(self, review):
        with WorkDir(review, "live") as live:
            # Made after the live run started, which clears stale folders.
            stale = self.make(review, "crashed")
            unmarked = self.make(review, "somebody_elses", marker=False)
            wrong = self.make(review, "wrong_marker", marker=False)
            (wrong / MARKER_NAME).write_bytes(b"not ours")
            assert clear_stale(review) == 1
            assert not stale.exists()
            assert unmarked.exists() and wrong.exists()
            assert live.root.exists() and (live.root / MARKER_NAME).exists()

    def test_starting_a_run_clears_stale_folders(self, review):
        stale = self.make(review, "crashed")
        with WorkDir(review, "next"):
            assert not stale.exists()

    def test_a_missing_work_folder_is_nothing_to_clear(self, review):
        assert clear_stale(review) == 0

    def test_files_outside_folders_are_left(self, review):
        (review / WORK_DIRNAME).mkdir(parents=True)
        (review / WORK_DIRNAME / "stray.txt").write_bytes(b"x")
        assert clear_stale(review) == 0
        assert (review / WORK_DIRNAME / "stray.txt").exists()


class TestNothingIdentifyingIsLogged:

    def test_no_paths_in_the_log(self, review, tmp_path, caplog, no_sleep, monkeypatch):
        caplog.set_level(logging.DEBUG, logger="deid_lab")
        TestClearStale().make(review, "crashed")
        source = tmp_path / "Patient_Smith.pdf"
        source.write_bytes(b"%PDF-1.7")
        with WorkDir(review, "run1") as work:
            with open(source, "rb") as fh:
                path = work.spill(fh)
            monkeypatch.setattr(workdir.os, "remove", lambda *_a, **_k: (_ for _ in ()).throw(OSError(str(path))))
            work.remove(path)
            monkeypatch.undo()
            monkeypatch.setattr(workdir, "_sleep", lambda _s: None)
        text = caplog.text
        assert str(tmp_path) not in text
        assert "Smith" not in text and "000001" not in text and "run1" not in text
