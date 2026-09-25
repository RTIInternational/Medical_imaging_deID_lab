"""Progress events, and the guarantee that rendering them cannot fail a run.

Phase 4e. ``BatchPipeline`` built ``tqdm`` bars inside four of its own loops,
so the only progress a caller could have was the one the library chose -- the
notebook wanted an in-place HTML element with a heartbeat and an ETA, and had
to suppress stdout and build its own on the outside.

Two things are tested here that matter more than the event plumbing:

**A renderer cannot break a job.** A notebook whose browser socket has closed
raises on every display update. Without :class:`SafeObserver` that kills a
de-identification run partway through, with a traceback about a progress bar.

**The default is still a terminal bar.** ``run_job`` has six call sites in
``cloud_parallel_example.ipynb`` and one in
``examples/archive/archive_processing.py`` that get a bar today and pass no
observer, so ``None`` cannot mean silence. (Both are retired as of 7j's
archiving; the guarantee stands on its own and the call sites are the evidence
for why it was written.)
"""
from __future__ import annotations

import logging

import pytest

from conftest import make_dataset, write_dataset
from deid_lab.observer import (
    HEARTBEAT_SECONDS,
    NullObserver,
    RunObserver,
    RunProgress,
    SafeObserver,
    TqdmObserver,
    resolve,
)


class Recorder(NullObserver):
    """Records every event, in order, as ``(name, kwargs)``."""

    def __init__(self):
        self.events: list[tuple[str, dict]] = []

    def on_discovery_complete(self, **kw):
        self.events.append(("discovery", kw))

    def on_run_start(self, **kw):
        self.events.append(("start", kw))

    def on_file_start(self, **kw):
        self.events.append(("file_start", kw))

    def on_file_done(self, **kw):
        self.events.append(("file_done", kw))

    def on_heartbeat(self, **kw):
        self.events.append(("heartbeat", kw))

    def on_finish(self, **kw):
        self.events.append(("finish", kw))

    def names(self):
        return [name for name, _ in self.events]


class Exploder:
    """Raises on every event, like a renderer whose output stream is gone."""

    def __init__(self):
        self.calls = 0

    def __getattr__(self, name):
        if not name.startswith("on_"):
            raise AttributeError(name)

        def boom(**kwargs):
            self.calls += 1
            raise RuntimeError("display handle is closed")

        return boom


# ───────────────────────────────────────────────────────────────────────────
class TestTheProtocol:

    def test_null_observer_satisfies_it(self):
        assert isinstance(NullObserver(), RunObserver)

    def test_every_protocol_event_exists_on_null_observer(self):
        """``NullObserver`` is the documented way to get the rest as no-ops.

        A protocol method it lacks would make that false, and the failure
        would be an AttributeError in the middle of somebody's run.
        """
        events = [n for n in dir(RunObserver) if n.startswith("on_")]

        assert events, "the protocol declares no events"
        for name in events:
            assert callable(getattr(NullObserver(), name)), name

    def test_all_events_are_keyword_only(self):
        """So a later field cannot break a caller that spelled them out."""
        import inspect

        for name in (n for n in dir(RunObserver) if n.startswith("on_")):
            params = inspect.signature(
                getattr(NullObserver, name)).parameters
            positional = [
                p for p in params.values()
                if p.name != "self"
                and p.kind is not inspect.Parameter.KEYWORD_ONLY
            ]
            assert not positional, f"{name} takes {positional} positionally"

    def test_a_partial_implementation_is_enough(self):
        """Structural, so a notebook cell needs no import and no base class."""

        class OnlyFinish:
            def __init__(self):
                self.done = False

            def on_finish(self, *, succeeded, failed, elapsed):
                self.done = True

        partial = OnlyFinish()
        safe = SafeObserver(partial)

        safe.on_run_start(total=3, label="x")     # not implemented: ignored
        safe.on_file_done(index=1, total=3, path="a", success=True)
        safe.on_finish(succeeded=1, failed=0, elapsed=0.1)

        assert partial.done


# ───────────────────────────────────────────────────────────────────────────
class TestSafeObserver:
    """Rendering progress is never worth failing a run over."""

    def test_an_exploding_observer_is_absorbed(self):
        exploder = Exploder()
        safe = SafeObserver(exploder)

        safe.on_run_start(total=1, label="x")
        safe.on_file_start(index=1, total=1, path="a")
        safe.on_file_done(index=1, total=1, path="a", success=True)
        safe.on_heartbeat(done=0, total=1, elapsed=1.0)
        safe.on_finish(succeeded=1, failed=0, elapsed=1.0)

        assert exploder.calls == 5, "every event was still attempted"

    def test_it_complains_once_per_event_not_once_per_file(self, caplog):
        """A 4000-file run must not produce 4000 identical DEBUG lines."""
        safe = SafeObserver(Exploder())

        with caplog.at_level(logging.DEBUG, logger="deid_lab.observer"):
            for i in range(50):
                safe.on_file_done(index=i, total=50, path="a", success=True)

        assert caplog.text.count("Observer") == 1

    def test_resolve_is_idempotent(self):
        """The private job methods each normalise; double-wrapping must not."""
        once = resolve(Recorder())
        twice = resolve(once)

        assert twice is once

    def test_resolve_wraps_even_our_own_renderers(self):
        """tqdm writing to a closed stream raises like anything else."""
        assert type(resolve(TqdmObserver(disable=True))) is SafeObserver

    def test_none_means_the_default_bar_not_silence(self):
        """run_job's existing callers pass nothing and expect a bar."""
        observer = resolve(None)

        assert type(observer._delegate) is TqdmObserver

    def test_progress_false_means_silence(self):
        observer = resolve(None, progress=False)

        # ``type() is`` rather than ``isinstance``: TqdmObserver *subclasses*
        # NullObserver, so isinstance passes for the renderer too and the
        # assertion says nothing. A mutation removing the progress branch
        # survived the isinstance version of this test.
        assert type(observer._delegate) is NullObserver


# ───────────────────────────────────────────────────────────────────────────
class TestRunProgress:

    def test_the_event_sequence(self):
        recorder = Recorder()
        progress = RunProgress(recorder, ["a", "b"], label="Job 1")

        for _index, _item in progress:
            progress.done(success=True)
        progress.finish()

        assert recorder.names() == [
            "start", "file_start", "file_done", "file_start", "file_done",
            "finish",
        ]

    def test_start_carries_the_total_and_label(self):
        recorder = Recorder()

        list(RunProgress(recorder, ["a", "b", "c"], label="Job 7"))

        assert recorder.events[0] == ("start", {"total": 3, "label": "Job 7"})

    def test_indices_are_one_based_and_carry_the_total(self):
        recorder = Recorder()
        progress = RunProgress(recorder, ["a", "b"])

        for _i, _item in progress:
            progress.done(success=True)

        starts = [kw for name, kw in recorder.events if name == "file_start"]
        assert [s["index"] for s in starts] == [1, 2]
        assert all(s["total"] == 2 for s in starts)

    def test_finish_reports_the_tally(self):
        recorder = Recorder()
        progress = RunProgress(recorder, ["a", "b", "c"])

        for _i, item in progress:
            progress.done(success=item != "b")
        progress.finish()

        _, kw = recorder.events[-1]
        assert kw["succeeded"] == 2 and kw["failed"] == 1
        assert kw["elapsed"] >= 0

    def test_finish_is_idempotent(self):
        """So it works in a ``finally`` that a raising body also reaches."""
        recorder = Recorder()
        progress = RunProgress(recorder, ["a"])

        progress.finish()
        progress.finish()
        progress.finish()

        assert recorder.names().count("finish") == 1

    def test_finish_still_fires_after_an_exception(self):
        """Otherwise a notebook is left showing a bar that never completes."""
        recorder = Recorder()
        progress = RunProgress(recorder, ["a", "b"])

        with pytest.raises(ValueError):
            try:
                for _i, _item in progress:
                    raise ValueError("boom")
            finally:
                progress.finish()

        assert recorder.names()[-1] == "finish"

    def test_no_heartbeat_within_the_interval(self):
        recorder = Recorder()
        progress = RunProgress(recorder, list("abcdef"))

        for _i, _item in progress:
            progress.done(success=True)

        assert "heartbeat" not in recorder.names()

    def test_a_heartbeat_fires_once_the_interval_passes(self):
        """A single multi-frame study can take minutes with no file event."""
        recorder = Recorder()
        progress = RunProgress(recorder, list("abc"), interval=0.0)

        for _i, _item in progress:
            progress.done(success=True)

        beats = [kw for name, kw in recorder.events if name == "heartbeat"]
        assert len(beats) == 3
        assert beats[0]["total"] == 3
        assert [b["done"] for b in beats] == [0, 1, 2], "done, not started"

    def test_the_default_interval_is_the_documented_one(self):
        recorder = Recorder()
        progress = RunProgress(recorder, ["a"])

        assert progress._interval == HEARTBEAT_SECONDS

    def test_an_empty_run_still_starts_and_finishes(self):
        """Zero files is a legitimate outcome of a filter, not an error."""
        recorder = Recorder()
        progress = RunProgress(recorder, [])

        list(progress)
        progress.finish()

        assert recorder.names() == ["start", "finish"]
        assert recorder.events[0][1]["total"] == 0


# ───────────────────────────────────────────────────────────────────────────
class TestTqdmObserver:

    def test_it_opens_and_closes_a_bar(self):
        observer = TqdmObserver(disable=True)

        assert observer._bar is None
        observer.on_run_start(total=2, label="x")
        assert observer._bar is not None
        observer.on_file_done(index=1, total=2, path="a", success=True)
        observer.on_finish(succeeded=1, failed=0, elapsed=0.1)
        assert observer._bar is None, "closed, and not reusable by accident"

    def test_file_done_before_start_does_not_raise(self):
        """Defensive: the pipeline orders these, a direct caller may not."""
        TqdmObserver(disable=True).on_file_done(
            index=1, total=1, path="a", success=True)

    def test_importing_the_module_does_not_import_tqdm(self):
        """The renderer is lazy, so the protocol costs nothing to import."""
        import ast
        from pathlib import Path

        source = (Path(__file__).parent.parent / "deid_lab"
                  / "observer.py").read_text(encoding="utf-8")

        module_level = set()
        for node in ast.parse(source).body:
            if isinstance(node, ast.Import):
                module_level.update(a.name for a in node.names)
            elif isinstance(node, ast.ImportFrom) and node.module:
                module_level.add(node.module)

        assert module_level, "the import scan found nothing to check"
        assert "tqdm" not in module_level


# ───────────────────────────────────────────────────────────────────────────
class TestThePipelineEmitsEvents:
    """The point of the phase: the loops report, they do not render."""

    @staticmethod
    def _tree(root, n=3):
        (root / "in").mkdir()
        for i in range(n):
            write_dataset(make_dataset(rows=8, cols=8),
                          root / "in" / f"f{i}.dcm")
        recipe = root / "r.dicom"
        recipe.write_text(
            "FORMAT dicom\n\n%header\n\nBLANK InstitutionName\n",
            encoding="utf-8")
        return str(recipe), str(root / "in"), str(root / "out")

    def _pipeline(self, recipe):
        from deid_lab.pipeline.batch import BatchPipeline

        return BatchPipeline(recipe_path=recipe, enable_ocr=False)

    def test_batch_py_no_longer_imports_tqdm(self):
        """The structural half of the change, asserted rather than assumed."""
        from pathlib import Path

        source = (Path(__file__).parent.parent / "deid_lab" / "pipeline"
                  / "batch.py").read_text(encoding="utf-8")

        assert "tqdm" not in source

    def test_a_directory_job_reports_every_file(self, tmp_path):
        recipe, in_dir, out_dir = self._tree(tmp_path)
        recorder = Recorder()

        job = self._pipeline(recipe).run_job(in_dir, out_dir,
                                             observer=recorder)

        assert job.processed_files == 3
        assert recorder.names().count("file_done") == 3
        assert recorder.names()[0] == "start"
        assert recorder.names()[-1] == "finish"
        _, finish = recorder.events[-1]
        assert finish["succeeded"] == 3 and finish["failed"] == 0

    def test_the_reported_total_matches_what_was_discovered(self, tmp_path):
        recipe, in_dir, out_dir = self._tree(tmp_path, n=5)
        recorder = Recorder()

        self._pipeline(recipe).run_job(in_dir, out_dir, observer=recorder)

        assert recorder.events[0][1]["total"] == 5

    def test_paths_reach_the_observer(self, tmp_path):
        recipe, in_dir, out_dir = self._tree(tmp_path)
        recorder = Recorder()

        self._pipeline(recipe).run_job(in_dir, out_dir, observer=recorder)

        paths = [kw["path"] for name, kw in recorder.events
                 if name == "file_start"]
        assert len(paths) == 3
        assert all(p.endswith(".dcm") for p in paths)

    def test_an_exploding_observer_does_not_fail_the_job(self, tmp_path):
        """The guarantee. A broken renderer must not cost the de-identification."""
        recipe, in_dir, out_dir = self._tree(tmp_path)
        exploder = Exploder()

        job = self._pipeline(recipe).run_job(in_dir, out_dir,
                                             observer=exploder)

        assert job.status == "completed"
        assert job.processed_files == 3, "every file still processed"
        assert exploder.calls > 0, "and the observer was really called"

    def test_a_null_observer_silences_it(self, tmp_path):
        recipe, in_dir, out_dir = self._tree(tmp_path)

        job = self._pipeline(recipe).run_job(in_dir, out_dir,
                                             observer=NullObserver())

        assert job.processed_files == 3

    def test_passing_no_observer_still_works(self, tmp_path):
        """The six notebook call sites that pass nothing."""
        recipe, in_dir, out_dir = self._tree(tmp_path)

        job = self._pipeline(recipe).run_job(in_dir, out_dir)

        assert job.processed_files == 3

    def test_run_forwards_to_run_job(self, tmp_path):
        recipe, in_dir, out_dir = self._tree(tmp_path)
        recorder = Recorder()
        pipeline = self._pipeline(recipe)

        pipeline.run_job(in_dir, out_dir, observer=recorder)

        assert recorder.names().count("file_done") == 3

    def test_the_cli_drives_one_renderer_over_both_pools(self, tmp_path,
                                                          monkeypatch):
        """The CLI used to build its own bar *and* get one from the pipeline.

        An archive run therefore showed two. It now drives the same events,
        over one list of tagged units, with one error handler instead of the
        four near-identical blocks it had.
        """
        from click.testing import CliRunner

        import deid_lab.cli as cli_mod

        recipe, in_dir, out_dir = self._tree(tmp_path, n=2)
        (tmp_path / "in" / "broken.dcm").write_bytes(b"not a dicom")
        recorder = Recorder()
        monkeypatch.setattr(cli_mod, "TqdmObserver",
                            lambda **kwargs: recorder)

        result = CliRunner().invoke(cli_mod.cli, [
            "redact", "--input", in_dir, "--output", out_dir,
            "--recipe", recipe, "--no-ocr",
        ])

        assert result.exit_code == 1, "a failed file is a non-zero exit"
        assert "2 succeeded, 1 failed" in result.output

        outcomes = [kw["success"] for name, kw in recorder.events
                    if name == "file_done"]
        assert outcomes.count(True) == 2
        assert outcomes.count(False) == 1, "the unreadable file is reported"
        assert recorder.names().count("start") == 1, "one renderer, not two"
        assert recorder.names()[-1] == "finish"

        _, finish = recorder.events[-1]
        assert (finish["succeeded"], finish["failed"]) == (2, 1), (
            "the observer's tally agrees with the printed summary"
        )

    def test_a_failing_file_is_reported_as_failed(self, tmp_path):
        """A file the processor rejects comes back as a failed audit."""
        recipe, in_dir, out_dir = self._tree(tmp_path)
        (tmp_path / "in" / "broken.dcm").write_bytes(b"not a dicom at all")
        recorder = Recorder()

        self._pipeline(recipe).run_job(in_dir, out_dir, observer=recorder)

        outcomes = [kw["success"] for name, kw in recorder.events
                    if name == "file_done"]
        assert outcomes.count(True) == 3
        assert outcomes.count(False) == 1
        _, finish = recorder.events[-1]
        assert finish["succeeded"] == 3 and finish["failed"] == 1

    def test_a_raising_processor_is_also_reported_as_failed(self, tmp_path,
                                                            monkeypatch):
        """The loop's ``except`` branch, which the audit path never reaches.

        ``_process_single_file`` absorbs most failures into a failed audit, so
        the exception handler around it only runs for something it cannot
        absorb -- and a mutation making that branch report success survived
        until this test existed.
        """
        recipe, in_dir, out_dir = self._tree(tmp_path, n=2)
        pipeline = self._pipeline(recipe)
        recorder = Recorder()

        def explode(self, *args, **kwargs):
            raise OSError("disk went away")

        monkeypatch.setattr(type(pipeline), "_process_single_file", explode)

        job = pipeline.run_job(in_dir, out_dir, observer=recorder)

        outcomes = [kw["success"] for name, kw in recorder.events
                    if name == "file_done"]
        assert outcomes == [False, False]
        _, finish = recorder.events[-1]
        assert finish["succeeded"] == 0 and finish["failed"] == 2
        assert job.failed_files == 2, "and the job agrees with the observer"
