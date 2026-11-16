"""``DeidRunner`` -- the last of the three surfaces, and Phase 4's exit criterion.

Discovery, selection and processing used to live in one 228-line CLI function,
which is why the notebook reimplemented all three. They are now
``discover()`` / ``select()`` / ``run()``.

The criterion the plan sets is "0b passes through the runner". That is
demonstrated two ways, and both matter:

* ``test_s3_discovery.py`` -- Phase 0b's contract, grown to 58 tests -- runs
  **completely unchanged**: ``git diff`` over that file for this phase is
  empty, because ``cli.py`` keeps its private names bound to the relocated
  functions.
* The output-key contract it pins is re-asserted here *through* ``DeidRunner``,
  since passing through an alias only proves the move was faithful, not that
  the runner wires them together correctly.
"""
from __future__ import annotations

import os
import pathlib
import zipfile

import boto3
import pytest
from moto import mock_aws

from conftest import dataset_bytes, make_dataset, write_dataset
from deid_lab.observer import NullObserver
from deid_lab.runner import DeidRunner, RunConfig, RunPlan, RunResult
from deid_lab.types import FileAuditLog

BUCKET = "runner-bucket"
PREFIX = "deID/in/"
REGION = "us-east-1"


class Recorder(NullObserver):
    def __init__(self):
        self.events: list[tuple[str, dict]] = []

    def on_discovery_complete(self, **kw):
        self.events.append(("discovery", kw))

    def on_run_start(self, **kw):
        self.events.append(("start", kw))

    def on_file_done(self, **kw):
        self.events.append(("file_done", kw))

    def on_finish(self, **kw):
        self.events.append(("finish", kw))

    def names(self):
        return [n for n, _ in self.events]


@pytest.fixture
def recipe(tmp_path):
    path = tmp_path / "r.dicom"
    path.write_text(
        "FORMAT dicom\n\n%header\n\nBLANK PatientID\nBLANK PatientName\n"
        "BLANK InstitutionName\n", encoding="utf-8")
    return str(path)


@pytest.fixture
def local_tree(tmp_path):
    (tmp_path / "in" / "0575" / "Visit_1").mkdir(parents=True)
    (tmp_path / "in" / "0576").mkdir(parents=True)
    for rel in ("0575/Visit_1/a.dcm", "0575/Visit_1/b.dcm", "0576/c.dcm"):
        write_dataset(make_dataset(rows=8, cols=8), tmp_path / "in" / rel)
    (tmp_path / "in" / "0575" / "notes.txt").write_text("nope")
    return str(tmp_path / "in"), str(tmp_path / "out")


@pytest.fixture(scope="module")
def _mocked_aws():
    with mock_aws():
        yield


@pytest.fixture
def s3(_mocked_aws):
    client = boto3.client("s3", region_name=REGION)
    try:
        listing = client.list_objects_v2(Bucket=BUCKET).get("Contents", [])
        if listing:
            client.delete_objects(Bucket=BUCKET, Delete={
                "Objects": [{"Key": o["Key"]} for o in listing]})
        client.delete_bucket(Bucket=BUCKET)
    except client.exceptions.NoSuchBucket:
        pass
    client.create_bucket(Bucket=BUCKET)
    yield client


def dicom_bytes(patient_id="0575"):
    return dataset_bytes(make_dataset(rows=8, cols=8, patient_id=patient_id))


# ───────────────────────────────────────────────────────────────────────────
class TestRunPlan:
    """Inspectable before anything expensive, and narrowed without surprise."""

    def test_total_counts_an_archive_as_one_unit(self):
        """However many files it holds -- that is what progress counts."""
        plan = RunPlan(dicom=("a", "b"), archives=("z.zip",))

        assert plan.total == 3
        assert not plan.is_empty

    def test_units_are_loose_files_then_archives(self):
        plan = RunPlan(dicom=("a",), archives=("z.zip",))

        assert plan.units() == [("dicom", "a"), ("archive", "z.zip")]

    def test_filter_returns_a_new_plan(self):
        """Frozen, so narrowing twice cannot leave a caller guessing."""
        plan = RunPlan(dicom=("Visit_1/a", "Visit_2/b"))

        narrowed = plan.filter(terms=("Visit_1",))

        assert narrowed is not plan
        assert plan.dicom == ("Visit_1/a", "Visit_2/b"), "unchanged"
        assert narrowed.dicom == ("Visit_1/a",)

    def test_filters_apply_before_index_selection(self):
        """``--start-index 1`` counts from the first *matching* file.

        The other order would make a resumable run select different files
        whenever the filter changed.
        """
        plan = RunPlan(dicom=("x/1", "keep/2", "x/3", "keep/4"))

        narrowed = plan.filter(terms=("keep",), start_index=1)

        assert narrowed.dicom == ("keep/4",)

    def test_require_all_versus_any(self):
        plan = RunPlan(dicom=("a/b", "a/c", "d/e"))

        assert plan.filter(terms=("a", "b"),
                           require_all=True).dicom == ("a/b",)
        assert plan.filter(terms=("a", "e"),
                           require_all=False).dicom == ("a/b", "a/c", "d/e")

    def test_explicit_indices_override_the_range(self):
        plan = RunPlan(dicom=tuple(f"f{i}" for i in range(6)))

        assert plan.filter(indices="0,3,5").dicom == ("f0", "f3", "f5")

    def test_the_two_pools_are_selected_independently(self):
        """Existing behaviour: max_files applies to each pool, not the total."""
        plan = RunPlan(dicom=("a", "b", "c"),
                       archives=("x.zip", "y.zip", "z.zip"))

        narrowed = plan.filter(max_files=2)

        assert narrowed.dicom == ("a", "b")
        assert narrowed.archives == ("x.zip", "y.zip")
        assert narrowed.total == 4, "two from each, not two overall"

    def test_archives_are_filtered_too(self):
        """Both pools, or an excluded subtree keeps its archives.

        A mutation returning ``self.archives`` unfiltered survived until this
        existed -- every other filter test had an archive pool small enough
        that filtered and unfiltered were the same list.
        """
        plan = RunPlan(dicom=("keep/a",),
                       archives=("keep/x.zip", "drop/y.zip"))

        narrowed = plan.filter(terms=("keep",))

        assert narrowed.dicom == ("keep/a",)
        assert narrowed.archives == ("keep/x.zip",)

    def test_skipped_and_root_survive_filtering(self):
        """Losing the root would break prefix-relative output keys."""
        plan = RunPlan(dicom=("a",), skipped=7, root="deID/in/",
                       bucket="b")

        narrowed = plan.filter(terms=("a",))

        assert narrowed.skipped == 7
        assert narrowed.root == "deID/in/" and narrowed.bucket == "b"


# ───────────────────────────────────────────────────────────────────────────
class TestRunResult:

    def _audits(self, *successes):
        return [FileAuditLog(file_path=f"f{i}", file_type="dicom",
                             input_hash="h", success=s)
                for i, s in enumerate(successes)]

    def test_tallies(self):
        result = RunResult(audits=self._audits(True, False, True))

        assert (result.succeeded, result.failed) == (2, 1)
        assert not result.ok

    def test_ok_when_nothing_failed(self):
        assert RunResult(audits=self._audits(True, True)).ok

    def test_an_empty_result_is_ok(self):
        """Zero files is a filter outcome, not a failure."""
        assert RunResult().ok

    def test_write_csv_returns_the_row_count(self, tmp_path):
        result = RunResult(audits=self._audits(True))
        path = tmp_path / "out.csv"

        rows = result.write_csv(str(path))

        assert rows == 0, "no detections on these audits"
        assert path.exists()


# ───────────────────────────────────────────────────────────────────────────
class TestDiscovery:

    def test_a_local_tree(self, recipe, local_tree):
        in_dir, out_dir = local_tree
        runner = DeidRunner(_cfg(recipe, in_dir, out_dir),
                            observer=NullObserver())

        plan = runner.discover()

        assert len(plan.dicom) == 3
        assert plan.archives == ()
        assert plan.root == in_dir

    def test_a_missing_local_directory_raises(self, recipe, tmp_path):
        runner = DeidRunner(_cfg(recipe, str(tmp_path / "nope"), None),
                            observer=NullObserver())

        with pytest.raises(NotADirectoryError):
            runner.discover()

    def test_discovery_notifies_the_observer(self, recipe, local_tree):
        in_dir, out_dir = local_tree
        recorder = Recorder()
        runner = DeidRunner(_cfg(recipe, in_dir, out_dir), observer=recorder)

        runner.discover()

        assert recorder.names() == ["discovery"]
        assert recorder.events[0][1] == {"dicom": 3, "archives": 0,
                                         "skipped": 0}

    def test_an_s3_prefix(self, recipe, s3, tmp_path):
        for key in ("0575/a.dcm", "0575/IMG00412123", "notes.txt"):
            s3.put_object(Bucket=BUCKET, Key=PREFIX + key,
                          Body=dicom_bytes() if key != "notes.txt" else b"x")
        runner = DeidRunner(_cfg(recipe, f"s3://{BUCKET}/{PREFIX}", None),
                            observer=NullObserver(), s3_client=s3)

        plan = runner.discover()

        assert len(plan.dicom) == 2, "the extension-less key was probed"
        assert plan.skipped == 1
        assert plan.bucket == BUCKET and plan.root == PREFIX

    def test_a_local_run_never_touches_boto3(self, recipe, local_tree,
                                             monkeypatch):
        """The client is built on first use, so no credentials are needed."""
        in_dir, out_dir = local_tree
        runner = DeidRunner(_cfg(recipe, in_dir, out_dir),
                            observer=NullObserver())

        def explode(*args, **kwargs):
            raise AssertionError("boto3 client was constructed")

        monkeypatch.setattr(boto3, "client", explode)

        runner.run(runner.select(runner.discover()))


# ───────────────────────────────────────────────────────────── defect #31 ──
@pytest.fixture
def walk_trap(tmp_path):
    """A tree whose ``os.walk`` order is not its sorted order.

    ``os.walk`` yields a directory's own files before descending into its
    subdirectories, so ``z.dcm`` in the root comes out ahead of ``aaa/a.dcm``
    below it. A flat fixture cannot show this: NTFS returns a single
    directory in roughly alphabetical order already, so the sort and its
    absence look the same. The archives are there because ``RunPlan.filter``
    slices them by index too.
    """
    d = tmp_path / "in"
    for rel in ("z.dcm", "aaa/a.dcm", "aaa/b.dcm", "mmm/c.dcm"):
        (d / rel).parent.mkdir(parents=True, exist_ok=True)
        write_dataset(make_dataset(rows=8, cols=8), d / rel)
    (d / "z.zip").write_bytes(b"PK\x03\x04")
    (d / "aaa" / "a.zip").write_bytes(b"PK\x03\x04")
    walked = [os.path.join(r, f) for r, _d, fs in os.walk(d) for f in fs
              if f.endswith(".dcm")]
    assert walked != sorted(walked), "fixture cannot show the difference"
    return str(d)


def _reversed_walk(real_walk):
    """``os.walk`` as a filesystem with no alphabetical habit might return it.

    On Linux ext4 a directory's entries come back in hash order, not name
    order, so the run's file order depended on which machine it ran on. This
    reverses both the directories and each one's files -- as far from sorted
    as a walk can get while still being a valid walk.
    """
    def walk(top, *args, **kwargs):
        return [(root, dirs, list(reversed(files)))
                for root, dirs, files in reversed(list(real_walk(top, *args,
                                                                 **kwargs)))]
    return walk


class TestLocalDiscoveryIsSorted:
    """Defect #31. The run listed local files in ``os.walk`` order.

    ``list_s3_objects`` sorts, and says why in its docstring: selection slices
    the list by index, so an unstable order makes ``--start-index`` and
    ``--file-indices`` pick different files. The local branch never got the
    same treatment. Found on 2026-09-30 while planning #30, by noticing that
    the review sorted and the run did not -- with ``max_files=2`` the run took
    ``b.dcm, a/y.dcm`` and the review ``a/y.dcm, a/z.dcm``.

    It is not only a disagreement between two surfaces. ``os.walk`` order is
    the filesystem's, so a local run resumed with ``start_index`` on a
    different machine could resume on a different file.
    """

    def _plan(self, recipe, in_dir):
        return DeidRunner(_cfg(recipe, in_dir, None),
                          observer=NullObserver()).discover()

    def test_the_run_lists_local_files_sorted(self, recipe, walk_trap):
        plan = self._plan(recipe, walk_trap)
        assert list(plan.dicom) == sorted(plan.dicom)
        assert list(plan.archives) == sorted(plan.archives)

    def test_the_order_does_not_depend_on_the_filesystem(
            self, recipe, walk_trap, monkeypatch):
        expected = self._plan(recipe, walk_trap)
        monkeypatch.setattr(os, "walk", _reversed_walk(os.walk))
        shuffled = self._plan(recipe, walk_trap)
        assert shuffled.dicom == expected.dicom
        assert shuffled.archives == expected.archives

    def test_a_resume_lands_on_the_same_files_whatever_the_walk(
            self, recipe, walk_trap, monkeypatch):
        """The concrete harm: ``start_index`` resuming somewhere else."""
        expected = self._plan(recipe, walk_trap).filter(start_index=1,
                                                        max_files=2)
        monkeypatch.setattr(os, "walk", _reversed_walk(os.walk))
        resumed = self._plan(recipe, walk_trap).filter(start_index=1,
                                                       max_files=2)
        assert resumed.dicom == expected.dicom

    def test_the_run_and_the_review_list_a_batch_identically(
            self, recipe, walk_trap):
        """The disagreement that exposed it, pinned directly."""
        from deid_lab.triage import open_batch

        plan = self._plan(recipe, walk_trap)
        src = open_batch(walk_trap)
        assert plan.dicom == src.names
        assert plan.archives == src.archives


# ───────────────────────────────────────────────────────────── defect #32 ──
#: Relative paths of the exclusion fixture, laid out identically on disk and
#: under an S3 prefix so the two can be compared path for path.
EXCLUDE_TREE = (
    "aaa/a.dcm", "aaa/b.dcm", "mmm/c.dcm", "mmm/draft_c.dcm",
    "redacted/aaa/a.dcm", "redacted/mmm/c.dcm",
)
EXCLUDE_ZIPS = ("zz.zip", "redacted/old.zip")


@pytest.fixture
def exclude_tree(tmp_path):
    """An input tree with a previous run's output nested inside it.

    ``redacted/`` is the case ``exclude_dir`` exists for: output written
    below its own input, which the next discovery would otherwise pick up and
    process again. ``draft_c.dcm`` is there because the match is a substring
    of the whole path, not a directory name -- a file can be excluded by name.
    """
    d = tmp_path / "in"
    for rel in EXCLUDE_TREE:
        (d / rel).parent.mkdir(parents=True, exist_ok=True)
        write_dataset(make_dataset(rows=8, cols=8), d / rel)
    for rel in EXCLUDE_ZIPS:
        (d / rel).parent.mkdir(parents=True, exist_ok=True)
        # A real, empty archive: a run extracts it, and a four-byte stub fails
        # extraction and fills the log with errors that are not the test.
        zipfile.ZipFile(d / rel, "w").close()
    return str(d)


def _rel(paths, root):
    return sorted(os.path.relpath(p, root).replace(os.sep, "/") for p in paths)


class TestExcludeDirWorksOnLocalInput:
    """Defect #32. ``exclude_dir`` did nothing for a local input.

    ``list_s3_objects`` has always applied it; ``discover_local_files`` took
    no such argument, so the run and the notebook's review both discovered
    every file whatever it was set to -- while ``--exclude-dir``'s help said
    "Skip S3 keys / local paths" and preflight check #6 reasoned as though it
    worked. On the real corpus every value tried left all 32 files and both
    archives in place.

    The case it exists for is output nested under its own input: without it a
    second run picks up the first run's output and processes it again.

    The semantics are S3's: a **case-sensitive substring test against the
    whole path**, applied before any file is opened. Separators are
    normalised on the local side so ``"redacted/aaa"`` means the same on
    Windows as on S3 -- the one deliberate difference, since a local path is
    written with the platform's separator and an S3 key never is.
    """

    def _plan(self, recipe, in_dir, exclude):
        cfg = RunConfig(recipe_path=recipe, input_path=in_dir, output=None,
                        mode="scan", exclude_dir=exclude,
                        enable_ocr=False, use_gliner=False,
                        use_builtin_patterns=False)
        return DeidRunner(cfg, observer=NullObserver()).discover()

    def test_the_run_skips_excluded_local_paths(self, recipe, exclude_tree):
        plan = self._plan(recipe, exclude_tree, "redacted")
        assert _rel(plan.dicom, exclude_tree) == [
            "aaa/a.dcm", "aaa/b.dcm", "mmm/c.dcm", "mmm/draft_c.dcm"]
        assert _rel(plan.archives, exclude_tree) == ["zz.zip"]

    def test_the_review_skips_them_too(self, exclude_tree):
        from deid_lab.triage import open_batch

        src = open_batch(exclude_tree, exclude_dir="redacted")
        assert not any("redacted" in n for n in src.names + src.archives)
        assert len(src.names) == 4

    def test_the_run_and_the_review_agree(self, recipe, exclude_tree):
        from deid_lab.triage import open_batch

        for exclude in (None, "redacted", "draft", "aaa/"):
            plan = self._plan(recipe, exclude_tree, exclude)
            src = open_batch(exclude_tree, exclude_dir=exclude)
            assert plan.dicom == src.names, exclude
            assert plan.archives == src.archives, exclude

    def test_a_file_can_be_excluded_by_name(self, recipe, exclude_tree):
        plan = self._plan(recipe, exclude_tree, "draft")
        assert "mmm/draft_c.dcm" not in _rel(plan.dicom, exclude_tree)
        assert len(plan.dicom) == len(EXCLUDE_TREE) - 1

    def test_a_forward_slash_segment_matches_on_every_platform(
            self, recipe, exclude_tree):
        """On Windows the path is ``...\\redacted\\aaa\\a.dcm``."""
        plan = self._plan(recipe, exclude_tree, "redacted/aaa")
        assert _rel(plan.dicom, exclude_tree) == [
            "aaa/a.dcm", "aaa/b.dcm", "mmm/c.dcm", "mmm/draft_c.dcm",
            "redacted/mmm/c.dcm"]

    def test_excluded_files_are_never_opened(self, recipe, exclude_tree,
                                              monkeypatch):
        """The probe opens a file to read 132 bytes. An excluded one must not
        pay that -- a nested output tree can be as large as the input."""
        from deid_lab.runner import discovery

        probed = []
        real = discovery.is_dicom_file

        def spy(path, *args, **kwargs):
            probed.append(path)
            return real(path, *args, **kwargs)

        monkeypatch.setattr(discovery, "is_dicom_file", spy)
        self._plan(recipe, exclude_tree, "redacted")
        assert probed, "the spy is not on the path discovery takes"
        assert not [p for p in probed if "redacted" in p]

    def test_a_second_run_does_not_reprocess_its_own_output(
            self, recipe, exclude_tree):
        """The harm, end to end: output nested under its input."""
        out = os.path.join(exclude_tree, "redacted2")
        cfg = RunConfig(recipe_path=recipe, input_path=exclude_tree,
                        output=out, mode="redact", exclude_dir="redacted",
                        enable_ocr=False, use_gliner=False,
                        use_builtin_patterns=False)
        first = DeidRunner(cfg, observer=NullObserver())
        first.run(first.select(first.discover()))
        assert os.listdir(out), "the first run wrote nothing to compare"

        second = DeidRunner(cfg, observer=NullObserver()).discover()
        assert not any("redacted" in p for p in second.dicom)
        assert len(second.dicom) == 4

    @pytest.mark.parametrize("exclude", [
        "redacted", "aaa/", "draft", "redacted/aaa", "a.dcm", "zip",
        "REDACTED",           # case-sensitive, on both sides
    ])
    def test_local_and_s3_exclude_identically(self, recipe, exclude_tree, s3,
                                              exclude):
        """Parity with the S3 branch, path for path. The S3 behaviour predates
        this fix and is the specification."""
        for rel in EXCLUDE_TREE:
            s3.put_object(Bucket=BUCKET, Key=PREFIX + rel, Body=dicom_bytes())
        for rel in EXCLUDE_ZIPS:
            s3.put_object(Bucket=BUCKET, Key=PREFIX + rel,
                          Body=(pathlib.Path(exclude_tree) / rel).read_bytes())

        local = self._plan(recipe, exclude_tree, exclude)
        cfg = RunConfig(recipe_path=recipe, input_path=f"s3://{BUCKET}/{PREFIX}",
                        output=None, mode="scan", exclude_dir=exclude,
                        enable_ocr=False, use_gliner=False,
                        use_builtin_patterns=False)
        remote = DeidRunner(cfg, observer=NullObserver(),
                            s3_client=s3).discover()

        strip = lambda keys: sorted(k[len(PREFIX):] for k in keys)
        assert _rel(local.dicom, exclude_tree) == strip(remote.dicom)
        assert _rel(local.archives, exclude_tree) == strip(remote.archives)

    def test_preflight_catches_a_self_excluding_local_path(self, recipe,
                                                           tmp_path):
        """Check #6 must use the same matcher, or a forward-slash value that
        excludes a Windows input entirely would pass preflight and report an
        empty batch -- the failure the check exists to prevent."""
        in_dir = tmp_path / "data" / "batch"
        in_dir.mkdir(parents=True)
        cfg = RunConfig(recipe_path=recipe, input_path=str(in_dir),
                        output=None, mode="scan", exclude_dir="data/batch")
        assert "self-excluding-prefix" in [f.check for f in cfg.validate().errors]


# ───────────────────────────────────────────────────────────────────────────
class TestRunning:

    def test_a_local_run_writes_the_tree(self, recipe, local_tree):
        in_dir, out_dir = local_tree
        runner = DeidRunner(_cfg(recipe, in_dir, out_dir),
                            observer=NullObserver())

        result = runner.run()

        assert result.succeeded == 3 and result.failed == 0
        written = sorted(
            os.path.relpath(os.path.join(r, f), out_dir).replace(os.sep, "/")
            for r, _d, fs in os.walk(out_dir) for f in fs)
        assert written == ["0575/Visit_1/a.dcm", "0575/Visit_1/b.dcm",
                           "0576/c.dcm"]

    def test_run_with_no_plan_discovers_and_selects(self, recipe, local_tree):
        in_dir, out_dir = local_tree
        cfg = _cfg(recipe, in_dir, out_dir)
        cfg.max_files = 1
        runner = DeidRunner(cfg, observer=NullObserver())

        result = runner.run()

        assert result.plan.total == 1, "the config's own selection applied"

    def test_the_observer_sees_the_whole_run(self, recipe, local_tree):
        in_dir, out_dir = local_tree
        recorder = Recorder()
        runner = DeidRunner(_cfg(recipe, in_dir, out_dir), observer=recorder)

        runner.run()

        names = recorder.names()
        assert names[0] == "discovery"
        assert names[1] == "start"
        assert names.count("file_done") == 3
        assert names[-1] == "finish"

    def test_one_failing_unit_does_not_abort_the_batch(self, recipe,
                                                       local_tree,
                                                       monkeypatch):
        """A restored-from-Glacier object must not cost the other 3999."""
        in_dir, out_dir = local_tree
        runner = DeidRunner(_cfg(recipe, in_dir, out_dir),
                            observer=NullObserver())
        seen = []
        real = runner._process

        def sometimes(kind, item, plan, s3_out):
            seen.append(item)
            if item.endswith("b.dcm"):
                raise OSError("disk went away")
            return real(kind, item, plan, s3_out)

        monkeypatch.setattr(runner, "_process", sometimes)
        result = runner.run()

        assert len(seen) == 3, "every unit was attempted"
        assert result.succeeded == 2

    def test_the_error_hook_is_called(self, recipe, local_tree, monkeypatch):
        """The CLI overrides this to write its JSONL error file."""
        in_dir, out_dir = local_tree
        runner = DeidRunner(_cfg(recipe, in_dir, out_dir),
                            observer=NullObserver())
        logged = []
        monkeypatch.setattr(
            runner, "_on_error",
            lambda kind, item, exc: logged.append((kind, str(exc))))
        monkeypatch.setattr(
            runner, "_process",
            lambda *a, **k: (_ for _ in ()).throw(OSError("nope")))

        runner.run()

        assert len(logged) == 3
        assert all(kind == "dicom" for kind, _ in logged)

    def test_an_injected_pipeline_is_used(self, recipe, local_tree):
        """So a caller with a pipeline already loaded does not build a second.

        Two pipelines means two model loads, which is the expensive thing this
        whole layer exists to arrange around.
        """
        from deid_lab.pipeline.batch import BatchPipeline

        in_dir, out_dir = local_tree
        pipeline = BatchPipeline(recipe_path=recipe, enable_ocr=False)

        runner = DeidRunner(_cfg(recipe, in_dir, out_dir),
                            observer=NullObserver(), pipeline=pipeline)

        assert runner.pipeline is pipeline

    def test_an_injected_s3_client_is_the_one_used(self, recipe, s3):
        """Otherwise a caller's configured client is quietly replaced.

        It matters beyond tests: a caller with an assumed-role session, a
        custom endpoint or a retry config would find none of it applied.
        """
        s3.put_object(Bucket=BUCKET, Key=PREFIX + "a.dcm", Body=dicom_bytes())
        calls = []

        class Recording:
            def __getattr__(self, name):
                calls.append(name)
                return getattr(s3, name)

        runner = DeidRunner(_cfg(recipe, f"s3://{BUCKET}/{PREFIX}", None),
                            observer=NullObserver(), s3_client=Recording())

        runner.discover()

        assert calls, "the injected client was never touched"

    def test_an_archive_whose_member_fails_is_still_one_good_unit(
            self, recipe, tmp_path):
        """Deliberate, and preserved from the CLI.

        An archive is one work unit; its member files report themselves in the
        audits. Marking the whole archive failed because one member was odd
        would make the unit tally disagree with the audit tally, and the
        summary is printed from the audits.
        """
        import zipfile

        (tmp_path / "in").mkdir()
        archive = tmp_path / "in" / "study.zip"
        with zipfile.ZipFile(archive, "w") as zf:
            zf.writestr("good.dcm", dicom_bytes())
            zf.writestr("bad.dcm", b"not a dicom at all")
        recorder = Recorder()
        runner = DeidRunner(_cfg(recipe, str(tmp_path / "in"),
                                 str(tmp_path / "out")), observer=recorder)

        result = runner.run()

        outcomes = [kw["success"] for n, kw in recorder.events
                    if n == "file_done"]
        assert outcomes == [True], "one unit, reported successful"
        assert result.failed == 1, "and the failing member is in the audits"
        assert result.succeeded == 1

    def test_an_empty_plan_runs_cleanly(self, recipe, local_tree):
        in_dir, out_dir = local_tree
        runner = DeidRunner(_cfg(recipe, in_dir, out_dir),
                            observer=NullObserver())

        result = runner.run(RunPlan())

        assert result.audits == [] and result.ok


# ───────────────────────────────────────────────────────────────────────────
class TestTheZeroBContractThroughTheRunner:
    """Phase 4's exit criterion, asserted through ``DeidRunner`` itself.

    ``test_s3_discovery.py`` already passes unchanged, which proves the move
    was faithful. These prove the runner *wires* the moved pieces correctly --
    a plan whose ``root`` was dropped, or a bucket not threaded through, would
    pass every test in that file and still flatten the output tree.
    """

    def _populate(self, s3):
        for patient in ("21", "22"):
            s3.put_object(Bucket=BUCKET,
                          Key=f"{PREFIX}{patient}/Visit_1/IMG001.dcm",
                          Body=dicom_bytes(patient_id=patient))

    def test_output_keys_are_prefix_relative(self, recipe, s3):
        """Bug #4. Two patients, one filename, two surviving objects."""
        self._populate(s3)
        cfg = _cfg(recipe, f"s3://{BUCKET}/{PREFIX}",
                   f"s3://{BUCKET}/deID/out/")
        runner = DeidRunner(cfg, observer=NullObserver(), s3_client=s3)

        result = runner.run()

        assert result.succeeded == 2
        written = sorted(o["Key"] for o in s3.list_objects_v2(
            Bucket=BUCKET, Prefix="deID/out/")["Contents"])
        assert written == ["deID/out/21/Visit_1/IMG001.dcm",
                           "deID/out/22/Visit_1/IMG001.dcm"]

    def test_the_id_resolves_against_the_prefix_relative_path(self, recipe, s3,
                                                              tmp_path):
        """Phase 3d. A bucket name must not be in scope for path IDs."""
        s3.put_object(Bucket=BUCKET, Key=PREFIX + "0575/Visit_1/a.dcm",
                      Body=dicom_bytes(patient_id="0575"))
        table = tmp_path / "t.csv"
        table.write_text("patient_id,blinded_id\n0575,BLIND_0001\n",
                         encoding="utf-8")
        cfg = _cfg(recipe, f"s3://{BUCKET}/{PREFIX}",
                   f"s3://{BUCKET}/deID/out/")
        cfg.lookup_table = str(table)
        cfg.replace_path_ids = True
        runner = DeidRunner(cfg, observer=NullObserver(), s3_client=s3)

        runner.run()

        written = [o["Key"] for o in s3.list_objects_v2(
            Bucket=BUCKET, Prefix="deID/out/")["Contents"]]
        assert written == ["deID/out/BLIND_0001/Visit_1/a.dcm"]

    def test_extensionless_keys_reach_processing(self, recipe, s3):
        """4b's probe, all the way through to an output object."""
        s3.put_object(Bucket=BUCKET, Key=PREFIX + "21/IMG00412123",
                      Body=dicom_bytes())
        cfg = _cfg(recipe, f"s3://{BUCKET}/{PREFIX}",
                   f"s3://{BUCKET}/deID/out/")
        runner = DeidRunner(cfg, observer=NullObserver(), s3_client=s3)

        result = runner.run()

        assert result.succeeded == 1
        written = [o["Key"] for o in s3.list_objects_v2(
            Bucket=BUCKET, Prefix="deID/out/")["Contents"]]
        assert written == ["deID/out/21/IMG00412123"]

    def test_scan_writes_nothing_without_an_output(self, recipe, s3):
        self._populate(s3)
        cfg = _cfg(recipe, f"s3://{BUCKET}/{PREFIX}", None, mode="scan")
        runner = DeidRunner(cfg, observer=NullObserver(), s3_client=s3)

        runner.run()

        assert s3.list_objects_v2(
            Bucket=BUCKET, Prefix="deID/out/").get("KeyCount", 0) == 0

    def test_scan_with_an_output_writes_the_marked_files(self, recipe, s3):
        """Changed in 7c -- defect #24; see ``test_s3_discovery`` for why.

        Whether a run writes is decided by whether it was given somewhere to
        write, which is the only thing ``scan`` and ``redact`` differ on: the
        option is optional on one and required on the other.
        """
        self._populate(s3)
        cfg = _cfg(recipe, f"s3://{BUCKET}/{PREFIX}",
                   f"s3://{BUCKET}/deID/out/", mode="scan")
        runner = DeidRunner(cfg, observer=NullObserver(), s3_client=s3)

        runner.run()

        assert s3.list_objects_v2(
            Bucket=BUCKET, Prefix="deID/out/").get("KeyCount", 0) > 0


# ───────────────────────────────────────────────────────────────────────────
#: What ``cli.py`` re-exported from 4f until 7k, so the tests written in
#: Phase 0b could keep calling ``cli._list_s3_objects`` against code that had
#: moved. The move was the point; the aliases were the scaffolding that let it
#: be proved behaviour-preserving, and they outlived their proof.
RETIRED_CLI_ALIASES = (
    ("_is_dicom_file", "discovery", "is_dicom_file"),
    ("_is_archive_file", "discovery", "is_archive_file"),
    ("_discover_local_files", "discovery", "discover_local_files"),
    ("_list_s3_objects", "discovery", "list_s3_objects"),
    ("_apply_filters_and_selection", "discovery", "apply_filters_and_selection"),
    ("_output_relative_key", "processing", "output_relative_key"),
    ("_process_s3_loose", "processing", "process_s3_loose"),
    ("_process_s3_archive", "processing", "process_s3_archive"),
    ("_process_local_dicom", "processing", "process_local_dicom"),
    ("_process_local_archive", "processing", "process_local_archive"),
    ("_export_csv", "export", "export_csv"),
)


class TestTheCliIsOnlyASurface:
    """7k. ``cli.py`` holds option declarations and dispatch, nothing else.

    Phase 4f moved eleven helpers into ``deid_lab.runner`` and kept them bound
    to their old private names here, so Phase 0b's 58 contract tests ran
    **completely unchanged** against the relocated code -- which is the
    evidence that the move preserved behaviour. That evidence has been in the
    history for three phases; what the aliases did after that was let 52 test
    call sites keep addressing library functions through a command-line
    module.

    ⚠️ **They were re-exports, not wrappers, and no test ever patched one.**
    So retiring them is a rename at the call sites and nothing else -- checked
    before doing it, because an alias used as a ``monkeypatch`` target would
    have made this a behaviour change: patching ``cli._list_s3_objects`` does
    not affect a caller that reached ``discovery.list_s3_objects`` directly.
    """

    @pytest.mark.parametrize("alias,module,_name", RETIRED_CLI_ALIASES,
                             ids=[a for a, _, _ in RETIRED_CLI_ALIASES])
    def test_the_alias_is_gone(self, alias, module, _name):
        from deid_lab import cli

        assert not hasattr(cli, alias), (
            f"cli.{alias} is back. It belongs to deid_lab.runner.{module}; "
            f"reaching it through the CLI is what 7k removed."
        )

    @pytest.mark.parametrize("_alias,module,name", RETIRED_CLI_ALIASES,
                             ids=[n for _, _, n in RETIRED_CLI_ALIASES])
    def test_the_library_function_is_still_there(self, _alias, module, name):
        """The other half. "Gone from cli" must not become "gone".

        ⚠️ **Redundant today, and kept deliberately.** A mutation replacing
        this body with ``assert True`` **survived**: every one of the eleven
        has an in-library caller the suite exercises, so deleting one breaks
        something else first. Three of them -- ``is_dicom_file``,
        ``is_archive_file`` and ``process_local_dicom`` -- have no direct call
        site in ``tests/`` at all and are reached only through
        ``discover_local_files`` and the runner, which is exactly as true
        before 7k as after it: their only previous mention was the alias
        identity assertion this replaced.

        It stays because it is what makes the assertion above mean something.
        ``test_the_alias_is_gone`` passes just as happily if the function was
        deleted outright, and "the coupling is gone because the feature is"
        is not the outcome 7k wanted.
        """
        import importlib

        assert callable(getattr(
            importlib.import_module(f"deid_lab.runner.{module}"), name))

    def test_the_cli_defines_none_of_them(self):
        """A re-added definition, rather than a re-added alias, is as bad."""
        import ast
        import inspect

        from deid_lab import cli

        tree = ast.parse(inspect.getsource(cli))
        defined = {n.name for n in tree.body if isinstance(n, ast.FunctionDef)}
        retired = {a for a, _, _ in RETIRED_CLI_ALIASES}
        assert not (defined & retired), f"redefined in cli.py: {defined & retired}"

    def test_no_test_reaches_a_private_name_on_the_cli(self):
        """The reason the aliases survived: 52 call sites addressed them.

        A new test written against ``cli._something`` would recreate the
        coupling one line at a time, and each line looks harmless.

        ⚠️ **By AST, not by grep.** The first version searched the text and
        found three hits in this very class -- the docstrings above, which
        name the retired aliases in order to explain them. A guard that
        cannot be described without tripping itself is a guard nobody keeps.
        """
        import ast
        import pathlib

        offenders = []
        for path in sorted(pathlib.Path(__file__).resolve().parent
                           .glob("test_*.py")):
            tree = ast.parse(path.read_text(encoding="utf-8"))
            for node in ast.walk(tree):
                if (isinstance(node, ast.Attribute)
                        and isinstance(node.value, ast.Name)
                        and node.value.id in ("cli", "cli_mod")
                        and node.attr.startswith("_")):
                    offenders.append(f"{path.name}:{node.lineno} "
                                     f"{node.value.id}.{node.attr}")
        assert not offenders, (
            f"reaching into the CLI's privates at {offenders}; call the "
            f"library function instead"
        )

    def test_the_cli_reports_an_empty_selection_and_stops(self, recipe,
                                                          tmp_path):
        """"Nothing to process" is a distinct outcome from a failed run.

        Without the guard the run proceeds to a zero-unit loop, prints a
        success summary and exits 0 -- which reads as "4000 files were fine".
        """
        from click.testing import CliRunner

        from deid_lab import cli

        (tmp_path / "in").mkdir()
        write_dataset(make_dataset(rows=8, cols=8), tmp_path / "in" / "a.dcm")

        result = CliRunner().invoke(cli.cli, [
            "scan", "--input", str(tmp_path / "in"), "--recipe", recipe,
            "--no-ocr", "--path-filter", "no-such-term",
        ])

        assert result.exit_code == 0
        assert "Nothing to process" in result.output
        assert "Processed" not in result.output, "it stopped before the run"

    def test_the_cli_echoes_the_skipped_count(self, recipe, s3, tmp_path, monkeypatch):
        """Reported, never silent -- the difference between an empty prefix
        and 4000 unrecognised names."""
        from click.testing import CliRunner

        from deid_lab import cli

        monkeypatch.chdir(tmp_path)     # scan writes detected_text_<run_id>.csv here (7-2)
        s3.put_object(Bucket=BUCKET, Key=PREFIX + "a.dcm", Body=dicom_bytes())
        s3.put_object(Bucket=BUCKET, Key=PREFIX + "notes.txt", Body=b"text")
        s3.put_object(Bucket=BUCKET, Key=PREFIX + "more.txt", Body=b"text")

        result = CliRunner().invoke(cli.cli, [
            "scan", "--input", f"s3://{BUCKET}/{PREFIX}", "--recipe", recipe,
            "--no-ocr", "--aws-access-key-id", "t",
            "--aws-secret-access-key", "t",
        ])

        assert "Skipped 2 non-DICOM files" in result.output

    def test_the_cli_echoes_what_the_path_filter_matched(self, recipe, s3, tmp_path,
                                                          monkeypatch):
        """#35: --path-filter is applied at listing, so "Found N" counts only
        matching keys -- the narrowing has to be said, or a filter that
        matched the wrong patients reads as a small prefix."""
        from click.testing import CliRunner

        from deid_lab import cli

        monkeypatch.chdir(tmp_path)     # scan writes detected_text_<run_id>.csv here (7-2)
        for name in ("p1/a.dcm", "p2/b.dcm", "p3/c.dcm"):
            s3.put_object(Bucket=BUCKET, Key=PREFIX + name, Body=dicom_bytes())

        result = CliRunner().invoke(cli.cli, [
            "scan", "--input", f"s3://{BUCKET}/{PREFIX}", "--recipe", recipe,
            "--no-ocr", "--aws-access-key-id", "t",
            "--aws-secret-access-key", "t", "--path-filter", "/p2/",
        ])

        assert "--path-filter matched 1 of 3 listed" in result.output
        assert "Found 1 loose DICOM" in result.output

    def test_the_library_does_not_import_the_cli(self):
        """The direction of the dependency is the point of the move."""
        from pathlib import Path

        package = Path(__file__).parent.parent / "deid_lab"
        offenders = []
        for path in package.rglob("*.py"):
            if path.name == "cli.py" or "__pycache__" in str(path):
                continue
            if "from deid_lab.cli" in path.read_text(encoding="utf-8"):
                offenders.append(str(path.relative_to(package)))

        assert not offenders, offenders


def _cfg(recipe, input_path, output, mode="redact"):
    return RunConfig(recipe_path=recipe, input_path=input_path or "",
                     output=output, mode=mode, enable_ocr=False,
                     allow_overwrite=True)
