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
class TestTheCliStillPointsAtTheseFunctions:
    """The aliases are load-bearing: Phase 0b's 58 tests call them by name."""

    def test_every_alias_is_the_library_function(self):
        from deid_lab import cli
        from deid_lab.runner import discovery, export, processing

        assert cli._is_dicom_file is discovery.is_dicom_file
        assert cli._is_archive_file is discovery.is_archive_file
        assert cli._discover_local_files is discovery.discover_local_files
        assert cli._list_s3_objects is discovery.list_s3_objects
        assert (cli._apply_filters_and_selection
                is discovery.apply_filters_and_selection)
        assert cli._output_relative_key is processing.output_relative_key
        assert cli._process_s3_loose is processing.process_s3_loose
        assert cli._process_s3_archive is processing.process_s3_archive
        assert cli._process_local_dicom is processing.process_local_dicom
        assert cli._process_local_archive is processing.process_local_archive
        assert cli._export_csv is export.export_csv

    def test_the_cli_no_longer_defines_them(self):
        """An alias shadowed by a re-added definition would be silent."""
        import ast
        import inspect

        from deid_lab import cli

        defined = {
            n.name for n in ast.parse(
                inspect.getsource(cli)).body
            if isinstance(n, ast.FunctionDef)
        }
        moved = {"_is_dicom_file", "_is_archive_file", "_discover_local_files",
                 "_list_s3_objects", "_apply_filters_and_selection",
                 "_output_relative_key", "_process_s3_loose",
                 "_process_s3_archive", "_process_local_dicom",
                 "_process_local_archive", "_export_csv"}

        assert not (defined & moved), f"redefined in cli.py: {defined & moved}"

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

    def test_the_cli_echoes_the_skipped_count(self, recipe, s3):
        """Reported, never silent -- the difference between an empty prefix
        and 4000 unrecognised names."""
        from click.testing import CliRunner

        from deid_lab import cli

        s3.put_object(Bucket=BUCKET, Key=PREFIX + "a.dcm", Body=dicom_bytes())
        s3.put_object(Bucket=BUCKET, Key=PREFIX + "notes.txt", Body=b"text")
        s3.put_object(Bucket=BUCKET, Key=PREFIX + "more.txt", Body=b"text")

        result = CliRunner().invoke(cli.cli, [
            "scan", "--input", f"s3://{BUCKET}/{PREFIX}", "--recipe", recipe,
            "--no-ocr", "--aws-access-key-id", "t",
            "--aws-secret-access-key", "t",
        ])

        assert "Skipped 2 non-DICOM files" in result.output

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
