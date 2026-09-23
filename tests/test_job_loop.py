"""``BatchPipeline._process_files_into`` -- the loop all three jobs run (5h).

Local archive, S3 archive and directory each wrote this out. The copies had
already drifted in **four** ways, all in how they handle audit logging:

  ============================  ==============================  ==============
  ..                            local archive                   S3 archive
  ============================  ==============================  ==============
  logger construction           ``AuditLogger(audit_dir or       ``... if
                                output_dir)`` -- always          audit_dir
                                                                 else None``
  per-file gate                 ``if audit_dir``                 ``if
                                                                 audit_logger``
  job logged at the end         no                               yes
  empty-archive message         "archive {path}"                 "S3 archive
                                                                 {uri}"
  ============================  ==============================  ==============

Three of the four are preserved; only the per-file gate is now shared, and it
means the same thing in both. The drift is the argument for the merge: two
copies of a loop that decides whether an audit record exists is two chances
for one surface to stop logging.

The loop itself is covered here. The three jobs end to end are covered by a
scratchpad differential over fourteen runs -- directory, ZIP and TAR, with and
without an audit directory, with and without a file that raises.
"""
from __future__ import annotations

import pathlib

import numpy as np
import pytest
from pydicom.dataset import Dataset, FileMetaDataset
from pydicom.uid import ExplicitVRLittleEndian

from deid_lab.pipeline.batch import BatchPipeline
from deid_lab.types import JobMetadata


def dataset_file(path, uid="1.2.3.4"):
    ds = Dataset()
    ds.file_meta = FileMetaDataset()
    ds.file_meta.MediaStorageSOPClassUID = "1.2.840.10008.5.1.4.1.1.7"
    ds.file_meta.MediaStorageSOPInstanceUID = uid
    ds.file_meta.TransferSyntaxUID = ExplicitVRLittleEndian
    ds.file_meta.ImplementationClassUID = "1.2.3.4"
    ds.SOPClassUID = "1.2.840.10008.5.1.4.1.1.7"
    ds.SOPInstanceUID = uid
    ds.StudyInstanceUID = "1.2.3.4.6"
    ds.SeriesInstanceUID = "1.2.3.4.7"
    ds.PatientID = "PT001234"
    ds.Modality = "US"
    ds.SamplesPerPixel = 1
    ds.PhotometricInterpretation = "MONOCHROME2"
    ds.BitsAllocated = ds.BitsStored = 8
    ds.HighBit = 7
    ds.PixelRepresentation = 0
    ds.Rows = ds.Columns = 8
    ds.PixelData = np.full((8, 8), 40, np.uint8).tobytes()
    path.parent.mkdir(parents=True, exist_ok=True)
    ds.save_as(str(path), enforce_file_format=True)
    return str(path)


def job_metadata():
    from datetime import datetime

    return JobMetadata(
        job_id="abc123", created_at=datetime.now(), recipe_path="r.dicom",
        input_dir="in", output_dir="out", status="running",
    )


class Events:
    def __init__(self):
        self.started = []
        self.done = []
        self.finished = []

    def on_discovery_complete(self, **kw):
        pass

    def on_run_start(self, **kw):
        self.started.append(kw.get("total"))

    def on_file_start(self, **kw):
        pass

    def on_file_done(self, **kw):
        self.done.append(kw.get("success"))

    def on_heartbeat(self, **kw):
        pass

    def on_finish(self, **kw):
        self.finished.append((kw.get("succeeded"), kw.get("failed")))


@pytest.fixture
def pipeline(tmp_path):
    recipe = tmp_path / "r.dicom"
    recipe.write_text("FORMAT dicom\n\n%header\n\nBLANK InstitutionName\n",
                      encoding="utf-8")
    return BatchPipeline(recipe_path=str(recipe), enable_ocr=False)


def run(pipeline, tmp_path, *, files, audit_logger=None, observer=None):
    from deid_lab.observer import resolve as resolve_observer

    job = job_metadata()
    pipeline._process_files_into(
        files, str(tmp_path / "in"), str(tmp_path / "out"), job,
        resolve_observer(observer, progress=False), audit_logger,
    )
    return job


class TestTallies:
    def test_successful_files_are_counted(self, pipeline, tmp_path):
        files = [dataset_file(tmp_path / "in" / f"f{i}.dcm", f"1.2.3.{i}")
                 for i in range(3)]

        job = run(pipeline, tmp_path, files=files)

        assert (job.processed_files, job.failed_files) == (3, 0)
        assert job.errors == []

    def test_a_file_that_raises_is_counted_failed_and_the_loop_continues(
        self, pipeline, tmp_path, monkeypatch
    ):
        """One malformed file must not abandon the rest of a job."""
        files = [dataset_file(tmp_path / "in" / f"f{i}.dcm", f"1.2.3.{i}")
                 for i in range(3)]
        real = pipeline._process_single_file

        def explode(path, *args, **kwargs):
            if path.endswith("f1.dcm"):
                raise OSError("disk went away")
            return real(path, *args, **kwargs)

        monkeypatch.setattr(pipeline, "_process_single_file", explode)

        job = run(pipeline, tmp_path, files=files)

        assert (job.processed_files, job.failed_files) == (2, 1)
        assert "disk went away" in " ".join(job.errors)

    def test_an_unsuccessful_audit_contributes_its_errors(
        self, pipeline, tmp_path, monkeypatch
    ):
        """Failure without an exception -- a skipped file, say -- still has to
        reach ``job.errors``, or a report says "1 failed" and nothing else."""
        from deid_lab.types import FileAuditLog

        files = [dataset_file(tmp_path / "in" / "f.dcm")]

        def skipped(path, *args, **kwargs):
            audit = FileAuditLog(file_path=path, file_type="dicom",
                                 input_hash="0")
            audit.success = False
            audit.errors = ["Skipped: PatientID not found in lookup table"]
            return audit

        monkeypatch.setattr(pipeline, "_process_single_file", skipped)

        job = run(pipeline, tmp_path, files=files)

        assert (job.processed_files, job.failed_files) == (0, 1)
        assert job.errors == ["Skipped: PatientID not found in lookup table"]


class TestObserverEvents:
    def test_one_done_event_per_file_carrying_its_outcome(
        self, pipeline, tmp_path, monkeypatch
    ):
        files = [dataset_file(tmp_path / "in" / f"f{i}.dcm", f"1.2.3.{i}")
                 for i in range(3)]
        real = pipeline._process_single_file
        monkeypatch.setattr(
            pipeline, "_process_single_file",
            lambda p, *a, **k: (_ for _ in ()).throw(OSError("no"))
            if p.endswith("f2.dcm") else real(p, *a, **k))
        events = Events()

        run(pipeline, tmp_path, files=files, observer=events)

        assert events.started == [3]
        assert events.done == [True, True, False]
        assert events.finished == [(2, 1)]

    def test_finish_fires_even_when_the_loop_dies(
        self, pipeline, tmp_path, monkeypatch
    ):
        """``progress.finish()`` is in a ``finally``.

        Without it a run that dies leaves a progress bar that never completes
        -- and in the notebook, an HTML element that never resolves.
        """
        files = [dataset_file(tmp_path / "in" / "f.dcm")]
        events = Events()

        from deid_lab.observer import RunProgress

        original = RunProgress.done

        def boom(self, success=True):
            raise KeyboardInterrupt("user gave up")

        monkeypatch.setattr(RunProgress, "done", boom)

        with pytest.raises(KeyboardInterrupt):
            run(pipeline, tmp_path, files=files, observer=events)

        monkeypatch.setattr(RunProgress, "done", original)
        assert events.finished, "finish() did not fire on the way out"


class TestAuditLogging:
    def test_none_means_no_per_file_logging(self, pipeline, tmp_path):
        """The local archive job passes None when there is no audit dir,
        having nonetheless constructed a logger -- see its comment."""
        files = [dataset_file(tmp_path / "in" / "f.dcm")]

        job = run(pipeline, tmp_path, files=files, audit_logger=None)

        assert job.processed_files == 1
        assert not (tmp_path / "out" / "audit.jsonl").exists()

    def test_a_logger_receives_one_record_per_file(self, pipeline, tmp_path):
        from deid_lab.audit.logger import AuditLogger

        files = [dataset_file(tmp_path / "in" / f"f{i}.dcm", f"1.2.3.{i}")
                 for i in range(3)]
        audit_dir = tmp_path / "audit"

        run(pipeline, tmp_path, files=files,
            audit_logger=AuditLogger(str(audit_dir)))

        lines = (audit_dir / "audit.jsonl").read_text(
            encoding="utf-8").strip().splitlines()
        assert len(lines) == 3

    def test_a_failing_file_is_still_logged(
        self, pipeline, tmp_path, monkeypatch
    ):
        """A skipped file is exactly what an audit reader is looking for."""
        from deid_lab.audit.logger import AuditLogger
        from deid_lab.types import FileAuditLog

        files = [dataset_file(tmp_path / "in" / "f.dcm")]

        def skipped(path, *args, **kwargs):
            audit = FileAuditLog(file_path=path, file_type="dicom",
                                 input_hash="0")
            audit.success = False
            audit.errors = ["Skipped"]
            return audit

        monkeypatch.setattr(pipeline, "_process_single_file", skipped)
        audit_dir = tmp_path / "audit"

        run(pipeline, tmp_path, files=files,
            audit_logger=AuditLogger(str(audit_dir)))

        assert (audit_dir / "audit.jsonl").read_text(encoding="utf-8").strip()


class TestNoJobWritesTheLoopItself:
    """A reintroduced copy behaves identically until it drifts -- which is
    what happened to the four differences this merge found."""

    def test_only_the_shared_helper_calls_process_single_file(self):
        import ast
        import pathlib

        from deid_lab.pipeline import batch

        tree = ast.parse(
            pathlib.Path(batch.__file__).read_text(encoding="utf-8"))
        callers = []
        for node in ast.walk(tree):
            if not isinstance(node, ast.FunctionDef):
                continue
            for inner in ast.walk(node):
                if (isinstance(inner, ast.Call)
                        and isinstance(inner.func, ast.Attribute)
                        and inner.func.attr == "_process_single_file"):
                    callers.append(node.name)

        assert callers == ["_process_files_into"], (
            f"a job grew its own processing loop again: {callers}"
        )


# ───────────────────────────────────────────────────────────────────────────
# The three call sites
# ───────────────────────────────────────────────────────────────────────────
def seeded_input(tmp_path, count=2):
    for index in range(count):
        dataset_file(tmp_path / "in" / "PT001234" / f"f{index}.dcm",
                     f"1.2.3.{index}")
    return str(tmp_path / "in")


def zipped(tmp_path, count=2):
    import zipfile

    source = seeded_input(tmp_path, count)
    archive = tmp_path / "in.zip"
    with zipfile.ZipFile(archive, "w") as zf:
        for path in sorted(pathlib.Path(source).rglob("*.dcm")):
            zf.write(path, str(path.relative_to(source)))
    return str(archive)


class TestTheDirectoryJob:
    """5h's mutations found this layer almost untested: 9 of 13 survived, and
    only twelve tests in the suite touched any job method at all."""

    def test_output_lands_relative_to_the_input_root(self, pipeline, tmp_path):
        """Passing the wrong root here is bug #4's shape: every file
        flattens into one directory, and two patients sharing a filename
        leave one object while the run reports success."""
        source = seeded_input(tmp_path)
        out = tmp_path / "out"

        job = pipeline._run_directory_job(source, str(out), None, None)

        assert job.processed_files == 2
        written = sorted(p.relative_to(out).as_posix()
                         for p in out.rglob("*.dcm"))
        assert written == ["PT001234/f0.dcm", "PT001234/f1.dcm"], (
            "the patient folder was not preserved"
        )

    def test_failures_are_tallied_and_reported(self, pipeline, tmp_path,
                                               monkeypatch):
        source = seeded_input(tmp_path)
        real = pipeline._process_single_file
        monkeypatch.setattr(
            pipeline, "_process_single_file",
            lambda p, *a, **k: (_ for _ in ()).throw(OSError("bad sector"))
            if p.endswith("f1.dcm") else real(p, *a, **k))

        job = pipeline._run_directory_job(source, str(tmp_path / "out"),
                                          None, None)

        assert (job.processed_files, job.failed_files) == (1, 1)
        assert any("bad sector" in e for e in job.errors)

    def test_it_writes_an_audit_record_per_file(self, pipeline, tmp_path):
        """The directory job always logs -- it defaults audit_dir itself."""
        source = seeded_input(tmp_path)
        out = tmp_path / "out"

        pipeline._run_directory_job(source, str(out), None, None)

        lines = (out / "audit" / "audit.jsonl").read_text(
            encoding="utf-8").strip().splitlines()
        assert len(lines) == 2


class TestTheLocalArchiveJob:
    def test_it_logs_per_file_when_given_an_audit_directory(
        self, pipeline, tmp_path
    ):
        archive = zipped(tmp_path)
        audit_dir = tmp_path / "audit"

        job = pipeline._run_archive_job(
            archive, str(tmp_path / "out.zip"), str(audit_dir), None)

        assert job.processed_files == 2
        lines = (audit_dir / "audit.jsonl").read_text(
            encoding="utf-8").strip().splitlines()
        assert len(lines) == 2

    def test_it_logs_nothing_without_an_audit_directory(
        self, pipeline, tmp_path
    ):
        """⚠️ It still *constructs* an AuditLogger, whose ``__init__`` does
        ``mkdir``. Preserved in 5h rather than tidied; what must not happen is
        records being written."""
        archive = zipped(tmp_path)

        job = pipeline._run_archive_job(
            archive, str(tmp_path / "out.zip"), None, None)

        assert job.processed_files == 2
        assert not list(tmp_path.rglob("audit.jsonl"))

    def test_a_failing_member_does_not_abandon_the_archive(
        self, pipeline, tmp_path, monkeypatch
    ):
        archive = zipped(tmp_path, count=3)
        real = pipeline._process_single_file
        monkeypatch.setattr(
            pipeline, "_process_single_file",
            lambda p, *a, **k: (_ for _ in ()).throw(OSError("nope"))
            if p.endswith("f1.dcm") else real(p, *a, **k))

        job = pipeline._run_archive_job(
            archive, str(tmp_path / "out.zip"), None, None)

        assert (job.processed_files, job.failed_files) == (2, 1)
        assert job.status == "completed", "one bad member failed the job"


class TestProgressLabelling:
    def test_the_label_names_the_job(self, pipeline, tmp_path):
        """``Job {id}`` is what distinguishes concurrent bars and what a log
        reader correlates against ``job.json``."""
        seen = []

        class Labels:
            def on_discovery_complete(self, **kw):
                pass

            def on_run_start(self, **kw):
                seen.append(kw.get("label"))

            def on_file_start(self, **kw):
                pass

            def on_file_done(self, **kw):
                pass

            def on_heartbeat(self, **kw):
                pass

            def on_finish(self, **kw):
                pass

        source = seeded_input(tmp_path)
        job = pipeline._run_directory_job(source, str(tmp_path / "out"),
                                          None, Labels())

        assert seen == [f"Job {job.job_id}"]


class TestNothingExtraShipsInTheOutputArchive:
    """⚠️ The archive job's ``output_dir`` **is** what gets packed.

    So anything written there travels to the recipient. A mutation passing the
    audit logger unconditionally -- rather than only when an audit directory
    was asked for -- put ``audit.jsonl`` inside the output ZIP, and that file
    carries ``detected_pii``: the actual burned-in text that was found, which
    is the PHI the run exists to remove.

    The first version of this test asserted on ``tmp_path`` and missed it
    entirely, because the extraction directory is a temp dir that is deleted
    after packing. **Assert on the archive, not on the filesystem.**
    """

    def test_only_dicom_files_are_packed(self, pipeline, tmp_path):
        import zipfile

        archive = zipped(tmp_path, count=2)

        pipeline._run_archive_job(
            archive, str(tmp_path / "out.zip"), None, None)

        with zipfile.ZipFile(tmp_path / "out.zip") as zf:
            names = sorted(zf.namelist())
        assert names == ["PT001234/f0.dcm", "PT001234/f1.dcm"], (
            f"something other than the de-identified files was packed: {names}"
        )

    def test_an_audit_directory_does_not_put_records_in_the_archive(
        self, pipeline, tmp_path
    ):
        """Asking for audit logs must write them *beside* the archive."""
        import zipfile

        archive = zipped(tmp_path, count=2)
        audit_dir = tmp_path / "audit"

        pipeline._run_archive_job(
            archive, str(tmp_path / "out.zip"), str(audit_dir), None)

        with zipfile.ZipFile(tmp_path / "out.zip") as zf:
            names = sorted(zf.namelist())
        assert names == ["PT001234/f0.dcm", "PT001234/f1.dcm"]
        assert (audit_dir / "audit.jsonl").exists(), "records went nowhere"


# ───────────────────────────────────────────────────────────────────────────
# The S3 archive job
# ───────────────────────────────────────────────────────────────────────────
@pytest.fixture(scope="module")
def _mocked_aws():
    """moto once per module -- entering it costs 1-4 s for botocore's models.

    Same arrangement as ``test_s3_discovery.py``; the per-test fixture below
    recreates the bucket, so isolation is unaffected.
    """
    from moto import mock_aws

    with mock_aws():
        yield


@pytest.fixture
def s3_bucket(_mocked_aws):
    import boto3

    client = boto3.client("s3", region_name="us-east-1")
    try:
        listing = client.list_objects_v2(Bucket="deid-jobs")
        keys = [{"Key": o["Key"]} for o in listing.get("Contents", [])]
        if keys:
            client.delete_objects(Bucket="deid-jobs",
                                  Delete={"Objects": keys})
        client.delete_bucket(Bucket="deid-jobs")
    except client.exceptions.NoSuchBucket:
        pass
    client.create_bucket(Bucket="deid-jobs")
    return client


class TestTheS3ArchiveJob:
    """⚠️ Before these, ``_run_s3_archive_job`` had **no end-to-end test**.

    Two mutations that stop it logging -- per file, and the job record --
    survived the whole suite. It is the third of the three job types and the
    only one whose audit behaviour nothing checked.
    """

    def _upload(self, client, tmp_path, count=2):
        import tarfile

        source = seeded_input(tmp_path, count)
        archive = tmp_path / "in.tar.gz"
        with tarfile.open(archive, "w:gz") as tf:
            tf.add(source, arcname=".")
        client.upload_file(str(archive), "deid-jobs", "in/in.tar.gz")
        return "s3://deid-jobs/in/in.tar.gz", "s3://deid-jobs/out/out.tar.gz"

    def _pipeline(self, tmp_path):
        recipe = tmp_path / "r.dicom"
        recipe.write_text(
            "FORMAT dicom\n\n%header\n\nBLANK InstitutionName\n",
            encoding="utf-8")
        return BatchPipeline(recipe_path=str(recipe), enable_ocr=False,
                             aws_region="us-east-1")

    def test_it_processes_every_member_and_uploads_the_result(
        self, s3_bucket, tmp_path
    ):
        src, dst = self._upload(s3_bucket, tmp_path)

        job = self._pipeline(tmp_path)._run_s3_archive_job(src, dst, None, None)

        assert job.status == "completed"
        assert job.total_files == 2
        listing = s3_bucket.list_objects_v2(Bucket="deid-jobs", Prefix="out/")
        assert [o["Key"] for o in listing.get("Contents", [])] == [
            "out/out.tar.gz"
        ]

    def test_it_logs_one_audit_record_per_file(self, s3_bucket, tmp_path):
        """The first of the two surviving mutations: stop building the logger
        and nothing in the suite noticed."""
        src, dst = self._upload(s3_bucket, tmp_path)
        audit_dir = tmp_path / "audit"

        self._pipeline(tmp_path)._run_s3_archive_job(
            src, dst, str(audit_dir), None)

        lines = (audit_dir / "audit.jsonl").read_text(
            encoding="utf-8").strip().splitlines()
        assert len(lines) == 2

    def test_it_logs_the_job_record_too(self, s3_bucket, tmp_path):
        """The second. Unlike the local archive job, the S3 one writes a job
        record from inside its callback -- a real difference between the two,
        preserved by 5h."""
        src, dst = self._upload(s3_bucket, tmp_path)
        audit_dir = tmp_path / "audit"

        self._pipeline(tmp_path)._run_s3_archive_job(
            src, dst, str(audit_dir), None)

        assert (audit_dir / "job.json").exists(), "no job record was written"

    def test_it_logs_nothing_without_an_audit_directory(
        self, s3_bucket, tmp_path
    ):
        src, dst = self._upload(s3_bucket, tmp_path)

        job = self._pipeline(tmp_path)._run_s3_archive_job(src, dst, None, None)

        assert job.status == "completed"
        assert not list(tmp_path.rglob("audit.jsonl"))
        assert not list(tmp_path.rglob("job.json"))
