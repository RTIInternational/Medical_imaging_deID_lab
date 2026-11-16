"""Steps 2 and 3 -- a run's audit files are named after the run, and merged.

``AuditLogger`` wrote ``audit.jsonl`` and ``job.json`` by those exact names.
The first appended, so several runs into one directory interleaved into one
file with nothing to say where one ended. The second opened with mode ``w``,
so **a second run silently overwrote the first's job record** while its
per-file records piled up underneath: a directory holding two runs described
one of them, and the description did not match the records beside it.

⚠️ **Writer and readers land together, and that is not tidiness.** All three
readers opened ``audit.jsonl`` by exact name and *warn-and-return* when it is
missing. Stamping the writer without them would have produced an empty report
and exit 0 -- the same silent-success shape as defects #24 and #27, arriving
through the fix for #27.

The cases that matter are the ones a single-run directory cannot show: two
runs in one directory, and a directory written before any of this existed.
"""
from __future__ import annotations

import csv
import json
import pathlib
from datetime import datetime

import pytest

from conftest import (audit_records, job_records, make_dataset,
                      write_dataset)
from deid_lab.audit.logger import AUDIT_NAME, AuditLogger, ReportGenerator, audit_files
from deid_lab.types import FileAuditLog, JobMetadata
from deid_lab.utils.run_stamp import new_run_id, run_id_of, stamped


def an_audit(path="a.dcm", success=True, **kw):
    return FileAuditLog(file_path=path, file_type="dicom", input_hash="h",
                        success=success, **kw)


def a_job(run_id, **kw):
    return JobMetadata(job_id=run_id, created_at=datetime.now(),
                       recipe_path="r.dicom", input_dir="in", output_dir="out",
                       status="completed", **kw)


def write_run(directory, run_id, names):
    log = AuditLogger(str(directory), run_id=run_id)
    for name in names:
        log.log_file(an_audit(name))
    log.log_job(a_job(run_id, total_files=len(names),
                      processed_files=len(names)))
    return log


# ───────────────────────────────────────────────────────────────────────────
class TestOneRunOnePairOfFiles:
    def test_the_files_are_named_after_the_run(self, tmp_path):
        run_id = new_run_id()
        log = write_run(tmp_path, run_id, ["a.dcm"])

        assert log.audit_path.name == stamped(run_id, "audit.jsonl")
        assert log.job_path.name == stamped(run_id, "job.json")
        assert log.audit_path.exists() and log.job_path.exists()

    def test_a_run_id_is_generated_when_none_is_given(self, tmp_path):
        log = AuditLogger(str(tmp_path))

        assert run_id_of(log.audit_path) == log.run_id

    def test_the_stamp_is_settled_once_not_per_write(self, tmp_path):
        """⚠️ The failure this shape exists to prevent.

        ``log_file`` is called once per DICOM. A stamp computed there would
        put every record in its own file and the audit would be one line each.
        """
        log = AuditLogger(str(tmp_path))
        for name in ("a.dcm", "b.dcm", "c.dcm"):
            log.log_file(an_audit(name))

        assert len(audit_files(tmp_path)) == 1
        assert len(audit_records(tmp_path)) == 3


class TestTwoRunsInOneDirectory:
    """The case the old naming could not represent."""

    def _two(self, tmp_path):
        first = new_run_id(datetime(2026, 9, 27, 9, 0, 0))
        second = new_run_id(datetime(2026, 9, 27, 10, 0, 0))
        write_run(tmp_path, first, ["a.dcm", "b.dcm"])
        write_run(tmp_path, second, ["c.dcm"])
        return first, second

    def test_neither_run_overwrites_the_other(self, tmp_path):
        self._two(tmp_path)

        assert len(audit_files(tmp_path)) == 2
        assert len(audit_records(tmp_path)) == 3

    def test_both_job_records_survive(self, tmp_path):
        """The regression. ``job.json`` opened with mode ``w``."""
        first, second = self._two(tmp_path)

        ids = {record["job_id"] for record in job_records(tmp_path)}
        assert ids == {first, second}

    def test_the_report_merges_them(self, tmp_path):
        self._two(tmp_path)
        out = tmp_path / "report.csv"

        ReportGenerator(str(tmp_path)).generate_csv_report(str(out))

        rows = list(csv.DictReader(out.open(encoding="utf-8")))
        assert len(rows) == 3

    def test_every_row_says_which_run_produced_it(self, tmp_path):
        """Without this a merged report is a pile of rows from nowhere."""
        first, second = self._two(tmp_path)
        out = tmp_path / "report.csv"

        ReportGenerator(str(tmp_path)).generate_csv_report(str(out))

        rows = list(csv.DictReader(out.open(encoding="utf-8")))
        by_run = {}
        for row in rows:
            by_run.setdefault(row["run_id"], []).append(row["file_path"])
        assert by_run == {first: ["a.dcm", "b.dcm"], second: ["c.dcm"]}

    def test_the_summary_counts_the_runs(self, tmp_path):
        """"3 files" and "two runs totalling 3 files" are different answers."""
        self._two(tmp_path)

        summary = ReportGenerator(str(tmp_path)).generate_summary()

        assert summary["runs"] == 2
        assert summary["total_files"] == 3

    def test_runs_are_read_oldest_first(self, tmp_path):
        first, second = self._two(tmp_path)

        got = [run_id_of(p) for p in audit_files(tmp_path)]

        assert got == [first, second], "filenames sort, so runs read in order"


class TestADirectoryWrittenBeforeAnyOfThis:
    """Audit directories on the secure machine have a bare ``audit.jsonl``.

    A reader that only understood stamped names would report nothing over
    them and exit 0 -- discovered on real data, which is the worst place.
    """

    def _legacy(self, tmp_path, names=("old.dcm",)):
        (tmp_path / AUDIT_NAME).write_text(
            "".join(json.dumps({"file_path": n, "file_type": "dicom",
                                "success": True}) + "\n" for n in names),
            encoding="utf-8")

    def test_it_is_found(self, tmp_path):
        self._legacy(tmp_path)

        assert [p.name for p in audit_files(tmp_path)] == [AUDIT_NAME]

    def test_it_still_reports(self, tmp_path):
        self._legacy(tmp_path)
        out = tmp_path / "report.csv"

        ReportGenerator(str(tmp_path)).generate_csv_report(str(out))

        rows = list(csv.DictReader(out.open(encoding="utf-8")))
        assert [row["file_path"] for row in rows] == ["old.dcm"]

    def test_its_rows_carry_an_empty_run_id(self, tmp_path):
        """Empty, not absent: the column exists and says "before runs were
        named", which is different from any real run id."""
        self._legacy(tmp_path)
        out = tmp_path / "report.csv"

        ReportGenerator(str(tmp_path)).generate_csv_report(str(out))

        row = next(csv.DictReader(out.open(encoding="utf-8")))
        assert row["run_id"] == ""

    def test_it_merges_with_a_stamped_run(self, tmp_path):
        """A directory someone kept using after upgrading."""
        self._legacy(tmp_path)
        run_id = new_run_id()
        write_run(tmp_path, run_id, ["new.dcm"])
        out = tmp_path / "report.csv"

        ReportGenerator(str(tmp_path)).generate_csv_report(str(out))

        rows = list(csv.DictReader(out.open(encoding="utf-8")))
        assert [(r["run_id"], r["file_path"]) for r in rows] == [
            ("", "old.dcm"), (run_id, "new.dcm")], (
            "unstamped first: it carries no time, so it cannot be ordered "
            "against the others, and sorting it last would be misleading"
        )

    def test_the_summary_counts_it_as_a_run(self, tmp_path):
        self._legacy(tmp_path)
        write_run(tmp_path, new_run_id(), ["new.dcm"])

        summary = ReportGenerator(str(tmp_path)).generate_summary()

        assert summary["runs"] == 2 and summary["total_files"] == 2


class TestAnEmptyOrBrokenDirectory:
    def test_no_audit_files_reports_nothing_and_does_not_raise(self, tmp_path):
        out = tmp_path / "report.csv"

        ReportGenerator(str(tmp_path)).generate_csv_report(str(out))

        assert not out.exists()
        assert ReportGenerator(str(tmp_path)).generate_summary()["runs"] == 0

    @pytest.mark.parametrize("kind", ["missing", "a file"])
    def test_a_path_that_is_not_a_directory_is_not_an_error(self, tmp_path,
                                                            kind):
        """⚠️ The ``is_dir`` guard is **provably redundant** and a mutation
        removing it survives: measured, ``Path.glob`` returns an empty list
        for both of these rather than raising.

        Pinned anyway, because that tolerance is a CPython implementation
        detail -- the glob internals were rewritten in 3.13 -- so the
        *behaviour* is what this asserts, not the guard.
        """
        target = tmp_path / "nope"
        if kind == "a file":
            target.write_text("not a directory", encoding="utf-8")

        assert audit_files(target) == []

    def test_one_broken_file_does_not_cost_the_others(self, tmp_path):
        """⚠️ Each file is read in its own ``try``.

        Wrapping the whole walk would throw away thirty-nine good runs
        because of one truncated line in the fortieth.
        """
        write_run(tmp_path, new_run_id(datetime(2026, 9, 27, 9, 0, 0)),
                  ["good.dcm"])
        (tmp_path / stamped(new_run_id(datetime(2026, 9, 27, 10, 0, 0)),
                            AUDIT_NAME)).write_text(
            "{not json at all\n", encoding="utf-8")

        rows = list(ReportGenerator(str(tmp_path)).entries())

        assert [row["file_path"] for _run, row in rows] == ["good.dcm"]


class TestOneRunNamesEverythingAlike:
    """Step 4. The point of the exercise, and nothing else checks it.

    Before this, a run's files carried three unrelated identities: the debug
    log a ``strftime`` computed in ``_setup_structured_logging``, the report a
    ``uuid4`` minted in ``batch.py``, and the audit nothing at all. So there
    was no string that found everything one invocation wrote.
    """

    def _run(self, tmp_path, extra=()):
        from click.testing import CliRunner

        from deid_lab import cli

        recipe = tmp_path / "r.dicom"
        recipe.write_text("FORMAT dicom\n\n%header\n\nBLANK InstitutionName\n",
                          encoding="utf-8")
        source = tmp_path / "in"
        source.mkdir(exist_ok=True)     # called twice by the two-run test
        ds = make_dataset(rows=16, cols=16)
        ds.InstitutionName = "SOMEWHERE GENERAL"
        write_dataset(ds, source / "a.dcm")

        # In a folder of its own: with no --pii-output, scan writes
        # detected_text_<run_id>.csv to the working directory (7-2).
        runner = CliRunner()
        with runner.isolated_filesystem(temp_dir=tmp_path):
            result = runner.invoke(cli.cli, [
                "scan", "--recipe", str(recipe), "--input", str(source),
                "--no-ocr",
                "--audit", str(tmp_path / "audit"),
                "--log-dir", str(tmp_path / "logs"),
                *extra,
            ])
        assert result.exit_code == 0, result.output
        return result

    def test_the_log_and_the_audit_share_one_run_id(self, tmp_path):
        self._run(tmp_path)

        audit = run_id_of(audit_files(tmp_path / "audit")[0])
        logs = list((tmp_path / "logs").glob("*_debug.log"))
        assert len(logs) == 1
        # ``scan_<run_id>_debug.log`` -- the mode leads, so strip it before
        # parsing rather than assuming the id is at position zero.
        assert audit and logs[0].name == f"scan_{audit}_debug.log"

    def test_the_job_record_carries_the_same_id_as_its_filename(self, tmp_path):
        """The file and the record inside it cannot disagree."""
        self._run(tmp_path)

        record, = job_records(tmp_path / "audit")
        path, = (tmp_path / "audit").glob("*job.json")
        assert record["job_id"] == run_id_of(path)

    def test_the_audit_pair_shares_one_id(self, tmp_path):
        self._run(tmp_path)

        audit, = (tmp_path / "audit").glob("*audit.jsonl")
        job, = (tmp_path / "audit").glob("*job.json")
        assert run_id_of(audit) == run_id_of(job)

    def test_two_invocations_share_nothing(self, tmp_path):
        """Two runs into one directory must be two of everything."""
        self._run(tmp_path)
        self._run(tmp_path)

        assert len(audit_files(tmp_path / "audit")) == 2
        assert len(job_records(tmp_path / "audit")) == 2
        assert len(list((tmp_path / "logs").glob("*_debug.log"))) == 2


class TestARunnerUsedTwice:
    """Two ``run()`` calls are two runs -- unless the caller says otherwise.

    Caching the first logger would make the second call append to the first's
    file and overwrite its job record, which is the defect this whole change
    removes. An injected ``run_id`` is the caller declaring them one run.
    """

    def _runner(self, tmp_path, **kw):
        from deid_lab.observer import NullObserver
        from deid_lab.runner import RunConfig
        from deid_lab.runner.runner import DeidRunner

        recipe = tmp_path / "r.dicom"
        recipe.write_text("FORMAT dicom\n\n%header\n\nBLANK InstitutionName\n",
                          encoding="utf-8")
        source = tmp_path / "in"
        source.mkdir()
        write_dataset(make_dataset(rows=16, cols=16), source / "a.dcm")

        cfg = RunConfig(recipe_path=str(recipe), input_path=str(source),
                        output=str(tmp_path / "out"), mode="redact",
                        enable_ocr=False, audit=str(tmp_path / "audit"))
        return DeidRunner(cfg, observer=NullObserver(), **kw)

    def test_two_runs_write_two_audits(self, tmp_path):
        runner = self._runner(tmp_path)

        runner.run()
        runner.run()

        assert len(audit_files(tmp_path / "audit")) == 2
        assert len(job_records(tmp_path / "audit")) == 2

    def test_an_injected_run_id_makes_them_one(self, tmp_path):
        run_id = new_run_id()
        runner = self._runner(tmp_path, run_id=run_id)

        runner.run()
        runner.run()

        files = audit_files(tmp_path / "audit")
        assert len(files) == 1 and run_id_of(files[0]) == run_id
        assert len(audit_records(tmp_path / "audit")) == 2

    def test_audit_log_reports_the_run_that_just_ran(self, tmp_path):
        runner = self._runner(tmp_path)
        runner.run()
        first = runner.audit_log.audit_path

        runner.run()

        assert runner.audit_log.audit_path != first, (
            "audit_log must follow the latest run, or the CLI prints a stale "
            "path"
        )


class TestEveryArtifactCarriesTheRunsId:
    """The five the step 4 campaign found unguarded.

    Each is a filename nothing asserted, and a filename is the whole point of
    this change: an unstamped one means the next run overwrites it.
    """

    def _pipeline(self, tmp_path):
        from deid_lab.pipeline.batch import BatchPipeline

        recipe = tmp_path / "r.dicom"
        recipe.write_text("FORMAT dicom\n\n%header\n\nBLANK InstitutionName\n",
                          encoding="utf-8")
        return BatchPipeline(recipe_path=str(recipe), enable_ocr=False)

    def _a_dicom(self, path):
        path.parent.mkdir(parents=True, exist_ok=True)
        write_dataset(make_dataset(rows=16, cols=16), path)
        return path

    def test_the_report_csv_is_stamped(self, tmp_path):
        """``report.csv`` unstamped means each job overwrites the last."""
        pipeline = self._pipeline(tmp_path)
        audit_dir = tmp_path / "audit"
        run_id = new_run_id()
        AuditLogger(str(audit_dir), run_id=run_id).log_file(an_audit())

        pipeline._generate_job_report(str(audit_dir), run_id)

        reports = list(audit_dir.glob("*report.csv"))
        assert [p.name for p in reports] == [stamped(run_id, "report.csv")]

    def test_the_directory_jobs_audit_carries_its_job_id(self, tmp_path):
        pipeline = self._pipeline(tmp_path)
        source = tmp_path / "in"
        self._a_dicom(source / "a.dcm")
        audit_dir = tmp_path / "audit"

        job = pipeline._run_directory_job(str(source), str(tmp_path / "out"),
                                          str(audit_dir), None)

        assert run_id_of(audit_files(audit_dir)[0]) == job.job_id

    def test_the_local_archive_jobs_audit_carries_its_job_id(self, tmp_path):
        import zipfile

        pipeline = self._pipeline(tmp_path)
        staged = self._a_dicom(tmp_path / "stage" / "a.dcm")
        archive = tmp_path / "in.zip"
        with zipfile.ZipFile(archive, "w") as zf:
            zf.write(staged, "a.dcm")
        audit_dir = tmp_path / "audit"

        job = pipeline._run_archive_job(str(archive),
                                        str(tmp_path / "out.zip"),
                                        str(audit_dir), None)

        assert run_id_of(audit_files(audit_dir)[0]) == job.job_id

    def test_an_injected_audit_logger_is_used_as_given(self, tmp_path):
        """``audit_logger=`` is documented as injectable, like ``pipeline``.

        A caller holding one -- a host application writing elsewhere, or a
        test -- must get theirs, not a second one built from the config.
        """
        from deid_lab.observer import NullObserver
        from deid_lab.runner import RunConfig
        from deid_lab.runner.runner import DeidRunner

        recipe = tmp_path / "r.dicom"
        recipe.write_text("FORMAT dicom\n\n%header\n\nBLANK InstitutionName\n",
                          encoding="utf-8")
        self._a_dicom(tmp_path / "in" / "a.dcm")
        theirs = AuditLogger(str(tmp_path / "theirs"), run_id=new_run_id())

        DeidRunner(
            RunConfig(recipe_path=str(recipe), input_path=str(tmp_path / "in"),
                      output=str(tmp_path / "out"), mode="redact",
                      enable_ocr=False, audit=str(tmp_path / "ignored")),
            observer=NullObserver(), audit_logger=theirs).run()

        assert len(audit_records(tmp_path / "theirs")) == 1
        assert not (tmp_path / "ignored").exists(), (
            "the config's audit directory must not be built over an injected "
            "logger"
        )

    def test_the_default_scan_csv_is_stamped(self, tmp_path):
        """``scan`` with no ``--pii-output`` names the CSV itself.

        Unstamped, two scans in one working directory overwrite each other's
        detections -- and that file is the one an operator reads.
        """
        from click.testing import CliRunner

        from deid_lab import cli

        recipe = tmp_path / "r.dicom"
        recipe.write_text("FORMAT dicom\n\n%header\n\nBLANK InstitutionName\n",
                          encoding="utf-8")
        self._a_dicom(tmp_path / "in" / "a.dcm")

        runner = CliRunner()
        with runner.isolated_filesystem() as here:
            result = runner.invoke(cli.cli, [
                "scan", "--recipe", str(recipe),
                "--input", str(tmp_path / "in"), "--no-ocr",
            ])
            assert result.exit_code == 0, result.output
            written = [p.name for p in pathlib.Path(here).glob("*.csv")]

        assert len(written) == 1
        assert run_id_of(written[0].replace("detected_text_", "")), (
            f"{written[0]} carries no run id, so the next scan overwrites it"
        )


class TestTheReadersAllMoved:
    """Three readers opened the file by name; all three had to change.

    A reader left behind would warn and return, and the caller would get an
    empty export and a zero exit -- which is how this whole line of defects
    keeps presenting.
    """

    def test_no_reader_opens_the_file_by_a_fixed_name(self):
        """By AST: a string literal is the shape the defect took."""
        import ast
        import pathlib

        root = pathlib.Path(__file__).resolve().parents[1] / "deid_lab"
        offenders = []
        for path in sorted(root.rglob("*.py")):
            if path.name == "logger.py":
                continue                      # defines AUDIT_NAME
            for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
                if isinstance(node, ast.Constant) and node.value in (
                        "audit.jsonl", "job.json"):
                    offenders.append(f"{path.name}:{node.lineno}")
        assert not offenders, (
            f"an audit file named by literal at {offenders}; the name carries "
            f"the run id now, so use audit_files() or AuditLogger.audit_path"
        )

    def test_the_pii_export_reads_a_stamped_directory(self, tmp_path):
        """``_export_detected_pii`` was the third reader, in batch.py."""
        from deid_lab.pipeline.batch import BatchPipeline

        recipe = tmp_path / "r.dicom"
        recipe.write_text("%header\nBLANK PatientName\n", encoding="utf-8")
        audit_dir = tmp_path / "audit"

        log = AuditLogger(str(audit_dir), run_id=new_run_id())
        log.log_file(an_audit("a.dcm", detected_pii=[
            {"text": "JOHN", "pii_type": "name", "frame": 0,
             "x": 1, "y": 2, "width": 3, "height": 4}]))
        out = tmp_path / "pii.csv"

        pipeline = BatchPipeline(recipe_path=str(recipe), enable_ocr=False)
        pipeline._export_detected_pii(str(audit_dir), str(out),
                                      include_all_text=False)

        rows = list(csv.DictReader(out.open(encoding="utf-8")))
        assert [row["detected_text"] for row in rows] == ["JOHN"]
