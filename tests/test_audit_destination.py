"""Defect #27 -- ``--audit`` was accepted and discarded.

``deid-lab redact --audit /some/dir`` exited 0, wrote the de-identified files,
and created **nothing** in that directory. Not even the directory. ``cfg.audit``
was read by no code at all.

The cause is Phase 4f's move: execution went from
``BatchPipeline.run_job(audit_dir=...)``, which writes ``audit.jsonl``, to
``DeidRunner`` + ``runner/processing.py``, which return audits in memory. The
option, the field and the plumbing into ``RunConfig`` all survived the move;
the thing that consumed them did not.

Same shape as **defect #24** (``scan --output`` accepted and discarded), and
the gap register does not cover either: it asserts every *pipeline* setting
has an option, not that every option reaches something.

⚠️ Nothing was lost to a caller holding the ``RunResult`` -- the records are
on ``result.audits`` and ``write_csv`` exports detections. What was lost is
the trail an operator explicitly asked for, which is the record of what a
de-identification run actually did to each file.
"""
from __future__ import annotations

import json
import pathlib

import pytest
from click.testing import CliRunner

from conftest import make_dataset, write_dataset
from deid_lab import cli
from deid_lab.observer import NullObserver
from deid_lab.runner import RunConfig
from deid_lab.runner.runner import DeidRunner

RECIPE = "FORMAT dicom\n\n%header\n\nBLANK InstitutionName\n"


@pytest.fixture
def batch(tmp_path):
    recipe = tmp_path / "r.dicom"
    recipe.write_text(RECIPE, encoding="utf-8")
    source = tmp_path / "in"
    source.mkdir()
    for name in ("a.dcm", "b.dcm"):
        ds = make_dataset(rows=16, cols=16)
        ds.InstitutionName = "SOMEWHERE GENERAL"
        write_dataset(ds, source / name)
    return recipe, source


def files_and_job(audit_dir):
    """The per-file records and the job record.

    ⚠️ **Two files, not one.** ``AuditLogger.log_file`` appends to
    ``audit.jsonl``; ``log_job`` writes ``job.json`` with mode ``w``. Reading
    both out of ``audit.jsonl`` is the obvious wrong guess and this test made
    it. It also means the job record is **overwritten** by a second run into
    the same directory while the file records accumulate -- pre-existing
    behaviour, not something 27's fix introduced.
    """
    directory = pathlib.Path(audit_dir)
    lines = (directory / "audit.jsonl").read_text(
        encoding="utf-8").splitlines()
    per_file = [json.loads(line) for line in lines]

    job_path = directory / "job.json"
    job = [json.loads(job_path.read_text(encoding="utf-8"))] \
        if job_path.exists() else []
    return per_file, job


def a_config(recipe, source, tmp_path, **kw):
    return RunConfig(recipe_path=str(recipe), input_path=str(source),
                     output=str(tmp_path / "out"), mode="redact",
                     enable_ocr=False, **kw)


# ───────────────────────────────────────────────────────────────────────────
class TestTheAuditIsWritten:
    def test_the_api_writes_it_when_asked(self, batch, tmp_path):
        recipe, source = batch
        audit_dir = tmp_path / "audit"

        DeidRunner(a_config(recipe, source, tmp_path, audit=str(audit_dir)),
                   observer=NullObserver()).run()

        per_file, _ = files_and_job(audit_dir)
        assert len(per_file) == 2
        assert {pathlib.Path(r["file_path"]).name for r in per_file} == {
            "a.dcm", "b.dcm"}

    def test_the_cli_writes_it_when_asked(self, batch, tmp_path):
        """The defect as reported: exit 0, and the directory never appeared."""
        recipe, source = batch
        audit_dir = tmp_path / "audit"

        result = CliRunner().invoke(cli.cli, [
            "redact", "--recipe", str(recipe), "--input", str(source),
            "--output", str(tmp_path / "out"), "--no-ocr",
            "--audit", str(audit_dir),
        ])

        assert result.exit_code == 0, result.output
        assert audit_dir.exists(), "the audit directory was never created"
        per_file, _ = files_and_job(audit_dir)
        assert len(per_file) == 2

    def test_the_cli_says_where_it_went(self, batch, tmp_path):
        """"Wrote nothing" and "wrote somewhere I did not look" are the same
        to an operator unless the path is echoed."""
        recipe, source = batch
        audit_dir = tmp_path / "audit"

        result = CliRunner().invoke(cli.cli, [
            "redact", "--recipe", str(recipe), "--input", str(source),
            "--output", str(tmp_path / "out"), "--no-ocr",
            "--audit", str(audit_dir),
        ])

        assert "audit.jsonl" in result.output

    def test_the_record_carries_what_the_run_did(self, batch, tmp_path):
        """A file of empty shells would satisfy a "the file exists" test."""
        recipe, source = batch
        audit_dir = tmp_path / "audit"

        DeidRunner(a_config(recipe, source, tmp_path, audit=str(audit_dir)),
                   observer=NullObserver()).run()

        per_file, _ = files_and_job(audit_dir)
        assert all(r["success"] for r in per_file)
        assert all(r["input_hash"] for r in per_file)
        assert all("InstitutionName" in r["tags_blanked"] for r in per_file), (
            "the recipe blanked InstitutionName and the audit should say so"
        )

    def test_a_file_that_failed_is_in_the_audit(self, batch, tmp_path):
        """The record of a failure is the one most worth having.

        Logging only the successes would leave an audit that agrees with
        itself and describes a run that did not happen -- and the summary
        counts come from the audits.
        """
        recipe, source = batch
        (source / "broken.dcm").write_bytes(b"DICM" + b"\x00" * 200)
        audit_dir = tmp_path / "audit"

        result = DeidRunner(
            a_config(recipe, source, tmp_path, audit=str(audit_dir)),
            observer=NullObserver()).run()

        per_file, _ = files_and_job(audit_dir)
        assert len(per_file) == len(result.audits), (
            "every record on the result should be on disk"
        )
        failed = [r for r in per_file if not r["success"]]
        assert len(failed) == 1 and failed[0]["errors"]

    def test_a_job_record_is_written_too(self, batch, tmp_path):
        recipe, source = batch
        audit_dir = tmp_path / "audit"

        DeidRunner(a_config(recipe, source, tmp_path, audit=str(audit_dir)),
                   observer=NullObserver()).run()

        _, job = files_and_job(audit_dir)
        assert len(job) == 1
        assert job[0]["status"] == "completed"
        assert job[0]["processed_files"] == 2
        assert job[0]["failed_files"] == 0
        assert job[0]["total_files"] == 2


class TestNothingIsWrittenUnlessAsked:
    """No default location, and that is a decision rather than an oversight.

    ``run_job`` falls back to ``audit_dir or output_dir``. Copying that here
    would write ``detected_pii`` into the deliverable by default -- worse than
    the defect being fixed.
    """

    def test_no_audit_no_file(self, batch, tmp_path):
        recipe, source = batch

        DeidRunner(a_config(recipe, source, tmp_path),
                   observer=NullObserver()).run()

        out = tmp_path / "out"
        assert out.exists(), "the run should still have written its output"
        assert not list(out.rglob("audit.jsonl"))
        assert not list(tmp_path.rglob("audit.jsonl"))

    def test_constructing_a_runner_creates_no_directory(self, batch, tmp_path):
        """Inspecting a plan must not leave a directory behind."""
        recipe, source = batch
        audit_dir = tmp_path / "audit"

        runner = DeidRunner(
            a_config(recipe, source, tmp_path, audit=str(audit_dir)),
            observer=NullObserver())
        runner.discover()

        assert not audit_dir.exists()

    def test_the_records_are_on_the_result_either_way(self, batch, tmp_path):
        """What the defect did *not* break, pinned so the fix is understood.

        A caller holding the result always had the records; only the operator
        asking for a file got nothing.
        """
        recipe, source = batch

        result = DeidRunner(a_config(recipe, source, tmp_path),
                            observer=NullObserver()).run()

        assert len(result.audits) == 2


class TestTheAuditIsWrittenAsItGoes:
    def test_a_run_that_dies_partway_keeps_what_it_had(self, batch, tmp_path,
                                                       monkeypatch):
        """Per unit, not once at the end.

        A four-thousand-file run that dies at three thousand must leave three
        thousand records. An audit assembled after the loop leaves none --
        which is the state the run is least able to explain.
        """
        recipe, source = batch
        audit_dir = tmp_path / "audit"
        runner = DeidRunner(
            a_config(recipe, source, tmp_path, audit=str(audit_dir)),
            observer=NullObserver())

        real = runner._process
        calls = {"n": 0}

        def explode_on_the_second(*args, **kwargs):
            calls["n"] += 1
            if calls["n"] > 1:
                raise KeyboardInterrupt("operator gave up")
            return real(*args, **kwargs)

        monkeypatch.setattr(runner, "_process", explode_on_the_second)

        with pytest.raises(KeyboardInterrupt):
            runner.run()

        per_file, job = files_and_job(audit_dir)
        assert len(per_file) == 1, "the first file's record should survive"
        assert job and job[0]["status"] == "failed", (
            "a job that came apart must not record itself as completed"
        )


class TestValidateGuardsTheDestination:
    def test_an_s3_audit_uri_is_an_error(self, batch, tmp_path):
        """``AuditLogger`` writes locally: this would make a dir named 's3:'."""
        recipe, source = batch
        report = a_config(recipe, source, tmp_path,
                          audit="s3://bucket/audit/").validate()

        assert "audit-cannot-be-an-s3-uri" in {f.check for f in report.errors}

    def test_a_local_audit_path_is_fine(self, batch, tmp_path):
        recipe, source = batch
        report = a_config(recipe, source, tmp_path,
                          audit=str(tmp_path / "audit")).validate()

        assert "audit-cannot-be-an-s3-uri" not in {f.check
                                                   for f in report.findings}
        assert "audit-inside-output" not in {f.check for f in report.findings}

    @pytest.mark.parametrize("where", ["out", "out/nested"])
    def test_an_audit_inside_the_output_warns(self, batch, tmp_path, where):
        """audit.jsonl carries detected_pii; the output is what gets sent."""
        recipe, source = batch
        report = a_config(recipe, source, tmp_path,
                          audit=str(tmp_path / where)).validate()

        assert "audit-inside-output" in {f.check for f in report.warnings}

    def test_a_sibling_directory_does_not_warn(self, batch, tmp_path):
        """``out-audit`` starts with ``out`` and is not inside it.

        A prefix test without the separator would flag this, which is how a
        path check becomes noise nobody reads.
        """
        recipe, source = batch
        report = a_config(recipe, source, tmp_path,
                          audit=str(tmp_path / "out-audit")).validate()

        assert "audit-inside-output" not in {f.check for f in report.findings}
