"""``deid-lab pdf-review`` and :mod:`deid_lab.pdf.command` -- the PDF review's
dry run (preflight and counts) and its run.

The logic moved into the package in 6-1 (``dry_run``, ``review``,
``predict``, ``count_attachments``, ``write_empty_ledgers``,
``format_counts``); 6-3 put the click command in front of it and retired
``tools/pdf_review.py``, whose tests these were -- every behaviour they
pinned, now through the command. What neither may ever do: print a path, a
file name or anything read from a document, or load a model in a dry run.

The command is driven in-process with click's ``CliRunner``. In the helpers
below the first element of an argument list is the input (``--input``), as
it was the tool's positional argument; the rest are the command's options.
"""
from __future__ import annotations

import json
import logging
import os
import pathlib
import re
import shutil
import subprocess
import sys

import pytest

pytest.importorskip("pypdfium2")
pytest.importorskip("pypdf")
pytest.importorskip("reportlab")

import pdf_corpus  # noqa: E402

from click.testing import CliRunner  # noqa: E402

from deid_lab import cli  # noqa: E402
from deid_lab.pdf import command, memory  # noqa: E402

#: The AWS keys' options read the environment (as DICOM's do); a machine
#: that has them set must not change what these tests build.
NO_AWS = {"AWS_ACCESS_KEY_ID": None, "AWS_SECRET_ACCESS_KEY": None}


def _command(argv):
    """``pdf-review --input <argv[0]> <argv[1:]>``."""
    argv = [str(a) for a in argv]
    return ["pdf-review", "--input", argv[0], *argv[1:]]


class _Built(Exception):
    """Raised by the stand-ins below once the command has built its config."""


def config_from_args(argv):
    """The :class:`PdfReviewConfig` the command builds from *argv* -- caught
    as it is handed to the dry run or the run, which then do nothing.

    Patched on :mod:`deid_lab.pdf.command`, where the command looks them up
    when it runs (7-1a: ``cli`` no longer imports them at import time)."""
    seen = {}

    def capture(cfg, **_kwargs):
        seen["cfg"] = cfg
        raise _Built

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(command, "dry_run", capture)
        patch.setattr(command, "review", capture)
        result = CliRunner(env=NO_AWS).invoke(cli.cli, _command(argv))
    assert isinstance(result.exception, _Built), result.output
    return seen["cfg"]


@pytest.fixture(autouse=True)
def plenty_of_memory(monkeypatch):
    monkeypatch.setattr(memory, "available_memory", lambda: 10 ** 12)


@pytest.fixture(scope="module")
def synth(tmp_path_factory):
    return pdf_corpus.synth_corpus(tmp_path_factory)


@pytest.fixture
def batch(synth, tmp_path):
    """A private copy of the synthetic set in a folder with a revealing name."""
    folder, manifest = synth
    source = tmp_path / "Patient_Jane_Doe_batch"
    shutil.copytree(folder, source)
    return source, tmp_path / "review", manifest


def _run(*argv):
    """``(exit status, stdout, stderr)`` of the command. An exception the
    command did not turn into an exit status is raised, never read as 1."""
    result = CliRunner(env=NO_AWS).invoke(cli.cli, _command(argv))
    if result.exception is not None and not isinstance(result.exception, SystemExit):
        raise result.exception
    return result.exit_code, result.stdout, result.stderr


def _names(folder: pathlib.Path):
    names = {str(folder), folder.name}
    for path in folder.rglob("*"):
        names.update({path.name, path.stem})
    return {n for n in names if len(n) > 3}


class TestTheDryRun:
    def test_it_counts_what_it_found_and_selected(self, batch, capsys):
        source, review, manifest = batch
        code, out, _err = _run(source, "--review-dir", review)
        assert code == 0, out
        counts = command.dry_run(config_from_args([str(source), "--review-dir",
                                                str(review)]))
        units = len(manifest["documents"])
        assert counts["discovery"]["listed"] == units + 1          # + manifest.json
        assert counts["discovery"]["not_pdf_or_archive"] == 1
        assert counts["discovery"]["units_archive"] == 3           # S8's three
        # s8_misnamed.bin is a PDF by its first bytes; manifest.json is nothing
        assert counts["discovery"]["units_pdf"] == units - 3
        assert counts["selected"]["units"] == units
        assert "selected:" in out and "census:" in out
        assert "settings fingerprint:" in out
        report = counts["report"]
        assert [f.check for f in report.findings] == ["run-time-estimate",
                                                      "documents-will-not-open"]
        opened = [d for d in manifest["documents"] if d["is_pdf"] and not d["expected_error"]]
        assert counts["census"]["documents_opened"] == len(opened)
        assert counts["census"]["pages"] == sum(len(d["pages"]) for d in opened)
        assert counts["census"]["will_not_open"] == 2
        assert counts["census"]["in_archives"] == 3

    def test_it_says_what_cannot_be_clean_before_scanning(self, batch, capsys):
        source, review, manifest = batch
        counts = command.dry_run(config_from_args([str(source), "--review-dir",
                                                str(review)]))
        before = counts.get("before_scanning")
        assert before == {"can_be_complete": counts["census"]["documents_opened"],
                          "cannot_be_complete": 3, "reason_corrupt": 1,
                          "reason_encrypted": 1, "reason_not_pdf": 1}
        limited = command.dry_run(config_from_args([
            str(source), "--review-dir", str(review), "--max-pages-per-document", "1",
            "--no-annotation-scan"]))["before_scanning"]
        assert limited["can_be_complete"] == 0
        assert limited.get("reason_scan_off:annotations") == len(manifest["documents"])
        assert limited.get("reason_page_limit") == sum(
            1 for d in manifest["documents"]
            if d["is_pdf"] and not d["expected_error"] and len(d["pages"]) > 1) > 0
        code, out, _err = _run(source, "--review-dir", review)
        assert "before_scanning:" in out and "cannot_be_complete" in out

    def test_pypdf_failing_alone_cannot_be_complete(self, synth, tmp_path):
        folder, _ = synth
        source = tmp_path / "in"
        source.mkdir()
        (source / "a.pdf").write_bytes(
            pdf_corpus.tail_cut((folder / "s1_baseline.pdf").read_bytes()))
        counts = command.dry_run(config_from_args([str(source), "--review-dir",
                                                str(tmp_path / "review")]))
        assert counts["census"]["metadata_unreadable"] == 1
        assert counts["before_scanning"] == {"can_be_complete": 0, "cannot_be_complete": 1,
                                             "reason_metadata_unreadable": 1}

    def test_the_page_limit_reaches_the_census(self, batch):
        source, review, _ = batch
        counts = command.dry_run(config_from_args([
            str(source), "--review-dir", str(review), "--max-pages-per-document", "1"]))
        assert counts["census"]["pages_within_limit"] == counts["census"]["documents_opened"]
        assert counts["census"]["documents_cut_by_limit"] > 0
        assert "page-limit-cuts-documents" in {f.check for f in counts["report"].findings}
        assert not (review / ".deid_pdf_work").exists()

    def test_the_file_limit_reaches_the_census(self, batch):
        source, review, _ = batch
        counts = command.dry_run(config_from_args([
            str(source), "--review-dir", str(review), "--max-file-bytes", "2000"]))
        assert counts["census"]["over_size_limit"] > 0
        assert "documents-over-size-limit" in {f.check for f in counts["report"].findings}

    def test_the_selection_is_the_configs(self, batch):
        source, review, _ = batch
        cfg = config_from_args([str(source), "--review-dir", str(review),
                                "--path-filter", "s9_", "--max-files", "2"])
        counts = command.dry_run(cfg)
        assert counts["discovery"]["matched"] == 3
        assert counts["selected"] == {"pdf": 2, "units": 2}
        from deid_lab.pdf.runner import PdfReviewRunner

        runner = PdfReviewRunner(cfg)
        chosen = runner.select(runner.discover())
        assert [pathlib.Path(u.key).name for u in chosen.units] == [
            "s9_owner_only.pdf", "s9_truncated.pdf"]

    def test_discovery_and_selection_are_the_runners(self):
        """5-6: neither the command line nor the package's command has its
        own -- the dry run and the run cannot select different files."""
        for module in (cli, command):
            assert not hasattr(module, "discover") and not hasattr(module, "select")

    def test_the_command_is_only_a_surface(self, tmp_path):
        """6-1/6-3: what each mode does is :mod:`deid_lab.pdf.command`'s --
        the click command calls the package's functions, not copies. 7-1a:
        it reaches them through the module when it runs, so ``cli`` holds
        none of them -- importing it must not load the PDF libraries."""
        calls = []
        done = {"report": type("_Report", (), {"errors": ()})()}

        def stand_in(name):
            def call(*_args, **_kwargs):
                calls.append(name)
                return "the counts" if name == "format_counts" else done
            return call

        with pytest.MonkeyPatch.context() as patch:
            for name in ("dry_run", "review", "format_counts"):
                patch.setattr(command, name, stand_in(name))
            for extra, expected in (([], ["dry_run", "format_counts"]),
                                    (["--run"], ["review", "format_counts"])):
                calls.clear()
                result = CliRunner(env=NO_AWS).invoke(
                    cli.cli, _command(["in", "--review-dir", tmp_path, *extra]))
                assert result.exit_code == 0, result.output
                assert calls == expected, extra
                assert result.stdout.strip() == "the counts"
        for name in ("dry_run", "review", "format_counts", "predict", "count_attachments",
                     "write_empty_ledgers"):
            assert not hasattr(cli, name), name

    def test_the_tool_is_retired(self):
        """Decided 2026-11-06: ``deid-lab pdf-review`` is the only PDF
        command line."""
        assert not (pathlib.Path(__file__).resolve().parents[1] / "tools"
                    / "pdf_review.py").exists()

    def test_a_usage_error_names_nothing(self, batch):
        """click's own errors: the bad value is named, never the input."""
        source, review, _ = batch
        code, out, err = _run(source, "--review-dir", review, "--dpi", "two hundred")
        assert code == 2 and "--dpi" in out + err
        for name in _names(source):
            assert name not in out + err, name

    def test_an_error_is_exit_one(self, batch, capsys):
        source, review, _ = batch
        code, out, _err = _run(source, "--review-dir", review, "--dpi", "10")
        assert code == 1
        assert "invalid-dpi" in out

    def test_an_input_that_is_not_a_folder_is_reported_not_listed(self, tmp_path,
                                                                  capsys):
        code, out, _err = _run(tmp_path / "nowhere", "--review-dir",
                               tmp_path / "review")
        assert code == 1
        assert "input-not-a-folder" in out and "discovery:" not in out

    def test_nothing_names_a_file(self, batch, capsys, caplog):
        source, review, _ = batch
        caplog.set_level(logging.DEBUG)
        code, out, err = _run(source, "--review-dir", review,
                              "--path-filter", "nothing-matches-this")
        _run(source, "--review-dir", review)
        logged = "\n".join(r.getMessage() for r in caplog.records)
        for name in _names(source):
            assert name not in out and name not in err and name not in logged, name

    def test_no_model_is_built(self, batch, monkeypatch):
        import deid_lab.redaction.ocr_pii as ocr_mod

        def explode(*_args, **_kwargs):
            raise AssertionError("a model was constructed during the dry run")

        monkeypatch.setattr(ocr_mod.OCREngine, "__init__", explode)
        monkeypatch.setattr(ocr_mod.PIIDetector, "__init__", explode)
        source, review, _ = batch
        command.dry_run(config_from_args([str(source), "--review-dir", str(review)]))


class TestTheAudit:
    """5-7: what the run's audit would record at its start -- the keys, and
    the environment -- printed without writing an audit."""

    def test_the_run_start_keys_and_the_environment(self, batch, capsys):
        from deid_lab.pdf.review_audit import run_start_record

        source, review, _ = batch
        cfg = config_from_args([str(source), "--review-dir", str(review)])
        counts = command.dry_run(cfg)
        assert counts["audit_run_start"] == sorted(run_start_record(cfg, unit_keys=[]))
        assert {"page_limit", "threads", "versions", "memory_policy"} <= set(
            counts["audit_run_start"])
        env = counts["environment"]
        assert {"python", "pypdf", "pdfium", "torch", "paddleocr", "gliner", "cpu_count",
                "omp_num_threads", "torch_threads", "memory_available_gb"} <= set(env)
        code, out, _err = _run(source, "--review-dir", review)
        assert "environment:" in out and "audit run_start keys:" in out
        assert "page_limit" in out
        assert not list(review.glob("*audit*")), "a dry run writes no audit"

    def test_the_environment_without_an_input(self, tmp_path, capsys):
        code, out, _err = _run(tmp_path / "nowhere", "--review-dir",
                               tmp_path / "review")
        assert code == 1 and "environment:" in out and "audit run_start keys:" not in out


class TestCountingAttachments:
    """``--count-attachments``: every document opened again, its attached
    files read the way the run will (5-5), counted by kind and status."""

    @pytest.fixture
    def folder(self, tmp_path):
        from pdf_containers_fixtures import std_zip, tiny_pdf
        from test_pdf_attachments import attach

        inner = attach(tiny_pdf("inner"), document=[("Jane_Doe_note.txt", b"no data")])
        parent = attach(tiny_pdf("parent"), document=[
            ("Jane_Doe_inner.pdf", inner), ("Doe_bundle.zip", std_zip([("Doe_z.pdf", tiny_pdf())])),
            ("Doe_labs.txt", b"no data")])
        source = tmp_path / "Patient_Jane_Doe_batch"
        source.mkdir()
        (source / "Jane_Doe_visit.pdf").write_bytes(parent)
        (source / "Doe_plain.pdf").write_bytes(tiny_pdf("plain"))
        return source, tmp_path / "review"

    def test_off_by_default(self, folder):
        source, review = folder
        counts = command.dry_run(config_from_args([str(source), "--review-dir", str(review)]))
        assert "attachments" not in counts and "not_scanned" not in counts

    def test_attachments_are_counted_by_kind_and_status(self, folder):
        source, review = folder
        counts = command.dry_run(config_from_args([str(source), "--review-dir", str(review)]),
                                 attachments=True)
        assert counts["attachments"] == {"documents_read": 4, "archive_ok": 1,
                                         "entry_not_pdf": 2, "pdf_ok": 2}
        assert counts["not_scanned"] == {"attachment_contents": 2}
        assert not (review / ".deid_pdf_work").exists()

    def test_the_flag_names_nothing(self, folder, capsys, caplog):
        source, review = folder
        caplog.set_level(logging.DEBUG)
        code, out, err = _run(source, "--review-dir", review,
                              "--count-attachments")
        assert code == 0, out
        assert "attachments:" in out and "not_scanned:" in out and "pdf_ok" in out
        logged = "\n".join(r.getMessage() for r in caplog.records)
        for name in _names(source) | {"Jane_Doe_inner", "Doe_bundle", "Doe_labs", "Doe_z",
                                      "Jane_Doe_note"}:
            assert name not in out and name not in err and name not in logged, name

    def test_the_flag_is_not_a_setting(self, tmp_path):
        from deid_lab.pdf.config import PdfReviewConfig

        cfg = config_from_args(["in", "--review-dir", str(tmp_path), "--count-attachments"])
        assert cfg == PdfReviewConfig(review_dir=str(tmp_path), input_path="in")


class TestTheLedgers:
    """5-4: the six ledgers' column counts, and ``--ledgers-dry-run``, which
    writes them -- headers only -- the way the run will and removes them."""

    def test_the_column_counts_are_printed_and_nothing_is_written(self, batch, capsys):
        from deid_lab.pdf.ledgers import DOCUMENT_COLUMNS, LEDGER_COLUMNS, PAGE_COLUMNS

        source, review, _ = batch
        counts = command.dry_run(config_from_args([str(source), "--review-dir", str(review)]))
        assert counts["ledgers"] == {name: len(c) for name, c in LEDGER_COLUMNS.items()}
        assert counts["ledgers"]["documents"] == len(DOCUMENT_COLUMNS)
        assert counts["ledgers"]["pages"] == len(PAGE_COLUMNS)
        assert "ledgers_written" not in counts
        code, out, _err = _run(source, "--review-dir", review)
        assert "ledgers:" in out and "ledgers_written:" not in out
        assert not list(review.rglob("*.csv"))

    def test_the_dry_run_writes_all_six_and_leaves_nothing(self, batch, capsys, caplog):
        source, review, _ = batch
        caplog.set_level(logging.DEBUG)
        code, out, err = _run(source, "--review-dir", review,
                              "--ledgers-dry-run")
        assert code == 0, out
        assert "ledgers_written:" in out
        counts = command.dry_run(config_from_args([str(source), "--review-dir",
                                                str(review)]), ledgers=True)
        assert counts["ledgers_written"] == counts["ledgers"]
        assert len(counts["ledgers_written"]) == 6
        assert not list(review.rglob("*.csv"))
        assert not (review / ".deid_pdf_work").exists()
        logged = "\n".join(r.getMessage() for r in caplog.records)
        for name in _names(source):
            assert name not in out and name not in err and name not in logged, name

    def test_it_needs_no_input(self, tmp_path):
        counts = command.dry_run(config_from_args([str(tmp_path / "nowhere"), "--review-dir",
                                                str(tmp_path / "review")]), ledgers=True)
        assert len(counts["ledgers_written"]) == 6

    def test_not_inside_a_checkout(self, tmp_path):
        repo = tmp_path / "repo"
        (repo / ".git").mkdir(parents=True)
        try:
            counts = command.dry_run(config_from_args([str(tmp_path), "--review-dir",
                                                    str(repo / "review")]), ledgers=True)
        except Exception as exc:  # noqa: BLE001 -- a report is owed, not a traceback
            pytest.fail(f"the dry run tried to write inside the checkout ({type(exc).__name__})")
        assert "review-dir-in-repository" in {f.check for f in counts["report"].errors}
        assert "ledgers_written" not in counts
        assert not (repo / "review").exists()

    def test_a_ledger_that_is_not_its_header_alone_is_an_error(self, tmp_path,
                                                               monkeypatch):
        from deid_lab.pdf.ledgers import LEDGER_COLUMNS

        expected = dict(LEDGER_COLUMNS, pages=("doc_index", "identity"))
        monkeypatch.setattr(command, "LEDGER_COLUMNS", expected)
        with pytest.raises(RuntimeError, match="pages"):
            command.write_empty_ledgers(tmp_path / "review")
        assert not (tmp_path / "review" / ".deid_pdf_work").exists()

    def test_the_flag_is_not_a_setting(self, tmp_path):
        from deid_lab.pdf.config import PdfReviewConfig

        cfg = config_from_args(["in", "--review-dir", str(tmp_path), "--ledgers-dry-run"])
        assert cfg == PdfReviewConfig(review_dir=str(tmp_path), input_path="in")


class TestTheRun:
    """5-6: ``--run`` does the review into ``--review-dir``. Here with the
    patterns only and no image scan, so no model is loaded."""

    ARGS = ("--no-gliner", "--no-image-scan", "--dpi", "72")

    def test_it_writes_the_ledgers_and_prints_counts(self, batch, capsys):
        source, review, _ = batch
        code, out, err = _run(source, "--review-dir", review, "--run",
                              *self.ARGS)
        assert code == 0, out
        assert "run:" in out and "run ID:" in out and "written in the review folder:" in out
        assert re.search(r"^memory: estimate [\d.]+ GB, peak [\d.]+ GB$", out, re.MULTILINE)
        # 6-2: a bar on stderr, pages against the census's count -- counts only
        assert re.search(r"PDF review: .*\b(\d+)/\1 .*documents \d+ \(\d+ selected\)", err), err[-300:]
        [documents] = review.glob("*_documents.csv")
        assert documents.name.split("_documents.csv")[0] in out
        for name in ("pages", "image_scan", "text_layer", "metadata", "annotations"):
            assert len(list(review.glob(f"*_{name}.csv"))) == 1, name
        assert len(list(review.glob("*_audit.jsonl"))) == 1
        for name in _names(source):
            assert name not in out and name not in err, name
        assert str(review) not in out

    def test_the_run_and_the_dry_run_select_the_same(self, batch):
        source, review, _ = batch
        argv = [str(source), "--review-dir", str(review), "--path-filter", "s9_", *self.ARGS]
        ran = command.review(config_from_args(argv))
        dry = command.dry_run(config_from_args(argv))
        assert ran["selected"]["units"] == dry["selected"]["units"] == 3
        assert ran["run"]["documents"] == 3 and ran["run"]["errors"] == 2

    def test_not_inside_a_git_checkout(self, batch, capsys):
        source, _review, _ = batch
        inside = pathlib.Path(__file__).resolve().parents[1] / "tests" / "command_run_out"
        assert not inside.exists()
        try:
            code, out, _err = _run(source, "--review-dir", inside, "--run",
                                   *self.ARGS)
            assert code == 1 and "review-dir-in-repository" in out and "run:" not in out
            assert "stopped by preflight check(s) review-dir-in-repository" in out
            assert not inside.exists()
        finally:
            if inside.exists():
                shutil.rmtree(inside)

    def test_an_input_that_is_not_a_folder_stops_the_run(self, tmp_path, capsys):
        """Without ``--strict`` too: there is nothing to list, so every
        preflight error is what stopped it -- no discovery, no review folder."""
        argv = [str(tmp_path / "nowhere"), "--review-dir", str(tmp_path / "review"), "--run",
                *self.ARGS]
        try:
            counts = command.review(config_from_args(argv))
        except Exception as exc:  # noqa: BLE001 -- the failure this test exists to name
            pytest.fail(f"the run started on an input it cannot list ({type(exc).__name__})")
        assert counts.get("stopped_by") == ["input-not-a-folder"]
        assert "discovery" not in counts and "run" not in counts
        code, out, _err = _run(*argv)
        assert code == 1 and "discovery:" not in out
        assert "run not started: stopped by preflight check(s) input-not-a-folder" in out
        assert not (tmp_path / "review").exists()

    def test_resume_finishes_the_run_or_names_what_changed(self, batch, capsys):
        """5-8: ``--resume <run_id>`` with the same settings is the same run;
        a changed setting is refused by name, exit 1, no traceback."""
        source, review, _ = batch
        argv = [str(source), "--review-dir", str(review), "--run", "--path-filter", "s1_",
                *self.ARGS]
        first = command.review(config_from_args(argv))
        code, out, _err = _run(*argv, "--resume", first["run_id"])
        assert code == 0, out
        assert f"run ID: {first['run_id']}" in out
        code, out, _err = _run(*argv[:-1], "100", "--resume", first["run_id"])
        assert code == 1 and "resume refused:" in out and "dpi" in out

    def test_strict_refuses_on_a_preflight_error(self, batch, capsys):
        source, review, _ = batch
        code, out, _err = _run(source, "--review-dir", review, "--run",
                               "--strict", "--max-pages-per-document", "0", *self.ARGS)
        assert code == 1 and "invalid-page-limit" in out and "run:" not in out
        assert "run not started: stopped by preflight check(s) invalid-page-limit" in out
        assert not list(review.glob("*_documents.csv"))

    def test_strict_refuses_on_a_census_error(self, batch, capsys):
        source, review, _ = batch
        code, out, _err = _run(source, "--review-dir", review, "--run",
                               "--strict", "--path-filter", "matches_nothing", *self.ARGS)
        assert code == 1 and "run:" not in out
        assert "run not started: stopped by preflight check(s) empty-selection" in out
        assert not list(review.glob("*_documents.csv"))

    def test_without_strict_another_error_does_not_stop_the_run(self, batch, capsys):
        source, review, _ = batch
        code, out, _err = _run(source, "--review-dir", review, "--run",
                               "--max-pages-per-document", "0", *self.ARGS)
        assert "invalid-page-limit" in out and "run:" in out and code == 1
        assert "run not started" not in out

    @pytest.mark.parametrize("problem, check", [
        ("no detector", "no-pii-detector"),
        ("a pattern file that is not JSON", "pattern-file-unusable"),
        ("a pattern that does not compile", "pattern-file-unusable"),
    ])
    def test_errors_that_make_clean_meaningless_stop_it_strict_or_not(
            self, batch, capsys, problem, check):
        """Decided 2026-11-02: no PII detector, a pattern file that fails to
        load, an output folder in a git checkout -- each stops ``--run``
        without ``--strict``, and the command says which check stopped it."""
        source, review, _ = batch
        patterns = review.parent / "patterns.json"
        patterns.write_text({"a pattern file that is not JSON": "{not json",
                             "a pattern that does not compile": '{"MRN": "MRN-(\\\\d"}',
                             }.get(problem, '{"MRN": "MRN-\\\\d+"}'), encoding="utf-8")
        argv = [source, "--review-dir", review, "--run", "--dpi", "72", "--no-image-scan",
                "--no-gliner"]
        if problem == "no detector":
            argv.append("--no-builtin-patterns")
        else:
            argv += ["--custom-pii-patterns", patterns]
        code, out, _err = _run(*argv)
        assert code == 1 and f"[error] {check}" in out
        assert f"run not started: stopped by preflight check(s) {check}" in out
        assert "run:" not in out and not review.exists()

    def test_the_checks_that_always_stop_a_run(self):
        """One reviewable list (checks 1, 5 and 6)."""
        from deid_lab.pdf.config import STOPS_EVERY_RUN

        assert STOPS_EVERY_RUN == {"review-dir-in-repository", "pattern-file-unusable",
                                   "no-pii-detector"}

    def test_the_flag_is_not_a_setting(self, tmp_path):
        from deid_lab.pdf.config import PdfReviewConfig

        cfg = config_from_args(["in", "--review-dir", str(tmp_path), "--run"])
        assert cfg == PdfReviewConfig(review_dir=str(tmp_path), input_path="in")


class FakeS3:
    """A listing and get_object, recording every call."""

    def __init__(self, objects):
        self.objects = dict(objects)
        self.calls = []

    def get_paginator(self, _name):
        return self

    def paginate(self, *, Bucket, Prefix):
        yield {"Contents": [{"Key": k} for k in self.objects if k.startswith(Prefix)]}

    def get_object(self, *, Bucket, Key, Range=None):
        import io

        self.calls.append((Key, Range))
        data = self.objects[Key]
        if Range:
            start, end = (int(x) for x in Range.split("=")[1].split("-"))
            data = data[start:end + 1]
        return {"Body": io.BytesIO(data), "ContentLength": len(data)}


class TestOnS3:
    @pytest.fixture
    def client(self, synth):
        folder, _ = synth
        return FakeS3({f"batch/{name}": (folder / name).read_bytes()
                       for name in ("s1_baseline.pdf", "s3_rotate_flag.pdf", "s8_in.zip")})

    def test_without_census_s3_nothing_is_downloaded(self, client, tmp_path):
        cfg = config_from_args(["s3://bucket/batch/", "--review-dir",
                                str(tmp_path / "review")])
        counts = command.dry_run(cfg, s3_client=client)
        assert [r for _k, r in client.calls if r is None] == []
        assert "census" not in counts
        assert [f.check for f in counts["report"].findings] == ["census-skipped"]
        assert counts["selected"]["units"] == 3

    def test_with_census_s3_the_pages_are_counted(self, client, tmp_path):
        cfg = config_from_args(["s3://bucket/batch/", "--review-dir",
                                str(tmp_path / "review"), "--census-s3"])
        counts = command.dry_run(cfg, s3_client=client)
        assert sorted(k for k, r in client.calls if r is None) == sorted(client.objects)
        assert counts["census"]["documents_opened"] == 3
        assert counts["census"]["pages"] == 1 + 3 + 1
        assert not (tmp_path / "review" / ".deid_pdf_work").exists()


class TestTheArguments:
    def test_every_flag_reaches_the_config(self, tmp_path):
        cfg = config_from_args([
       "s3://bucket/prefix/", "--review-dir", str(tmp_path), "--exclude-dir", "/x/",
            "--no-probe-magic", "--io-workers", "8", "--path-filter", "a", "--path-filter", "b",
            "--require-any-filter", "--start-index", "1", "--max-files", "2", "--file-indices",
            "0,1", "--aws-access-key-id", "AKIDEXAMPLE", "--aws-secret-access-key", "s3cr3t",
            "--aws-region", "eu-west-1", "--census-s3", "--resume", "r",
            "--no-image-scan", "--no-text-layer-scan", "--no-metadata-scan",
            "--no-annotation-scan", "--dpi", "300", "--detect-all-text", "--no-lean",
            "--no-gliner", "--no-builtin-patterns", "--custom-pii-patterns", "p.json",
            "--torch-threads", "2", "--batch-size", "4", "--text-batch-size", "3",
            "--max-pages-per-document", "5",
            "--max-file-bytes", "1000", "--write-page-images", "--strict"])
        assert cfg.input_path == "s3://bucket/prefix/"
        assert cfg.review_dir == str(tmp_path)
        assert (cfg.exclude_dir, cfg.probe_magic, cfg.io_workers) == ("/x/", False, 8)
        assert cfg.selection() == {"terms": ("a", "b"), "require_all": False,
                                   "start_index": 1, "max_files": 2, "indices": "0,1"}
        assert (cfg.aws_access_key_id, cfg.aws_secret_access_key) == ("AKIDEXAMPLE", "s3cr3t")
        assert (cfg.aws_region, cfg.census_s3, cfg.resume) == ("eu-west-1", True, "r")
        assert cfg.scans() == dict.fromkeys(cfg.scans(), False)
        assert (cfg.dpi, cfg.detect_all_text, cfg.lean, cfg.use_gliner,
                cfg.use_builtin_patterns, cfg.custom_pii_patterns) == (
            300, True, False, False, False, "p.json")
        assert (cfg.torch_threads, cfg.batch_size, cfg.text_batch_size,
                cfg.max_pages_per_document, cfg.max_file_bytes, cfg.write_page_images,
                cfg.strict) == (2, 4, 3, 5, 1000, True, True)

    def test_the_defaults_are_the_configs(self, tmp_path):
        from deid_lab.pdf.config import PdfReviewConfig

        cfg = config_from_args(["in", "--review-dir", str(tmp_path)])
        assert cfg == PdfReviewConfig(review_dir=str(tmp_path), input_path="in")

    def test_every_switch_turns_back_on(self, tmp_path):
        """The ``--x`` half of each pair: the default restated explicitly is
        the default."""
        from deid_lab.pdf.config import PdfReviewConfig

        cfg = config_from_args([
            "in", "--review-dir", str(tmp_path), "--probe-magic", "--require-all-filters",
            "--no-census-s3", "--image-scan", "--text-layer-scan", "--metadata-scan",
            "--annotation-scan", "--pii-only", "--lean", "--use-gliner",
            "--use-builtin-patterns", "--no-write-page-images", "--no-strict"])
        assert cfg == PdfReviewConfig(review_dir=str(tmp_path), input_path="in")

    def test_the_aws_keys_come_from_the_environment(self, tmp_path, monkeypatch):
        """As DICOM's do: the options read ``AWS_ACCESS_KEY_ID`` and
        ``AWS_SECRET_ACCESS_KEY`` when not given."""
        seen = {}

        def capture(cfg, **_kwargs):
            seen["cfg"] = cfg
            raise _Built

        monkeypatch.setattr(command, "dry_run", capture)
        CliRunner(env={"AWS_ACCESS_KEY_ID": "AKIDENV", "AWS_SECRET_ACCESS_KEY": "envsecret"}
                  ).invoke(cli.cli, _command(["in", "--review-dir", str(tmp_path)]))
        assert (seen["cfg"].aws_access_key_id, seen["cfg"].aws_secret_access_key) == (
            "AKIDENV", "envsecret")

    def test_input_is_an_option_and_review_dir_is_required(self, tmp_path):
        result = CliRunner(env=NO_AWS).invoke(cli.cli, ["pdf-review", str(tmp_path)])
        assert result.exit_code == 2
        result = CliRunner(env=NO_AWS).invoke(cli.cli, ["pdf-review", "--input", str(tmp_path)])
        assert result.exit_code == 2 and "--review-dir" in result.output


class TestTheCommandLineStartsWithoutThePdfLibraries:
    """7-1a: from Phase 6 until 7-1, ``import deid_lab.cli`` loaded pypdfium2
    and pypdf -- about a second on every command, DICOM's ``scan`` included.
    ``pdf-review`` now imports :mod:`deid_lab.pdf.command` when it runs.

    In a process of its own each time: this test module has imported both
    libraries already, so asking ``sys.modules`` here would prove nothing.
    """

    PKG_ROOT = pathlib.Path(__file__).resolve().parents[1]

    def _python(self, *argv, cwd):
        env = {k: v for k, v in os.environ.items()
               if k not in ("AWS_ACCESS_KEY_ID", "AWS_SECRET_ACCESS_KEY")}
        env["PYTHONPATH"] = os.pathsep.join(
            [str(self.PKG_ROOT), *filter(None, [os.environ.get("PYTHONPATH")])])
        env["PYTHONIOENCODING"] = "utf-8"
        return subprocess.run([sys.executable, *argv], cwd=cwd, env=env, capture_output=True,
                              text=True, encoding="utf-8", errors="replace", timeout=600)

    def _loaded_after(self, module, tmp_path):
        probe = (f"import json, pathlib, sys, {module}, deid_lab\n"
                 "print(json.dumps({'loaded': sorted(m for m in ('pypdfium2', 'pypdf') "
                 "if m in sys.modules), 'package': str(pathlib.Path(deid_lab.__file__)"
                 ".resolve().parents[1])}))")
        proc = self._python("-c", probe, cwd=tmp_path)
        assert proc.returncode == 0, proc.stderr[-2000:]
        seen = json.loads(proc.stdout.strip().splitlines()[-1])
        # The guard on the guard: the package under test, not an installed copy.
        assert pathlib.Path(seen["package"]) == self.PKG_ROOT
        return seen["loaded"]

    def test_importing_the_cli_loads_neither_pdf_library(self, tmp_path):
        assert self._loaded_after("deid_lab.cli", tmp_path) == []

    def test_nor_does_the_pdf_config_the_options_read_their_defaults_from(self, tmp_path):
        """``PdfReviewConfig`` is imported by ``cli`` for the options'
        defaults, so it must stay light too: it reached pdfium through
        :mod:`deid_lab.pdf.memory`, which read one constant from ``render``."""
        assert self._loaded_after("deid_lab.pdf.config", tmp_path) == []

    def test_the_libraries_are_there_to_be_loaded(self, tmp_path):
        """Otherwise the two tests above would pass on a machine without them."""
        assert self._loaded_after("deid_lab.pdf.command", tmp_path) == ["pypdf", "pypdfium2"]

    def test_the_dry_run_and_the_run_work_in_a_fresh_process(self, tmp_path):
        """The command still finds what it imports late -- both branches, from
        ``python -m deid_lab.cli`` with nothing imported beforehand. The run
        uses no model: patterns only and no image scan."""
        from pdf_containers_fixtures import tiny_pdf

        source = tmp_path / "in"
        source.mkdir()
        (source / "one.pdf").write_bytes(tiny_pdf())
        review = tmp_path / "review"
        dry = self._python("-m", "deid_lab.cli", "pdf-review", "--input", str(source),
                           "--review-dir", str(review), cwd=tmp_path)
        assert dry.returncode == 0, dry.stdout[-2000:] + dry.stderr[-2000:]
        assert "selected:" in dry.stdout and "census:" in dry.stdout
        run = self._python("-m", "deid_lab.cli", "pdf-review", "--input", str(source),
                           "--review-dir", str(review), "--run", "--no-gliner",
                           "--no-image-scan", cwd=tmp_path)
        assert run.returncode == 0, run.stdout[-2000:] + run.stderr[-2000:]
        found = re.search(r"^run ID: (\S+)$", run.stdout, re.MULTILINE)
        assert found, f"--run printed no run ID: {run.stdout[-2000:]}"
        assert (review / f"{found.group(1)}_documents.csv").is_file()
