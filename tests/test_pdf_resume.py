"""PDF pipeline 5-8: resuming a run by its run ID.

No model: the runner's tests' fakes (:mod:`test_pdf_runner`). The binding
property: a run made to fail part-way and then resumed writes ledgers
**byte-identical** to a run that never failed (timings live in the audit,
so they cannot differ). A document is done when its documents.csv row
verifies; everything else written for a document that is not done is
thrown away and the document redone. Any change that affects results is
refused, by name.
"""
from __future__ import annotations

import dataclasses
import json
import pathlib
import shutil
import sys

import pytest

pytest.importorskip("pypdfium2")
pytest.importorskip("pypdf")
pytest.importorskip("reportlab")

import pdf_corpus  # noqa: E402
from pdf_containers_fixtures import tiny_pdf  # noqa: E402
from test_pdf_attachments import attach  # noqa: E402
from test_pdf_runner import PATTERNS, Crash, FakeScanner, config  # noqa: E402

from deid_lab.pdf import config as config_module  # noqa: E402
from deid_lab.pdf import memory  # noqa: E402
from deid_lab.pdf.ledgers import ENCODING, SCAN_FILES  # noqa: E402
from deid_lab.pdf.resume import (ResumeRefused, ResumeState, fingerprint_digests,  # noqa: E402
                                 load_resume)
from deid_lab.pdf.runner import PdfReviewRunner  # noqa: E402
from deid_lab.pdf.workdir import LOCK_NAME, MARKER_NAME, MARKER_TEXT, WORK_DIRNAME  # noqa: E402

LEDGERS = ("documents", "pages") + tuple(SCAN_FILES.values())


@pytest.fixture(autouse=True)
def plenty_of_memory(monkeypatch):
    monkeypatch.setattr(memory, "available_memory", lambda: 10 ** 12)


@pytest.fixture(scope="module")
def synth(tmp_path_factory):
    return pdf_corpus.synth_corpus(tmp_path_factory)


@pytest.fixture
def batch(synth, tmp_path):
    """The synthetic set plus a PDF with an attached PDF that has one of its own."""
    folder, _ = synth
    source = tmp_path / "Patient_Jane_Doe_batch"
    shutil.copytree(folder, source)
    deep = tiny_pdf("SSN 123-45-6788 within")
    mid = attach(tiny_pdf("Middle"), document=[("deep.pdf", deep)])
    (source / "t_nested.pdf").write_bytes(attach(tiny_pdf("Top"), document=[
        # the name tree is sorted by name: z_late.pdf is read after mid.pdf's subtree
        ("mid.pdf", mid), ("z_late.pdf", tiny_pdf("Read after mid.pdf's subtree"))]))
    return source


#: A finding on every one-page document's page and on each of S2's six: page
#: images to keep or throw away.
FINDINGS = {(1, 1): 1, **{(6, n): 1 for n in range(1, 7)}}


def start(cfg, scanner, run_id=None):
    runner = PdfReviewRunner(cfg, detector=PATTERNS, image_scanner=scanner, run_id=run_id)
    plan = runner.select(runner.discover())
    return runner, plan


def complete_run(cfg):
    runner, plan = start(cfg, FakeScanner(findings=FINDINGS))
    return runner.run(plan)


def crashed_run(cfg, fail_on):
    runner, plan = start(cfg, FakeScanner(findings=FINDINGS, fail_on=fail_on, error=Crash))
    with pytest.raises(Crash):
        runner.run(plan)
    return runner.run_id


def resume_as_asked(cfg, run_id, scanner=None):
    scanner = scanner or FakeScanner(findings=FINDINGS)
    runner, plan = start(dataclasses.replace(cfg, resume=run_id), scanner)
    return runner.run(plan), scanner


def resumed_run(cfg, run_id, scanner=None):
    """A resume that is expected to go through: a refusal fails the test."""
    try:
        return resume_as_asked(cfg, run_id, scanner)
    except ResumeRefused as refused:
        assert False, f"the resume was refused: {refused}"


def ledger_bytes(review, run_id):
    return {name: (pathlib.Path(review) / f"{run_id}_{name}.csv").read_bytes()
            for name in LEDGERS}


def same_ledgers(one_dir, one_id, two_dir, two_id):
    one, two = ledger_bytes(one_dir, one_id), ledger_bytes(two_dir, two_id)
    for name in LEDGERS:
        assert one[name] == two[name], name
    return True


def images(review, run_id):
    folder = pathlib.Path(review) / f"{run_id}_page_images"
    return {p.name: p.read_bytes() for p in folder.iterdir()} if folder.is_dir() else {}


def audit(review, run_id):
    path = pathlib.Path(review) / f"{run_id}_audit.jsonl"
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


# ─────────────────────────────────────────────── interrupted, then resumed ──
class TestResumeIsTheSameRun:
    @pytest.mark.parametrize("fail_on", [1, 4, 9, 14, 20, 26, 27])
    def test_ledgers_byte_identical_to_an_uninterrupted_run(self, batch, tmp_path, fail_on):
        """Made to fail on the k-th page read -- in the first document, in an
        archive member, inside an attachment's subtree -- then resumed."""
        whole_dir, cut_dir = tmp_path / "whole", tmp_path / "cut"
        whole = complete_run(config(batch, whole_dir, write_page_images=True))
        cfg = config(batch, cut_dir, write_page_images=True)
        run_id = crashed_run(cfg, fail_on)
        result, scanner = resumed_run(cfg, run_id)
        assert result.run_id == run_id
        assert same_ledgers(whole_dir, whole.run_id, cut_dir, run_id)
        assert images(whole_dir, whole.run_id) == images(cut_dir, run_id)
        assert (result.documents, result.clean, result.errors, dict(result.findings)) == (
            whole.documents, whole.clean, whole.errors, dict(whole.findings))
        assert result.counts() == whole.counts()           # containers too (5-14)
        assert result.pages_scanned == whole.pages_scanned
        # only what was not done is read again: from the failed document on
        assert whole.pages_scanned - fail_on + 1 <= len(scanner.calls)
        assert len(scanner.calls) <= whole.pages_scanned - (fail_on > 1)
        records = audit(cut_dir, run_id)
        resumed = [r for r in records if r["record"] == "run_resumed"]
        assert len(resumed) == 1 and resumed[0]["resumed_from"] == run_id
        assert resumed[0]["documents_done"] < whole.documents
        assert (resumed[0]["documents_done"] == 0) == (fail_on == 1)
        assert [r["state"] for r in records if r["record"] == "run_end"] == [
            "failed", "completed"]
        assert not (cut_dir / WORK_DIRNAME).exists()

    def test_a_truncated_last_document_row_is_redone(self, batch, tmp_path):
        whole_dir, cut_dir = tmp_path / "whole", tmp_path / "cut"
        whole = complete_run(config(batch, whole_dir))
        cfg = config(batch, cut_dir)
        first = complete_run(cfg)
        documents = cut_dir / f"{first.run_id}_documents.csv"
        data = documents.read_bytes()
        documents.write_bytes(data[:-7])                       # a crash mid-row
        _result, scanner = resumed_run(cfg, first.run_id)
        assert scanner.calls, "the last document was read again"
        assert same_ledgers(whole_dir, whole.run_id, cut_dir, first.run_id)

    def test_a_document_cut_by_the_page_limit_is_done(self, batch, tmp_path):
        """Done is not complete: a document the limit cut is not redone."""
        cfg = config(batch, tmp_path / "review", max_pages_per_document=1)
        first = complete_run(cfg)
        before = ledger_bytes(tmp_path / "review", first.run_id)
        result, scanner = resumed_run(cfg, first.run_id)
        assert scanner.calls == []
        assert ledger_bytes(tmp_path / "review", first.run_id) == before
        resumed = [r for r in audit(tmp_path / "review", first.run_id)
                   if r["record"] == "run_resumed"]
        assert resumed[0]["documents_redone"] == 0
        assert resumed[0]["documents_done"] == result.documents

    def test_a_skipped_documents_attachments_still_spend_the_budget(self, tmp_path,
                                                                    monkeypatch):
        """One byte budget per listed key: a done archive member skipped on
        resume still counts what its attachments spent, so a later member's
        attachment is refused exactly as in the run that never stopped."""
        from pdf_containers_fixtures import std_zip

        from deid_lab.pdf.config import PdfReviewConfig
        from deid_lab.pdf.containers import ArchiveLimits

        one = attach(tiny_pdf("First"), document=[("a.pdf", tiny_pdf("Attached " + "x" * 40))])
        two = attach(tiny_pdf("Second"), document=[("b.pdf", tiny_pdf("Attached " + "y" * 40))])
        source = tmp_path / "in"
        source.mkdir()
        (source / "z.zip").write_bytes(std_zip([("m1.pdf", one), ("m2.pdf", two)]))
        attached = len(tiny_pdf("Attached " + "x" * 40))
        limit = len(one) + len(two) + attached + attached // 2   # room for one attachment
        monkeypatch.setattr(PdfReviewConfig, "archive_limits", property(
            lambda self: ArchiveLimits(max_total_bytes=limit)))
        whole = complete_run(config(source, tmp_path / "whole"))
        rows = _read(tmp_path / "whole", whole.run_id, "documents")
        assert next(r for r in rows if r["identity"].endswith("m2.pdf!/b.pdf"))[
            "source_status"] == "archive_total_limit"
        cfg = config(source, tmp_path / "cut")
        run_id = crashed_run(cfg, 3)            # m1, its a.pdf, then m2's page
        resumed_run(cfg, run_id)
        assert same_ledgers(tmp_path / "whole", whole.run_id, tmp_path / "cut", run_id)

    def test_after_a_ledger_that_could_not_be_written(self, batch, tmp_path, monkeypatch):
        """5-12: a ledger write failing ends the run (the ledgers cannot be
        trusted past it); resume finishes it, byte-identical."""
        from deid_lab.pdf import runner as runner_module

        whole = complete_run(config(batch, tmp_path / "whole"))
        real = runner_module.LedgerWriter.document
        calls = []

        def full_disk(self, row):
            calls.append(1)
            if len(calls) == 5:
                raise OSError(28, "No space left on device")
            return real(self, row)

        cfg = config(batch, tmp_path / "cut")
        with monkeypatch.context() as patch:
            patch.setattr(runner_module.LedgerWriter, "document", full_disk)
            runner, plan = start(cfg, FakeScanner(findings=FINDINGS))
            with pytest.raises(OSError):
                runner.run(plan)
        resumed_run(cfg, runner.run_id)
        assert same_ledgers(tmp_path / "whole", whole.run_id, tmp_path / "cut", runner.run_id)

    def test_a_document_with_an_unexpected_error_is_done(self, batch, tmp_path, monkeypatch):
        """5-12: a document an unexpected error stopped has a whole row -- an
        error row -- so it is done, and its counts are carried over: one
        stopped mid-scan, one stopped before it opened."""
        from deid_lab.pdf import runner as runner_module

        real = runner_module._file_sha256

        def failing(payload):
            if payload.path is not None and str(payload.path).endswith("s1_baseline.pdf"):
                raise OSError("made to fail")
            return real(payload)

        cfg = config(batch, tmp_path / "review")
        with monkeypatch.context() as patch:
            patch.setattr(runner_module, "_file_sha256", failing)
            runner, plan = start(cfg, FakeScanner(findings=FINDINGS, fail_on=2))
            first = runner.run(plan)
        written = _read(tmp_path / "review", first.run_id, "documents")
        assert sorted(r["incomplete_reasons"] for r in written
                      if r["incomplete_reasons"].startswith("unexpected")) == [
            "unexpected:OSError", "unexpected:RuntimeError"]
        result, scanner = resumed_run(cfg, first.run_id)
        assert scanner.calls == []
        assert result.counts() == first.counts()

    def test_the_crashed_runs_work_folder_is_cleared(self, batch, tmp_path):
        cfg = config(batch, tmp_path / "review")
        run_id = crashed_run(cfg, 3)
        stale = tmp_path / "review" / WORK_DIRNAME / run_id
        stale.mkdir(parents=True)
        (stale / MARKER_NAME).write_bytes(MARKER_TEXT)
        (stale / LOCK_NAME).write_bytes(b"")
        (stale / "000001.bin").write_bytes(b"left by a process that died")
        resumed_run(cfg, run_id)
        assert not (tmp_path / "review" / WORK_DIRNAME).exists()


@pytest.mark.skipif(sys.platform != "win32", reason="Windows' read-only folder attribute")
class TestAWorkFolderMarkedReadOnly:
    """7-1b: a review folder a cloud sync client syncs gets its folders marked read-only,
    and Windows will not remove a read-only folder -- so every corpus run left
    an empty ``.deid_pdf_work/<run_id>``. Resume needs nothing in it (the
    ledgers, the audit and the page images are all it reads), but it opens a
    work folder under the same run ID, and an empty one left behind made that
    fail with FileExistsError."""

    @pytest.fixture(autouse=True)
    def synced(self, monkeypatch):
        from test_pdf_workdir import SyncedWorkDir

        from deid_lab.pdf import runner as runner_module

        monkeypatch.setattr(runner_module, "WorkDir", SyncedWorkDir)

    def test_a_run_leaves_no_work_folder(self, batch, tmp_path):
        result = complete_run(config(batch, tmp_path / "review"))
        assert result.documents
        assert not (tmp_path / "review" / WORK_DIRNAME).exists()

    def test_a_crashed_run_resumes_as_before(self, batch, tmp_path):
        whole = complete_run(config(batch, tmp_path / "whole"))
        cfg = config(batch, tmp_path / "cut")
        run_id = crashed_run(cfg, 9)
        assert not (tmp_path / "cut" / WORK_DIRNAME / run_id).exists()
        try:
            result, _scanner = resumed_run(cfg, run_id)
        except FileExistsError:
            assert False, "the resume tripped on the work folder the crashed run left"
        assert result.run_id == run_id
        assert same_ledgers(tmp_path / "whole", whole.run_id, tmp_path / "cut", run_id)
        assert not (tmp_path / "cut" / WORK_DIRNAME).exists()

    def test_after_a_power_cut_the_resume_clears_the_folder_and_finishes(self, batch,
                                                                        tmp_path):
        """A process that died left its marked folder, read-only by now:
        ``clear_stale`` must remove it, not just empty it, or the resume's own
        work folder cannot be made under the same run ID."""
        from test_pdf_workdir import mark_read_only

        whole = complete_run(config(batch, tmp_path / "whole"))
        cfg = config(batch, tmp_path / "cut")
        run_id = crashed_run(cfg, 9)
        stale = tmp_path / "cut" / WORK_DIRNAME / run_id
        stale.mkdir(parents=True, exist_ok=True)   # what the dead process left behind
        (stale / MARKER_NAME).write_bytes(MARKER_TEXT)
        (stale / LOCK_NAME).write_bytes(b"")
        (stale / "000001.bin").write_bytes(b"left by a process that died")
        for folder in (stale, stale.parent):
            mark_read_only(folder)
        try:
            resumed_run(cfg, run_id)
        except FileExistsError:
            assert False, "the resume tripped on the folder the dead process left"
        assert same_ledgers(tmp_path / "whole", whole.run_id, tmp_path / "cut", run_id)
        assert not (tmp_path / "cut" / WORK_DIRNAME).exists()


class TestWhatIsThrownAway:
    def test_rows_and_page_images_of_an_unfinished_document(self, batch, tmp_path):
        cfg = config(batch, tmp_path / "review", write_page_images=True)
        review = tmp_path / "review"
        whole = complete_run(config(batch, tmp_path / "whole", write_page_images=True))
        documents = [r for r in _read(tmp_path / "whole", whole.run_id, "documents")]
        s2 = next(r for r in documents if r["identity"].endswith("s2_mixed_rotation.pdf"))
        before_s2 = sum(int(r["page_count"] or 0) for r in documents
                        if int(r["doc_index"]) < int(s2["doc_index"]))
        # fail on the third page of S2: two of its pages and their images are on disk
        run_id = crashed_run(cfg, before_s2 + 3)
        index = s2["doc_index"]
        assert f"{index}_p2.png" in images(review, run_id)
        state = load_resume(review, run_id, fingerprint_digests(
            cfg, start(cfg, FakeScanner())[1].keys))
        assert isinstance(state, ResumeState)
        assert int(index) not in state.done and int(index) - 1 in state.done
        state.discard_unfinished()
        assert not any(name.startswith(f"{index}_") for name in images(review, run_id))
        assert f"{int(index) - 1}_p1.png" in images(review, run_id), "a done one's stays"
        for name in LEDGERS[1:]:
            assert not [r for r in _read(review, run_id, name) if r["doc_index"] == index]
        assert not [r for r in _read(review, run_id, "documents")
                    if int(r["doc_index"]) not in state.done]
        for name in LEDGERS:
            path = review / f"{run_id}_{name}.csv"
            assert path.read_bytes().startswith(b"\xef\xbb\xbf")
            assert not list(review.glob(f"{run_id}_{name}.csv.*")), "no temporary left"

    def test_the_subtree_of_an_unfinished_parent_is_redone(self, batch, tmp_path):
        """An attachment's row is written before its parent's: when the
        parent is not done, its finished children are not done either."""
        cfg = config(batch, tmp_path / "review")
        whole = complete_run(config(batch, tmp_path / "whole"))
        documents = _read(tmp_path / "whole", whole.run_id, "documents")
        ordered = sorted(documents, key=lambda r: int(r["doc_index"]))
        deep = next(r for r in ordered if r["identity"].endswith("mid.pdf!/deep.pdf"))
        pages_before = sum(int(r["page_count"] or 0) for r in ordered
                           if int(r["doc_index"]) <= int(deep["doc_index"]))
        # the page after deep.pdf's is z_late.pdf's: deep's and mid's rows are
        # written, top.pdf's is not
        run_id = crashed_run(cfg, pages_before + 1)
        written = {r["identity"].rsplit("!/", 1)[-1]
                   for r in _read(tmp_path / "review", run_id, "documents")}
        assert {"deep.pdf", "mid.pdf"} <= written
        state = load_resume(tmp_path / "review", run_id, fingerprint_digests(
            cfg, start(cfg, FakeScanner())[1].keys))
        assert int(deep["doc_index"]) not in state.done
        resumed_run(cfg, run_id)
        assert same_ledgers(tmp_path / "whole", whole.run_id, tmp_path / "review", run_id)


def _read(review, run_id, name):
    import csv

    with open(pathlib.Path(review) / f"{run_id}_{name}.csv", encoding=ENCODING,
              newline="") as fh:
        return list(csv.DictReader(fh))


# ──────────────────────────────────────────────────── refused changes ──
class TestChangesAreRefused:
    @pytest.fixture
    def done(self, batch, tmp_path):
        cfg = config(batch, tmp_path / "review", path_filter=("s1_", "s5_"),
                     require_all_filters=False)
        return cfg, crashed_run(cfg, 2)

    def _refused(self, cfg, run_id):
        with pytest.raises(ResumeRefused) as caught:
            resume_as_asked(cfg, run_id)
        return str(caught.value)

    def test_a_changed_setting_is_named(self, done):
        cfg, run_id = done
        message = self._refused(dataclasses.replace(cfg, dpi=100), run_id)
        assert "dpi" in message and "lean" not in message

    def test_a_changed_pattern_file_is_named(self, done, tmp_path):
        cfg, run_id = done
        patterns = tmp_path / "p.json"
        patterns.write_text('{"CASE": "CASE-\\\\d{4}"}', encoding="utf-8")
        first = dataclasses.replace(cfg, review_dir=str(tmp_path / "r2"),
                                    custom_pii_patterns=str(patterns))
        other_id = crashed_run(first, 2)
        patterns.write_text('{"CASE": "CASE-\\\\d{5}"}', encoding="utf-8")
        assert "custom_pii_patterns" in self._refused(first, other_id)

    def test_a_changed_library_version_is_named(self, done, monkeypatch):
        cfg, run_id = done
        real = config_module._result_versions

        def bumped():
            versions = real()
            versions["numpy"] = "0.0.1"
            return versions

        monkeypatch.setattr(config_module, "_result_versions", bumped)
        assert "versions.numpy" in self._refused(cfg, run_id)

    def test_a_changed_file_list_is_named(self, done, batch):
        cfg, run_id = done
        (batch / "s1_added.pdf").write_bytes(tiny_pdf("a new file"))
        message = self._refused(cfg, run_id)
        assert "plan" in message

    def test_a_changed_page_limit_is_a_new_run(self, done):
        cfg, run_id = done
        message = self._refused(dataclasses.replace(cfg, max_pages_per_document=5), run_id)
        assert "reading more pages is a new run" in message

    def test_what_does_not_change_results_is_accepted(self, done, tmp_path):
        cfg, run_id = done
        changed = dataclasses.replace(cfg, io_workers=4, strict=True, aws_region="eu-west-1",
                                      aws_access_key_id="AKIAEXAMPLE",
                                      aws_secret_access_key="example")
        result, _scanner = resumed_run(changed, run_id)
        assert result.run_id == run_id

    def test_a_run_that_does_not_exist(self, batch, tmp_path):
        cfg = config(batch, tmp_path / "review")
        with pytest.raises(ResumeRefused, match="no run"):
            resume_as_asked(cfg, "20261029_120000_0123abcd")

    def test_the_refusal_names_no_value(self, done):
        cfg, run_id = done
        message = self._refused(dataclasses.replace(cfg, dpi=100), run_id)
        assert "100" not in message and str(cfg.input_path) not in message


class TestTheRunId:
    def test_resume_uses_the_run_id_it_names(self, batch, tmp_path):
        cfg = config(batch, tmp_path / "review", resume="20261029_120000_0123abcd")
        assert PdfReviewRunner(cfg).run_id == "20261029_120000_0123abcd"
        with pytest.raises(ValueError, match="resume"):
            PdfReviewRunner(cfg, run_id="20261029_120000_0123abce")
