"""``pdf/review_audit.py`` -- the run audit: settings, versions, counts, kinds, timings.

PDF pipeline, Phase 5-7. Timings live only here, so the ledgers of two runs
of the same input are byte-identical. The audit is also the one artifact
that is pasted into tickets, so it carries no secret, path, file name or
identity -- tested by writing a run's worth of records full of planted ones
and searching the file for each.
"""
from __future__ import annotations

import dataclasses
import hashlib
import json
import os
import pathlib
import subprocess
import sys

import pytest

pytest.importorskip("pypdfium2")
pytest.importorskip("pypdf")

from deid_lab.pdf import memory, review_audit  # noqa: E402
from deid_lab.pdf.config import PdfReviewConfig  # noqa: E402
from deid_lab.pdf.review_audit import (  # noqa: E402
    document_record,
    page_record,
    ReviewAudit,
    run_end_record,
    run_resumed_record,
    environment,
    run_start_record,
)
from deid_lab.redaction.ocr_pii import PIIDetector  # noqa: E402
from deid_lab.utils.output_guard import OutputInsideRepositoryError  # noqa: E402
from deid_lab.utils.run_stamp import new_run_id, run_id_of  # noqa: E402

PKG_ROOT = pathlib.Path(__file__).resolve().parents[1]

RUN_START_KEYS = {"record", "config", "fingerprint", "fingerprint_items", "plan_digest",
                  "plan_units", "versions",
                  "threads", "memory_policy", "memory_estimate_bytes",
                  "memory_available_bytes", "page_limit", "dpi", "gliner_model", "census"}
COMMON = {"record", "run_id", "time"}
VERSION_KEYS = {"python", "deid_lab", "deid_lab_commit", "pypdfium2", "pdfium", "pypdf", "cryptography",
                "paddleocr", "paddle", "torch", "gliner", "transformers", "numpy", "opencv",
                "opencv_distributions"}
HEAVY = ("torch", "paddle", "paddleocr", "gliner", "transformers")


@pytest.fixture(autouse=True)
def known_memory(monkeypatch):
    monkeypatch.setattr(memory, "available_memory", lambda: 12_345_678_901)


def _cfg(tmp_path, **kwargs):
    return PdfReviewConfig(review_dir=str(tmp_path / "review"),
                           input_path=str(tmp_path / "in"), **kwargs)


# ─────────────────────────────────────────────────────────── run_start ──
class TestRunStart:
    def test_the_keys(self, tmp_path):
        record = run_start_record(_cfg(tmp_path), unit_keys=["a.pdf"])
        assert set(record) == RUN_START_KEYS
        assert record["record"] == "run_start"

    def test_the_page_limit_dpi_and_model(self, tmp_path):
        record = run_start_record(_cfg(tmp_path, max_pages_per_document=7, dpi=300),
                                  unit_keys=[])
        assert record["page_limit"] == 7 and record["dpi"] == 300
        assert run_start_record(_cfg(tmp_path), unit_keys=[])["page_limit"] is None
        import inspect

        default = inspect.signature(PIIDetector.__init__).parameters["model_name"].default
        assert record["gliner_model"] == default and "/" in default

    def test_the_thread_settings(self, tmp_path, monkeypatch):
        monkeypatch.setenv("OMP_NUM_THREADS", "3")
        threads = run_start_record(_cfg(tmp_path, torch_threads=5), unit_keys=[])["threads"]
        assert threads["torch_threads_configured"] == 5
        assert threads["omp_num_threads"] == "3"
        assert threads["cpu_count"] == os.cpu_count()
        assert "torch_threads" in threads

    def test_the_memory_policy_and_estimate(self, tmp_path):
        record = run_start_record(_cfg(tmp_path), unit_keys=[])
        assert record["memory_policy"] == dataclasses.asdict(memory.MemoryPolicy())
        assert record["memory_estimate_bytes"] == \
            memory.MemoryPolicy().estimate_peak_bytes(gliner=True) + memory.text_scan_bytes(4)
        assert record["memory_available_bytes"] == 12_345_678_901
        off = run_start_record(_cfg(tmp_path, image_scan=False, use_gliner=False),
                               unit_keys=[])
        assert off["memory_estimate_bytes"] == memory.IMPORT_BYTES

    def test_the_fingerprint_and_plan_digest(self, tmp_path):
        cfg = _cfg(tmp_path)
        record = run_start_record(cfg, unit_keys=["b.pdf", "a.zip"])
        assert record["fingerprint"] == cfg.fingerprint()
        assert record["plan_units"] == 2
        assert record["plan_digest"] == hashlib.sha256(b"a.zip\nb.pdf").hexdigest()
        assert run_start_record(cfg, unit_keys=["a.zip", "b.pdf"])["plan_digest"] == \
            record["plan_digest"]
        assert run_start_record(cfg, unit_keys=["a.zip", "c.pdf"])["plan_digest"] != \
            record["plan_digest"]

    def test_the_census_counts(self, tmp_path):
        class Census:
            counted = True

            def counts(self, limit):
                return {"units": 2, "pages": 9, "limit_seen": limit}
        record = run_start_record(_cfg(tmp_path, max_pages_per_document=4), unit_keys=[],
                                  census=Census())
        assert record["census"] == {"units": 2, "pages": 9, "limit_seen": 4}
        assert run_start_record(_cfg(tmp_path), unit_keys=[])["census"] is None

    def test_the_config_keeps_settings_and_drops_secrets_and_paths(self, tmp_path):
        patterns = tmp_path / "patterns.json"
        patterns.write_text('{"X": "x+"}', encoding="utf-8")
        cfg = _cfg(tmp_path, aws_access_key_id="AKIA-PLANTED", aws_secret_access_key="s3cr3t",
                   exclude_dir="/skip/", path_filter=("one", "two"),
                   custom_pii_patterns=str(patterns), max_pages_per_document=3)
        config = run_start_record(cfg, unit_keys=[])["config"]
        assert "aws_access_key_id" not in config and "aws_secret_access_key" not in config
        assert config["input_path"] == {"given": True, "s3": False}
        assert config["review_dir"] == "redacted" and config["exclude_dir"] == "redacted"
        assert config["path_filter"] == {"terms": 2}
        assert config["custom_pii_patterns"] == {
            "sha256": hashlib.sha256(patterns.read_bytes()).hexdigest()}
        assert config["max_pages_per_document"] == 3 and config["dpi"] == 200
        assert config["aws_region"] == "us-east-1"

    def test_every_config_field_is_placed(self):
        """A new field has to be put on one list: written, redacted or secret."""
        fields = {f.name for f in dataclasses.fields(PdfReviewConfig)}
        written = set(review_audit._AUDITED_FIELDS)
        redacted = set(review_audit._REDACTED_FIELDS)
        secret = set(review_audit._SECRET_FIELDS)
        assert written | redacted | secret == fields
        assert not (written & redacted or written & secret or redacted & secret)
        hidden = {f.name for f in dataclasses.fields(PdfReviewConfig) if not f.repr}
        assert hidden and hidden <= secret


# ─────────────────────────────────────────────────────────── versions ──
class TestEnvironment:
    def test_the_versions(self):
        from importlib import metadata

        versions = environment()["versions"]
        assert set(versions) == VERSION_KEYS
        assert versions["pypdf"] == metadata.version("pypdf")
        assert versions["python"] == ".".join(map(str, sys.version_info[:3]))
        for key, dist in (("torch", "torch"), ("gliner", "gliner"),
                          ("paddleocr", "paddleocr"), ("paddle", "paddlepaddle")):
            try:
                expected = metadata.version(dist)
            except metadata.PackageNotFoundError:
                expected = None
            assert versions[key] == expected, key

    def test_no_heavy_library_is_imported(self):
        """Versions come from package metadata: reading them must not import
        torch, paddle, PaddleOCR or GLiNER (seconds, gigabytes, threads)."""
        code = ("import sys, json\n"
                "import deid_lab.pdf.review_audit as a\n"
                f"heavy = {HEAVY!r}\n"
                "before = {m for m in sys.modules if m.split('.')[0] in heavy}\n"
                "env = a.environment()\n"
                "after = {m for m in sys.modules if m.split('.')[0] in heavy}\n"
                "print(json.dumps([sorted(before), sorted(after), env['versions']['torch']]))\n")
        env = dict(os.environ, PYTHONPATH=str(PKG_ROOT))
        proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True,
                              env=env, cwd=str(PKG_ROOT), timeout=300)
        assert proc.returncode == 0, proc.stderr[-2000:]
        before, after, torch_version = json.loads(proc.stdout.strip().splitlines()[-1])
        assert before == [] and after == [], after
        if torch_version is None:
            pytest.skip("torch is not installed here, so this proves less")

    def test_the_torch_threads_seen_without_importing_torch(self, monkeypatch):
        monkeypatch.delitem(sys.modules, "torch", raising=False)
        assert environment()["threads"]["torch_threads"] is None

        class FakeTorch:
            @staticmethod
            def get_num_threads():
                return 4
        monkeypatch.setitem(sys.modules, "torch", FakeTorch)
        assert environment()["threads"]["torch_threads"] == 4


# ──────────────────────────────────────────────────────────── records ──
class TestRecords:
    def test_document(self):
        record = document_record(3, statuses={"image": "ran", "metadata": "error"},
                                 error_kinds={"metadata": ["metadata_unreadable"]},
                                 details=["pypdf could not read the document"],
                                 torch_threads_seen=6, seconds=12.5)
        assert set(record) == {"record", "doc_index", "source_status", "statuses",
                               "error_kinds", "details", "torch_threads_seen", "seconds",
                               "attachment_bytes"}
        assert record["attachment_bytes"] == 0
        assert record["record"] == "document" and record["doc_index"] == 3
        assert record["torch_threads_seen"] == 6 and record["seconds"] == 12.5

    def test_the_fingerprint_items_are_digests_not_values(self, tmp_path):
        """5-8: what resume compares, per item -- and the audit holds no path."""
        cfg = _cfg(tmp_path)
        items = run_start_record(cfg, unit_keys=["batch/Jane_Doe.pdf"])["fingerprint_items"]
        assert {"dpi", "max_pages_per_document", "custom_pii_patterns", "plan",
                "versions.numpy"} <= set(items)
        assert all(len(v) == 16 for v in items.values())
        text = json.dumps(items)
        assert "Jane_Doe" not in text and str(tmp_path) not in text
        assert not {"io_workers", "review_dir", "aws_region", "strict"} & set(items)

    def test_document_error_kinds_are_values(self):
        from deid_lab.pdf.document import PdfErrorKind
        from deid_lab.pdf.scan import ScanError

        record = document_record(0, statuses={}, error_kinds={
            "image": [PdfErrorKind.RENDER_FAILED, ScanError(2, "gliner_failed", "x")]},
            seconds=1.0)
        assert record["error_kinds"] == {"image": ["render_failed", "gliner_failed"]}

    def test_page(self):
        record = page_record(3, 2, {"render_seconds": 0.5, "ocr_seconds": 11.25})
        assert record == {"record": "page", "doc_index": 3, "page_number": 2,
                          "timings": {"ocr_seconds": 11.25, "render_seconds": 0.5}}

    def test_run_resumed(self):
        assert run_resumed_record("20261016_120000_abcdef12", documents_done=4,
                                  documents_redone=1) == {
            "record": "run_resumed", "resumed_from": "20261016_120000_abcdef12",
            "documents_done": 4, "documents_redone": 1}

    @pytest.mark.parametrize("state", ["completed", "interrupted", "failed"])
    def test_run_end(self, state):
        record = run_end_record(state, counts={"documents": 3}, elapsed_seconds=9.5,
                                error_type="MemoryError" if state == "failed" else None)
        assert set(record) == {"record", "state", "counts", "elapsed_seconds", "error_type"}
        assert record["state"] == state

    def test_run_end_states_are_fixed(self):
        with pytest.raises(ValueError):
            run_end_record("done", counts={}, elapsed_seconds=1.0)


# ─────────────────────────────────────────────────────────── the file ──
def _lines(path):
    return path.read_text(encoding="utf-8").splitlines()


class TestTheFile:
    def test_the_name_carries_the_run_id(self, tmp_path):
        run_id = new_run_id()
        with ReviewAudit(tmp_path / "review", run_id) as audit:
            audit.write(page_record(0, 1, {"render_seconds": 0.1}))
        assert audit.path == (tmp_path / "review" / f"{run_id}_audit.jsonl").resolve()
        assert run_id_of(audit.path) == run_id
        assert [p.name for p in (tmp_path / "review").iterdir()] == [f"{run_id}_audit.jsonl"]

    def test_a_run_id_is_required(self, tmp_path):
        for bad in ("", "../x", "audit", "20261016_120000_abcdef12/../x"):
            with pytest.raises(ValueError):
                with ReviewAudit(tmp_path / "review", bad):
                    pass
        assert not (tmp_path / "review").exists()

    def test_inside_a_git_repository_is_refused(self, tmp_path):
        repo = tmp_path / "checkout"
        (repo / ".git").mkdir(parents=True)
        with pytest.raises(OutputInsideRepositoryError):
            with ReviewAudit(repo / "review", new_run_id()):
                pass
        assert not (repo / "review").exists()

    def test_flushed_after_every_record(self, tmp_path):
        with ReviewAudit(tmp_path, new_run_id()) as audit:
            audit.write(page_record(0, 1, {"render_seconds": 0.1}))
            assert len(_lines(audit.path)) == 1
            audit.write(page_record(0, 2, {"render_seconds": 0.2}))
            assert len(_lines(audit.path)) == 2

    def test_one_object_per_line_with_keys_in_order(self, tmp_path):
        run_id = new_run_id()
        with ReviewAudit(tmp_path, run_id) as audit:
            audit.write(run_start_record(_cfg(tmp_path), unit_keys=["k"]))
            audit.write(document_record(0, statuses={"text_layer": "ran", "image": "ran"},
                                        error_kinds={}, seconds=2.0))
            audit.write(run_end_record("completed", counts={"b": 1, "a": 2},
                                       elapsed_seconds=3.0))
        lines = _lines(audit.path)
        assert len(lines) == 3
        for line in lines:
            obj = json.loads(line)
            assert isinstance(obj, dict) and COMMON <= set(obj) and obj["run_id"] == run_id
            assert line == json.dumps(obj, sort_keys=True, ensure_ascii=True)
        assert [json.loads(line)["record"] for line in lines] == \
            ["run_start", "document", "run_end"]

    def test_appended_on_resume(self, tmp_path):
        run_id = new_run_id()
        with ReviewAudit(tmp_path, run_id) as audit:
            audit.write(run_end_record("interrupted", counts={}, elapsed_seconds=1.0))
        with ReviewAudit(tmp_path, run_id) as audit:
            audit.write(run_resumed_record(run_id, documents_done=1, documents_redone=0))
        assert [json.loads(line)["record"] for line in _lines(audit.path)] == \
            ["run_end", "run_resumed"]

    def test_a_record_missing_a_key_is_refused(self, tmp_path):
        with ReviewAudit(tmp_path, new_run_id()) as audit:
            record = page_record(0, 1, {})
            del record["timings"]
            with pytest.raises(ValueError):
                audit.write(record)
            with pytest.raises(ValueError):
                audit.write({"record": "something_else"})
        assert _lines(audit.path) == []


# ─────────────────────────────────────── nothing identifying, anywhere ──
class TestNothingIdentifying:
    PLANTED = ("AKIAPLANTEDKEY", "PLANTED-SECRET-VALUE", "Jane", "Doe", "Smith", "Fairbanks",
               "Jones", "visit.pdf", "labs.zip", "bucket-of-phi", "s3://", "/mnt/", "C:\\data",
               "C:/data", "\\\\server")

    def test_a_runs_worth_of_records(self, tmp_path, monkeypatch):
        folder = tmp_path / "Jones_patterns"
        folder.mkdir()
        patterns = folder / "Smith_rules.json"
        patterns.write_text('{"X": "x+"}', encoding="utf-8")
        review = tmp_path / "Patient_Jane_Doe_review"
        cfg = PdfReviewConfig(
            review_dir=str(review), input_path="s3://bucket-of-phi/Patient_Jane_Doe/",
            exclude_dir="/Smith_private/", path_filter=("Fairbanks",),
            aws_access_key_id="AKIAPLANTEDKEY", aws_secret_access_key="PLANTED-SECRET-VALUE",
            custom_pii_patterns=str(patterns), resume=None)
        chain = ("C:/data/Patient_Jane_Doe/labs.zip", "Doe/visit.pdf")
        details = [
            "FileNotFoundError: [Errno 2] No such file or directory: "
            "'C:\\data\\Patient_Jane_Doe\\labs.zip'",
            "could not read /mnt/Jane_Doe/visit.pdf (OSError)",
            "the object s3://bucket-of-phi/Patient_Jane_Doe/labs.zip ended early",
            "\\\\server\\share\\Smith\\visit.pdf is locked",
            "pdfium could not open labs.zip!/Doe/visit.pdf (error code 3: format)",
        ]
        run_id = new_run_id()
        with ReviewAudit(review, run_id) as audit:
            audit.write(run_start_record(cfg, unit_keys=list(chain)))
            audit.write(document_record(0, statuses={"image": "error"},
                                        error_kinds={"image": ["page_load_failed"]},
                                        details=details, torch_threads_seen=6, seconds=3.5,
                                        names=chain))
            audit.write(page_record(0, 1, {"render_seconds": 0.5}))
            audit.write(run_resumed_record(run_id, documents_done=1, documents_redone=0))
            audit.write(run_end_record("failed", counts={"documents": 1}, elapsed_seconds=4.0,
                                       error_type="OSError"))
        text = audit.path.read_text(encoding="utf-8")
        escaped = json.dumps(text)
        assert len(text.splitlines()) == 5
        for planted in self.PLANTED + (str(review), str(tmp_path), str(patterns)):
            assert planted not in text and planted not in escaped, planted
            assert json.dumps(planted)[1:-1] not in text, planted
        document = json.loads(text.splitlines()[1])
        assert len(document["details"]) == len(details)
        assert "error code 3: format" in document["details"][-1]
