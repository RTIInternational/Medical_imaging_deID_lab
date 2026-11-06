"""PDF pipeline 5-6: the runner -- discover, select, census, run -- and its progress events.

No PaddleOCR, no GLiNER. The text, metadata and annotation scans are the real
ones with ``PIIDetector(use_gliner=False)`` (patterns only). The image scan
is either a fake that returns page rows (:class:`FakeScanner`), or the real
``scan_image`` on the fake bar-reading OCR engine of
``test_pdf_image_scan.py``, on PDFs whose "lines" are grey bars.

What these hold the runner to, above all: **every document and every page
has a row**, a document is reported clean only when every scan read all of
it, and no event, log line or printed count names a file.
"""
from __future__ import annotations

import csv
import json
import logging
import pathlib
import shutil

import numpy as np
import pytest

pytest.importorskip("pypdfium2")
pytest.importorskip("pypdf")
pytest.importorskip("reportlab")

import pdf_corpus  # noqa: E402
from pdf_containers_fixtures import std_zip, tiny_pdf  # noqa: E402
from test_pdf_attachments import attach, encrypted  # noqa: E402
from test_pdf_image_scan import cache_for  # noqa: E402
from test_pdf_scan_image import LINE_1, LINE_2, LINE_3, THREE, pdf as bars_pdf  # noqa: E402

from deid_lab.pdf import memory  # noqa: E402
from deid_lab.pdf import runner as runner_module  # noqa: E402
from deid_lab.pdf.config import SCANS, PdfReviewConfig  # noqa: E402
from deid_lab.pdf.containers import ArchiveLimits  # noqa: E402
from deid_lab.pdf.image_scan import IMAGE_PAGE_COLUMNS, IMAGE_SCAN_COLUMNS  # noqa: E402
from deid_lab.pdf.ledgers import verify_row  # noqa: E402
from deid_lab.pdf.progress import NullPdfObserver, resolve_pdf_observer  # noqa: E402
from deid_lab.pdf.render import PageImage  # noqa: E402
from deid_lab.pdf.runner import PdfReviewPlan, PdfReviewResult, PdfReviewRunner  # noqa: E402
from deid_lab.pdf.scan import ScanError, ScanResult  # noqa: E402
from deid_lab.redaction.ocr_pii import PIIDetector  # noqa: E402
from deid_lab.utils.output_guard import OutputInsideRepositoryError  # noqa: E402
from deid_lab.utils.run_stamp import RUN_ID_RE  # noqa: E402

PATTERNS = PIIDetector(use_gliner=False)
PKG_ROOT = pathlib.Path(__file__).resolve().parents[1]


# ──────────────────────────────────────────────────────────── the fakes ──
#: What a failing scan's exception says: a path and an identity, which must
#: never reach a ledger, the audit or a log (5-12: the type name only).
SECRET = "Zelda Quimby"
SECRET_MESSAGE = f"made to fail reading {SECRET}'s chart, C:\\Secret\\chart_2261.pdf"


class Crash(BaseException):
    """What a crash looks like to the run: not an ``Exception``, so it ends
    the run (as KeyboardInterrupt or a dying process would)."""


def fake_page_row(number, *, state="text", flagged=False, findings=0, rotations="0"):
    """An IMAGE_PAGE_COLUMNS row as scan_image writes one, with timings."""
    row = dict.fromkeys(IMAGE_PAGE_COLUMNS, "")
    row.update(page_number=number, image_state=state,
               clean=state in ("text", "no_text") and findings == 0, dpi_requested=72,
               dpi_used=72, findings=findings, gliner_failed=0, flagged=flagged,
               rotation=0, orientation_state="text", scan_rotations=rotations,
               orientation_seconds=0.25, ocr_seconds=1.5, pii_seconds=0.5)
    return row


def fake_finding(number, box=1):
    row = dict.fromkeys(IMAGE_SCAN_COLUMNS)
    row.update(page_number=number, box_number=box, text="SSN 123-45-6789", confidence=0.9,
               rotation=0, rotations_read="0", readings_merged=1, dpi=72, px_x0=10.0,
               px_y0=10.0, px_x1=50.0, px_y1=20.0, x0=10.0, y0=70.0, x1=50.0, y1=80.0,
               gliner="off", label="SSN", source="pattern", start=4, end=15,
               matched="123-45-6789", score=1.0)
    return row


class FakeScanner:
    """scan_image's shape: a page row for every page, the asked ones read.

    *findings* maps a page count (the document's) and page number to
    findings; *states* likewise to an image_state; *fail_on* raises *error*
    on the n-th page read -- a ``RuntimeError`` by default, which the run
    records as an unexpected error in that document and goes on past (5-12);
    a :class:`Crash` ends the run, as a power cut would (for resume)."""

    def __init__(self, *, findings=None, states=None, fail_on=None, error=RuntimeError,
                 fail_after_drawing=False):
        self.findings = findings or {}
        self.states = states or {}
        self.fail_on = fail_on
        self.error = error
        self.fail_after_drawing = fail_after_drawing
        self.calls = []

    def __call__(self, handle, detector, engines, *, pages=None, dpi=200,
                 detect_all_text=False, lean=True, memory_policy=None, batch_size=16,
                 on_page=None):
        self.calls.append({"pages": list(pages), "dpi": dpi,
                           "detect_all_text": detect_all_text, "lean": lean,
                           "batch_size": batch_size, "policy": memory_policy,
                           "detector": detector, "engines": engines})
        failing = self.fail_on is not None and len(self.calls) == self.fail_on
        if failing and not self.fail_after_drawing:
            raise self.error(SECRET_MESSAGE)
        count = handle.page_count
        rows, page_rows = [], []
        for number in pages:
            found = self.findings.get((count, number), 0)
            state = self.states.get((count, number), "text")
            row = fake_page_row(number, state=state, findings=found)
            mine = [fake_finding(number, box) for box in range(1, found + 1)]
            rows.extend(mine)
            page_rows.append(row)
            if on_page is not None:
                pixels = np.full((40, 30, 3), 250, dtype=np.uint8)
                on_page(PageImage(number, pixels, 72, 72, 72, None), row, tuple(mine))
        if failing:
            raise self.error(SECRET_MESSAGE)            # after the page image was drawn
        for number in range(1, count + 1):
            if number not in pages:
                page_rows.append(dict(fake_page_row(number, state="not_scanned"),
                                      image_state="not_scanned", clean=False))
        return ScanResult(rows=tuple(rows), errors=(), read_counts={},
                          pages=tuple(page_rows))


class Recording(NullPdfObserver):
    """Every event and its keyword arguments."""

    def __init__(self):
        self.events = []

    def __getattribute__(self, name):
        if name.startswith("on_"):
            events = object.__getattribute__(self, "events")
            return lambda **kwargs: events.append((name, kwargs))
        return object.__getattribute__(self, name)


@pytest.fixture(autouse=True)
def plenty_of_memory(monkeypatch):
    monkeypatch.setattr(memory, "available_memory", lambda: 10 ** 12)


@pytest.fixture(scope="module")
def synth(tmp_path_factory):
    return pdf_corpus.synth_corpus(tmp_path_factory)


@pytest.fixture
def batch(synth, tmp_path):
    """The synthetic set, copied into a folder with a revealing name."""
    folder, manifest = synth
    source = tmp_path / "Patient_Jane_Doe_batch"
    shutil.copytree(folder, source)
    return source, tmp_path / "review", manifest


def config(source, review, **over):
    over.setdefault("dpi", 72)
    return PdfReviewConfig(review_dir=str(review), input_path=str(source), **over)


def run(cfg, *, scanner=None, observer=None, engines=None, detector=PATTERNS, census=True):
    runner = PdfReviewRunner(cfg, observer=observer, detector=detector, engines=engines,
                             image_scanner=scanner or FakeScanner())
    plan = runner.select(runner.discover())
    counted = runner.census(plan) if census else None
    result = runner.run(plan, census=counted)
    return runner, result


def run_accepted(cfg, **kwargs):
    """:func:`run`, with a row the ledgers refused as inconsistent -- a
    page left out, a ``complete`` the page limit contradicts -- reported as
    the failed expectation it is."""
    try:
        return run(cfg, **kwargs)
    except ValueError as exc:
        assert False, f"the ledgers refused a row the runner built: {exc}"
    except Exception as exc:  # noqa: BLE001 -- 5-12: one document's error is recorded
        assert False, (f"the run stopped on {type(exc).__name__}, which it should have "
                       "recorded in that document and gone past")


def read(path):
    with open(path, encoding="utf-8-sig", newline="") as fh:
        return list(csv.DictReader(fh))


def ledgers(review, result):
    return {name: read(pathlib.Path(review) / file)
            for name, file in result.artifacts.items() if file.endswith(".csv")}


def audit(review, result):
    path = pathlib.Path(review) / result.artifacts["audit"]
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def by_identity(rows, suffix):
    found = [r for r in rows if r["identity"].endswith(suffix)]
    assert len(found) == 1, (suffix, [r["identity"] for r in found])
    return found[0]


def one_folder(tmp_path, files, name="in"):
    folder = tmp_path / name
    folder.mkdir()
    for file, data in files.items():
        (folder / file).write_bytes(data)
    return folder


# ───────────────────────────────────────────────────── models and steps ──
class TestTheSteps:
    def test_no_model_before_run_and_one_detector_in_it(self, batch, monkeypatch):
        """Decided 2026-10-14: models load in run(), once -- never in the
        constructor, discover, select, census or the preflight -- so the
        notebook can look at the plan first."""
        import deid_lab.redaction.ocr_pii as ocr_mod

        def explode(*_args, **_kwargs):
            raise AssertionError("a model was built before run()")

        monkeypatch.setattr(ocr_mod.OCREngine, "__init__", explode)
        monkeypatch.setattr(ocr_mod.PIIDetector, "__init__", explode)
        source, review, _ = batch
        cfg = config(source, review, use_gliner=False)
        runner = PdfReviewRunner(cfg, observer=NullPdfObserver(), image_scanner=FakeScanner())
        plan = runner.select(runner.discover())
        census = runner.census(plan)
        cfg.validate(census=census)

        built = []
        monkeypatch.setattr(runner_module, "PIIDetector",
                            lambda **kwargs: built.append(kwargs) or PATTERNS)
        runner.run(plan, census=census)
        assert len(built) == 1
        assert built[0]["torch_threads"] == cfg.torch_threads
        assert built[0]["use_gliner"] is False

    def test_the_plan_and_the_selection(self, batch):
        source, review, manifest = batch
        runner = PdfReviewRunner(config(source, review, path_filter=("s9_",), max_files=2),
                                 image_scanner=FakeScanner())
        found = runner.discover()
        assert isinstance(found, PdfReviewPlan)
        assert len(found.units) == 3
        chosen = runner.select(found)
        assert [pathlib.Path(k).name for k in chosen.keys] == [
            "s9_owner_only.pdf", "s9_truncated.pdf"]

    def test_the_input_filter_reports_without_the_input(self, batch, caplog):
        """The shared NameFilter logs its listing label -- the input path --
        whenever path_filter is set; the runner's says "the input"."""
        source, review, _ = batch
        caplog.set_level(logging.DEBUG)
        PdfReviewRunner(config(source, review, path_filter=("s9_",)),
                        image_scanner=FakeScanner()).discover()
        logged = "\n".join(r.getMessage() for r in caplog.records)
        assert str(source) not in logged and source.name not in logged

    def test_a_run_id_is_one_minted_by_new_run_id(self, batch):
        source, review, _ = batch
        runner = PdfReviewRunner(config(source, review))
        assert RUN_ID_RE.match(runner.run_id).group(1) == runner.run_id
        with pytest.raises(ValueError, match="run_id"):
            PdfReviewRunner(config(source, review), run_id="../x")

    def test_inside_a_git_checkout_nothing_is_written(self, batch):
        source, _review, _ = batch
        inside = PKG_ROOT / "tests" / "runner_out"
        assert not inside.exists()
        try:
            with pytest.raises(OutputInsideRepositoryError):
                run(config(source, inside))
            assert not inside.exists()
        finally:
            if inside.exists():
                shutil.rmtree(inside)

    @staticmethod
    def _files(review):
        return sorted(p.relative_to(review).as_posix() for p in pathlib.Path(review).rglob("*")) \
            if pathlib.Path(review).exists() else []

    def _refused(self, cfg):
        """run() on *cfg*: the PreflightRefused it raises, after checking
        that nothing was written and no model was built."""
        built = []
        runner = PdfReviewRunner(cfg, detector=PATTERNS, image_scanner=FakeScanner())
        plan = runner.select(runner.discover())
        before = self._files(cfg.review_dir)
        original = runner._models
        runner._models = lambda: built.append(1) or original()
        try:
            runner.run(plan)
        except runner_module.PreflightRefused as exc:
            refused = exc
        except Exception as exc:  # noqa: BLE001 -- e.g. resume refusing first
            assert False, f"run() raised {type(exc).__name__}, not PreflightRefused"
        else:
            assert False, "run() started"
        assert self._files(cfg.review_dir) == before
        assert built == []
        return refused

    def test_no_pii_detector_refuses_the_run_strict_or_not(self, batch):
        """Decided 2026-11-05: the runner itself refuses the errors that
        stop every --run (STOPS_EVERY_RUN), so a notebook calling run()
        directly cannot report documents clean with no detector on."""
        source, review, _ = batch
        for strict in (False, True):
            cfg = config(source, review, use_gliner=False, use_builtin_patterns=False,
                         strict=strict)
            refused = self._refused(cfg)
            assert refused.checks == ("no-pii-detector",)
            assert "no-pii-detector" in str(refused)

    def test_an_unusable_pattern_file_refuses_the_run(self, batch, tmp_path):
        source, review, _ = batch
        patterns = tmp_path / "Patient_Jane_Doe_patterns.json"
        patterns.write_text('{"mrn": "MRN[0-9"}', encoding="utf-8")
        refused = self._refused(config(source, review, use_gliner=False,
                                       custom_pii_patterns=str(patterns)))
        assert refused.checks == ("pattern-file-unusable",)
        assert "Patient_Jane_Doe" not in str(refused)       # check IDs only, never a path

    def test_a_resume_is_refused_before_anything_changes(self, batch, tmp_path):
        source, review, _ = batch
        first, result = run(config(source, review, use_gliner=False))
        patterns = tmp_path / "broken.json"
        patterns.write_text("not json", encoding="utf-8")
        cfg = config(source, review, use_gliner=False, custom_pii_patterns=str(patterns),
                     resume=result.run_id)
        written = {name: (pathlib.Path(review) / file).read_bytes()
                   for name, file in result.artifacts.items()}
        refused = self._refused(cfg)
        assert refused.checks == ("pattern-file-unusable",)
        assert {name: (pathlib.Path(review) / file).read_bytes()
                for name, file in result.artifacts.items()} == written

    def test_errors_outside_the_list_still_leave_the_run_to_the_tool(self, batch):
        """Every other preflight error stops a run only under the tool's
        strict; run() itself refuses only STOPS_EVERY_RUN's."""
        source, review, _ = batch
        cfg = config(source, review, use_gliner=False, dpi=10, strict=True)
        assert {f.check for f in cfg.validate().errors} - runner_module.STOPS_EVERY_RUN
        run(cfg)


# ──────────────────────────────────────────── every document, every page ──
class TestEveryDocumentAndPage:
    def test_every_record_is_a_row_and_every_page_too(self, batch):
        source, review, manifest = batch
        _runner, result = run(config(source, review))
        rows = ledgers(review, result)
        documents, pages = rows["documents"], rows["pages"]
        assert all(verify_row(r) for r in documents)
        # one row per document, refusal, archive and member -- 23 records from
        # the source -- and S6's attached text file: 24
        assert len(documents) == result.documents == 24
        assert len({r["doc_index"] for r in documents}) == 24
        assert len({r["identity"] for r in documents}) == 24
        s6_file = by_identity(documents, "_labs.txt")
        assert (s6_file["container"], s6_file["source_status"]) == ("attachment", "not_pdf")
        assert s6_file["parent_index"] == by_identity(documents, "s6_annotations.pdf")[
            "doc_index"]
        for row in documents:
            if row["open_status"] == "ok":
                numbers = sorted(int(p["page_number"]) for p in pages
                                 if p["doc_index"] == row["doc_index"])
                assert numbers == list(range(1, int(row["page_count"]) + 1)), row["identity"]
            else:
                assert not [p for p in pages if p["doc_index"] == row["doc_index"]]
        expected_pages = sum(len(d["pages"]) for d in manifest["documents"]
                             if d["is_pdf"] and not d["expected_error"])
        assert len(pages) == expected_pages == result.pages_scanned
        assert result.pages_skipped == 0

    def test_locked_and_broken_files_are_errors_never_clean(self, batch):
        source, review, _ = batch
        _runner, result = run(config(source, review))
        documents = ledgers(review, result)["documents"]
        locked = by_identity(documents, "s9_user_password.pdf")
        cut = by_identity(documents, "s9_truncated.pdf")
        fake = by_identity(documents, "s8_not_really.pdf")
        assert (locked["open_status"], cut["open_status"]) == ("encrypted", "corrupt")
        assert fake["source_status"] == "not_pdf" and fake["open_status"] == ""
        for row in (locked, cut, fake):
            assert (row["complete"], row["clean"]) == ("False", "False")
            assert {row[f"{s}_status"] for s in ("image", "text", "metadata",
                                                 "annotations")} == {"not_run"}
        owner = by_identity(documents, "s9_owner_only.pdf")
        assert owner["open_status"] == "ok" and owner["encrypted"] == "True"
        assert result.errors >= 3

    def test_archive_members_and_their_archives(self, batch):
        source, review, _ = batch
        _runner, result = run(config(source, review))
        documents = ledgers(review, result)["documents"]
        member = by_identity(documents, "s8_nested.zip!/inner.zip!/deep/scan.pdf")
        assert (member["container"], member["depth"]) == ("archive", "2")
        assert member["open_status"] == "ok"
        summary = by_identity(documents, "s8_nested.zip")
        assert summary["kind"] == "archive" and summary["clean"] == "False"

    def test_an_archives_own_row_is_a_container_counted_apart(self, batch):
        """5-14 (decided 2026-11-02): a walked archive's own row reads
        ``container`` -- never clean -- and is counted in ``containers``,
        not in complete, incomplete, clean or errors, so "incomplete" only
        means documents that were not fully scanned."""
        source, review, _ = batch
        observer = Recording()
        _runner, result = run_accepted(config(source, review), observer=observer)
        documents = ledgers(review, result)["documents"]
        archives = [r for r in documents if r["kind"] == "archive"]
        assert len(archives) == 4                    # s8_in.zip, s8_nested.zip, inner.zip, .tar.gz
        assert {(r["incomplete_reasons"], r["complete"], r["clean"]) for r in archives} == {
            ("container", "False", "False")}
        assert result.containers == 4 and result.counts().get("containers") == 4
        assert (result.complete + result.incomplete + result.containers
                + result.not_pdf_attachments) == result.documents
        assert result.incomplete == sum(r["complete"] == "False" and r["kind"] == "pdf"
                                        for r in documents)
        assert not any("not_run:" in r["incomplete_reasons"] for r in documents)
        statuses = {kw["index"]: kw["status"] for e, kw in observer.events
                    if e == "on_document_done"}
        assert sorted(statuses[int(r["doc_index"])] for r in archives) == ["container"] * 4

    def test_clean_means_complete_with_no_finding(self, batch):
        source, review, _ = batch
        _runner, result = run(config(source, review))
        documents = ledgers(review, result)["documents"]
        for row in documents:
            assert row["clean"] == str(row["complete"] == "True"
                                       and row["findings_total"] == "0")
        clean_twin = by_identity(documents, "s5_metadata_clean.pdf")
        assert clean_twin["metadata_findings"] == "0"
        planted = by_identity(documents, "s5_metadata.pdf")
        assert int(planted["metadata_findings"]) > 0 and planted["clean"] == "False"
        assert result.clean == sum(r["clean"] == "True" for r in documents)
        assert result.complete == sum(r["complete"] == "True" for r in documents)
        assert result.incomplete == (result.documents - result.complete - result.containers
                                     - result.not_pdf_attachments)

    def test_a_documents_scan_rows_and_pages_come_before_its_row(self, batch):
        source, review, _ = batch
        _runner, result = run(config(source, review))
        rows = ledgers(review, result)
        assert all(r["identity"] for name in rows for r in rows[name])
        text = rows["text_layer"]
        assert text, "S4's text layer has findings"
        indexes = {r["doc_index"] for r in text}
        documents = {r["doc_index"]: r for r in rows["documents"]}
        for index in indexes:
            assert int(documents[index]["text_findings"]) == sum(
                r["doc_index"] == index and r["label"] != "" for r in text)


# ─────────────────────────────────────────────────── scans and the limit ──
class TestScansAndTheLimit:
    def test_a_scan_turned_off_makes_every_document_incomplete(self, batch):
        source, review, _ = batch
        _runner, result = run(config(source, review, annotation_scan=False))
        rows = ledgers(review, result)
        assert result.complete == 0 and result.clean == 0
        for row in rows["documents"]:
            assert row["complete"] == "False"
            if row["kind"] == "archive":
                assert row["incomplete_reasons"] == "container"    # 5-14: not a document
                continue
            if row["kind"] == "entry":
                assert row["incomplete_reasons"] == "attached_not_pdf"     # 5-15
                continue
            assert "scan_off:annotations" in row["incomplete_reasons"].split(";")
            assert row["annotations_status"] == "not_run"
            assert row["annotation_findings"] == ""
        assert {p["annotation_findings"] for p in rows["pages"]} == {""}
        assert rows["annotations"] == []

    def test_the_page_limit_gives_partial_and_rows_for_the_rest(self, batch):
        source, review, manifest = batch
        scanner = FakeScanner()
        _runner, result = run_accepted(config(source, review, max_pages_per_document=1),
                                       scanner=scanner)
        rows = ledgers(review, result)
        s2 = by_identity(rows["documents"], "s2_mixed_rotation.pdf")
        count = int(s2["page_count"])
        assert count > 1
        assert (s2["image_status"], s2["text_status"]) == ("partial", "partial")
        assert (s2["metadata_status"], s2["annotations_status"]) == ("ran", "ran")
        assert s2["complete"] == "False" and "page_limit" in s2["incomplete_reasons"]
        assert (s2["pages_in_scope"], s2["pages_skipped_by_limit"]) == ("1", str(count - 1))
        skipped = [p for p in rows["pages"] if p["doc_index"] == s2["doc_index"]
                   and p["page_number"] != "1"]
        assert len(skipped) == count - 1
        assert {(p["in_scope"], p["skip_reason"], p["image_status"], p["text_status"])
                for p in skipped} == {("False", "page_limit", "not_run", "not_run")}
        assert all(call["pages"] == [1] for call in scanner.calls)
        assert result.pages_skipped == sum(len(d["pages"]) - 1 for d in manifest["documents"]
                                           if d["is_pdf"] and not d["expected_error"])

    def test_each_page_is_read_alone(self, batch):
        """Decision 12 (2026-10-14): the text layer and the image page by
        page, so the page limit and resume work cleanly."""
        source, review, _ = batch
        scanner = FakeScanner()
        _runner, result = run(config(source, review), scanner=scanner)
        assert all(len(call["pages"]) == 1 for call in scanner.calls)
        assert len(scanner.calls) == result.pages_scanned

    def test_the_scan_settings_reach_the_image_scan(self, batch):
        source, review, _ = batch
        scanner = FakeScanner()
        run(config(source, review, detect_all_text=True, lean=False, batch_size=4, dpi=100,
                   path_filter=("s1_",)), scanner=scanner)
        call = scanner.calls[0]
        assert (call["dpi"], call["detect_all_text"], call["lean"], call["batch_size"]) == (
            100, True, False, 4)
        assert call["detector"] is PATTERNS
        assert isinstance(call["policy"], memory.MemoryPolicy)

    def test_the_text_scans_take_their_own_batch(self, batch, monkeypatch):
        """5-11: GLiNER reads the text-layer, metadata and annotation scans'
        texts ``text_batch_size`` at a time (4 by default: their peak is
        GLiNER's loading, not 2.3 GB above it at 16); the image scan keeps
        ``batch_size``."""
        seen = {}
        for name in ("scan_text_layer", "scan_metadata", "scan_annotations"):
            real = getattr(runner_module, name)

            def spy(*args, _real=real, _name=name, **kwargs):
                seen.setdefault(_name, set()).add(kwargs.get("batch_size"))
                return _real(*args, **kwargs)

            monkeypatch.setattr(runner_module, name, spy)
        source, review, _ = batch
        scanner = FakeScanner()
        run(config(source, review, path_filter=("s1_",)), scanner=scanner)
        assert seen == dict.fromkeys(seen, {4}) and len(seen) == 3
        assert scanner.calls[0]["batch_size"] == 16
        seen.clear()
        run(config(source, review / "two", path_filter=("s1_",), text_batch_size=2,
                   batch_size=8), scanner=scanner)
        assert seen == dict.fromkeys(seen, {2}) and len(seen) == 3
        assert scanner.calls[-1]["batch_size"] == 8

    def test_an_image_finding_reaches_every_ledger(self, batch):
        source, review, _ = batch
        scanner = FakeScanner(findings={(1, 1): 2})
        _runner, result = run(config(source, review, path_filter=("s1_",)), scanner=scanner)
        rows = ledgers(review, result)
        [doc] = rows["documents"]
        assert (doc["image_findings"], doc["pages_with_findings"], doc["clean"]) == (
            "2", "1", "False")
        assert [r["label"] for r in rows["image_scan"]] == ["SSN", "SSN"]
        assert rows["pages"][0]["image_findings"] == "2"
        assert result.findings["image"] == 2

    def test_an_image_page_that_failed_is_an_error(self, batch):
        source, review, _ = batch
        scanner = FakeScanner(states={(1, 1): "error"})
        _runner, result = run(config(source, review, path_filter=("s1_",)), scanner=scanner)
        rows = ledgers(review, result)
        [doc] = rows["documents"]
        assert doc["image_status"] == "error" and doc["page_errors"] == "1"
        assert "page_errors" in doc["incomplete_reasons"] and doc["clean"] == "False"
        assert rows["pages"][0]["image_status"] == "error"

    def test_xfa_does_not_block(self, batch, monkeypatch):
        """Decided 2026-10-12: XFA's datasets are listed as not scanned; the
        xfa_form error does not make a document incomplete."""
        real = runner_module.scan_annotations

        def with_xfa(handle, detector, **kwargs):
            got = real(handle, detector, **kwargs)
            return ScanResult(rows=got.rows, read_counts=got.read_counts,
                              errors=got.errors + (ScanError(None, "xfa_form", "XFA"),))

        monkeypatch.setattr(runner_module, "scan_annotations", with_xfa)
        source, review, _ = batch
        _runner, result = run(config(source, review, path_filter=("s5_metadata_clean",)))
        [doc] = ledgers(review, result)["documents"]
        assert doc["xfa_form"] == "True" and "xfa_form" in doc["scan_errors"]
        assert (doc["annotations_status"], doc["complete"], doc["clean"]) == (
            "ran", "True", "True")


# ─────────────────────────────────────────────────────────── attachments ──
def _parent(tmp_path, **attached):
    child = tiny_pdf("Patient SSN 123-45-6789 seen")
    zipped = std_zip([("inner.pdf", tiny_pdf("MRN 22618841 noted"))])
    base = tiny_pdf("A parent with nothing to find")
    data = attach(base, document=[("child.pdf", child), ("bundle.zip", zipped)]
                  + list(attached.get("more", [])))
    return one_folder(tmp_path, {"parent.pdf": data})


class TestAttachments:
    def test_an_attached_pdf_and_zip_are_documents_of_their_own(self, tmp_path):
        source = _parent(tmp_path)
        review = tmp_path / "review"
        _runner, result = run(config(source, review))
        rows = ledgers(review, result)
        documents = rows["documents"]
        parent = by_identity(documents, "parent.pdf")
        child = by_identity(documents, "parent.pdf!/child.pdf")
        inner = by_identity(documents, "parent.pdf!/bundle.zip!/inner.pdf")
        bundle = by_identity(documents, "parent.pdf!/bundle.zip")
        assert (child["container"], child["parent_index"], child["depth"]) == (
            "attachment", parent["doc_index"], "1")
        assert (inner["container"], inner["parent_index"], inner["depth"]) == (
            "archive", parent["doc_index"], "2")
        assert bundle["kind"] == "archive"
        assert parent["nested_documents"] == "3"
        assert [r["identity"] for r in documents][-1].endswith("parent.pdf"), \
            "the parent's row is written last, after its attachments'"
        assert int(child["text_findings"]) >= 1 and int(inner["text_findings"]) >= 1
        found = {r["identity"].split("!/", 1)[1] for r in rows["text_layer"]}
        assert found == {"child.pdf", "bundle.zip!/inner.pdf"}
        assert parent["text_findings"] == "0"
        assert "attachment_pdfs" not in parent["not_scanned"], "attachments are scanned"

    def test_an_attached_pdf_has_its_own_attachments_read(self, tmp_path):
        grandchild = tiny_pdf("SSN 123-45-6788 within")
        child = attach(tiny_pdf("Middle layer"), document=[("deep.pdf", grandchild)])
        source = one_folder(tmp_path, {"top.pdf": attach(tiny_pdf("Top"),
                                                         document=[("mid.pdf", child)])})
        review = tmp_path / "review"
        _runner, result = run(config(source, review))
        documents = ledgers(review, result)["documents"]
        mid = by_identity(documents, "top.pdf!/mid.pdf")
        deep = by_identity(documents, "top.pdf!/mid.pdf!/deep.pdf")
        assert deep["parent_index"] == mid["doc_index"] and deep["depth"] == "2"
        assert int(deep["text_findings"]) >= 1
        assert mid["nested_documents"] == "1"
        identities = [r["identity"] for r in documents]
        assert identities.index(deep["identity"]) < identities.index(mid["identity"]) \
            < identities.index(by_identity(documents, "top.pdf")["identity"])

    def test_encrypted_and_damaged_attachments_are_error_rows(self, tmp_path):
        """Decided 2026-10-26: a damaged attached PDF is passed through and
        recorded as an error by the runner, as a loose one is."""
        good = tiny_pdf("Fine")
        source = one_folder(tmp_path, {"p.pdf": attach(tiny_pdf("Parent"), document=[
            ("locked.pdf", encrypted(good)), ("broken.pdf", pdf_corpus.xref_and_trailer_cut(
                pdf_corpus.inherited_boxes_pdf()))])})
        review = tmp_path / "review"
        _runner, result = run(config(source, review))
        documents = ledgers(review, result)["documents"]
        locked = by_identity(documents, "p.pdf!/locked.pdf")
        broken = by_identity(documents, "p.pdf!/broken.pdf")
        assert locked["source_status"] == "encrypted_member"
        assert (broken["source_status"], broken["open_status"]) == ("ok", "corrupt")
        for row in (locked, broken):
            assert (row["complete"], row["clean"]) == ("False", "False")
        assert result.errors >= 2

    def test_an_attached_non_pdf_is_listed_apart_and_never_clean(self, batch):
        """5-15 (decided 2026-11-02): an attached file that is not a PDF is
        its own category -- ``attached_not_pdf``, counted in
        ``not_pdf_attachments``, not as an error or incomplete -- never
        clean, and still in its parent's not-scanned list."""
        source, review, _ = batch
        observer = Recording()
        _runner, result = run_accepted(config(source, review), observer=observer)
        documents = ledgers(review, result)["documents"]
        labs = by_identity(documents, "_labs.txt")
        assert (labs["kind"], labs["source_status"], labs["container"]) == (
            "entry", "not_pdf", "attachment")
        assert (labs["incomplete_reasons"], labs["complete"], labs["clean"]) == (
            "attached_not_pdf", "False", "False")
        assert result.not_pdf_attachments == 1
        assert result.counts().get("not_pdf_attachments") == 1
        assert (result.complete + result.incomplete + result.containers
                + result.not_pdf_attachments) == result.documents
        parent = by_identity(documents, "s6_annotations.pdf")
        assert "attachment_contents:1" in parent["not_scanned"].split(";")
        # the three that claimed to be PDFs are the errors: named .pdf, locked, truncated
        assert result.errors == result.incomplete == 3
        statuses = {kw["index"]: kw["status"] for e, kw in observer.events
                    if e == "on_document_done"}
        assert statuses[int(labs["doc_index"])] == "attached_not_pdf"

    def test_an_attachment_that_claims_to_be_a_pdf_and_is_not_is_an_error(self, tmp_path):
        source = one_folder(tmp_path, {"p.pdf": attach(tiny_pdf("Parent"), document=[
            ("fake.pdf", b"not a pdf at all"), ("notes.txt", b"synthetic notes")])})
        review = tmp_path / "review"
        _runner, result = run_accepted(config(source, review))
        documents = ledgers(review, result)["documents"]
        fake = by_identity(documents, "p.pdf!/fake.pdf")
        notes = by_identity(documents, "p.pdf!/notes.txt")
        assert (fake["kind"], fake["source_status"], fake["incomplete_reasons"]) == (
            "pdf", "not_pdf", "not_pdf")
        assert notes["incomplete_reasons"] == "attached_not_pdf"
        assert (result.errors, result.not_pdf_attachments) == (1, 1)
        parent = by_identity(documents, "p.pdf")
        assert "attachment_contents:2" in parent["not_scanned"].split(";")

    def test_one_byte_budget_across_the_archive_and_its_attachments(self, tmp_path,
                                                                    monkeypatch):
        """The listed key's budget is charged by the archive walk and then by
        the attachments of the PDFs in it: once the walk has spent it, an
        attachment is refused ``archive_total_limit``."""
        attached = tiny_pdf("Attached " + "x" * 20)
        member = attach(tiny_pdf("Member"), document=[("a.pdf", attached)])
        zipped = std_zip([("m.pdf", member)])
        source = one_folder(tmp_path, {"z.zip": zipped})
        limit = len(member) + len(attached) - 1         # the walk fits, the two do not
        monkeypatch.setattr(PdfReviewConfig, "archive_limits", property(
            lambda self: ArchiveLimits(max_total_bytes=limit)))
        review = tmp_path / "review"
        _runner, result = run(config(source, review))
        documents = ledgers(review, result)["documents"]
        assert by_identity(documents, "z.zip!/m.pdf")["open_status"] == "ok"
        assert by_identity(documents, "z.zip!/m.pdf!/a.pdf")["source_status"] == \
            "archive_total_limit"

    def test_a_loose_pdfs_attachments_have_a_budget_of_their_own(self, tmp_path,
                                                                 monkeypatch):
        attached = tiny_pdf("Attached")
        source = one_folder(tmp_path, {"a.pdf": attach(tiny_pdf("A"), document=[
            ("x.pdf", attached)]), "b.pdf": attach(tiny_pdf("B"), document=[
                ("y.pdf", attached)])})
        monkeypatch.setattr(PdfReviewConfig, "archive_limits", property(
            lambda self: ArchiveLimits(max_total_bytes=len(attached) + 10)))
        review = tmp_path / "review"
        _runner, result = run(config(source, review))
        documents = ledgers(review, result)["documents"]
        assert by_identity(documents, "a.pdf!/x.pdf")["open_status"] == "ok"
        assert by_identity(documents, "b.pdf!/y.pdf")["open_status"] == "ok"


# ────────────────────────────────────────────────────────── page images ──
TABLE = {(1, 0): ("Patient MRN 22618841 seen today", 0.97),
         (2, 0): ("Room 12 on the third floor", 0.97),
         (3, 0): ("Call 919-555-0155 before noon", 0.97),
         (4, 0): ("Seen in the morning clinic", 0.97),
         (5, 0): ("Follow up in the spring", 0.97),
         (6, 0): ("Bring the earlier letters", 0.97)}
NOTHING = [(4, LINE_1), (5, LINE_2), (6, LINE_3)]


class TestPageImages:
    """The real image scan on the bar-reading engine: a page with a finding
    and an ink-without-text page get an image (decided 2026-10-28); a page
    read with nothing found does not."""

    def _run(self, tmp_path, **over):
        pages = [THREE, NOTHING, [(9, LINE_1)]]           # finding; nothing; ink, no text
        source = one_folder(tmp_path, {"bars.pdf": bars_pdf(pages)})
        review = tmp_path / "review"
        cache, _built = cache_for(TABLE)
        over.setdefault("write_page_images", True)
        _runner, result = run(config(source, review, **over),
                              scanner=runner_module.scan_image, engines=cache)
        return review, result

    def test_which_pages_get_an_image(self, tmp_path):
        review, result = self._run(tmp_path)
        rows = ledgers(review, result)
        assert [p["image_state"] for p in rows["pages"]] == ["text", "text", "ink_no_text"]
        folder = review / result.artifacts["page_images"]
        assert sorted(p.name for p in folder.iterdir()) == ["1_p1.png", "1_p3.png"]
        assert result.page_images == 2

    def test_no_images_unless_asked(self, tmp_path):
        review, result = self._run(tmp_path, write_page_images=False)
        assert "page_images" not in result.artifacts
        assert not any(p.name.endswith("_page_images") for p in review.iterdir())

    def test_detect_all_text_reaches_the_drawing(self, tmp_path, monkeypatch):
        seen = []
        real = runner_module.write_page_image

        def spy(*args, **kwargs):
            seen.append(kwargs)
            return real(*args, **kwargs)

        monkeypatch.setattr(runner_module, "write_page_image", spy)
        self._run(tmp_path, detect_all_text=True)
        assert [k["detect_all_text"] for k in seen] == [True, True, True]
        assert [k["ink_no_text"] for k in seen] == [False, False, True]
        assert all(k["doc_index"] == 1 and k["first_rotation"] == 0 for k in seen)


# ─────────────────────────────────────────────── the audit and the result ──
class TestTheAuditAndTheResult:
    def test_the_audit_records_the_run(self, batch):
        source, review, _ = batch
        _runner, result = run(config(source, review))
        records = audit(review, result)
        kinds = [r["record"] for r in records]
        assert kinds[0] == "run_start" and kinds[-1] == "run_end"
        assert kinds.count("document") == result.documents
        assert kinds.count("page") == result.pages_scanned
        assert records[-1]["state"] == "completed"
        assert {r["run_id"] for r in records} == {result.run_id}
        page = next(r for r in records if r["record"] == "page")
        assert {"ocr_seconds", "text_seconds", "page_seconds"} <= set(page["timings"])

    def test_timings_only_in_the_audit(self, batch):
        source, review, _ = batch
        _runner, result = run(config(source, review))
        for name, rows in ledgers(review, result).items():
            assert not any(c.endswith("_seconds") for c in (rows[0] if rows else {})), name

    def test_two_runs_write_byte_identical_ledgers(self, batch, tmp_path):
        source, _review, _ = batch
        first_dir, second_dir = tmp_path / "one", tmp_path / "two"
        _r, first = run(config(source, first_dir))
        _r, second = run(config(source, second_dir))
        for name in ("documents", "pages", "image_scan", "text_layer", "metadata",
                     "annotations"):
            one = (first_dir / first.artifacts[name]).read_bytes()
            two = (second_dir / second.artifacts[name]).read_bytes()
            assert one == two, name

    def test_the_result_carries_counts_and_file_names_only(self, batch):
        source, review, _ = batch
        _runner, result = run(config(source, review))
        assert isinstance(result, PdfReviewResult)
        assert set(result.findings) == set(SCANS)
        for name, file in result.artifacts.items():
            assert file.startswith(result.run_id) and "/" not in file and "\\" not in file
            assert (review / file).exists(), name
        assert set(result.artifacts) >= {"documents", "pages", "image_scan", "text_layer",
                                         "metadata", "annotations", "audit"}
        counts = result.counts()
        assert all(isinstance(v, int) for v in counts.values())
        assert not (review / ".deid_pdf_work").exists(), "the work folder is removed"

    def test_the_memory_estimate_and_the_peak_are_reported(self, batch):
        """5-10: the preflight's estimate, and the process's peak commit at
        the end, in the result and the audit's run_end."""
        source, review, _ = batch
        _runner, result = run(config(source, review, path_filter=("s1_",)))
        assert result.memory_estimate_bytes == memory.MemoryPolicy().estimate_peak_bytes(
            gliner=True) + memory.text_scan_bytes(4)
        assert result.peak_commit_bytes is not None and result.peak_commit_bytes > 10 ** 7
        end = audit(review, result)[-1]
        assert (end["memory_estimate_bytes"], end["peak_commit_bytes"]) == (
            result.memory_estimate_bytes, result.peak_commit_bytes)
        assert "memory_estimate_bytes" not in result.counts(), "counts are counts"

    def test_a_crashed_run_is_recorded_failed(self, batch):
        source, review, _ = batch
        runner = PdfReviewRunner(config(source, review), detector=PATTERNS,
                                 image_scanner=FakeScanner(fail_on=3, error=Crash))
        plan = runner.select(runner.discover())
        with pytest.raises(Crash):
            runner.run(plan)
        last = last_audit_record(review, runner.run_id)
        assert (last["record"], last["state"], last["error_type"]) == (
            "run_end", "failed", "Crash")


def last_audit_record(review, run_id):
    path = pathlib.Path(review) / f"{run_id}_audit.jsonl"
    return json.loads(path.read_text(encoding="utf-8").splitlines()[-1])


def pages_before(documents, suffix):
    """Pages read before the document named *suffix*'s first page."""
    target = int(by_identity(documents, suffix)["doc_index"])
    return sum(int(r["page_count"] or 0) for r in documents if int(r["doc_index"]) < target)


def everything_written(review, result_or_id):
    run_id = getattr(result_or_id, "run_id", result_or_id)
    return "\n".join(p.read_text(encoding="utf-8-sig") for p in pathlib.Path(review).glob(
        f"{run_id}_*") if p.is_file())


# ────────────────────────────────────────────── 5-12: an unexpected error ──
class TestAnUnexpectedErrorInOneDocument:
    """Decided 2026-11-02: an exception no scan turns into a recorded error
    makes that document an error row -- ``unexpected:<type name>``, never
    its message -- and the run goes on. What it had written stays, and the
    pages it did not reach get rows saying so, so every ledger check holds."""

    def _whole(self, batch, tmp_path):
        source, _review, _ = batch
        whole_dir = tmp_path / "whole"
        _r, whole = run(config(source, whole_dir))
        return whole_dir, whole, ledgers(whole_dir, whole)

    def test_a_document_that_fails_mid_page_is_an_error_and_the_run_goes_on(
            self, batch, tmp_path, caplog):
        source, review, _ = batch
        whole_dir, whole, whole_rows = self._whole(batch, tmp_path)
        before = pages_before(whole_rows["documents"], "s2_mixed_rotation.pdf")
        observer = Recording()
        caplog.set_level(logging.DEBUG)
        _r, result = run_accepted(config(source, review), observer=observer,
                                  scanner=FakeScanner(fail_on=before + 3))
        rows = ledgers(review, result)
        documents = rows["documents"]
        assert all(verify_row(r) for r in documents)
        s2 = by_identity(documents, "s2_mixed_rotation.pdf")
        assert s2["incomplete_reasons"] == "unexpected:RuntimeError"
        assert (s2["complete"], s2["clean"], s2["open_status"]) == ("False", "False", "ok")
        assert {s2[f"{s}_status"] for s in ("image", "text", "metadata", "annotations")} \
            == {"error"}
        pages = sorted((p for p in rows["pages"] if p["doc_index"] == s2["doc_index"]),
                       key=lambda p: int(p["page_number"]))
        assert [p["page_number"] for p in pages] == [str(n) for n in range(1, 7)]
        assert [(p["in_scope"], p["skip_reason"]) for p in pages] == \
            [("True", "")] * 2 + [("False", "unexpected")] * 4
        assert {(p["image_status"], p["text_status"]) for p in pages[2:]} == {
            ("not_run", "not_run")}
        assert (s2["pages_in_scope"], s2["pages_skipped_by_limit"]) == ("2", "0")
        # the run went on: every other document reads as in a run that never failed
        others = [r for r in documents if r["doc_index"] != s2["doc_index"]]
        assert others == [r for r in whole_rows["documents"]
                          if r["doc_index"] != s2["doc_index"]]
        assert (result.documents, result.errors) == (whole.documents, whole.errors + 1)
        assert result.pages_scanned == whole.pages_scanned - 4
        records = audit(review, result)
        assert records[-1]["state"] == "completed"
        [record] = [r for r in records if r["record"] == "document"
                    and r["doc_index"] == int(s2["doc_index"])]
        assert record["unexpected"] == "RuntimeError"
        done = [kw for e, kw in observer.events if e == "on_document_done"
                and kw["index"] == int(s2["doc_index"])]
        assert [kw["status"] for kw in done] == ["error"]
        # the type name only: the message never reaches a ledger, the audit or a log
        assert SECRET not in everything_written(review, result)
        assert SECRET not in "\n".join(r.getMessage() for r in caplog.records)
        assert "RuntimeError" in "\n".join(r.getMessage() for r in caplog.records)

    def test_one_that_fails_before_it_opens(self, batch, tmp_path, monkeypatch):
        real = runner_module._file_sha256

        def failing(payload):
            if payload.path is not None and str(payload.path).endswith("s1_baseline.pdf"):
                raise OSError(SECRET_MESSAGE)
            return real(payload)

        monkeypatch.setattr(runner_module, "_file_sha256", failing)
        source, review, _ = batch
        _r, result = run_accepted(config(source, review, path_filter=("s1_", "s5_"),
                                         require_all_filters=False))
        documents = ledgers(review, result)["documents"]
        s1 = by_identity(documents, "s1_baseline.pdf")
        assert s1["incomplete_reasons"] == "unexpected:OSError"
        assert (s1["open_status"], s1["page_count"], s1["clean"]) == ("", "", "False")
        assert {s1[f"{s}_status"] for s in ("image", "text", "metadata", "annotations")} \
            == {"not_run"}
        assert result.errors == 1 and result.documents == len(documents) > 1
        assert SECRET not in everything_written(review, result)

    def test_one_that_fails_in_a_whole_document_scan(self, batch, tmp_path, monkeypatch):
        real = runner_module.scan_metadata

        def failing(handle, detector, **kwargs):
            if handle.page_count == 6:
                raise KeyError(SECRET_MESSAGE)
            return real(handle, detector, **kwargs)

        monkeypatch.setattr(runner_module, "scan_metadata", failing)
        source, review, _ = batch
        _r, result = run_accepted(config(source, review, path_filter=("s2_", "s1_"),
                                         require_all_filters=False))
        rows = ledgers(review, result)
        s2 = by_identity(rows["documents"], "s2_mixed_rotation.pdf")
        assert s2["incomplete_reasons"] == "unexpected:KeyError"
        assert s2["page_count"] == "6" and s2["metadata_findings"] == "0"
        pages = [p for p in rows["pages"] if p["doc_index"] == s2["doc_index"]]
        assert {(p["in_scope"], p["skip_reason"]) for p in pages} == {("False", "unexpected")}
        assert len(pages) == 6
        assert by_identity(rows["documents"], "s1_baseline.pdf")["complete"] == "True"

    def test_an_attachment_that_fails_leaves_its_parent_read(self, tmp_path):
        source = _parent(tmp_path)
        review = tmp_path / "review"
        # the parent's page is read first, then its first attachment's: that one fails
        _r, result = run_accepted(config(source, review), scanner=FakeScanner(fail_on=2))
        documents = ledgers(review, result)["documents"]
        parent = by_identity(documents, "parent.pdf")
        [failed] = [r for r in documents if r["incomplete_reasons"].startswith("unexpected")]
        assert failed["incomplete_reasons"] == "unexpected:RuntimeError"
        assert failed["parent_index"] == parent["doc_index"]
        assert parent["complete"] == "True" and parent["nested_documents"] == "3"
        others = [r for r in documents if r["kind"] == "pdf" and r is not failed]
        assert len(others) == 2 and all(r["complete"] == "True" for r in others)
        assert result.errors == 1

    def test_the_page_image_of_a_page_without_its_row_is_removed(self, tmp_path):
        """The image scan drew the page, then failed: the page has no row of
        its own (it reads not reached), so it keeps no image either."""
        source = one_folder(tmp_path, {"a.pdf": tiny_pdf("A"), "b.pdf": tiny_pdf("B")})
        review = tmp_path / "review"
        scanner = FakeScanner(findings={(1, 1): 1}, fail_on=2, fail_after_drawing=True)
        _r, result = run_accepted(config(source, review, write_page_images=True),
                                  scanner=scanner)
        documents = ledgers(review, result)["documents"]
        failed = by_identity(documents, "b.pdf")
        assert failed["incomplete_reasons"] == "unexpected:RuntimeError"
        folder = review / result.artifacts["page_images"]
        index = by_identity(documents, "a.pdf")["doc_index"]
        assert sorted(p.name for p in folder.iterdir()) == [f"{index}_p1.png"]
        assert result.page_images == 1

    # ── what still ends the run: the ledgers or the audit failing ──
    def test_a_ledger_refusing_a_row_still_ends_the_run(self, batch, monkeypatch):
        real = runner_module.page_row
        calls = []

        def inconsistent(*args, **kwargs):
            row = real(*args, **kwargs)
            calls.append(1)
            if len(calls) == 3:
                row["findings_total"] = 99            # the page's findings add to less
            return row

        monkeypatch.setattr(runner_module, "page_row", inconsistent)
        source, review, _ = batch
        runner = PdfReviewRunner(config(source, review), detector=PATTERNS,
                                 image_scanner=FakeScanner())
        with pytest.raises(Exception) as caught:
            runner.run(runner.select(runner.discover()))
        assert type(caught.value) is ValueError and "findings_total" in str(caught.value)
        last = last_audit_record(review, runner.run_id)
        assert (last["state"], last["error_type"]) == ("failed", "ValueError")
        assert len(read(pathlib.Path(review) / f"{runner.run_id}_documents.csv")) == 2

    def test_a_ledger_that_cannot_be_written_ends_the_run(self, batch, monkeypatch):
        real = runner_module.LedgerWriter.document
        calls = []

        def full_disk(self, row):
            calls.append(1)
            if len(calls) == 3:
                raise OSError(28, "No space left on device")
            return real(self, row)

        monkeypatch.setattr(runner_module.LedgerWriter, "document", full_disk)
        source, review, _ = batch
        runner = PdfReviewRunner(config(source, review), detector=PATTERNS,
                                 image_scanner=FakeScanner())
        with pytest.raises(Exception) as caught:
            runner.run(runner.select(runner.discover()))
        assert type(caught.value) is OSError
        last = last_audit_record(review, runner.run_id)
        assert (last["state"], last["error_type"]) == ("failed", "OSError")

    def test_an_audit_that_cannot_be_written_ends_the_run(self, batch, monkeypatch):
        real = runner_module.ReviewAudit.write
        pages = []

        def failing(self, record):
            if record.get("record") == "page":
                pages.append(1)
                if len(pages) == 2:
                    raise OSError(28, "No space left on device")
            return real(self, record)

        monkeypatch.setattr(runner_module.ReviewAudit, "write", failing)
        source, review, _ = batch
        runner = PdfReviewRunner(config(source, review), detector=PATTERNS,
                                 image_scanner=FakeScanner())
        with pytest.raises(Exception) as caught:
            runner.run(runner.select(runner.discover()))
        assert type(caught.value) is OSError
        last = last_audit_record(review, runner.run_id)
        assert (last["state"], last["error_type"]) == ("failed", "OSError")


# ─────────────────────────────────────────────────── progress, no names ──
class TestProgressNamesNothing:
    def _names(self, folder: pathlib.Path):
        names = {str(folder), folder.name}
        for path in folder.rglob("*"):
            names.update({path.name, path.stem})
        return {n for n in names if len(n) > 3}

    def test_events_carry_counts_and_states_only(self, batch, caplog, capsys):
        source, review, _ = batch
        observer = Recording()
        caplog.set_level(logging.DEBUG)
        _runner, result = run(config(source, review, path_filter=("s",)), observer=observer)
        names = [e for e, _ in observer.events]
        assert names[0] == "on_discovery_complete" and names[-1] == "on_finish"
        assert names.count("on_document_start") == names.count("on_document_done") == \
            result.documents
        assert names.count("on_page_done") == result.pages_scanned
        secrets = self._names(source)
        for _event, kwargs in observer.events:
            for value in kwargs.values():
                assert isinstance(value, (int, float, str, type(None))), value
                if isinstance(value, str):
                    assert not any(s in value for s in secrets), value
                    assert "/" not in value and "\\" not in value
        finish = observer.events[-1][1]
        assert (finish["documents"], finish["complete"], finish["errors"]) == (
            result.documents, result.complete, result.errors)
        logged = "\n".join(r.getMessage() for r in caplog.records)
        out = capsys.readouterr()
        for name in secrets:
            assert name not in logged and name not in out.out and name not in out.err, name

    def test_the_document_events(self, batch):
        source, review, _ = batch
        observer = Recording()
        run(config(source, review, path_filter=("s9_", "s1_"), require_all_filters=False),
            observer=observer)
        done = {kw["index"]: kw for e, kw in observer.events if e == "on_document_done"}
        assert {kw["status"] for kw in done.values()} <= {"clean", "findings", "incomplete",
                                                          "error", "container",
                                                          "attached_not_pdf"}
        assert sorted(kw["status"] for kw in done.values()).count("error") == 2

    def test_a_broken_observer_cannot_fail_the_run(self, batch):
        class Broken(NullPdfObserver):
            def on_page_done(self, **_kwargs):
                raise BrokenPipeError("closed")

        source, review, _ = batch
        _runner, result = run(config(source, review, path_filter=("s1_",)),
                              observer=Broken())
        assert result.documents == 1

    def test_resolve(self):
        quiet = resolve_pdf_observer(None)
        assert resolve_pdf_observer(quiet) is quiet
        quiet.on_run_start(documents=1, pages=None, label="x")
