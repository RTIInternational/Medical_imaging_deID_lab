"""PDF pipeline 6-2: ``TqdmPdfObserver`` -- a terminal bar for a PDF review run.

A corpus run printed nothing for ~45 minutes: the runner emitted events and
nothing drew them. The bar draws pages done against the census's total
(when it counted them) and the documents.csv rows written -- **counts
only**. Every string it renders is checked here against a folder whose name
reveals a patient, the way the runner's own tests check its events.
"""
from __future__ import annotations

import io
import re
import shutil
import sys

import pytest

pytest.importorskip("pypdfium2")
pytest.importorskip("pypdf")
pytest.importorskip("reportlab")

import pdf_corpus  # noqa: E402
from test_pdf_runner import FakeScanner, config, run  # noqa: E402

from deid_lab.pdf import memory  # noqa: E402
from deid_lab.pdf.progress import NullPdfObserver, TqdmPdfObserver  # noqa: E402


@pytest.fixture(autouse=True)
def plenty_of_memory(monkeypatch):
    monkeypatch.setattr(memory, "available_memory", lambda: 10 ** 12)


@pytest.fixture(scope="module")
def synth(tmp_path_factory):
    return pdf_corpus.synth_corpus(tmp_path_factory)


@pytest.fixture
def batch(synth, tmp_path):
    """The synthetic set, copied into a folder with a revealing name, and a\n    review folder with another."""
    folder, manifest = synth
    source = tmp_path / "Patient_Jane_Doe_batch"
    shutil.copytree(folder, source)
    return source, tmp_path / "Review_Jane_Doe", manifest


def rendered(text: str) -> list:
    """Every state the bar drew: tqdm redraws in place with ``\\r``."""
    return [part.strip() for part in re.split(r"[\r\n]+", text) if part.strip()]


def names(folder) -> set:
    found = {str(folder), folder.name, "Jane", "Doe"}
    for path in folder.rglob("*"):
        found.update({path.name, path.stem})
    return {n for n in found if len(n) > 2}


class TestTheEvents:
    """Driven event by event, as the runner calls them."""

    def test_pages_against_the_census_total(self, capsys):
        bar = TqdmPdfObserver()
        bar.on_run_start(documents=2, pages=5, label="PDF review")
        bar.on_document_start(index=1, pages_to_scan=3)
        for number in (1, 2, 3):
            bar.on_page_done(index=1, page_number=number, pages_to_scan=3, state="text")
        bar.on_document_done(index=1, status="clean", complete=True, findings=0)
        bar.on_finish(documents=1, complete=1, incomplete=0, errors=0, elapsed=1.0)
        last = rendered(capsys.readouterr().err)[-1]
        assert last.startswith("PDF review:"), last
        assert "3/5" in last and "page" in last
        assert "documents 1 (2 selected)" in last

    def test_without_a_census_it_counts_pages_with_no_total(self, capsys):
        """An S3 run without ``census_s3``: the pages are not known in advance."""
        bar = TqdmPdfObserver()
        bar.on_run_start(documents=4, pages=None, label="PDF review")
        for number in (1, 2):
            bar.on_page_done(index=1, page_number=number, pages_to_scan=2, state="text")
        bar.on_finish(documents=1, complete=1, incomplete=0, errors=0, elapsed=1.0)
        last = rendered(capsys.readouterr().err)[-1]
        assert re.search(r"\b2page", last.replace(" ", "")), last
        assert not re.search(r"\d/\d", last) and "%" not in last, last
        assert "documents 0 (4 selected)" in last

    def test_every_document_row_is_counted_attachments_too(self, capsys):
        bar = TqdmPdfObserver()
        bar.on_run_start(documents=1, pages=1, label="PDF review")
        for index in (1, 2, 3):
            bar.on_document_done(index=index, status="findings", complete=True, findings=2)
        bar.on_finish(documents=3, complete=3, incomplete=0, errors=0, elapsed=1.0)
        assert "documents 3 (1 selected)" in rendered(capsys.readouterr().err)[-1]

    def test_the_label_is_the_runs(self, capsys):
        bar = TqdmPdfObserver(label="fallback")
        bar.on_run_start(documents=1, pages=1, label="the run's own")
        bar.on_finish(documents=0, complete=0, incomplete=0, errors=0, elapsed=0.0)
        assert rendered(capsys.readouterr().err)[-1].startswith("the run's own:")
        bar = TqdmPdfObserver(label="fallback")
        bar.on_run_start(documents=1, pages=1, label="")
        bar.on_finish(documents=0, complete=0, incomplete=0, errors=0, elapsed=0.0)
        assert rendered(capsys.readouterr().err)[-1].startswith("fallback:")

    def test_finish_closes_the_bar_and_a_heartbeat_redraws_it(self, capsys):
        bar = TqdmPdfObserver()
        bar.on_run_start(documents=1, pages=2, label="PDF review")
        bar.on_page_done(index=1, page_number=1, pages_to_scan=2, state="text")
        capsys.readouterr()
        bar.on_heartbeat(done_pages=1, elapsed=31.0)
        assert "1/2" in capsys.readouterr().err
        bar.on_finish(documents=1, complete=1, incomplete=0, errors=0, elapsed=40.0)
        capsys.readouterr()
        bar.on_page_done(index=1, page_number=2, pages_to_scan=2, state="text")
        bar.on_heartbeat(done_pages=2, elapsed=41.0)
        assert capsys.readouterr().err == "", "a closed bar draws nothing"

    def test_events_before_the_run_starts_draw_nothing(self, capsys):
        bar = TqdmPdfObserver()
        bar.on_discovery_complete(pdfs=3, archives=1, unsupported=0, unreadable=0,
                                  unrecognised=2)
        bar.on_page_done(index=1, page_number=1, pages_to_scan=1, state="text")
        bar.on_document_done(index=1, status="clean", complete=True, findings=0)
        bar.on_heartbeat(done_pages=1, elapsed=1.0)
        assert capsys.readouterr().err == ""

    def test_disabled_draws_nothing(self, capsys):
        bar = TqdmPdfObserver(disable=True)
        bar.on_run_start(documents=1, pages=1, label="PDF review")
        bar.on_page_done(index=1, page_number=1, pages_to_scan=1, state="text")
        bar.on_finish(documents=1, complete=1, incomplete=0, errors=0, elapsed=1.0)
        assert capsys.readouterr().err == ""

    def test_it_supplies_every_event(self):
        """A run calls all seven; the observer is a NullPdfObserver underneath."""
        assert isinstance(TqdmPdfObserver(), NullPdfObserver)


class TestARun:
    """A real run (patterns only, the fake image scan) drawn by the bar."""

    def test_it_draws_counts_and_never_a_name(self, batch, capsys):
        source, review, manifest = batch
        cfg = config(source, review, use_gliner=False)
        _runner, result = run(cfg, observer=TqdmPdfObserver())
        captured = capsys.readouterr()
        states = rendered(captured.err)
        assert states, "the bar drew nothing"
        last = states[-1]
        opened = [d for d in manifest["documents"] if d["is_pdf"] and not d["expected_error"]]
        pages = sum(len(d["pages"]) for d in opened)
        assert f"{result.pages_scanned}/{pages}" in last, last
        assert f"documents {result.documents} ({len(manifest['documents'])} selected)" in last
        for text in states + rendered(captured.out):
            for name in names(source) | {str(review), review.name}:
                assert name not in text, (name, text)

    def test_a_bar_that_cannot_write_does_not_fail_the_run(self, batch, monkeypatch):
        """A closed stream raises on every redraw; the runner's wrapper
        (``_SafePdfObserver``) swallows it, and the run finishes."""
        source, review, manifest = batch
        closed = io.StringIO()
        closed.close()
        monkeypatch.setattr(sys, "stderr", closed)
        _runner, result = run(config(source, review, use_gliner=False),
                              observer=TqdmPdfObserver())
        opened = [d for d in manifest["documents"] if d["is_pdf"] and not d["expected_error"]]
        assert result.pages_scanned == sum(len(d["pages"]) for d in opened)
