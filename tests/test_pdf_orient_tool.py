"""``tools/pdf_orient.py`` -- page orientation over a folder, in counts only.

The tool is the dead-exports caller for ``deid_lab/pdf/ocr_engines.py`` (and,
from 3-2, ``orient.py``) until the PDF runner exists, and it is how the
orientation numbers in the commit messages are measured. Like
``tools/pdf_facts.py``: counts only, never a file name, and its optional
summary file refuses to land inside a checkout.

No PaddleOCR here: the engine cache is given a fake factory.
"""
from __future__ import annotations

import importlib.util
import itertools
import json
import pathlib
from collections import Counter

import pytest

pytest.importorskip("pypdfium2")
pytest.importorskip("pypdf")
pytest.importorskip("reportlab")

import pdf_corpus  # noqa: E402
from deid_lab.pdf.ocr_engines import OcrEngineCache  # noqa: E402

TOOL = pathlib.Path(__file__).resolve().parents[1] / "tools" / "pdf_orient.py"

#: Text regions the fake detector reports, page after page.
CYCLE = (0, 1, 2, 3, 7)


class FakeEngine:
    """Square regions, so the shape says nothing and all four are scored;
    every crop reads the same, so every scored page ties at 0 degrees."""

    def __init__(self, counts):
        self._counts = counts
        self.images = []

    def detect_text_regions(self, image):
        self.images.append(image.shape)
        return [(0.0, 0.0, 10.0, 10.0)] * next(self._counts)

    def recognize_crops(self, crops):
        return [("ABC", 0.8)] * len(crops)


class FakeFactory:
    def __init__(self):
        self.counts = itertools.cycle(CYCLE)
        self.built = []

    def __call__(self, **kwargs):
        engine = FakeEngine(self.counts)
        engine.kwargs = kwargs
        self.built.append(engine)
        return engine


@pytest.fixture(scope="module")
def tool():
    spec = importlib.util.spec_from_file_location("pdf_orient_tool", TOOL)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def synth(tmp_path_factory):
    return pdf_corpus.synth_corpus(tmp_path_factory)


@pytest.fixture
def factory(tool, monkeypatch):
    fake = FakeFactory()
    monkeypatch.setattr(tool, "OcrEngineCache", lambda **kw: OcrEngineCache(factory=fake, **kw))
    return fake


def _names(folder):
    names = set()
    for path in folder.iterdir():
        names.add(path.name)
        names.add(path.stem)
    return names


def _run(tool, capsys, *argv):
    code = tool.main([str(a) for a in argv])
    captured = capsys.readouterr()
    return code, captured.out, captured.err


def _expected_pages(manifest, first_only):
    """Pages the synthetic folder renders: every openable PDF, S9's locked one aside."""
    total = 0
    for doc in manifest["documents"]:
        if not doc["file"].endswith(".pdf") or doc["expected_error"]:
            continue
        total += 1 if first_only else len(doc["pages"])
    return total


class TestCounts:
    def test_every_page_is_counted_once(self, tool, synth, factory):
        folder, manifest = synth
        summary = tool.survey(folder, pages="all", engines=tool.OcrEngineCache())
        pages = _expected_pages(manifest, first_only=False)
        assert summary["pages"] == {"oriented": pages}           # no early exits
        regions = summary["text_regions"]
        expected = {"0": 0, "1-2": 0, "3+": 0}
        for count in itertools.islice(itertools.cycle(CYCLE), pages):
            expected["0" if count == 0 else "1-2" if count < 3 else "3+"] += 1
        assert regions == {k: v for k, v in expected.items() if v}
        assert summary["states"] == {"no_text": expected["0"],
                                     "too_little_text": expected["1-2"],
                                     "text": expected["3+"]}
        assert summary["rotations"] == {"none": expected["0"] + expected["1-2"],
                                        "0": expected["3+"]}
        assert summary["flagged"] == {"too_little_text": expected["1-2"],
                                      "weak_shape": expected["3+"]}
        assert summary["candidates"] == {"none": expected["0"] + expected["1-2"],
                                         "four": expected["3+"]}
        assert summary["seconds_per_page"]["mean"] is not None

    def test_first_means_page_one_of_each(self, tool, synth, factory):
        folder, manifest = synth
        summary = tool.survey(folder, pages="first", engines=tool.OcrEngineCache())
        assert summary["pages"]["oriented"] == _expected_pages(manifest, first_only=True)

    def test_engines_are_counted_and_shared(self, tool, synth, factory):
        folder, _manifest = synth
        summary = tool.survey(folder, pages="all", engines=tool.OcrEngineCache())
        assert summary["engines"]["built"] == len(factory.built) >= 1
        assert summary["engines"]["limits"] == sorted(
            e.kwargs["det_limit_side_len"] for e in factory.built)
        assert all(e.kwargs["strict"] is True and e.kwargs["drop_score"] == 0.0
                   for e in factory.built)
        assert "start_seconds" in summary["engines"]

    def test_failures_are_counted_by_kind(self, tool, synth, factory):
        folder, _manifest = synth
        summary = tool.survey(folder, pages="first", engines=tool.OcrEngineCache())
        assert summary["documents"]["failed"] >= 2           # not a PDF, password, truncated
        assert sum(summary["errors"].values()) == summary["documents"]["failed"]

    def test_an_ocr_failure_is_one_page_not_the_run(self, tool, synth, factory):
        """Seen on the corpus: oneDNN "could not create a primitive" under
        memory pressure. The page is counted and the run carries on."""
        from deid_lab.redaction.ocr_pii import OCRFailed

        folder, manifest = synth
        calls = itertools.count()

        def flaky(image):
            if next(calls) % 4 == 1:
                raise OCRFailed("could not create a primitive")
            return [(0.0, 0.0, 1.0, 1.0)] * 3

        cache = tool.OcrEngineCache()
        cache.for_limit(10_000).detect_text_regions = flaky
        summary = tool.survey(folder, pages="all", engines=cache)
        pages = _expected_pages(manifest, first_only=False)
        failed = len([i for i in range(pages) if i % 4 == 1])
        assert summary["page_errors"]["ocr_failed"] == failed
        assert summary["pages"]["oriented"] == pages - failed


class TestNoNames:
    def test_the_output_names_no_file(self, tool, synth, factory, capsys, tmp_path):
        folder, _manifest = synth
        out = tmp_path / "summary"
        code, printed, err = _run(tool, capsys, folder, "--pages", "all", "--out", out)
        assert code == 0
        written = (out / "pdf_orient_summary.json").read_text(encoding="utf-8")
        summary = json.loads(written)
        table = (out / "pdf_orient_pages.csv").read_text(encoding="utf-8")
        for name in _names(folder):
            assert name not in printed and name not in err and name not in written
            assert name not in table

    def test_the_page_rows(self, tool, synth, factory, capsys, tmp_path):
        """One row per oriented page: the pages.csv columns after a document
        number -- its position in name order, never its name."""
        import csv

        folder, _manifest = synth
        out = tmp_path / "rows"
        code, _printed, _err = _run(tool, capsys, folder, "--pages", "all", "--out", out)
        assert code == 0
        summary = json.loads((out / "pdf_orient_summary.json").read_text(encoding="utf-8"))
        with open(out / "pdf_orient_pages.csv", encoding="utf-8", newline="") as fh:
            rows = list(csv.DictReader(fh))
        assert len(rows) == summary["pages"]["oriented"]
        assert list(rows[0])[:3] == ["document", "page_number", "rotation"]
        assert "scan_rotations" in rows[0] and "orientation_scores" in rows[0]
        documents = [int(r["document"]) for r in rows]
        assert documents == sorted(documents) and documents[0] >= 1
        pdfs = sorted(p.name for p in folder.iterdir() if p.suffix == ".pdf")
        assert max(documents) <= len(pdfs)
        states = Counter(r["state"] for r in rows)
        assert dict(states) == summary["states"]

    def test_out_inside_a_checkout_is_refused(self, tool, synth, factory, capsys):
        folder, _manifest = synth
        inside = pathlib.Path(__file__).resolve().parent / "orient_out"
        code, _printed, err = _run(tool, capsys, folder, "--out", inside)
        assert code == 2 and "git" in err.lower()
        assert not inside.exists()
        assert factory.built == []

    def test_a_missing_folder_is_refused(self, tool, tmp_path, factory, capsys):
        code, _printed, _err = _run(tool, capsys, tmp_path / "nope")
        assert code == 2
        assert factory.built == []
