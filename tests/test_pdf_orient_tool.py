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

import numpy as np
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
        self.released = 0

    def detect_text_regions(self, image):
        self.images.append(image.shape)
        return [(0.0, 0.0, 10.0, 10.0)] * next(self._counts)

    def recognize_crops(self, crops):
        return [("ABC", 0.8)] * len(crops)

    def release_workspace(self):
        self.released += 1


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

    def test_early_exits_are_counted(self, tool, synth, monkeypatch):
        """Wide regions read confidently: every page stops at 0 degrees."""
        class Confident(FakeEngine):
            def detect_text_regions(self, image):
                return [(0.0, 20.0 * i, 100.0, 20.0 * i + 10.0) for i in range(5)]

            def recognize_crops(self, crops):
                return [("ABCDEFGHIJ", 0.95)] * len(crops)

        monkeypatch.setattr(tool, "OcrEngineCache", lambda **kw: OcrEngineCache(
            factory=lambda **k: Confident(itertools.cycle([0])), **kw))
        folder, manifest = synth
        summary = tool.survey(folder, pages="all", engines=tool.OcrEngineCache())
        pages = _expected_pages(manifest, first_only=False)
        assert summary["pages"] == {"oriented": pages, "early_exit": pages}
        assert summary["rotations"] == {"0": pages} and summary["flagged"] == {}
        assert summary["candidates"] == {"one": pages}          # stopped after the first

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


class TestMemory:
    """4b-M: the tool is the dead-exports caller for ``pdf/memory.py`` until
    the image scan exists. One engine at the policy's limit serves every
    page, orientation included; each page is planned (whole or tiled) and
    counted; every engine's workspace is released after each page; the
    preflight estimate is printed."""

    def test_one_engine_at_the_policy_limit(self, tool, synth, factory):
        folder, _manifest = synth
        summary = tool.survey(folder, pages="all", engines=tool.OcrEngineCache())
        assert summary["engines"]["limits"] == [4128]
        assert [e.kwargs["det_limit_side_len"] for e in factory.built] == [4128]

    def test_pages_are_counted_whole_or_tiled(self, tool, synth, factory):
        folder, manifest = synth
        summary = tool.survey(folder, pages="all", engines=tool.OcrEngineCache())
        pages = _expected_pages(manifest, first_only=False)
        memory = summary["memory"]
        assert memory["whole"] + memory["tiled"] == pages
        assert memory["whole"] == pages                  # 200 DPI synthetic pages fit

    def test_a_smaller_budget_tiles_them(self, tool, synth, factory):
        folder, manifest = synth
        small = tool.MemoryPolicy(max_detection_pixels=1_000_000, tile_side=1000,
                                  tile_overlap=100)
        summary = tool.survey(folder, pages="all", engines=tool.OcrEngineCache(),
                              policy=small)
        pages = _expected_pages(manifest, first_only=False)
        assert summary["memory"]["tiled"] == pages and summary["memory"]["whole"] == 0
        assert summary["memory"]["estimate_gb"] < tool.MemoryPolicy().estimate_peak_bytes() / 1e9

    def test_the_workspace_is_released_after_every_page(self, tool, synth, factory):
        folder, manifest = synth
        tool.survey(folder, pages="all", engines=tool.OcrEngineCache())
        [engine] = factory.built
        assert engine.released == _expected_pages(manifest, first_only=False)

    def test_the_estimate(self, tool, synth, factory):
        folder, _manifest = synth
        summary = tool.survey(folder, pages="first", engines=tool.OcrEngineCache())
        expected = tool.MemoryPolicy().estimate_peak_bytes() / 1e9
        assert summary["memory"]["estimate_gb"] == round(expected, 1)
        available = summary["memory"]["available_gb"]
        assert available is None or available > 0

    def test_printed(self, tool, synth, factory, capsys):
        folder, _manifest = synth
        code, printed, _err = _run(tool, capsys, folder)
        assert code == 0
        assert "detection: whole" in printed and "estimate" in printed

    def test_the_rows_carry_the_ledger_fields(self, tool, synth, factory, capsys, tmp_path):
        import csv

        folder, _manifest = synth
        out = tmp_path / "rows"
        assert _run(tool, capsys, folder, "--pages", "all", "--out", out)[0] == 0
        with open(out / "pdf_orient_pages.csv", encoding="utf-8", newline="") as fh:
            rows = list(csv.DictReader(fh))
        assert {r["det_mode"] for r in rows} == {"whole"}
        assert list(rows[0])[-5:] == ["det_mode", "det_side_used", "det_reduced", "tiles",
                                      "det_est_mb"]


class CornerEngine(FakeEngine):
    """Finds one square region in the bottom-right corner of what is drawn on
    the image it is given: the shape says nothing, so every rotation is
    scanned, and a box mapped with the wrong geometry lands off the page.

    Since 4b-M every detection pass is padded to a fixed canvas with the
    image's median colour, so "what is drawn" is the extent of the pixels
    unlike the bottom-right one (padding, or a plain margin); a page that is
    all one colour -- a blank page -- shows nothing."""

    def detect_text_regions(self, image):
        self.images.append(image.shape)
        # Every other pixel is close enough (to a pixel) and halves the time.
        drawn = np.any(image[::2, ::2] != image[-1, -1], axis=-1)
        rows, cols = np.flatnonzero(drawn.any(axis=1)), np.flatnonzero(drawn.any(axis=0))
        if not len(rows):
            return []
        h, w = 2.0 * rows[-1] + 1.0, 2.0 * cols[-1] + 1.0
        return [(w - 40.0, h - 40.0, w - 10.0, h - 10.0)] * 3


class TestCheckMapping:
    """``--check-mapping``: OCR each rotation the scan would read on the
    upright copy, map every box to PDF points, count those off the page."""

    @pytest.fixture
    def corner(self, tool, monkeypatch):
        built = []

        def factory(**kwargs):
            engine = CornerEngine(itertools.cycle([3]))
            engine.kwargs = kwargs
            built.append(engine)
            return engine

        monkeypatch.setattr(tool, "OcrEngineCache",
                            lambda **kw: OcrEngineCache(factory=factory, **kw))
        return built

    def test_every_box_lands_on_the_page(self, tool, synth, corner):
        folder, manifest = synth
        summary = tool.survey(folder, pages="all", engines=tool.OcrEngineCache(),
                              check_mapping=True)
        pages = _expected_pages(manifest, first_only=False)
        text, blank = summary["states"]["text"], summary["states"].get("no_text", 0)
        assert text + blank == pages and text >= pages - 2
        assert summary["flagged"] == {"weak_shape": text}           # all four scanned
        assert summary["mapping"] == {"rotations": 4 * text + blank, "boxes": 12 * text,
                                      "outside": 0}

    def test_the_upright_copy_is_what_is_read(self, tool, synth, corner):
        folder, _manifest = synth
        tool.survey(folder, pages="first", engines=tool.OcrEngineCache(),
                    check_mapping=True)
        [engine] = corner
        thumbs = [s for s in engine.images if max(s[:2]) == 1024]
        full = [s for s in engine.images if max(s[:2]) != 1024]
        assert len(full) == 4 * len(thumbs)
        # 4b-M: every pass is the one canvas, so the copies' own shapes are
        # not visible here; the mapping test above shows each was turned.
        assert set(thumbs) == {(1024, 1024, 3)} and set(full) == {(2432, 2432, 3)}

    def test_a_box_off_the_bitmap_is_counted(self, tool, synth, monkeypatch):
        """Guard on the guard: "outside" can be non-zero."""
        class OffPage(CornerEngine):
            def detect_text_regions(self, image):
                h, w = image.shape[:2]
                if max(h, w) == 1024:                          # the thumbnail
                    return super().detect_text_regions(image)
                return [(w + 20.0, 5.0, w + 60.0, 45.0), (5.0, 5.0, 45.0, 45.0)]

        monkeypatch.setattr(tool, "OcrEngineCache", lambda **kw: OcrEngineCache(
            factory=lambda **k: OffPage(itertools.cycle([3])), **kw))
        folder, _manifest = synth
        summary = tool.survey(folder, pages="first", engines=tool.OcrEngineCache(),
                              check_mapping=True)
        rotations = summary["mapping"]["rotations"]
        assert summary["mapping"] == {"rotations": rotations, "boxes": 2 * rotations,
                                      "outside": rotations}

    def test_tiled_pages_are_mapped_too(self, tool, synth, corner):
        """Under a small budget the full-page detection is tiled (4b-M);
        merged boxes still land on the page."""
        folder, _manifest = synth
        small = tool.MemoryPolicy(max_detection_pixels=1_000_000, tile_side=1000,
                                  tile_overlap=100)
        summary = tool.survey(folder, pages="first", engines=tool.OcrEngineCache(),
                              check_mapping=True, policy=small)
        assert summary["memory"]["tiled"] == summary["pages"]["oriented"] > 0
        assert summary["mapping"]["boxes"] > 3 * summary["mapping"]["rotations"]
        assert summary["mapping"]["outside"] == 0
        [engine] = corner
        full = {s for s in engine.images if max(s[:2]) != 1024}         # not thumbnails
        assert full == {(1000, 1000, 3)}                                # the one canvas

    def test_off_by_default(self, tool, synth, corner):
        folder, _manifest = synth
        summary = tool.survey(folder, pages="first", engines=tool.OcrEngineCache())
        assert "mapping" not in summary

    def test_the_flag(self, tool, synth, corner, capsys):
        folder, _manifest = synth
        code, printed, _err = _run(tool, capsys, folder, "--check-mapping")
        assert code == 0 and "mapping:" in printed and "outside" in printed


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
