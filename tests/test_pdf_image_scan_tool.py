"""``tools/pdf_image_scan.py``: the image scan over a folder, in counts only.

No PaddleOCR: a fake engine reports three wide regions on every image and
reads them, region by region, as a long confident line, a low-confidence
name and a reading with no letter or digit. Orientation takes 0 degrees
after the first candidate (early exit), so every page is read once, and
every count the tool prints is known per page. (Merging is
``test_pdf_image_scan.py``'s.)
"""
from __future__ import annotations

import importlib.util
import json
import pathlib
import re
import shutil

import pytest

pytest.importorskip("pypdfium2")
pytest.importorskip("pypdf")
pytest.importorskip("reportlab")

import pdf_corpus  # noqa: E402
from deid_lab.pdf.ocr_engines import OcrEngineCache  # noqa: E402
from deid_lab.utils.run_stamp import RUN_ID_RE, stamped  # noqa: E402

TOOL = pathlib.Path(__file__).resolve().parents[1] / "tools" / "pdf_image_scan.py"

REGIONS = [(10.0, 10.0, 90.0, 30.0), (10.0, 50.0, 90.0, 70.0), (10.0, 90.0, 90.0, 110.0)]
READS = [("ABCDEFGHIJKLMNOPQRSTUVWXYZ" * 2, 0.99), ("Maria", 0.3), ("--", 0.9)]
#: What one page adds up to (see the module docstring).
PER_PAGE = {"readings": 2, "boxes": 2, "merged": 0, "boxes_from_two_or_more_rotations": 0,
            "low_confidence_boxes": 1, "empty_readings": 1}


class FakeEngine:
    def __init__(self, **kwargs):
        self.kwargs = kwargs
        self.released = 0
        self.fail_after = None
        self.calls = 0

    def detect_text_regions(self, image):
        return list(REGIONS)

    def detect_text_quads(self, image):
        return [((x0, y0), (x1, y0), (x1, y1), (x0, y1)) for x0, y0, x1, y1 in REGIONS]

    def recognize_crops(self, crops):
        self.calls += 1
        if self.fail_after is not None and self.calls > self.fail_after:
            from deid_lab.redaction.ocr_pii import OCRFailed
            self.fail_after = None
            raise OCRFailed("Text recognition failed: stub")
        return [READS[i % 3] for i in range(len(crops))]

    def release_workspace(self):
        self.released += 1


class FakeFactory:
    def __init__(self):
        self.built = []

    def __call__(self, **kwargs):
        engine = FakeEngine(**kwargs)
        self.built.append(engine)
        return engine


@pytest.fixture(scope="module")
def tool():
    spec = importlib.util.spec_from_file_location("pdf_image_scan_tool", TOOL)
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


def _pages(manifest, files=None):
    return sum(len(d["pages"]) for d in manifest["documents"]
               if d["file"].endswith(".pdf") and not d["expected_error"]
               and (files is None or d["file"] in files))


def _pdf_names(folder):
    return sorted(p.name for p in folder.iterdir() if p.suffix.lower() == ".pdf")


class TestCounts:
    def test_every_page_is_read_and_counted(self, tool, synth, factory):
        folder, manifest = synth
        summary = tool.survey(folder, engines=tool.OcrEngineCache())
        pages = _pages(manifest)
        assert summary["pages"] == {"rendered": pages}
        assert summary["states"] == {"text": pages, "ink_no_text": 0, "no_text": 0, "error": 0}
        assert summary["reading"] == {key: n * pages for key, n in PER_PAGE.items()}
        assert summary["rotations"] == {"0": pages}
        assert summary["detection"] == {"whole": pages}
        failed = [d["expected_error"] for d in manifest["documents"]
                  if d["file"].endswith(".pdf") and d["expected_error"]]
        assert summary["documents"]["failed"] == len(failed) == sum(summary["errors"].values())

    def test_documents_by_position_in_name_order(self, tool, synth, factory):
        folder, manifest = synth
        names = _pdf_names(folder)
        summary = tool.survey(folder, documents=[2, 4], engines=tool.OcrEngineCache())
        assert summary["documents"]["found"] == 2
        assert summary["pages"]["rendered"] == _pages(manifest, {names[1], names[3]})

    def test_pages(self, tool, synth, factory):
        folder, manifest = synth
        opened = sum(1 for d in manifest["documents"]
                     if d["file"].endswith(".pdf") and not d["expected_error"])
        summary = tool.survey(folder, pages=[1], engines=tool.OcrEngineCache())
        assert summary["pages"]["rendered"] == opened

    def test_one_engine_at_the_policy_limit_released_after_every_page(self, tool, synth,
                                                                     factory):
        folder, manifest = synth
        tool.survey(folder, engines=tool.OcrEngineCache())
        [engine] = factory.built
        assert engine.kwargs["det_limit_side_len"] == 4128
        assert engine.released == _pages(manifest)

    def test_an_ocr_failure_is_one_page_not_the_run(self, tool, synth, factory):
        folder, manifest = synth
        engines = tool.OcrEngineCache()
        engine = engines.for_limit(4128)
        engine.fail_after = 3          # page 1: orientation's call and the page's; page 2's
                                       # orientation; then page 2's reading fails
        summary = tool.survey(folder, engines=engines)
        pages = _pages(manifest)
        assert summary["page_errors"] == {"ocr_failed": 1}
        assert summary["states"]["error"] == 1 and summary["states"]["text"] == pages - 1
        assert summary["pages"]["rendered"] == pages

    def test_printed_counts_name_no_file_and_no_text(self, tool, synth, factory, capsys):
        folder, _manifest = synth
        assert tool.main([str(folder), "--documents", "1,2"]) == 0
        out = capsys.readouterr().out
        assert "states:" in out and "low_confidence_boxes" in out
        for path in folder.iterdir():
            assert path.name not in out and path.stem not in out
        for text, _conf in READS:
            assert text not in out

    def test_not_a_folder(self, tool, tmp_path, capsys):
        assert tool.main([str(tmp_path / "missing")]) == 2


# ──────────────────────────────────────────────────────── --detect (4b-3) ──
@pytest.fixture
def stub_detector(tool, monkeypatch):
    """GLiNER that finds the name "Maria"; records how the tool asked for it."""
    from test_find_pii import StubGliner, _detector

    asked = []

    def build(use_gliner):
        asked.append(use_gliner)
        return _detector(StubGliner(names=["Maria"]), torch_threads=6)

    monkeypatch.setattr(tool, "_detector", build)
    return asked


class TestDetect:
    def test_the_detector_reads_with_six_threads(self, tool):
        assert tool._detector(use_gliner=False).torch_threads == 6

    def test_counts(self, tool, synth, factory, stub_detector):
        folder, manifest = synth
        detector = tool._detector(True)
        summary = tool.survey_detect(folder, detector, engines=tool.OcrEngineCache())
        pages = _pages(manifest)
        assert summary["image_states"]["text"] == pages
        scan = summary["scan"]
        assert (scan["pages_scanned"], scan["boxes"], scan["boxes_flagged"]) == (
            pages, 2 * pages, pages)
        assert scan["pages_flagged"] == pages and scan["pages_clean"] == 0
        assert summary["labels"] == {"name": pages}
        assert summary["flags_per_box"] == 0.5 and summary["flags_per_page"] == 1.0
        assert summary["torch_threads"] in ({}, {"6": pages})       # {} without torch
        assert sum(v["pages"] for v in summary["seconds_by_boxes"].values()) == pages
        assert summary["seconds_by_boxes"]["under_40_boxes"]["pages"] == pages

    def test_pages_not_asked_for_are_counted_not_scanned(self, tool, synth, factory,
                                                         stub_detector):
        folder, manifest = synth
        summary = tool.survey_detect(folder, tool._detector(True), pages=[1],
                                     engines=tool.OcrEngineCache())
        opened = [d for d in manifest["documents"]
                  if d["file"].endswith(".pdf") and not d["expected_error"]]
        assert summary["scan"]["pages_scanned"] == len(opened)
        assert summary["image_states"]["not_scanned"] == sum(len(d["pages"]) - 1
                                                             for d in opened)

    def test_out_writes_the_rows_and_page_rows(self, tool, synth, factory, stub_detector,
                                               tmp_path, capsys):
        import csv
        import json

        folder, manifest = synth
        out = tmp_path / "out"
        assert tool.main([str(folder), "--detect", "--documents", "1", "--out", str(out)]) == 0
        printed = capsys.readouterr().out
        assert "Maria" not in printed and "flags per box" in printed
        with open(out / "image_pages.csv", encoding="utf-8") as fh:
            reader = csv.DictReader(fh)
            assert reader.fieldnames == ["document", *tool.IMAGE_PAGE_COLUMNS]
            pages = list(reader)
        with open(out / "image_scan.csv", encoding="utf-8") as fh:
            reader = csv.DictReader(fh)
            assert reader.fieldnames == ["document", *tool.IMAGE_SCAN_COLUMNS]
            rows = list(reader)
        first = sorted(p.name for p in folder.iterdir() if p.suffix.lower() == ".pdf")[0]
        assert {p["document"] for p in pages} == {first}
        assert rows and {r["matched"] for r in rows} == {"Maria"}
        assert json.loads((out / "pdf_image_scan_summary.json").read_text())["scan"]
        assert stub_detector == [True]

    def test_no_gliner(self, tool, synth, factory, stub_detector):
        folder, _manifest = synth
        assert tool.main([str(folder), "--detect", "--no-gliner", "--documents", "1"]) == 0
        assert stub_detector == [False]

    def test_out_inside_a_checkout_is_refused(self, tool, synth, factory, capsys):
        folder, _manifest = synth
        inside = pathlib.Path(__file__).resolve().parent / "image_scan_out"
        assert tool.main([str(folder), "--detect", "--out", str(inside)]) == 2
        assert not inside.exists()


# ─────────────────────────────────────────────────── --page-images (5-9) ──
PAGE_IMAGE_NAME = re.compile(r"^(\d+)_p(\d+)\.png$")


def _image_folders(out):
    return sorted(p for p in out.iterdir() if p.is_dir() and p.name.endswith("_page_images"))


class TestPageImages:
    """``--page-images`` writes a review image of every page orientation
    flagged or with a finding -- named by the document's position and the
    page, in a run-stamped folder under ``--out`` -- and prints counts only."""

    def test_one_image_per_page_with_a_finding(self, tool, synth, factory, stub_detector,
                                               tmp_path, capsys):
        folder, manifest = synth
        out = tmp_path / "out"
        assert tool.main([str(folder), "--detect", "--documents", "2,4", "--out", str(out),
                          "--page-images"]) == 0
        printed = capsys.readouterr().out
        [images] = _image_folders(out)
        assert RUN_ID_RE.match(images.name) and images.name == stamped(
            RUN_ID_RE.match(images.name).group(1), "page_images")
        names = _pdf_names(folder)
        expected = {f"{position}_p{number}.png"
                    for position in (2, 4)
                    for d in manifest["documents"] if d["file"] == names[position - 1]
                    and not d["expected_error"]
                    for number in range(1, len(d["pages"]) + 1)}
        assert expected and {p.name for p in images.iterdir()} == expected
        summary = json.loads((out / "pdf_image_scan_summary.json").read_text())
        assert summary["page_images"]["pages"] == len(expected)
        assert summary["page_images"]["boxes"] == len(expected)       # one "Maria" a page
        assert summary["page_images"]["other_rotation_boxes"] == 0
        assert "page_images:" in printed

    def test_no_name_no_path_and_no_text_is_printed_or_named(self, tool, synth, factory,
                                                             stub_detector, tmp_path,
                                                             capsys):
        folder, _manifest = synth
        out = tmp_path / "out"
        assert tool.main([str(folder), "--detect", "--documents", "1,2", "--out", str(out),
                          "--page-images"]) == 0
        printed = capsys.readouterr().out
        [images] = _image_folders(out)
        for path in folder.iterdir():
            assert path.name not in printed and path.stem not in printed
            for image in images.iterdir():
                assert path.stem not in image.name
        assert str(out) not in printed and images.name not in printed
        assert "Maria" not in printed
        assert all(PAGE_IMAGE_NAME.match(p.name) for p in images.iterdir())

    def test_no_finding_and_no_flag_writes_nothing(self, tool, synth, factory, monkeypatch,
                                                   tmp_path):
        from test_find_pii import StubGliner, _detector

        monkeypatch.setattr(tool, "_detector",
                            lambda use_gliner: _detector(StubGliner(names=[]),
                                                         torch_threads=6))
        folder, _manifest = synth
        out = tmp_path / "out"
        assert tool.main([str(folder), "--detect", "--documents", "1", "--out", str(out),
                          "--page-images"]) == 0
        assert _image_folders(out) == []
        summary = json.loads((out / "pdf_image_scan_summary.json").read_text())
        assert summary["page_images"]["pages"] == 0

    @pytest.mark.parametrize("argv", [["--detect", "--page-images"],
                                      ["--page-images", "--out", "OUT"]])
    def test_only_with_detect_and_out(self, tool, synth, factory, stub_detector, tmp_path,
                                      capsys, argv):
        folder, _manifest = synth
        out = tmp_path / "out"
        argv = [str(out) if a == "OUT" else a for a in argv]
        assert tool.main([str(folder), *argv]) == 2
        assert "--page-images" in capsys.readouterr().err
        assert not out.exists()
        assert factory.built == [], "refused before any page is read"

    def test_inside_a_checkout_is_refused(self, tool, synth, factory, stub_detector):
        folder, _manifest = synth
        inside = pathlib.Path(__file__).resolve().parent / "tool_page_images_out"
        assert not inside.exists(), f"{inside} is left over from an earlier run"
        try:
            assert tool.main([str(folder), "--detect", "--out", str(inside),
                              "--page-images"]) == 2
            assert not inside.exists()
        finally:
            if inside.exists():          # a broken guard wrote here: not the next run's
                shutil.rmtree(inside)
