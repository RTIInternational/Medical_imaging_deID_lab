"""``tools/pdf_text_scans.py`` -- the text scans over a folder, counts only.

The dead-exports caller for the 4a scans until the runner exists (Phase 5),
and the tool that measures them on the corpus. It prints counts, never a
file name or a value read from a document; rows go to CSV only with
``--out``, which refuses to land inside a checkout.
"""
from __future__ import annotations

import csv
import importlib.util
import json
import pathlib

import pytest

pytest.importorskip("pypdfium2")
pytest.importorskip("pypdf")
pytest.importorskip("reportlab")

import pdf_corpus  # noqa: E402

TOOL = pathlib.Path(__file__).resolve().parents[1] / "tools" / "pdf_text_scans.py"


@pytest.fixture(scope="module")
def tool():
    spec = importlib.util.spec_from_file_location("pdf_text_scans_tool", TOOL)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def synth(tmp_path_factory):
    return pdf_corpus.synth_corpus(tmp_path_factory)


def _names(folder):
    names = set()
    for path in folder.iterdir():
        names.add(path.name)
        names.add(path.stem)
    return names


def _planted_values(manifest):
    values = set()
    for doc in manifest["documents"]:
        for page in doc["pages"]:
            values.update(p["text"] for p in page["planted"])
        values.update(p["text"] for p in doc["metadata_planted"])
        values.update(p["text"] for p in doc["annotations_planted"])
    return values


def _run(tool, capsys, *argv):
    code = tool.main([str(a) for a in argv])
    captured = capsys.readouterr()
    return code, captured.out, captured.err


class TestTextLayerCounts:
    def test_it_counts_lines_on_the_synthetic_set(self, tool, synth, capsys):
        folder, manifest = synth
        code, out, _err = _run(tool, capsys, folder)
        assert code == 0
        summary = tool.survey(folder)
        assert summary["documents"]["opened"] == summary["documents"]["found"] - 3
        # S4 x2 and S10 carry text layers; nothing else does.
        assert summary["text_layer"]["pages_with_text"] == 3
        assert summary["text_layer"]["lines"] >= 45
        assert summary["text_layer"]["visible_inside"] == summary["text_layer"]["lines"]
        assert summary["text_layer"]["pages_read"] == summary["pages"]
        assert summary["angles"] == {"0": summary["text_layer"]["lines"] - summary["angles"]["180"],
                                     "180": summary["angles"]["180"]}
        assert summary["angles"]["180"] >= 15                 # S10, upside down
        assert summary["page_errors"] == {}
        assert "lines" in out

    def test_it_prints_no_name_and_no_value(self, tool, synth, capsys):
        folder, manifest = synth
        _code, out, err = _run(tool, capsys, folder)
        for name in _names(folder):
            assert name not in out and name not in err, name
        for value in _planted_values(manifest):
            assert value not in out and value not in err


class TestTheOutputFolder:
    def test_it_is_refused_inside_a_repository(self, tool, synth, capsys):
        folder, _ = synth
        inside = pathlib.Path(__file__).resolve().parent / "pdf_text_scans_out"
        code, _out, err = _run(tool, capsys, folder, "--out", inside)
        assert code == 2
        assert "Refusing" in err
        assert not inside.exists()

    def test_lines_and_the_summary_are_written_outside(self, tool, synth, tmp_path, capsys):
        folder, manifest = synth
        out_dir = tmp_path / "review"
        code, out, _err = _run(tool, capsys, folder, "--out", out_dir)
        assert code == 0
        summary = json.loads((out_dir / "pdf_text_scans_summary.json").read_text(
            encoding="utf-8"))
        with open(out_dir / "text_layer.csv", newline="", encoding="utf-8") as fh:
            rows = list(csv.DictReader(fh))
        assert len(rows) == summary["text_layer"]["lines"]
        assert {"document", "page_number", "line_number", "text", "x0", "y0", "x1", "y1",
                "visible", "angle", "em_pt"} <= set(rows[0])
        hidden = next(d for d in manifest["documents"] if d["file"] == "s4_hidden_text.pdf")
        contact = next(p for p in hidden["pages"][0]["planted"] if p.get("text_layer_only"))
        assert any(contact["text"] in r["text"] for r in rows)
        # The rows hold PHI; the terminal still does not.
        assert contact["text"] not in out
