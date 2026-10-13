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
        # S4 x2, S10 and S11 (vector) carry text; nothing else does.
        assert summary["text_layer"]["pages_with_text"] == 4
        assert summary["text_layer"]["lines"] >= 45
        assert summary["text_layer"]["visible_inside"] == summary["text_layer"]["lines"]
        assert summary["text_layer"]["pages_read"] == summary["pages"]
        assert summary["angles"] == {"0": summary["text_layer"]["lines"] - summary["angles"]["180"],
                                     "180": summary["angles"]["180"]}
        assert summary["angles"]["180"] >= 15                 # S10, upside down
        assert summary["page_errors"] == {}
        assert "lines" in out
        # S11's one line in a layer that is off; nothing undecided.
        assert summary["text_layer"]["hidden_layer_lines"] == 1
        assert summary["text_layer"]["hidden_layer_unknown_lines"] == 0
        assert "hidden_layer_lines" in out and "hidden_layer_unknown_lines" in out

    def test_the_places_no_scan_reads_are_counted(self, tool, synth):
        folder, _ = synth
        summary = tool.survey(folder)
        # S6's attachment; S11's hidden layer.
        assert summary["not_scanned"] == {"attachment_contents": 1, "hidden_layers": 1}
        assert summary["not_scanned_documents"] == {"attachment_contents": 1,
                                                    "hidden_layers": 1}

    def test_it_prints_no_name_and_no_value(self, tool, synth, capsys):
        folder, manifest = synth
        _code, out, err = _run(tool, capsys, folder)
        for name in _names(folder):
            assert name not in out and name not in err, name
        for value in _planted_values(manifest):
            assert value not in out and value not in err


class TestDetection:
    """``--detect`` checks the text with the PII detector (4a-2). The tests
    pass a patterns-only detector; the CLI builds one with GLiNER unless
    ``--no-gliner``."""

    @pytest.fixture(scope="class")
    def detector(self):
        from deid_lab.redaction.ocr_pii import PIIDetector

        return PIIDetector(use_gliner=False)

    def test_findings_are_counted_by_label(self, tool, synth, detector):
        folder, _ = synth
        summary = tool.survey(folder, detector=detector)
        found = summary["text_layer_findings"]
        assert found["findings"] == sum(summary["text_layer_labels"].values())
        assert found["lines_flagged"] >= 3 * 8               # S4 x2 and S10
        assert summary["text_layer_labels"]["MRN"] >= 6
        assert summary["scan_errors"] == {}
        assert summary["torch_threads"] is None             # GLiNER was not used

    def test_a_flagged_line_in_a_hidden_layer_is_counted(self, tool, synth):
        from deid_lab.redaction.ocr_pii import PIIDetector
        from test_find_pii import StubGliner

        folder, manifest = synth
        s11 = next(d for d in manifest["documents"] if d["file"] == "s11_hidden_layer.pdf")
        layer = next(p["text"] for p in s11["pages"][0]["planted"] if p["layer"] == "hidden_layer")
        d = PIIDetector(use_gliner=False)
        d.model, d.use_gliner = StubGliner(names=[layer]), True
        found = tool.survey(folder, detector=d)["text_layer_findings"]
        assert found["lines_flagged_hidden_layer"] == 1
        assert found["hidden_layer_lines"] == 1 and found["hidden_layer_unknown_lines"] == 0

    def test_the_gliner_self_check(self, tool, detector):
        from deid_lab.redaction.ocr_pii import PIIDetector
        from test_find_pii import StubGliner

        def with_model(model):
            d = PIIDetector(use_gliner=False)
            d.model, d.use_gliner = model, True
            return d

        assert tool.gliner_self_check(detector) == "off"
        assert tool.gliner_self_check(with_model(StubGliner(names=["Maria Lopez"]))) == "ok"
        assert tool.gliner_self_check(with_model(StubGliner())) == "no entity"
        assert tool.gliner_self_check(
            with_model(StubGliner(raises=RuntimeError("x")))) == "RuntimeError"

    def test_without_a_detector_nothing_is_detected(self, tool, synth):
        folder, _ = synth
        summary = tool.survey(folder)
        assert "text_layer_findings" not in summary

    def test_it_prints_no_value(self, tool, synth, capsys, detector, monkeypatch):
        folder, manifest = synth
        monkeypatch.setattr(tool, "_detector", lambda use_gliner: detector)
        code, out, err = _run(tool, capsys, folder, "--detect", "--no-gliner")
        assert code == 0 and "MRN" in out
        for value in _planted_values(manifest):
            assert value not in out and value not in err

    def test_the_findings_csv(self, tool, synth, tmp_path, capsys, detector, monkeypatch):
        folder, manifest = synth
        monkeypatch.setattr(tool, "_detector", lambda use_gliner: detector)
        code, _out, _err = _run(tool, capsys, folder, "--detect", "--no-gliner",
                                "--out", tmp_path / "review")
        assert code == 0
        with open(tmp_path / "review" / "text_layer.csv", newline="", encoding="utf-8") as fh:
            rows = list(csv.DictReader(fh))
        from deid_lab.pdf.text_layer import TEXT_LAYER_COLUMNS

        assert tuple(rows[0]) == ("document",) + TEXT_LAYER_COLUMNS
        summary = json.loads((tmp_path / "review" / "pdf_text_scans_summary.json").read_text(
            encoding="utf-8"))
        assert len(rows) == summary["text_layer_findings"]["findings"]
        assert {r["document"] for r in rows} == {"s4_text_layer.pdf", "s4_hidden_text.pdf",
                                                 "s10_rotate_crop_content.pdf"}
        from deid_lab.pdf.metadata import METADATA_COLUMNS

        with open(tmp_path / "review" / "metadata.csv", newline="", encoding="utf-8") as fh:
            meta = list(csv.DictReader(fh))
        assert tuple(meta[0]) == ("document",) + METADATA_COLUMNS
        assert len(meta) == summary["metadata_findings"]["findings"]
        s5 = next(d for d in manifest["documents"] if d["file"] == "s5_metadata.pdf")
        mrn = next(p["text"] for p in s5["metadata_planted"] if p["kind"] == "mrn")
        assert any(r["document"] == "s5_metadata.pdf" and r["matched"] == mrn for r in meta)

    def test_annotations_are_counted_and_every_attachment_is_a_row(
            self, tool, synth, tmp_path, capsys, detector, monkeypatch):
        folder, manifest = synth
        monkeypatch.setattr(tool, "_detector", lambda use_gliner: detector)
        code, _out, _err = _run(tool, capsys, folder, "--detect", "--no-gliner",
                                "--out", tmp_path / "review")
        assert code == 0
        summary = json.loads((tmp_path / "review" / "pdf_text_scans_summary.json").read_text(
            encoding="utf-8"))
        found = summary["annotation_findings"]
        assert found["attachments"] == 1 and found["widgets"] == 2       # S6
        assert found["attachment_name_rows"] >= 1
        from deid_lab.pdf.annotations import ANNOTATION_COLUMNS

        with open(tmp_path / "review" / "annotations.csv", newline="", encoding="utf-8") as fh:
            rows = list(csv.DictReader(fh))
        assert tuple(rows[0]) == ("document",) + ANNOTATION_COLUMNS
        s6 = next(d for d in manifest["documents"] if d["file"] == "s6_annotations.pdf")
        attachment = next(p["text"] for p in s6["annotations_planted"]
                          if p["where"] == "attachment_name")
        assert any(r["part"] == "attachment_name" and r["text"] == attachment for r in rows)

    def test_metadata_is_counted_by_field_class(self, tool, synth, detector):
        folder, _ = synth
        found = tool.survey(folder, detector=detector)["metadata_findings"]
        assert found["values"] == found["values_descriptive"] + found["values_technical"]
        assert found["values_flagged_descriptive"] == 2          # S5's Title, Keywords
        assert found["findings"] >= found["values_flagged_descriptive"]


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
        assert list(rows[0]) == ["document", "page_number", "line_number", "text", "x0", "y0",
                                 "x1", "y1", "visible", "hidden_layer", "angle", "em_pt"]
        hidden = next(d for d in manifest["documents"] if d["file"] == "s4_hidden_text.pdf")
        contact = next(p for p in hidden["pages"][0]["planted"] if p.get("text_layer_only"))
        assert any(contact["text"] in r["text"] for r in rows)
        # The rows hold PHI; the terminal still does not.
        assert contact["text"] not in out
        s11 = next(d for d in manifest["documents"] if d["file"] == "s11_hidden_layer.pdf")
        layer = next(p["text"] for p in s11["pages"][0]["planted"] if p["layer"] == "hidden_layer")
        assert [r["hidden_layer"] for r in rows if layer in r["text"]] == ["True"]
        assert {r["hidden_layer"] for r in rows if layer not in r["text"]} == {"False"}

    def test_an_unknown_line_is_blank_in_the_csv(self, tool, tmp_path, capsys):
        import pdf_oc_cases

        folder = tmp_path / "in"
        folder.mkdir()
        (folder / "case.pdf").write_bytes(pdf_oc_cases.build("same_name")[0])
        code, out, _err = _run(tool, capsys, folder, "--out", tmp_path / "review")
        assert code == 0
        with open(tmp_path / "review" / "text_layer.csv", newline="", encoding="utf-8") as fh:
            rows = list(csv.DictReader(fh))
        assert sorted(r["hidden_layer"] for r in rows) == ["", "", "False"]
        summary = tool.survey(folder)
        assert summary["text_layer"]["hidden_layer_unknown_lines"] == 2
