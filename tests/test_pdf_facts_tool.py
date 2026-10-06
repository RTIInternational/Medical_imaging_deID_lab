"""``tools/pdf_facts.py`` -- counts of what a folder of PDFs is, and no names.

The tool is the dead-exports caller for ``deid_lab/pdf/`` until the runner
exists, and it is what an operator would run in the secure environment to see
what a delivery holds. So: counts only, never a file name, and its optional
summary file refuses to land inside a checkout.
"""
from __future__ import annotations

import importlib.util
import json
import pathlib

import pytest

pytest.importorskip("pypdfium2")
pytest.importorskip("pypdf")
pytest.importorskip("reportlab")

import pdf_corpus  # noqa: E402

TOOL = pathlib.Path(__file__).resolve().parents[1] / "tools" / "pdf_facts.py"


@pytest.fixture(scope="module")
def tool():
    spec = importlib.util.spec_from_file_location("pdf_facts_tool", TOOL)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def synth(tmp_path_factory):
    return pdf_corpus.synth_corpus(tmp_path_factory)


def _names(folder):
    """Every file name in *folder*, with and without its extension."""
    names = set()
    for path in folder.iterdir():
        names.add(path.name)
        names.add(path.stem)
    return names


def _run(tool, capsys, *argv):
    code = tool.main([str(a) for a in argv])
    captured = capsys.readouterr()
    return code, captured.out, captured.err


class TestCountsOnly:
    def test_it_counts_the_small_synthetic_set(self, tool, synth, capsys):
        folder, manifest = synth
        code, out, _err = _run(tool, capsys, folder)
        assert code == 0
        summary = tool.survey(folder)
        pdfs = [d for d in manifest["documents"] if d["file"].endswith(".pdf")]
        assert summary["documents"]["found"] == len(pdfs)
        assert summary["errors"] == {"encrypted": 1, "corrupt": 2}
        assert summary["documents"]["failed"] == 3
        assert summary["documents"]["opened"] == len(pdfs) - 3
        assert summary["documents"]["encrypted"] == 1          # the owner-only file
        assert summary["pages"] == sum(len(d["pages"]) for d in pdfs
                                       if d["expected_error"] is None and d["is_pdf"])
        assert "encrypted" in out and "corrupt" in out

    def test_it_counts_forms_encryption_and_rotations(self, tool, synth):
        folder, manifest = synth
        summary = tool.survey(folder)
        opened = summary["documents"]["opened"]
        assert summary["form_types"] == {"none": opened - 1, "acroform": 1}     # S6
        assert summary["encryption"] == {"none": opened - 1, "AESV2 R4": 1}
        assert sum(summary["rotations"].values()) == summary["pages"]
        # S3 carries /Rotate 90, 180 and 270; S10 another 90.
        assert summary["rotations"]["90"] == 2
        assert summary["rotations"]["180"] == summary["rotations"]["270"] == 1
        assert summary["pdf_versions"] == {"1.3": opened}
        assert summary["versions"]["pypdf"]

    def test_it_prints_no_file_name(self, tool, synth, capsys):
        folder, _manifest = synth
        _code, out, err = _run(tool, capsys, folder)
        for name in _names(folder):
            assert name not in out and name not in err, name
        assert str(folder) not in out

    def test_rendering_the_first_pages_is_counted(self, tool, synth, capsys):
        folder, manifest = synth
        code, out, _err = _run(tool, capsys, folder, "--render", "first", "--dpi", "72")
        assert code == 0
        summary = tool.survey(folder, render="first", dpi=72)
        opened = summary["documents"]["opened"]
        assert summary["rendering"]["pages_rendered"] == opened
        assert summary["rendering"].get("stepped_down", 0) == 0
        assert summary["rendering"]["pixels"] >= opened * 612 * 792 - 1
        assert summary["page_errors"] == {}
        assert "pages_rendered" in out and "render_seconds" in out

    def test_rendering_every_page_is_counted(self, tool, synth):
        folder, _ = synth
        summary = tool.survey(folder, render="all", dpi=72)
        assert summary["rendering"]["pages_rendered"] == summary["pages"]

    def test_a_step_down_is_counted(self, tool, tmp_path):
        from reportlab.pdfgen import canvas

        c = canvas.Canvas(str(tmp_path / "big.pdf"), pagesize=(3000, 3000), invariant=1)
        c.showPage()
        c.save()
        summary = tool.survey(tmp_path, render="first")
        assert summary["rendering"] == {"pages_rendered": 1, "stepped_down": 1,
                                        "pixels": 36_000_000}

    def test_subfolders_are_not_read(self, tool, synth, tmp_path, capsys):
        folder, _ = synth
        (tmp_path / "review").mkdir()
        (tmp_path / "review" / "x.pdf").write_bytes((folder / "s1_baseline.pdf").read_bytes())
        (tmp_path / "top.pdf").write_bytes((folder / "s1_baseline.pdf").read_bytes())
        assert tool.survey(tmp_path)["documents"]["found"] == 1


class TestTheSummaryFile:
    def test_it_is_refused_inside_a_repository(self, tool, synth, capsys):
        folder, _ = synth
        inside = pathlib.Path(__file__).resolve().parent / "pdf_facts_out"
        code, _out, err = _run(tool, capsys, folder, "--out", inside)
        assert code == 2
        assert "Refusing" in err
        assert not inside.exists()

    def test_it_is_written_outside(self, tool, synth, tmp_path, capsys):
        folder, manifest = synth
        code, _out, _err = _run(tool, capsys, folder, "--out", tmp_path / "summary")
        assert code == 0
        written = json.loads((tmp_path / "summary" / "pdf_facts_summary.json").read_text(
            encoding="utf-8"))
        assert written["documents"]["found"] == sum(
            d["file"].endswith(".pdf") for d in manifest["documents"])
        assert sum(written["pdf_versions"].values()) == written["documents"]["opened"]
        for name in _names(folder):
            assert name not in json.dumps(written), name
