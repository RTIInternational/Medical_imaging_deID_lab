"""PDF pipeline 5-6: a real run, with the real PaddleOCR and GLiNER (opt-in).

``@pytest.mark.models``: runs only with ``DEID_MODEL_TESTS=1``. The runner's
smoke test: S1 (one scanned form) and S6 (annotations, form fields and an
attached file), synthetic at scanner resolution, through
:class:`~deid_lab.pdf.runner.PdfReviewRunner` with every scan on and the
models it loads itself.
"""
from __future__ import annotations

import csv
import json
import shutil

import pytest

pytest.importorskip("pypdfium2")
pytest.importorskip("pypdf")
pytest.importorskip("reportlab")

pytestmark = pytest.mark.models


def _read(path):
    with open(path, encoding="utf-8-sig", newline="") as fh:
        return list(csv.DictReader(fh))


@pytest.fixture(scope="module")
def full_synth(tmp_path_factory):
    import pdf_synth

    out = tmp_path_factory.mktemp("pdf_synth_full_runner")
    return out, pdf_synth.build_corpus(out, seed=0, profile="full")


def test_s1_and_s6_with_all_four_scans(full_synth, tmp_path):
    import importlib.util

    if importlib.util.find_spec("paddleocr") is None:
        pytest.skip("PaddleOCR is not installed")
    from deid_lab.pdf.config import PdfReviewConfig
    from deid_lab.pdf.runner import PdfReviewRunner

    folder, _manifest = full_synth
    source = tmp_path / "in"
    source.mkdir()
    for name in ("s1_baseline.pdf", "s6_annotations.pdf"):
        shutil.copy(folder / name, source / name)
    review = tmp_path / "review"
    cfg = PdfReviewConfig(review_dir=str(review), input_path=str(source),
                          write_page_images=True)
    runner = PdfReviewRunner(cfg)
    plan = runner.select(runner.discover())
    census = runner.census(plan)
    assert not cfg.validate(census=census).errors
    result = runner.run(plan, census=census)

    documents = _read(review / result.artifacts["documents"])
    by_name = {row["identity"].rsplit("\\", 1)[-1].rsplit("/", 1)[-1]: row
               for row in documents}
    s1, s6 = by_name["s1_baseline.pdf"], by_name["s6_annotations.pdf"]
    for row in (s1, s6):
        assert (row["image_status"], row["text_status"], row["metadata_status"],
                row["annotations_status"]) == ("ran", "ran", "ran", "ran"), row
        assert row["gliner_failed"] == "False" and row["clean"] == "False"
    assert int(s1["image_findings"]) >= 10, "S1's eleven planted items, by OCR"
    assert int(s6["annotation_findings"]) >= 6, "S6's annotations and form field"
    assert int(s6["image_findings"]) >= 5
    attached = [r for r in documents if r["parent_index"] == s6["doc_index"]]
    assert [(r["container"], r["source_status"]) for r in attached] == [
        ("attachment", "not_pdf")]
    assert result.documents == 3 and result.pages_scanned == 2
    assert result.page_images == 2, "both pages have findings"
    records = [json.loads(line) for line in
               (review / result.artifacts["audit"]).read_text(encoding="utf-8").splitlines()]
    assert records[-1]["state"] == "completed"
    pages = [r for r in records if r["record"] == "page"]
    assert all(r["timings"]["ocr_seconds"] > 0 for r in pages)
    threads = [r["torch_threads_seen"] for r in records if r["record"] == "document"
               and r["torch_threads_seen"] is not None]
    assert threads and set(threads) == {cfg.torch_threads}
