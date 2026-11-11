"""PDF pipeline 5-10: acceptance of the whole review, with the real models (opt-in).

``@pytest.mark.models``: runs only with ``DEID_MODEL_TESTS=1``. The full
synthetic set at scanner resolution goes through the command line
(``deid-lab pdf-review --run --write-page-images``, as ``python -m
deid_lab.cli``; ``tools/pdf_review.py`` until 6-3) in a process of its own,
so its memory peak is its own:

(a) all eight artifacts exist under one run ID -- the four scan CSVs,
    documents, pages, the audit and the page images -- and every planted
    item of S1-S7 and S10 is found by the scan that should find it: the
    page image's by the image scan (its box holds the item's centre, its
    text shares four characters with it), the text layer's by scan 2,
    S5's metadata by scan 3, S6's annotations by scan 4 (its attached
    file's bare-surname name is listed as a row, found or not -- decided
    2026-10-07);
(b) two runs of the same input write byte-identical ledgers;
(c) the memory estimate the run reports, and its peak commit under it.
"""
from __future__ import annotations

import csv
import json
import os
import pathlib
import re
import subprocess
import sys

import pytest

pytest.importorskip("pypdfium2")
pytest.importorskip("pypdf")
pytest.importorskip("reportlab")

from test_pdf_image_scan_models import _flagged, _planted  # noqa: E402

from deid_lab.pdf.document import PdfDocumentHandle  # noqa: E402
from deid_lab.pdf.ledgers import ENCODING, FORMULA_STARTS  # noqa: E402
from deid_lab.pdf.render import iter_page_images  # noqa: E402

pytestmark = pytest.mark.models

PKG_ROOT = pathlib.Path(__file__).resolve().parents[1]
LEDGERS = ("documents", "pages", "image_scan", "text_layer", "metadata", "annotations")
#: The sets whose every planted item must be found (S8 repeats S1, S9 is
#: locked or broken, S11 is the hidden layer, checked in 4b-H).
SETS = ("S1", "S2", "S3", "S4", "S5", "S6", "S7", "S10")
#: S4's study IDs are found by a pattern the operator supplies, as in 4a.
PATTERNS = {"STUDY_ID": r"M-?\d{7}"}


def _paddle():
    import importlib.util

    if importlib.util.find_spec("paddleocr") is None:
        pytest.skip("PaddleOCR is not installed")


def _read(review, run_id, name):
    with open(pathlib.Path(review) / f"{run_id}_{name}.csv", encoding=ENCODING,
              newline="") as fh:
        return list(csv.DictReader(fh))


def _unguarded(text: str) -> str:
    """A cell as the document had it: the formula guard's ``'`` taken off."""
    if text.startswith("'") and text[1:2] and text[1:2] in FORMULA_STARTS:
        return text[1:]
    return text


def _name(identity: str) -> str:
    return re.split(r"[\\/]", identity)[-1]


@pytest.fixture(scope="module")
def full_run(tmp_path_factory):
    """The whole synthetic set, full profile, through ``--run`` in a process
    of its own."""
    _paddle()
    import pdf_synth

    root = tmp_path_factory.mktemp("acceptance_5_10")
    source = root / "in"
    manifest = pdf_synth.build_corpus(source, seed=0, profile="full")
    patterns = root / "patterns.json"
    patterns.write_text(json.dumps(PATTERNS), encoding="utf-8")
    review = root / "review"
    proc = subprocess.run(
        [sys.executable, "-m", "deid_lab.cli", "pdf-review", "--input", str(source),
         "--review-dir", str(review), "--run", "--write-page-images",
         "--custom-pii-patterns", str(patterns)],
        capture_output=True, text=True, encoding="utf-8", errors="replace",
        env=dict(os.environ), timeout=3600)
    assert proc.returncode == 0, proc.stdout[-2000:] + proc.stderr[-2000:]
    run_id = re.search(r"^run ID: (\S+)$", proc.stdout, re.MULTILINE).group(1)
    return {"source": source, "manifest": manifest, "review": review, "run_id": run_id,
            "stdout": proc.stdout}


# ─────────────────────────────────────────────────────────────────── (a) ──
def test_all_eight_artifacts_under_one_run_id(full_run):
    review, run_id = full_run["review"], full_run["run_id"]
    names = sorted(p.name for p in review.iterdir())
    assert names == sorted([f"{run_id}_{n}.csv" for n in LEDGERS]
                           + [f"{run_id}_audit.jsonl", f"{run_id}_page_images"])
    images = list((review / f"{run_id}_page_images").iterdir())
    assert images and all(re.fullmatch(r"\d+_p\d+\.png", p.name) for p in images)
    for name in LEDGERS:
        assert (review / f"{run_id}_{name}.csv").read_bytes().startswith(b"\xef\xbb\xbf")


def _rows_of(rows, identity):
    return [r for r in rows if r["identity"] == identity]


def test_every_planted_item_is_found_by_its_scan(full_run):
    review, run_id = full_run["review"], full_run["run_id"]
    source, manifest = full_run["source"], full_run["manifest"]
    documents = {_name(r["identity"]): r for r in _read(review, run_id, "documents")
                 if r["depth"] == "0"}
    image = _read(review, run_id, "image_scan")
    text = _read(review, run_id, "text_layer")
    metadata = _read(review, run_id, "metadata")
    annotations = _read(review, run_id, "annotations")
    missed, checked = [], 0
    for doc in (d for d in manifest["documents"] if d["set"] in SETS):
        row = documents[doc["file"]]
        assert (row["image_status"], row["text_status"], row["metadata_status"],
                row["annotations_status"], row["gliner_failed"]) == (
            "ran", "ran", "ran", "ran", "False"), doc["file"]
        identity = row["identity"]
        found_image = [dict(r, x0=float(r["x0"]), y0=float(r["y0"]), x1=float(r["x1"]),
                            y1=float(r["y1"]), matched=_unguarded(r["matched"]))
                       for r in _rows_of(image, identity) if r["label"]]
        found_text = [dict(r, text=_unguarded(r["text"])) for r in _rows_of(text, identity)
                      if r["label"]]
        numbers = [e["page"] for e in doc["pages"]]
        with PdfDocumentHandle.open(source / doc["file"]) as handle:
            pages = {p.page_number: p for p in iter_page_images(handle, pages=numbers)}
        for entry in doc["pages"]:
            on_page = [r for r in found_image if int(r["page_number"]) == entry["page"]]
            for item, box in _planted(entry, pages[entry["page"]]):
                checked += 1
                if not _flagged(item, box, on_page):
                    missed.append((doc["file"], entry["page"], "image", item["kind"]))
            for item in entry["planted"]:
                if item.get("layer") != "text_layer" or item["kind"] == "decoy":
                    continue
                checked += 1
                if not any((at := r["text"].find(item["text"])) >= 0
                           and int(r["start"]) < at + len(item["text"]) and at < int(r["end"])
                           and int(r["page_number"]) == entry["page"] for r in found_text):
                    missed.append((doc["file"], entry["page"], "text_layer", item["kind"]))
        for item in doc.get("metadata_planted", []):
            checked += 1
            if not any((at := _unguarded(r["text"]).find(item["text"])) >= 0
                       and int(r["start"]) < at + len(item["text"]) and at < int(r["end"])
                       for r in _rows_of(metadata, identity) if r["label"]):
                missed.append((doc["file"], "metadata", item["kind"]))
        part_of = {"contents": "contents", "author": "author", "field_value": "value"}
        for item in doc.get("annotations_planted", []):
            checked += 1
            mine = _rows_of(annotations, identity)
            if item["where"] == "attachment_name":
                ok = any(r["part"] == "attachment_name" and r["text"] == item["text"]
                         for r in mine)
            else:
                ok = any(r["label"] and r["part"] == part_of[item["where"]]
                         and (at := _unguarded(r["text"]).find(item["text"])) >= 0
                         and int(r["start"]) < at + len(item["text"]) and at < int(r["end"])
                         for r in mine)
            if not ok:
                missed.append((doc["file"], "annotations", item["where"]))
    assert checked > 150
    assert missed == [], missed


def test_the_locked_and_broken_are_errors_and_s8_reads_like_s1(full_run):
    review, run_id = full_run["review"], full_run["run_id"]
    documents = _read(review, run_id, "documents")
    by = {_name(r["identity"]): r for r in documents}
    assert by["s9_user_password.pdf"]["open_status"] == "encrypted"
    assert by["s9_truncated.pdf"]["open_status"] == "corrupt"
    assert by["s8_not_really.pdf"]["source_status"] == "not_pdf"
    s1 = by["s1_baseline.pdf"]
    for name in ("scan.pdf", "s8_misnamed.bin"):
        copies = [r for r in documents if _name(r["identity"]) == name]
        assert copies
        for copy in copies:
            assert copy["image_findings"] == s1["image_findings"], copy["identity"]
    assert not [r for r in documents if r["clean"] == "True"
                and r["complete"] != "True"]


def test_the_counts_by_category(full_run):
    """5-14 and 5-15: of the 24 rows, the 4 archives' own rows are
    containers and S6's attached text file is an attached non-PDF -- each
    counted apart, so the incomplete are exactly the 3 errors, the three
    files that claimed to be PDFs (S8's not-really PDF, S9's locked and
    truncated ones). Before: 8 incomplete (4 of them archives' rows) and 4
    errors (S6's text file one of them)."""
    review, run_id = full_run["review"], full_run["run_id"]
    end = [json.loads(line) for line in
           (review / f"{run_id}_audit.jsonl").read_text(encoding="utf-8").splitlines()][-1]
    counts = end["counts"]
    assert (counts["documents"], counts["complete"], counts["incomplete"], counts["errors"],
            counts["containers"], counts["not_pdf_attachments"]) == (24, 16, 3, 3, 4, 1)
    documents = _read(review, run_id, "documents")
    assert sorted(_name(r["identity"]) for r in documents
                  if r["complete"] == "False" and r["kind"] == "pdf") == [
        "s8_not_really.pdf", "s9_truncated.pdf", "s9_user_password.pdf"]


# ─────────────────────────────────────────────────────────────────── (b) ──
def test_two_runs_write_byte_identical_ledgers(full_run, tmp_path):
    """The same input twice, every scan on, the real models each time."""
    from deid_lab.pdf.config import PdfReviewConfig
    from deid_lab.pdf.runner import PdfReviewRunner

    source = tmp_path / "in"
    source.mkdir()
    for name in ("s1_baseline.pdf", "s4_text_layer.pdf", "s6_annotations.pdf",
                 "s10_rotate_crop_content.pdf"):
        (source / name).write_bytes((full_run["source"] / name).read_bytes())
    ids = []
    for review in (tmp_path / "one", tmp_path / "two"):
        runner = PdfReviewRunner(PdfReviewConfig(review_dir=str(review),
                                                 input_path=str(source)))
        ids.append(runner.run(runner.select(runner.discover())).run_id)
    for name in LEDGERS:
        one = (tmp_path / "one" / f"{ids[0]}_{name}.csv").read_bytes()
        two = (tmp_path / "two" / f"{ids[1]}_{name}.csv").read_bytes()
        assert one == two, name
    assert len(_read(tmp_path / "one", ids[0], "image_scan")) > 10


# ─────────────────────────────────────────────────────────────────── (c) ──
def test_the_memory_estimate_is_reported_and_the_peak_stays_under_it(full_run):
    review, run_id = full_run["review"], full_run["run_id"]
    records = [json.loads(line) for line in
               (review / f"{run_id}_audit.jsonl").read_text(encoding="utf-8").splitlines()]
    start = next(r for r in records if r["record"] == "run_start")
    end = records[-1]
    assert end["record"] == "run_end" and end["state"] == "completed"
    estimate, peak = start["memory_estimate_bytes"], end["peak_commit_bytes"]
    assert estimate == end["memory_estimate_bytes"] > 0
    assert peak is not None and 0 < peak <= estimate, (peak, estimate)
    shown = re.search(r"memory: estimate ([\d.]+) GB, peak ([\d.]+) GB", full_run["stdout"])
    assert shown, "the command reports the estimate and the peak"
    assert float(shown.group(1)) == round(estimate / 1e9, 1)
