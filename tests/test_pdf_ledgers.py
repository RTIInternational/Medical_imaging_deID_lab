"""PDF pipeline 5-4: the run's ledgers -- documents.csv, pages.csv and the scan CSVs.

No model. The ledgers are what a reviewer reads, and the failure they exist
to prevent is a row that makes an unread document look clean -- so most of
these tests are about what the writer **refuses**: a ``clean`` that
contradicts ``complete``, a page left out, a fact written as ``0`` or
``False`` for a page nobody read, a scan column with no place in its file.
The contract tests run the real scans (patterns only; the image scan on the
fake OCR engine of ``test_pdf_image_scan.py``) and write what they return.
"""
from __future__ import annotations

import csv
import hashlib
import io
import json
import logging

import pytest

pytest.importorskip("pypdfium2")
pytest.importorskip("pypdf")

import pdf_corpus  # noqa: E402

from deid_lab.pdf import ledgers  # noqa: E402
from deid_lab.pdf.annotations import ANNOTATION_COLUMNS, scan_annotations  # noqa: E402
from deid_lab.pdf.config import SCANS  # noqa: E402
from deid_lab.pdf.coverage import NotScanned  # noqa: E402
from deid_lab.pdf.document import PdfDocumentHandle, PdfErrorKind  # noqa: E402
from deid_lab.pdf.image_scan import IMAGE_PAGE_COLUMNS, IMAGE_SCAN_COLUMNS  # noqa: E402
from deid_lab.pdf.ledgers import (DOCUMENT_COLUMNS, LEDGER_COLUMNS, PAGE_COLUMNS,  # noqa: E402
                                  SCAN_FILES, LedgerWriter, verify_row)
from deid_lab.pdf.metadata import METADATA_COLUMNS, scan_metadata  # noqa: E402
from deid_lab.pdf.scan import ScanError  # noqa: E402
from deid_lab.pdf.text_layer import TEXT_LAYER_COLUMNS, scan_text_layer  # noqa: E402
from deid_lab.redaction.ocr_pii import PIIDetector  # noqa: E402
from deid_lab.utils.output_guard import OutputInsideRepositoryError  # noqa: E402

RUN = "20261026_120000_0123abcd"
IDENTITY = "batch/Jane_Doe_visit.pdf"
TIMINGS = tuple(c for c in IMAGE_PAGE_COLUMNS if c.endswith("_seconds"))
SCAN_TUPLES = {"image": IMAGE_SCAN_COLUMNS, "text_layer": TEXT_LAYER_COLUMNS,
               "metadata": METADATA_COLUMNS, "annotations": ANNOTATION_COLUMNS}
NAMES = ("documents", "pages", "image_scan", "text_layer", "metadata", "annotations")
#: pages.csv columns that are image-scan facts (blank when it did not run).
IMAGE_FACTS = [c for c in PAGE_COLUMNS
               if PAGE_COLUMNS.index("image_status") < PAGE_COLUMNS.index(c)
               <= PAGE_COLUMNS.index("image_error_kind")
               and c not in ("image_state", "image_clean")]
TEXT_FACTS = ["text_error_kind", "text_lines", "text_chars", "text_findings",
              "hidden_layer_lines", "hidden_layer_unknown_lines"]


# ─────────────────────────────────────────────────────────────── helpers ──
def read(path):
    with open(path, encoding="utf-8-sig", newline="") as fh:
        return list(csv.DictReader(fh))


BOM = b"\xef\xbb\xbf"


def header_line(columns):
    """A ledger's first bytes: the BOM (decided 2026-10-27, for Excel), the header."""
    return BOM + (",".join(columns) + "\n").encode("utf-8")


def image_page(number, *, findings=0, seconds=1.5, state="text", flagged=False):
    """A page row as the image scan writes it (IMAGE_PAGE_COLUMNS)."""
    row = dict.fromkeys(IMAGE_PAGE_COLUMNS, "")
    row.update(
        page_number=number, image_state=state,
        clean=findings == 0 and state in ("text", "no_text"), dpi_requested=200, dpi_used=200,
        det_mode="whole", det_side_used=2432, det_reduced=False, tiles=0, det_est_mb=3100,
        rotations_scanned="0", readings=4, boxes=4, empty_readings=0, low_confidence_boxes=0,
        merged=0, ink_fraction=0.012345, findings=findings, gliner_skipped=1, gliner_failed=0,
        torch_threads=6, rotation=0, orientation_state="text", margin=0.71, flagged=flagged,
        reason="", vertical_fraction=0.0, text_regions=4, boxes_recognised=4,
        candidates_scored="0", orientation_scores="0:97.0", early_exit=True,
        first_candidate_confidence=0.97, scan_rotations="0")
    for column in TIMINGS:
        row[column] = seconds
    return row


def text_counts(findings=0, lines=3):
    return {"lines": lines, "chars": 80, "findings": findings, "hidden_layer_lines": 0,
            "hidden_layer_unknown_lines": 0, "pages_read": 1, "gliner_ran": 3}


def page_row(number, *, doc=0, identity=IDENTITY, image_findings=0, text_findings=0,
             annotation_findings=0, seconds=1.5, **kwargs):
    kwargs.setdefault("image", image_page(number, findings=image_findings, seconds=seconds))
    return ledgers.page_row(
        doc, identity, number, width_pt=612.0, height_pt=792.0, rotate=0,
        image_status="ran", text_status="ran", text=text_counts(text_findings),
        annotation_findings=annotation_findings, **kwargs)


def skipped_row(number, *, doc=0, identity=IDENTITY, annotation_findings=0):
    return ledgers.skipped_page_row(doc, identity, number, width_pt=612.0, height_pt=792.0,
                                    rotate=90, annotation_findings=annotation_findings)


def doc_row(**over):
    """A complete, clean two-page document; override to taste."""
    row = dict(
        doc_index=0, identity=IDENTITY, kind="pdf", container="", parent_index=None, depth=0,
        source_status="ok", size=12345, sha256="ab" * 32, open_status="ok",
        pdf_version="1.7", encrypted=False, form_type="none", page_count=2, page_limit=None,
        pages_in_scope=2, pages_image_scanned=2, pages_text_scanned=2,
        pages_skipped_by_limit=0, page_errors=0, image_status="ran", text_status="ran",
        metadata_status="ran", annotations_status="ran", image_findings=0, text_findings=0,
        metadata_findings=0, annotation_findings=0, findings_total=0, pages_with_findings=0,
        pages_flagged=0, pages_ink_no_text=0, gliner_failed=False, scan_errors="",
        xfa_form=False, not_scanned="", nested_documents=0, complete=True,
        incomplete_reasons=(), clean=True)
    row.update(over)
    return row


def text_row(page=1, label="SSN"):
    row = dict.fromkeys(TEXT_LAYER_COLUMNS)
    row.update(page_number=page, line_number=1, text="SSN 123-45-6789", label=label,
               source="pattern", start=4, end=15, matched="123-45-6789", score=1.0,
               chunked=False)
    return row


@pytest.fixture
def writer(tmp_path):
    w = LedgerWriter(tmp_path / "review", RUN)
    yield w
    w.close()


def clean_document(w, doc=0, identity=IDENTITY):
    for number in (1, 2):
        w.page(page_row(number, doc=doc, identity=identity))
    w.document(doc_row(doc_index=doc, identity=identity))


# ──────────────────────────────────────────────────────────────── files ──
class TestTheFiles:
    def test_all_six_exist_with_their_header_before_any_row(self, tmp_path):
        """An empty scan CSV means "nothing found", never "not run"."""
        review = tmp_path / "review"
        w = LedgerWriter(review, RUN)
        try:
            for name in NAMES:
                path = review / f"{RUN}_{name}.csv"
                assert path.read_bytes() == header_line(LEDGER_COLUMNS[name]), name
        finally:
            w.close()
        assert sorted(p.name for p in review.iterdir()) == sorted(
            f"{RUN}_{name}.csv" for name in NAMES)

    def test_every_name_is_stamped_with_the_run_id(self, writer):
        assert set(writer.paths) == set(NAMES)
        for name, path in writer.paths.items():
            assert path.name == f"{RUN}_{name}.csv"

    def test_the_six_are_the_documents_pages_and_one_per_scan(self):
        assert tuple(SCAN_FILES) == SCANS
        assert tuple(LEDGER_COLUMNS) == ("documents", "pages") + tuple(SCAN_FILES.values())

    @pytest.mark.parametrize("bad", ["", "run", "20261026_120000_0123ABCD",
                                     "20261026_120000_0123abcd_x", None])
    def test_a_run_id_not_minted_by_new_run_id_is_refused(self, tmp_path, bad):
        with pytest.raises(ValueError, match="run_id"):
            LedgerWriter(tmp_path / "review", bad)
        assert not (tmp_path / "review").exists()

    def test_a_review_folder_inside_a_git_checkout_is_refused_before_anything(self, tmp_path):
        repo = tmp_path / "repo"
        (repo / ".git").mkdir(parents=True)
        with pytest.raises(OutputInsideRepositoryError):
            LedgerWriter(repo / "review", RUN)
        assert not (repo / "review").exists()
        assert sorted(p.name for p in repo.iterdir()) == [".git"]

    def test_an_existing_ledger_is_never_overwritten(self, tmp_path):
        review = tmp_path / "review"
        review.mkdir()
        mine = review / f"{RUN}_metadata.csv"
        mine.write_bytes(b"someone else's\n")
        with pytest.raises(FileExistsError):
            LedgerWriter(review, RUN)
        assert mine.read_bytes() == b"someone else's\n"
        assert [p.name for p in review.iterdir()] == [mine.name], "half a set left behind"

    def test_utf8_and_one_newline_per_row(self, writer):
        identity = "lote/Zoë_Ñúñez\r\nvisita.pdf"
        clean_document(writer, identity=identity)
        writer.close()
        data = writer.paths["documents"].read_bytes()
        assert identity.encode("utf-8") in data
        assert data.count(b"\n") == 3            # header, row, and the one inside the name
        assert read(writer.paths["documents"])[0]["identity"] == identity

    def test_rows_reach_the_disk_after_every_page_and_document(self, writer):
        """Flushed: a crash keeps every row written before it."""
        writer.page(page_row(1))
        assert len(read(writer.paths["pages"])) == 1
        writer.page(page_row(2))
        assert len(read(writer.paths["pages"])) == 2
        writer.document(doc_row())
        assert len(read(writer.paths["documents"])) == 1

    def test_utf8_with_a_byte_order_mark_once(self, writer):
        """Excel reads a CSV without a BOM in the machine's code page, and a
        name like ``Zoë`` comes out as mojibake. One BOM, at the start only."""
        clean_document(writer, identity="lote/Zoë.pdf")
        writer.close()
        for path in writer.paths.values():
            data = path.read_bytes()
            assert data.startswith(BOM) and data.count(BOM) == 1, path.name
        assert "Zoë" in writer.paths["documents"].read_text(encoding="utf-8-sig")

    def test_every_page_and_document_row_is_fsynced(self, writer, monkeypatch):
        """Decided 2026-10-27: flushed *and* fsynced -- a crash or a power cut
        keeps every row written before it, which is what resume trusts."""
        synced = []
        monkeypatch.setattr(ledgers.os, "fsync", lambda fd: synced.append(fd))
        writer.page(page_row(1))
        assert len(synced) == len(NAMES), "every ledger, after the page's rows"
        assert len(set(synced)) == len(NAMES)
        writer.page(page_row(2))
        writer.document(doc_row())
        assert len(synced) == 3 * len(NAMES)

    def test_reopening_appends_after_what_is_done(self, tmp_path):
        """5-8: a resumed run appends to the stopped run's ledgers; the
        documents already written take nothing more; no second BOM."""
        review = tmp_path / "review"
        with LedgerWriter(review, RUN) as first:
            clean_document(first, doc=1)
        with LedgerWriter(review, RUN, done=[1]) as again:
            with pytest.raises(ValueError, match="written"):
                again.page(page_row(1, doc=1))
            clean_document(again, doc=2, identity="batch/other.pdf")
        data = again.paths["documents"].read_bytes()
        assert data.count(BOM) == 1
        assert [r["doc_index"] for r in read(again.paths["documents"])] == ["1", "2"]
        assert len(read(again.paths["pages"])) == 4

    def test_reopening_needs_every_ledger_with_its_header(self, tmp_path):
        review = tmp_path / "review"
        LedgerWriter(review, RUN).close()
        (review / f"{RUN}_metadata.csv").unlink()
        with pytest.raises(FileNotFoundError):
            LedgerWriter(review, RUN, done=[])
        LedgerWriter(review, "20261026_120000_0123abce").close()
        (review / "20261026_120000_0123abce_pages.csv").write_bytes(BOM + b"a,b\n")
        with pytest.raises(ValueError, match="header"):
            LedgerWriter(review, "20261026_120000_0123abce", done=[])

    def test_close_is_idempotent_and_final(self, writer):
        writer.close()
        writer.close()
        with pytest.raises(RuntimeError):
            writer.page(page_row(1))

    def test_a_context_manager(self, tmp_path):
        with LedgerWriter(tmp_path / "r", RUN) as w:
            clean_document(w)
        assert len(read(w.paths["documents"])) == 1
        with pytest.raises(RuntimeError):
            w.document(doc_row(doc_index=1))

    def test_the_writer_logs_nothing(self, tmp_path, caplog):
        caplog.set_level(logging.DEBUG)
        with LedgerWriter(tmp_path / "r", RUN) as w:
            clean_document(w)
        assert not caplog.records


# ─────────────────────────────────────────────────────────────── values ──
class TestValues:
    @pytest.mark.parametrize("value, cell", [
        (None, ""), (True, "True"), (False, "False"), (0, "0"), (12, "12"),
        (0.1 + 0.2, "0.3"), (1.0, "1"), (-0.0, "0"), (-1e-9, "0"), (0.0123456789, "0.012346"),
        (612.0, "612"), (2.5, "2.5"), ("", ""), ("a, b", "a, b"), ((0, 180), "0;180"),
        (PdfErrorKind.CORRUPT, "corrupt"), (float("nan"), "nan"),
    ])
    def test_one_spelling_per_value(self, value, cell):
        assert ledgers._cell(value) == cell

    def test_anything_else_is_refused(self):
        with pytest.raises(TypeError):
            ledgers._cell(object())


class TestFormulaGuard:
    """Decided 2026-10-27: a ledger is opened in a spreadsheet, and a cell
    starting ``=``, ``+``, ``-``, ``@``, a tab or a carriage return is read
    as a formula -- text read from a document must never run. Such a text
    cell gets a leading ``'``. Numbers, booleans and the run's own codes are
    never touched: ``-3.5`` is a coordinate, not a formula."""

    @pytest.mark.parametrize("text", ["=1+1", "+SUM(A1:A9)", "-2+3", "@cmd", "\tx", "\rx",
                                      '=HYPERLINK("http://x","y")'])
    def test_a_text_cell_that_would_be_a_formula_is_neutralised(self, text):
        assert ledgers._cell(text) == "'" + text

    @pytest.mark.parametrize("text", ["", "Maria", "a=b", "1-2", " =x", "'=x", "x\r\n"])
    def test_other_text_is_untouched(self, text):
        assert ledgers._cell(text) == text

    @pytest.mark.parametrize("value, cell", [(-3.5, "-3.5"), (-2, "-2"),
                                             (float("-inf"), "-inf"), ((-1, 2), "-1;2"),
                                             (PdfErrorKind.CORRUPT, "corrupt")])
    def test_numbers_and_codes_are_never_prefixed(self, value, cell):
        assert ledgers._cell(value) == cell

    def test_in_the_files(self, writer):
        row = text_row()
        row.update(text="=cmd|' /C calc'!A0", matched="=cmd", x0=-3.5, y0=-0.25)
        writer.scan_rows("text_layer", 0, "@batch/-visit.pdf", [row])
        writer.close()
        written = read(writer.paths["text_layer"])[0]
        assert written["text"] == "'=cmd|' /C calc'!A0"
        assert written["matched"] == "'=cmd"
        assert written["identity"] == "'@batch/-visit.pdf"
        assert (written["x0"], written["y0"]) == ("-3.5", "-0.25")

    def test_a_guarded_document_row_still_verifies(self, writer):
        identity = "=batch/visit.pdf"
        clean_document(writer, identity=identity)
        writer.close()
        row = read(writer.paths["documents"])[0]
        assert row["identity"] == "'" + identity
        assert verify_row(row)
        with pytest.raises(TypeError):
            ledgers._cell({"a": 1})


# ──────────────────────────────────────────────────────── the scan CSVs ──
class TestTheScanCsvs:
    @pytest.mark.parametrize("scan", SCANS)
    def test_identity_then_the_scans_own_columns(self, scan):
        assert LEDGER_COLUMNS[SCAN_FILES[scan]] == ("doc_index", "identity") + SCAN_TUPLES[scan]

    def test_every_row_carries_the_document_and_its_identity(self, writer):
        assert writer.scan_rows("text_layer", 3, IDENTITY, [text_row(1), text_row(2)]) == 2
        writer.close()
        rows = read(writer.paths["text_layer"])
        assert [(r["doc_index"], r["identity"], r["page_number"]) for r in rows] == [
            ("3", IDENTITY, "1"), ("3", IDENTITY, "2")]
        assert rows[0]["matched"] == "123-45-6789" and rows[0]["chunked"] == "False"
        assert rows[0]["score"] == "1" and rows[0]["mx0"] == ""

    def test_a_column_the_file_has_no_place_for_is_refused_not_dropped(self, writer):
        extra = dict(text_row(), new_column="x")
        with pytest.raises(ValueError, match="new_column"):
            writer.scan_rows("text_layer", 0, IDENTITY, [text_row(), extra])
        missing = text_row()
        del missing["chunked"]
        with pytest.raises(ValueError, match="chunked"):
            writer.scan_rows("text_layer", 0, IDENTITY, [missing])
        writer.close()
        assert writer.paths["text_layer"].read_bytes() == header_line(
            LEDGER_COLUMNS["text_layer"]), "a refused call writes none of its rows"

    def test_an_unknown_scan_is_refused(self, writer):
        with pytest.raises(ValueError):
            writer.scan_rows("ocr", 0, IDENTITY, [])

    def test_one_identity_per_document(self, writer):
        writer.scan_rows("text_layer", 0, IDENTITY, [text_row()])
        with pytest.raises(ValueError, match="identity"):
            writer.page(page_row(1, identity="other.pdf"))
        with pytest.raises(ValueError, match="identity"):
            writer.scan_rows("metadata", 0, "", [])


# ──────────────────────────────────────────────────────────── pages.csv ──
class TestPages:
    def test_no_timing_column(self):
        assert not [c for c in PAGE_COLUMNS if c.endswith("_seconds")]
        assert TIMINGS and {"orientation_seconds", "ocr_seconds", "pii_seconds"} <= set(TIMINGS)

    def test_the_image_scans_page_columns_in_its_order(self):
        """Every one but page_number and the timings, in order; ``clean`` and
        ``findings`` named for the image scan, beside the text layer's."""
        renamed = {"clean": "image_clean", "findings": "image_findings"}
        expected = [renamed.get(c, c) for c in IMAGE_PAGE_COLUMNS
                    if c != "page_number" and c not in TIMINGS]
        start = PAGE_COLUMNS.index("image_status") + 1
        assert list(PAGE_COLUMNS[start:start + len(expected)]) == expected
        assert PAGE_COLUMNS[start + len(expected)] == "image_error_kind"

    def test_the_layout(self):
        assert PAGE_COLUMNS[:9] == ("doc_index", "identity", "page_number", "in_scope",
                                    "skip_reason", "width_pt", "height_pt", "rotate",
                                    "image_status")
        assert PAGE_COLUMNS[-9:] == ("text_status", "text_error_kind", "text_lines",
                                     "text_chars", "text_findings", "hidden_layer_lines",
                                     "hidden_layer_unknown_lines", "annotation_findings",
                                     "findings_total")
        assert len(set(PAGE_COLUMNS)) == len(PAGE_COLUMNS)

    def test_a_page_row_drops_the_timings(self, writer):
        row = page_row(1)
        assert not [c for c in row if c.endswith("_seconds")]
        assert set(row) == set(PAGE_COLUMNS)
        timed = dict(row, ocr_seconds=2.0)
        with pytest.raises(ValueError, match="ocr_seconds"):
            writer.page(timed)

    def test_a_read_page(self, writer):
        writer.page(page_row(1, image_findings=2, text_findings=1, annotation_findings=1,
                             image_errors=(ScanError(1, "gliner_failed", "x"),
                                           ScanError(1, "ocr_failed", "y"),
                                           ScanError(1, "gliner_failed", "z"))))
        writer.close()
        row = read(writer.paths["pages"])[0]
        assert (row["in_scope"], row["skip_reason"], row["image_status"]) == ("True", "", "ran")
        assert (row["image_findings"], row["text_findings"], row["annotation_findings"],
                row["findings_total"]) == ("2", "1", "1", "4")
        assert row["image_clean"] == "False" and row["text_lines"] == "3"
        assert row["image_error_kind"] == "gliner_failed;ocr_failed"
        assert (row["width_pt"], row["height_pt"], row["ink_fraction"]) == (
            "612", "792", "0.012345")

    def test_a_page_past_the_limit_is_a_row_with_its_facts_blank(self, writer):
        writer.page(skipped_row(3, annotation_findings=2))
        writer.close()
        row = read(writer.paths["pages"])[0]
        assert (row["in_scope"], row["skip_reason"]) == ("False", "page_limit")
        assert (row["image_status"], row["text_status"]) == ("not_run", "not_run")
        assert (row["image_state"], row["image_clean"]) == ("not_scanned", "False")
        assert (row["width_pt"], row["height_pt"], row["rotate"]) == ("612", "792", "90")
        unread = {c: row[c] for c in IMAGE_FACTS + TEXT_FACTS if row[c] != ""}
        assert not unread, f"facts nobody read, written as values: {unread}"
        # the annotation scan covers every page: its count is a fact
        assert (row["annotation_findings"], row["findings_total"]) == ("2", "2")

    def test_a_page_with_the_image_scan_off(self, writer):
        row = ledgers.page_row(0, IDENTITY, 1, width_pt=612.0, height_pt=792.0, rotate=0,
                               image_status="not_run", text_status="ran", text=text_counts())
        writer.page(row)
        writer.close()
        got = read(writer.paths["pages"])[0]
        assert {c: got[c] for c in IMAGE_FACTS if got[c] != ""} == {}
        assert got["image_state"] == "not_scanned" and got["findings_total"] == "0"

    def test_with_nothing_read_the_total_is_blank(self, writer):
        writer.page(skipped_row(1, annotation_findings=None))
        writer.close()
        assert read(writer.paths["pages"])[0]["findings_total"] == ""

    @pytest.mark.parametrize("column, value", [
        ("findings", 0), ("flagged", False), ("boxes", 0), ("dpi_used", 200),
        ("text_lines", 0), ("hidden_layer_lines", 0), ("text_error_kind", "x"),
        ("image_error_kind", "x")])
    def test_a_fact_on_a_page_nobody_read_is_refused(self, writer, column, value):
        row = skipped_row(1)
        row[{"findings": "image_findings"}.get(column, column)] = value
        with pytest.raises(ValueError, match="blank"):
            writer.page(row)

    @pytest.mark.parametrize("change", [
        {"skip_reason": ""}, {"image_status": "ran"}, {"text_status": "error"},
        {"image_state": "text"}, {"image_clean": True}, {"in_scope": "False"},
        {"image_status": "partial"}, {"findings_total": 0}])
    def test_a_skipped_page_that_says_otherwise_is_refused(self, writer, change):
        row = dict(skipped_row(1, annotation_findings=None), **change)
        with pytest.raises(ValueError):
            writer.page(row)

    def test_the_skip_reasons(self, writer):
        """5-12: a page an unexpected error kept the document from reaching
        is out of scope with skip_reason ``unexpected``; nothing else is a
        reason, so a misspelt one cannot pass for either."""
        writer.page(dict(skipped_row(1, annotation_findings=None), skip_reason="unexpected"))
        for reason in ("later", "Unexpected", "page_limit "):
            with pytest.raises(ValueError, match="skip_reason"):
                writer.page(dict(skipped_row(2, annotation_findings=None), skip_reason=reason))

    def test_a_page_in_scope_with_a_skip_reason_is_refused(self, writer):
        with pytest.raises(ValueError):
            writer.page(dict(page_row(1), skip_reason="page_limit"))

    def test_a_wrong_total_is_refused(self, writer):
        with pytest.raises(ValueError, match="findings_total"):
            writer.page(dict(page_row(1, text_findings=1), findings_total=0))

    def test_a_page_twice_is_refused(self, writer):
        writer.page(page_row(1))
        with pytest.raises(ValueError):
            writer.page(page_row(1))

    def test_an_image_column_pages_csv_has_no_place_for_is_refused(self):
        image = dict(image_page(1), new_measure=3)
        with pytest.raises(ValueError, match="new_measure"):
            ledgers.page_row(0, IDENTITY, 1, width_pt=1.0, height_pt=1.0, rotate=0,
                             image_status="ran", image=image, text_status="not_run")

    def test_the_image_row_must_be_this_page(self):
        with pytest.raises(ValueError):
            ledgers.page_row(0, IDENTITY, 2, width_pt=1.0, height_pt=1.0, rotate=0,
                             image_status="ran", image=image_page(1), text_status="not_run")


# ──────────────────────────────────────────────────────── documents.csv ──
def _expected_check(row):
    cells = [row[c] for c in DOCUMENT_COLUMNS[:-1]]
    text = json.dumps(cells, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:8]


class TestRowCheck:
    @pytest.fixture
    def written(self, writer):
        clean_document(writer)
        writer.close()
        return read(writer.paths["documents"])[0]

    def test_the_columns_in_order(self):
        assert DOCUMENT_COLUMNS[0] == "doc_index"
        assert DOCUMENT_COLUMNS[-2:] == ("clean", "row_check")
        assert len(set(DOCUMENT_COLUMNS)) == len(DOCUMENT_COLUMNS) == 41
        # the order is the approved one, group by group
        assert DOCUMENT_COLUMNS[:9] == ("doc_index", "identity", "kind", "container",
                                        "parent_index", "depth", "source_status", "size",
                                        "sha256")
        assert DOCUMENT_COLUMNS[20:24] == ("image_status", "text_status", "metadata_status",
                                           "annotations_status")
        assert DOCUMENT_COLUMNS[32:] == ("gliner_failed", "scan_errors", "xfa_form",
                                         "not_scanned", "nested_documents", "complete",
                                         "incomplete_reasons", "clean", "row_check")

    def test_it_is_the_sha256_of_the_other_fields_in_column_order(self, written):
        assert written["row_check"] == _expected_check(written)
        assert len(written["row_check"]) == 8
        assert verify_row(written)

    @pytest.mark.parametrize("column", ["clean", "findings_total", "identity", "doc_index",
                                        "incomplete_reasons"])
    def test_a_changed_field_fails(self, written, column):
        changed = dict(written, **{column: written[column] + "x"})
        assert not verify_row(changed)

    def test_two_fields_swapped_fail(self, written):
        swapped = dict(written, image_status=written["metadata_findings"],
                       metadata_findings=written["image_status"])
        assert not verify_row(swapped)

    def test_a_row_cut_short_fails(self, writer):
        clean_document(writer)
        writer.close()
        line = writer.paths["documents"].read_text(encoding="utf-8").splitlines()[1]
        for cut in (len(line) - 1, len(line) - 9, len(line) // 2):
            data = ",".join(DOCUMENT_COLUMNS) + "\n" + line[:cut] + "\n"
            row = next(csv.DictReader(io.StringIO(data)))
            assert not verify_row(row), cut

    def test_a_row_with_more_fields_fails(self, written):
        data = ",".join(DOCUMENT_COLUMNS) + "\n" + ",".join(
            list(written.values()) + ["extra"]) + "\n"
        assert not verify_row(next(csv.DictReader(io.StringIO(data))))
        assert not verify_row(dict(written, extra="x"))

    def test_only_strings_as_read_back(self, written):
        assert not verify_row(dict(written, doc_index=0))


class TestDocuments:
    def test_a_clean_document(self, writer):
        clean_document(writer)
        writer.close()
        row = read(writer.paths["documents"])[0]
        assert (row["complete"], row["clean"], row["findings_total"]) == ("True", "True", "0")
        assert row["parent_index"] == "" and row["page_limit"] == ""

    def test_clean_when_incomplete_is_refused(self, writer):
        for number in (1, 2):
            writer.page(page_row(number))
        with pytest.raises(ValueError, match="clean"):
            writer.document(doc_row(complete=False, incomplete_reasons=("gliner_failed",)))
        writer.close()
        assert writer.paths["documents"].read_bytes() == header_line(DOCUMENT_COLUMNS)

    def test_clean_with_findings_is_refused(self, writer):
        writer.page(page_row(1, text_findings=1))
        writer.page(page_row(2))
        writer.scan_rows("text_layer", 0, IDENTITY, [text_row()])
        with pytest.raises(ValueError, match="clean"):
            writer.document(doc_row(text_findings=1, findings_total=1, pages_with_findings=1))
        writer.close()
        assert writer.paths["documents"].read_bytes() == header_line(DOCUMENT_COLUMNS)

    def test_not_clean_when_it_is_is_refused_too(self, writer):
        for number in (1, 2):
            writer.page(page_row(number))
        with pytest.raises(ValueError, match="clean"):
            writer.document(doc_row(clean=False))

    def test_a_document_with_findings(self, writer):
        writer.page(page_row(1, text_findings=1))
        writer.page(page_row(2))
        writer.scan_rows("text_layer", 0, IDENTITY, [text_row()])
        writer.document(doc_row(text_findings=1, findings_total=1, pages_with_findings=1,
                                clean=False))
        writer.close()
        row = read(writer.paths["documents"])[0]
        assert (row["complete"], row["clean"], row["text_findings"]) == ("True", "False", "1")

    @pytest.mark.parametrize("over", [
        dict(complete=True, incomplete_reasons=("page_limit",)),
        dict(complete=False, incomplete_reasons=(), clean=False),
        dict(complete=False, incomplete_reasons="", clean=False),
        dict(annotations_status="partial"),
        dict(metadata_status="error"),
        dict(gliner_failed=True),
        dict(page_errors=1, pages_image_scanned=1),
        dict(source_status="not_pdf"),
        dict(open_status="corrupt"),
        dict(complete="True"),
        dict(clean="True"),
    ])
    def test_a_complete_that_the_row_contradicts_is_refused(self, writer, over):
        for number in (1, 2):
            writer.page(page_row(number))
        with pytest.raises(ValueError):
            writer.document(doc_row(**over))

    # ── 5-14: an archive's own row ──
    @staticmethod
    def archive_row(**over):
        row = doc_row(kind="archive", sha256=None, open_status=None, pdf_version=None,
                      encrypted=None, form_type=None, page_count=None,
                      **dict.fromkeys(("pages_in_scope", "pages_image_scanned",
                                       "pages_text_scanned", "pages_skipped_by_limit",
                                       "page_errors", "pages_with_findings", "pages_flagged",
                                       "pages_ink_no_text", "image_findings", "text_findings",
                                       "metadata_findings", "annotation_findings",
                                       "findings_total", "gliner_failed", "xfa_form")),
                      image_status="not_run", text_status="not_run",
                      metadata_status="not_run", annotations_status="not_run",
                      complete=False, clean=False, incomplete_reasons=("container",))
        row.update(over)
        return row

    def test_an_archives_own_row_reads_container(self, writer):
        writer.document(self.archive_row())
        writer.close()
        row = read(writer.paths["documents"])[0]
        assert (row["incomplete_reasons"], row["complete"], row["clean"]) == (
            "container", "False", "False")

    @pytest.mark.parametrize("over", [
        dict(incomplete_reasons=("not_run:image", "not_run:text_layer", "not_run:metadata",
                                 "not_run:annotations")),
        dict(incomplete_reasons=("container", "scan_off:image")),
        dict(incomplete_reasons=()),
        dict(source_status="corrupt_archive"),
        dict(kind="pdf"),
        dict(kind="entry"),
        dict(metadata_status="ran", metadata_findings=0, findings_total=0),
        dict(complete=True, incomplete_reasons=()),
        dict(complete=True, clean=True, incomplete_reasons=()),
    ], ids=["not_run reasons", "another reason too", "no reason", "a refused archive",
            "a pdf", "an entry", "a scan ran", "complete", "clean"])
    def test_container_is_a_walked_archives_one_reason(self, writer, over):
        """A walked archive's own row has exactly the reason ``container``,
        nothing scanned, never complete or clean; no other row has it."""
        with pytest.raises(ValueError):
            writer.document(self.archive_row(**over))

    # ── 5-15: an attached file that is not a PDF ──
    @classmethod
    def attached_row(cls, **over):
        row = cls.archive_row(kind="entry", source_status="not_pdf", container="attachment",
                              parent_index=1, depth=1,
                              incomplete_reasons=("attached_not_pdf",))
        row.update(over)
        return row

    def test_an_attached_non_pdf_reads_attached_not_pdf(self, writer):
        writer.document(self.attached_row())
        writer.close()
        row = read(writer.paths["documents"])[0]
        assert (row["incomplete_reasons"], row["complete"], row["clean"]) == (
            "attached_not_pdf", "False", "False")

    @pytest.mark.parametrize("over", [
        dict(incomplete_reasons=("not_pdf",)),
        dict(incomplete_reasons=("attached_not_pdf", "scan_off:image")),
        dict(kind="pdf"),
        dict(source_status="member_too_large"),
        dict(container="", parent_index=None, depth=0),
        dict(container="archive"),
        dict(text_status="ran", text_findings=0, findings_total=0),
        dict(complete=True, clean=True, incomplete_reasons=()),
    ], ids=["the refusal's reason", "another reason too", "a pdf", "another refusal",
            "listed", "in an archive", "a scan ran", "clean"])
    def test_attached_not_pdf_is_an_attached_non_pdfs_one_reason(self, writer, over):
        with pytest.raises(ValueError):
            writer.document(self.attached_row(**over))

    def test_a_scan_that_did_not_run_has_blank_findings(self, writer):
        for number in (1, 2):
            writer.page(page_row(number))
        with pytest.raises(ValueError, match="metadata"):
            writer.document(doc_row(metadata_status="not_run", metadata_findings=0,
                                    complete=False, clean=False,
                                    incomplete_reasons=("scan_off:metadata",)))
        writer.document(doc_row(metadata_status="not_run", metadata_findings=None,
                                complete=False, clean=False,
                                incomplete_reasons=("scan_off:metadata",)))
        writer.close()
        row = read(writer.paths["documents"])[0]
        assert row["metadata_findings"] == "" and row["incomplete_reasons"] == (
            "scan_off:metadata")

    def test_findings_must_match_the_scan_rows_written(self, writer):
        for number in (1, 2):
            writer.page(page_row(number))
        writer.scan_rows("metadata", 0, IDENTITY, [
            dict(dict.fromkeys(METADATA_COLUMNS), label="PERSON", place="info", key="Author")])
        with pytest.raises(ValueError, match="metadata"):
            writer.document(doc_row())
        writer.document(doc_row(metadata_findings=1, findings_total=1, clean=False))

    def test_a_row_without_a_finding_is_not_counted(self, writer):
        """Scan 4 writes a row for every attachment name, found or not."""
        for number in (1, 2):
            writer.page(page_row(number))
        writer.scan_rows("annotations", 0, IDENTITY, [dict.fromkeys(ANNOTATION_COLUMNS)])
        writer.document(doc_row())

    def test_a_wrong_total_is_refused(self, writer):
        for number in (1, 2):
            writer.page(page_row(number))
        writer.scan_rows("text_layer", 0, IDENTITY, [text_row()])
        with pytest.raises(ValueError, match="findings_total"):
            writer.document(doc_row(text_findings=1, findings_total=0, clean=False,
                                    pages_with_findings=0))

    def test_every_page_must_have_its_row(self, writer):
        """A page left out of pages.csv is a page nobody can see was skipped --
        even when the document row's counts agree with what was written."""
        writer.page(page_row(1))
        row = doc_row(page_count=2, page_limit=1, pages_in_scope=1, pages_image_scanned=1,
                      pages_text_scanned=1, image_status="partial", text_status="partial",
                      complete=False, clean=False, incomplete_reasons=("page_limit",))
        assert {c: row[c] for c in writer.page_tallies(0)} == writer.page_tallies(0)
        with pytest.raises(ValueError, match="every page"):
            writer.document(row)
        writer.page(skipped_row(2))
        writer.document(dict(row, pages_skipped_by_limit=1))

    def test_no_page_beyond_the_last(self, writer):
        for number in (1, 2, 3):
            writer.page(page_row(number))
        with pytest.raises(ValueError, match="every page"):
            writer.document(doc_row(pages_in_scope=3, pages_image_scanned=3,
                                    pages_text_scanned=3))

    def test_no_page_rows_without_a_page_count(self, writer):
        writer.page(page_row(1))
        with pytest.raises(ValueError):
            writer.document(doc_row(page_count=None, pages_in_scope=None,
                                    pages_image_scanned=None, pages_text_scanned=None,
                                    pages_skipped_by_limit=None, page_errors=None,
                                    pages_with_findings=None, pages_flagged=None,
                                    pages_ink_no_text=None))

    def test_the_page_counts_must_be_pages_csvs(self, writer):
        writer.page(page_row(1))
        writer.page(page_row(2))
        with pytest.raises(ValueError, match="pages_flagged"):
            writer.document(doc_row(pages_flagged=1))

    def test_a_document_cut_by_the_page_limit(self, writer):
        """Limit 1 of 3: one page read, two rows of pages not run."""
        writer.page(page_row(1, image=image_page(1, state="ink_no_text")))
        writer.page(skipped_row(2))
        writer.page(skipped_row(3))
        tallies = writer.page_tallies(0)
        assert tallies == {"pages_in_scope": 1, "pages_image_scanned": 1,
                           "pages_text_scanned": 1, "pages_skipped_by_limit": 2,
                           "page_errors": 0, "pages_with_findings": 0, "pages_flagged": 0,
                           "pages_ink_no_text": 1}
        writer.document(doc_row(
            page_count=3, page_limit=1, image_status="partial", text_status="partial",
            complete=False, clean=False, incomplete_reasons=("page_limit",), **tallies))
        writer.close()
        assert [r["skip_reason"] for r in read(writer.paths["pages"])] == [
            "", "page_limit", "page_limit"]

    def test_a_document_that_never_opened(self, writer):
        writer.document(doc_row(
            open_status="corrupt", pdf_version=None, encrypted=None, form_type=None,
            page_count=None, pages_in_scope=None, pages_image_scanned=None,
            pages_text_scanned=None, pages_skipped_by_limit=None, page_errors=None,
            pages_with_findings=None, pages_flagged=None, pages_ink_no_text=None,
            image_status="not_run", text_status="not_run", metadata_status="not_run",
            annotations_status="not_run", image_findings=None, text_findings=None,
            metadata_findings=None, annotation_findings=None, findings_total=None,
            complete=False, clean=False, incomplete_reasons=("corrupt",)))
        writer.close()
        row = read(writer.paths["documents"])[0]
        assert row["findings_total"] == "" and row["clean"] == "False"
        assert verify_row(row)

    def test_a_document_twice_and_pages_after_it_are_refused(self, writer):
        clean_document(writer)
        with pytest.raises(ValueError):
            writer.document(doc_row())
        with pytest.raises(ValueError):
            writer.page(page_row(3))
        with pytest.raises(ValueError):
            writer.scan_rows("text_layer", 0, IDENTITY, [text_row()])

    def test_row_check_is_the_writers(self, writer):
        clean_document(writer)
        with pytest.raises(ValueError, match="row_check"):
            writer.document(doc_row(doc_index=1, row_check="00000000"))

    def test_the_cells_of_a_document(self):
        assert ledgers.scan_errors_cell({
            "text_layer": [ScanError(2, "gliner_failed", "x")],
            "image": [ScanError(1, "ocr_failed", "a"), ScanError(3, "ocr_failed", "b"),
                      ScanError(1, PdfErrorKind.RENDER_FAILED, "c")]}) == (
            "image:ocr_failed;image:render_failed;text_layer:gliner_failed")
        assert ledgers.scan_errors_cell({}) == ""
        with pytest.raises(ValueError):
            ledgers.scan_errors_cell({"ocr": ["x"]})
        assert ledgers.not_scanned_cell((NotScanned("earlier_revisions", 2),
                                         NotScanned("javascript", 1))) == (
            "earlier_revisions:2;javascript:1")


# ─────────────────────────────────────────────────────────── determinism ──
class TestTwoRunsAreIdentical:
    def _write(self, review, seconds):
        with LedgerWriter(review, RUN) as w:
            w.page(page_row(1, text_findings=1, seconds=seconds))
            w.page(skipped_row(2))
            w.scan_rows("text_layer", 0, IDENTITY, [text_row()])
            w.document(doc_row(page_count=2, page_limit=1, image_status="partial",
                               text_status="partial", text_findings=1, findings_total=1,
                               complete=False, clean=False, incomplete_reasons=("page_limit",),
                               **w.page_tallies(0)))
        return {name: path.read_bytes() for name, path in w.paths.items()}

    def test_byte_identical_whatever_the_timings(self, tmp_path):
        first = self._write(tmp_path / "a", seconds=1.25)
        second = self._write(tmp_path / "b", seconds=98.5)
        assert first == second
        assert b"98.5" not in second["pages"] and b"1.25" not in first["pages"]


# ──────────────────────────────────────────── the contract with the scans ──
@pytest.fixture(scope="module")
def synth(tmp_path_factory):
    return pdf_corpus.synth_corpus(tmp_path_factory)


def _bare(row):
    return {k: v for k, v in row.items() if k not in ("doc_index", "identity")}


class TestEveryColumnAScanEmitsIsWritten:
    """Every column a scan returns is in its file's header, or is a timing,
    which no ledger holds -- so a column added to a scan later cannot be
    silently dropped."""

    PATTERNS = PIIDetector(use_gliner=False)

    def _check(self, writer, scan, result):
        assert result.rows, f"the {scan} scan found nothing to test with"
        writer.scan_rows(scan, 0, IDENTITY, result.rows)
        writer.close()
        header = LEDGER_COLUMNS[SCAN_FILES[scan]]
        for row in result.rows:
            assert set(row) <= set(header)
        back = read(writer.paths[SCAN_FILES[scan]])
        assert len(back) == len(result.rows)
        for got, row in zip(back, result.rows):
            assert _bare(got) == {k: ledgers._cell(v) for k, v in row.items()}

    def test_scan_2_text_layer(self, synth, writer):
        with PdfDocumentHandle.open((synth[0] / "s4_text_layer.pdf").read_bytes()) as h:
            self._check(writer, "text_layer", scan_text_layer(h, self.PATTERNS))

    def test_scan_3_metadata(self, synth, writer):
        with PdfDocumentHandle.open((synth[0] / "s5_metadata.pdf").read_bytes()) as h:
            self._check(writer, "metadata", scan_metadata(h, self.PATTERNS))

    def test_scan_4_annotations(self, synth, writer):
        with PdfDocumentHandle.open((synth[0] / "s6_annotations.pdf").read_bytes()) as h:
            self._check(writer, "annotations", scan_annotations(h, self.PATTERNS))

    def test_scan_1_the_page_image_and_its_page_rows(self, writer):
        from test_pdf_scan_image import TABLE, THREE, pdf, scan

        result, _cache, _built = scan(pdf([THREE, THREE]), TABLE, detect_all_text=True,
                                      pages=[1])
        timings = set()
        for image in result.pages:
            timings |= {c for c, v in image.items() if c.endswith("_seconds")}
            if image["image_state"] == "not_scanned":
                row = ledgers.skipped_page_row(0, IDENTITY, image["page_number"],
                                               width_pt=612.0, height_pt=792.0, rotate=0)
            else:
                row = ledgers.page_row(0, IDENTITY, image["page_number"], width_pt=612.0,
                                       height_pt=792.0, rotate=0, image_status="ran",
                                       image=image, text_status="not_run")
            writer.page(row)
        writer.scan_rows("image", 0, IDENTITY, result.rows)
        assert set(TIMINGS) <= timings, "the scan's timings were not exercised"
        writer.close()
        pages = read(writer.paths["pages"])
        assert [p["image_state"] for p in pages] == ["text", "not_scanned"]
        renamed = {"clean": "image_clean", "findings": "image_findings"}
        first = result.pages[0]
        for column, value in first.items():
            if column in TIMINGS:
                assert column not in pages[0]
            else:
                assert pages[0][renamed.get(column, column)] == ledgers._cell(value), column
        images = read(writer.paths["image_scan"])
        assert len(images) == len(result.rows) == 3
        assert [_bare(r) for r in images] == [
            {k: ledgers._cell(v) for k, v in row.items()} for row in result.rows]

    def test_every_scans_columns_are_in_its_header(self):
        for scan, columns in SCAN_TUPLES.items():
            header = LEDGER_COLUMNS[SCAN_FILES[scan]]
            assert [c for c in columns if c not in header] == [], scan
        image_kept = {{"clean": "image_clean", "findings": "image_findings"}.get(c, c)
                      for c in IMAGE_PAGE_COLUMNS if c not in TIMINGS}
        assert image_kept - set(PAGE_COLUMNS) == set()
