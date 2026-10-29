"""PDF pipeline 4b-3: ``scan_image`` -- scan 1, the page image, end to end.

No PaddleOCR and no GLiNER. Real PDFs are written with reportlab and
rendered by pdfium at 72 DPI (one pixel a point); each "line of text" is a
grey bar whose level is its number, with a black marker where its reading
starts -- the fakes of ``test_pdf_image_scan.py`` read it. Orientation and
reading are the real code on those fakes; PII is ``PIIDetector`` with its
patterns, or with ``test_find_pii``'s stub GLiNER.
"""
from __future__ import annotations

import io
import logging
import sys

import pytest

pytest.importorskip("pypdfium2")
pytest.importorskip("reportlab")

from deid_lab.pdf import image_scan  # noqa: E402
from deid_lab.pdf.document import PdfDocumentHandle, PdfErrorKind  # noqa: E402
from deid_lab.pdf.image_scan import (IMAGE_PAGE_COLUMNS, IMAGE_SCAN_COLUMNS,  # noqa: E402
                                     OCR_FAILED, scan_image)
from deid_lab.pdf.memory import MemoryPolicy  # noqa: E402
from deid_lab.pdf.render import PageError  # noqa: E402
from deid_lab.pdf.scan import FINDING_COLUMNS, GLINER_FAILED  # noqa: E402
from deid_lab.redaction.ocr_pii import PIIDetector  # noqa: E402
from test_find_pii import StubGliner, _detector  # noqa: E402
from test_pdf_image_scan import cache_for  # noqa: E402
from test_pii_threads import FakeTorch  # noqa: E402

PATTERNS = PIIDetector(use_gliner=False)
LINE_1 = (60, 60, 360, 76)          # x0, top, x1, bottom in points, top-left origin
LINE_2 = (60, 120, 300, 136)
LINE_3 = (60, 180, 420, 196)


def pdf(pages):
    """A letter-size PDF; each page a list of ``(number, (x0, top, x1, bottom))``
    bars, marker at the left. An empty list is a blank page."""
    from reportlab.pdfgen import canvas

    buf = io.BytesIO()
    c = canvas.Canvas(buf, pagesize=(612, 792), invariant=1)
    for bars in pages:
        for number, (x0, top, x1, bottom) in bars:
            c.setFillGray(10 * number / 255)
            c.rect(x0, 792 - bottom, x1 - x0, bottom - top, stroke=0, fill=1)
            c.setFillGray(0)
            c.rect(x0, 792 - bottom, max(2, (x1 - x0) // 8), bottom - top, stroke=0, fill=1)
        c.showPage()
    c.save()
    return buf.getvalue()


THREE = [(1, LINE_1), (2, LINE_2), (3, LINE_3)]


def scan(data, table, detector=PATTERNS, **kwargs):
    cache, built = cache_for(table, **kwargs.pop("engine", {}))
    with PdfDocumentHandle.open(data) as handle:
        result = scan_image(handle, detector, cache, dpi=72, **kwargs)
    return result, cache, built


#: Confident readings, upright only: orientation exits early at 0 degrees.
TABLE = {(1, 0): ("Patient MRN 22618841 seen today", 0.97),
         (2, 0): ("Room 12 on the third floor", 0.97),
         (3, 0): ("Call 919-555-0155 before noon", 0.97)}


class TestRows:
    def test_one_row_per_finding_in_the_columns(self):
        result, _cache, _built = scan(pdf([THREE]), TABLE)
        assert [list(r) for r in result.rows] == [list(IMAGE_SCAN_COLUMNS)] * len(result.rows)
        assert [(r["box_number"], r["label"]) for r in result.rows] == [(1, "MRN"), (3, "PHONE")]
        row = result.rows[0]
        assert row["text"] == TABLE[(1, 0)][0] and row["matched"] == "22618841"
        assert row["text"][row["start"]:row["end"]] == "22618841"
        assert (row["rotation"], row["rotations_read"], row["readings_merged"]) == (0, "0", 1)
        assert row["dpi"] == 72 and row["gliner"] == "off" and row["confidence"] == 0.97
        # 72 DPI, no turn: pixels are points from the top; points are y-up.
        x0, top, x1, bottom = LINE_1
        assert (row["px_x0"], row["px_y0"]) == pytest.approx((x0, top), abs=1.01)
        assert (row["px_x1"], row["px_y1"]) == pytest.approx((x1, bottom), abs=1.01)
        assert (row["x0"], row["y0"], row["x1"], row["y1"]) == pytest.approx(
            (x0, 792 - bottom, x1, 792 - top), abs=1.01)

    def test_detect_all_text_adds_every_box_without_a_finding(self):
        result, _c, _b = scan(pdf([THREE]), TABLE, detect_all_text=True)
        assert [(r["box_number"], r["label"]) for r in result.rows] == [
            (1, "MRN"), (2, None), (3, "PHONE")]
        quiet = result.rows[1]
        assert all(quiet[c] is None for c in FINDING_COLUMNS)
        assert quiet["text"] == TABLE[(2, 0)][0]

    def test_off_by_default(self):
        result, _c, _b = scan(pdf([THREE]), TABLE)
        assert all(r["label"] is not None for r in result.rows)

    def test_rows_keep_the_findings_order(self):
        text = ("MRN 22618841 SSN 123-45-6789 email a.b@example.org ZIP 27709 "
                "phone 919-555-0155 DOB 1966-04-05")
        result, _c, _b = scan(pdf([[(1, LINE_1)]]), {(1, 0): (text, 0.97)})
        expected = [(s.label, text[s.start:s.end]) for s in PATTERNS.find_pii(text).spans]
        expected = list(dict.fromkeys(expected))
        assert len(expected) >= 6
        assert [(r["label"], r["matched"]) for r in result.rows] == expected

    def test_the_same_finding_twice_in_a_box_is_one_row(self):
        text = "MRN 22618841 / 22618841"
        result, _c, _b = scan(pdf([[(1, LINE_1)]]), {(1, 0): (text, 0.97)})
        assert [r["matched"] for r in result.rows] == ["22618841"]


#: Read better upside down: orientation flags the page (margin 0.37) and
#: the scan reads 180 then 0. The kept reading (180) misreads the name;
#: the one at 0 reads it right.
TWO_WAYS = {(1, 0): ("Maria Gonzalez MRN 22618841", 0.6),
            (1, 180): ("Maria Gonza1ez MRN 22618841", 0.95),
            (2, 0): ("Room 12 on the third floor", 0.6),
            (2, 180): ("Room 12 on the third floor", 0.95),
            (3, 0): ("Seen in the morning clinic", 0.6),
            (3, 180): ("Seen in the morning clinic", 0.95)}


class TestTwoRotations:
    def test_findings_from_every_merged_reading(self):
        detector = _detector(StubGliner(names=["Maria Gonzalez"]))
        result, _c, _b = scan(pdf([THREE]), TWO_WAYS, detector=detector)
        page = result.pages[0]
        assert page["scan_rotations"] == "180;0" and page["merged"] == 3
        rows = result.rows
        assert {r["text"] for r in rows} == {"Maria Gonza1ez MRN 22618841"}
        assert {r["rotations_read"] for r in rows} == {"0;180"}
        assert [(r["label"], r["matched"]) for r in rows] == [
            ("MRN", "22618841"), ("name", "Maria Gonzalez")]
        # The name was found in the other reading: no offsets into `text`.
        assert (rows[1]["start"], rows[1]["end"]) == (None, None)
        assert rows[0]["text"][rows[0]["start"]:rows[0]["end"]] == "22618841"


class TestPageRows:
    def test_every_page_row_has_exactly_the_columns(self, monkeypatch):
        """Text, blank, OCR error, render error and not scanned: same keys, same order."""
        data = pdf([THREE, [], THREE, THREE, THREE])
        real = image_scan.iter_page_images

        def render_fails_on_4(handle, **kwargs):
            for item in real(handle, **kwargs):
                yield (PageError(4, PdfErrorKind.RENDER_FAILED, "stub") if
                       getattr(item, "page_number", 0) == 4 else item)

        monkeypatch.setattr(image_scan, "iter_page_images", render_fails_on_4)
        # page 3: orientation's call (3rd), then the reading's call fails (4th)
        result, _c, _b = scan(data, TABLE, pages=[1, 2, 3, 4], engine={"fail_on_call": 4})
        assert [p["page_number"] for p in result.pages] == [1, 2, 3, 4, 5]
        assert [p["image_state"] for p in result.pages] == [
            "text", "no_text", "error", "error", "not_scanned"]
        for page in result.pages:
            assert list(page) == list(IMAGE_PAGE_COLUMNS)

    def test_timings_are_named_and_last(self):
        timings = [c for c in IMAGE_PAGE_COLUMNS if c.endswith("_seconds")]
        assert timings == ["orientation_seconds", "ocr_seconds", "pii_seconds"]
        assert list(IMAGE_PAGE_COLUMNS[-3:]) == timings
        assert len(set(IMAGE_PAGE_COLUMNS)) == len(IMAGE_PAGE_COLUMNS)

    def test_a_text_page(self):
        result, _c, _b = scan(pdf([THREE]), TABLE)
        [page] = result.pages
        assert page["image_state"] == "text" and page["clean"] is False
        assert (page["dpi_requested"], page["dpi_used"]) == (72, 72)
        assert (page["det_mode"], page["tiles"], page["det_est_mb"]) == ("whole", 0, 3667)
        assert (page["readings"], page["boxes"], page["findings"], page["merged"]) == (3, 3, 2, 0)
        assert page["rotations_scanned"] == "0" and page["orientation_state"] == "text"
        assert page["early_exit"] is True and page["ink_fraction"] > 0
        assert page["torch_threads"] == ""                   # no GLiNER, no count

    def test_a_blank_page_is_clean(self):
        result, _c, _b = scan(pdf([[]]), {})
        [page] = result.pages
        assert (page["image_state"], page["clean"], page["boxes"]) == ("no_text", True, 0)
        assert result.read_counts["pages_clean"] == 1

    def test_a_page_read_with_nothing_found_is_clean(self):
        result, _c, _b = scan(pdf([[(2, LINE_2)]]), TABLE)
        assert result.pages[0]["clean"] is True and result.rows == ()

    def test_pages_not_asked_for_are_not_scanned_and_not_clean(self):
        result, _c, _b = scan(pdf([[], [], [], []]), {}, pages=[3, 1])
        assert [(p["page_number"], p["image_state"], p["clean"]) for p in result.pages] == [
            (3, "no_text", True), (1, "no_text", True),
            (2, "not_scanned", False), (4, "not_scanned", False)]
        counts = result.read_counts
        assert (counts["pages_not_scanned"], counts["pages_clean"], counts["pages_no_text"]) == (
            2, 2, 2)

    def test_read_counts(self):
        result, _c, _b = scan(pdf([THREE, []]), TABLE)
        counts = result.read_counts
        assert (counts["pages_text"], counts["pages_no_text"], counts["pages_error"]) == (1, 1, 0)
        assert (counts["boxes"], counts["findings"], counts["boxes_flagged"]) == (3, 2, 2)


class TestErrors:
    def test_an_ocr_failure_is_an_error_page_keeping_what_was_read(self):
        # Orientation scores 0 and 180 (two calls), reading 180 (third) and
        # then 0 fails (fourth).
        table = dict(TWO_WAYS)
        result, _c, built = scan(pdf([THREE]), table, engine={"fail_on_call": 4})
        [page] = result.pages
        assert page["image_state"] == "error" and page["clean"] is False
        assert page["rotations_scanned"] == "180"
        [error] = result.errors
        assert (error.page_number, error.kind) == (1, OCR_FAILED)
        assert "OCRFailed" in error.detail and "Maria" not in error.detail
        assert [r["matched"] for r in result.rows] == ["22618841"]     # 180 was read
        assert result.read_counts["pages_error"] == 1 and result.read_counts["pages_clean"] == 0
        assert built[0].released >= 1

    def test_an_ocr_failure_in_orientation(self):
        result, _c, _b = scan(pdf([THREE, THREE]), TABLE, engine={"fail_on_call": 1})
        first, second = result.pages
        assert first["image_state"] == "error" and first["orientation_state"] == ""
        assert second["image_state"] == "text"                       # the run goes on
        assert [e.kind for e in result.errors] == [OCR_FAILED]
        assert all(r["page_number"] == 2 for r in result.rows)

    def test_a_render_error_is_an_error_page(self, monkeypatch):
        monkeypatch.setattr(image_scan, "iter_page_images", lambda handle, **kw: iter(
            [PageError(1, PdfErrorKind.PAGE_TOO_LARGE, "too large")]))
        result, _c, _b = scan(pdf([THREE]), TABLE)
        [page] = result.pages
        assert page["image_state"] == "error" and page["clean"] is False
        assert [(e.page_number, e.kind) for e in result.errors] == [(1, "page_too_large")]

    def test_a_gliner_failure_is_recorded(self):
        detector = _detector(StubGliner(raises=RuntimeError("stub")))
        result, _c, _b = scan(pdf([THREE]), TABLE, detector=detector)
        [page] = result.pages
        assert page["gliner_failed"] == 3 and page["clean"] is False
        [error] = result.errors
        assert error.kind == GLINER_FAILED and "RuntimeError" in error.detail
        assert {r["gliner"] for r in result.rows} == {"failed"}
        assert [r["label"] for r in result.rows] == ["MRN", "PHONE"]   # the patterns still ran


class TestGliner:
    #: Two boxes GLiNER needs, one it does not (fewer than two letters, three digits).
    LEAN = {(1, 0): ("Seen by Maria Gonzalez today", 0.97), (2, 0): ("12", 0.97),
            (3, 0): ("Call 919-555-0155 before noon", 0.97)}

    def test_lean_keeps_short_numbers_from_gliner(self):
        model = StubGliner(names=["Maria Gonzalez"])
        result, _c, _b = scan(pdf([THREE]), self.LEAN, detector=_detector(model),
                              detect_all_text=True)
        assert "12" not in model.texts_seen and len(model.texts_seen) == 2
        assert [r["gliner"] for r in result.rows] == ["ran", "skipped", "ran"]
        assert result.pages[0]["gliner_skipped"] == 1

    def test_without_lean_every_text_goes_to_gliner(self):
        model = StubGliner(names=["Maria Gonzalez"])
        result, _c, _b = scan(pdf([THREE]), self.LEAN, detector=_detector(model), lean=False,
                              detect_all_text=True)
        assert "12" in model.texts_seen
        assert {r["gliner"] for r in result.rows} == {"ran"}
        assert result.pages[0]["gliner_skipped"] == 0

    def test_one_batched_call_per_page(self):
        model = StubGliner(names=["Maria Gonzalez"])
        scan(pdf([THREE, THREE]), self.LEAN, detector=_detector(model))
        assert len(model.calls) == 2

    def test_the_thread_count_is_recorded(self, monkeypatch):
        monkeypatch.setitem(sys.modules, "torch", FakeTorch())
        detector = _detector(StubGliner(names=["Maria Gonzalez"]), torch_threads=6)
        result, _c, _b = scan(pdf([THREE]), self.LEAN, detector=detector)
        assert result.pages[0]["torch_threads"] == 6


class TestTheEngine:
    def test_one_engine_at_the_policys_limit(self):
        policy = MemoryPolicy(engine_limit=4160)
        result, cache, built = scan(pdf([THREE, THREE]), TABLE, memory_policy=policy)
        assert cache.limits == (4160,) and len(built) == 1
        assert built[0].released == 2                    # after every page

    def test_the_default_policy(self):
        _result, cache, _built = scan(pdf([THREE]), TABLE)
        assert cache.limits == (MemoryPolicy().engine_limit,)


class TestThePageHook:
    """5-6, additive: ``on_page(page_image, page_row, rows)`` after each page
    is read, so the runner can draw a page image from the pixels the scan
    already rendered instead of rendering the page again."""

    def test_called_once_per_rendered_page_with_its_own_rows(self):
        seen = []
        result, _c, _b = scan(pdf([THREE, []]), TABLE,
                              on_page=lambda image, row, rows: seen.append((image, row, rows)))
        assert [image.page_number for image, _row, _rows in seen] == [1, 2]
        assert [row for _image, row, _rows in seen] == list(result.pages)
        assert seen[0][1] is result.pages[0], "the page row itself, not a copy"
        assert list(seen[0][2]) == list(result.rows) and list(seen[1][2]) == []
        assert seen[0][0].pixels.shape[:2] == (792, 612)

    def test_called_for_a_page_whose_ocr_failed(self):
        seen = []
        scan(pdf([THREE, THREE]), TABLE, engine={"fail_on_call": 1},
             on_page=lambda image, row, rows: seen.append((row["image_state"], len(rows))))
        assert seen == [("error", 0), ("text", 2)]

    def test_not_called_for_a_page_that_did_not_render(self, monkeypatch):
        monkeypatch.setattr(image_scan, "iter_page_images", lambda handle, **kw: iter(
            [PageError(1, PdfErrorKind.PAGE_TOO_LARGE, "too large")]))
        seen = []
        scan(pdf([THREE]), TABLE, on_page=lambda *args: seen.append(args))
        assert seen == []

    def test_without_it_the_result_is_the_same(self):
        hooked, _c, _b = scan(pdf([THREE, []]), TABLE, on_page=lambda *args: None)
        plain, _c, _b = scan(pdf([THREE, []]), TABLE)
        strip = [{k: v for k, v in r.items() if not k.endswith("_seconds")} for r in plain.pages]
        assert [{k: v for k, v in r.items() if not k.endswith("_seconds")}
                for r in hooked.pages] == strip
        assert hooked.rows == plain.rows and hooked.errors == plain.errors


class TestNothingLeaks:
    def test_logs_carry_counts_only(self, caplog):
        detector = _detector(StubGliner(names=["Maria Gonzalez"]))
        with caplog.at_level(logging.DEBUG):
            scan(pdf([THREE]), TestGliner.LEAN, detector=detector, engine={"fail_on_call": 3})
            scan(pdf([THREE]), TestGliner.LEAN, detector=detector)
        messages = [r.getMessage() for r in caplog.records]
        assert any("Image scan: page" in m for m in messages)
        for word in ("Maria", "Gonzalez", "919-555-0155", "Seen by", "before noon"):
            assert not any(word in m for m in messages), word
