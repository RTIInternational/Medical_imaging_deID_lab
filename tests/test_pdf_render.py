"""PDF pipeline 2b-2 -- rendering pages, one at a time, at a known resolution.

M1 decided 200 DPI with PaddleOCR's detection limit set to the rendered size
(960 px lost small print on every real dense page). The review then asked for
the limit per page (longest side + 32) rather than a fixed 4096, and for a
pixel cap with a recorded step-down, so a poster-sized page neither exhausts
memory nor is silently shrunk. These tests pin each of those numbers, and the
two memory rules: pixels are an owned copy (pdfium's buffer dies with the
bitmap), and only one page is open at any time.
"""
from __future__ import annotations

import io
import math

import numpy as np
import pytest

pypdfium2 = pytest.importorskip("pypdfium2")
pytest.importorskip("pypdf")
pytest.importorskip("reportlab")

import pdf_corpus  # noqa: E402
from deid_lab.pdf.document import PdfDocumentHandle, PdfErrorKind  # noqa: E402
from deid_lab.pdf.render import PageError, PageImage, iter_page_images  # noqa: E402


@pytest.fixture(scope="module")
def synth(tmp_path_factory):
    return pdf_corpus.synth_corpus(tmp_path_factory)


def _open(synth, name):
    return PdfDocumentHandle.open((synth[0] / name).read_bytes())


def _pdf(page_sizes, draw=None) -> bytes:
    """A vector PDF with one page per ``(width, height)`` in points."""
    from reportlab.pdfgen import canvas

    buf = io.BytesIO()
    c = canvas.Canvas(buf, invariant=1)
    for i, size in enumerate(page_sizes):
        c.setPageSize(size)
        if draw:
            draw(c, i, size)
        c.showPage()
    c.save()
    return buf.getvalue()


def _pixels(w, h, dpi):
    """Bitmap pixel count, computed as pdfium sizes the bitmap."""
    return math.ceil(w * (dpi / 72)) * math.ceil(h * (dpi / 72))


# ─────────────────────────────────────────────────────────── resolution ──
class TestResolution:
    def test_a_letter_page_is_1700_by_2200_at_200_dpi(self, synth):
        with _open(synth, "s1_baseline.pdf") as handle:
            [image] = list(iter_page_images(handle))
        assert isinstance(image, PageImage)
        assert image.page_number == 1
        assert image.pixels.shape == (2200, 1700, 3)
        assert image.pixels.dtype == np.uint8
        assert (image.dpi_requested, image.dpi_used) == (200, 200)
        assert not image.stepped_down

    def test_the_default_is_200_dpi(self, synth):
        import inspect

        params = inspect.signature(iter_page_images).parameters
        assert params["dpi"].default == 200
        assert params["max_pixels"].default == 36_000_000
        assert params["min_dpi"].default == 72

    def test_another_dpi_is_honoured(self, synth):
        """⚠️ 1651 rows, not 1650: 792 * (150/72) is 1650.0000000000002 in
        floating point, and pdfium's bitmap is the ceiling of that. Harmless --
        geometry scales by the bitmap's real size -- but it is why sizes here
        are computed the way pdfium computes them, never as w * dpi // 72."""
        with _open(synth, "s1_baseline.pdf") as handle:
            [image] = list(iter_page_images(handle, dpi=150))
        assert image.pixels.shape == (1651, 1275, 3)
        assert image.dpi_used == 150

    def test_rotate_90_swaps_width_and_height(self):
        """Corpus 02 carries /Rotate 90: the render is the page as displayed."""
        path = pdf_corpus.corpus_file("02_rotated_skew.pdf")
        with PdfDocumentHandle.open(path) as handle:
            page = handle.pdfium[0]
            assert page.get_rotation() == 90
            x0, y0, x1, y1 = page.get_bbox()
            page.close()
            [image] = list(iter_page_images(handle))
        height, width, _ = image.pixels.shape
        # The stored page is landscape; /Rotate 90 displays it portrait.
        assert (x1 - x0) > (y1 - y0)
        assert width == math.ceil((y1 - y0) * (200 / 72))
        assert height == math.ceil((x1 - x0) * (200 / 72))
        assert height > width

    def test_the_channel_order_is_bgr(self):
        """PaddleOCR (through OpenCV) reads three channels as BGR."""
        def red(c, _i, size):
            c.setFillColorRGB(1, 0, 0)
            c.rect(0, 0, size[0], size[1], stroke=0, fill=1)

        with PdfDocumentHandle.open(_pdf([(72, 72)], red)) as handle:
            [image] = list(iter_page_images(handle))
        b, g, r = image.pixels[100, 100]
        assert (int(b), int(g), int(r)) == (0, 0, 255)


# ─────────────────────────────────────────────────── the detection limit ──
class TestTheDetectionLimit:
    def test_it_is_the_longest_side_plus_32(self, synth):
        with _open(synth, "s1_baseline.pdf") as handle:
            [image] = list(iter_page_images(handle))
        assert image.det_limit_side_len == 2200 + 32

    def test_it_follows_the_page_not_a_constant(self, synth):
        with _open(synth, "s1_baseline.pdf") as handle:
            [image] = list(iter_page_images(handle, dpi=100))
        assert image.det_limit_side_len == max(image.pixels.shape[:2]) + 32 == 1132

    def test_corpus_09_page_4_gets_1549(self):
        """Measured: 546 x 352 pt as displayed, so 1517 x 978 px at 200 DPI."""
        path = pdf_corpus.corpus_file("09_cropped-rotated-scaled.pdf")
        with PdfDocumentHandle.open(path) as handle:
            [image] = list(iter_page_images(handle, pages=[4]))
        assert image.pixels.shape[:2] == (978, 1517)
        assert image.det_limit_side_len == 1549

    def test_a_wide_page_uses_its_width(self):
        with PdfDocumentHandle.open(_pdf([(720, 72)])) as handle:
            [image] = list(iter_page_images(handle, dpi=72))
        assert image.pixels.shape[:2] == (72, 720)
        assert image.det_limit_side_len == 752


# ──────────────────────────────────────────────────────────── the pixel cap ──
class TestThePixelCap:
    def test_no_step_down_at_exactly_the_cap(self, synth):
        with _open(synth, "s1_baseline.pdf") as handle:
            [image] = list(iter_page_images(handle, max_pixels=1700 * 2200))
        assert image.dpi_used == 200 and not image.stepped_down

    def test_one_pixel_under_steps_down_to_the_largest_dpi_that_fits(self, synth):
        cap = 1700 * 2200 - 1
        with _open(synth, "s1_baseline.pdf") as handle:
            [image] = list(iter_page_images(handle, max_pixels=cap))
        fits = [d for d in range(72, 201) if _pixels(612, 792, d) <= cap]
        assert image.dpi_used == max(fits) == 199
        assert _pixels(612, 792, image.dpi_used + 1) > cap
        assert image.stepped_down and image.dpi_requested == 200
        h, w, _ = image.pixels.shape
        assert h * w <= cap
        assert (w, h) == (math.ceil(612 * 199 / 72), math.ceil(792 * 199 / 72))
        assert image.det_limit_side_len == h + 32

    def test_the_cap_holds_on_the_bitmap_pdfium_actually_draws(self, synth):
        """At 150 DPI a letter page is 1275 x 1651, not 1275 x 1650 (see
        above). A cap of exactly 1275 * 1650 must therefore step down: sizing
        by w * dpi // 72 would let one row too many through."""
        cap = 1275 * 1650
        with _open(synth, "s1_baseline.pdf") as handle:
            [image] = list(iter_page_images(handle, dpi=150, max_pixels=cap))
        h, w, _ = image.pixels.shape
        assert h * w <= cap
        assert image.dpi_used == 149

    def test_a_large_page_steps_down_under_the_default_cap(self):
        """3000 pt square: 8334 px a side at 200 DPI. 144 DPI is exactly 6000 px,
        36,000,000 pixels -- the cap itself, so it fits; 145 does not."""
        with PdfDocumentHandle.open(_pdf([(3000, 3000)])) as handle:
            [image] = list(iter_page_images(handle))
        assert image.dpi_used == 144
        assert image.pixels.shape[:2] == (6000, 6000)
        assert _pixels(3000, 3000, 145) > 36_000_000

    def test_a_page_too_large_even_at_the_minimum_is_a_page_error(self):
        """14400 pt (200 in) square is 207 megapixels at 72 DPI."""
        sizes = [(612, 792), (14400, 14400), (612, 792)]
        with PdfDocumentHandle.open(_pdf(sizes)) as handle:
            results = list(iter_page_images(handle))
        assert [type(r) for r in results] == [PageImage, PageError, PageImage]
        error = results[1]
        assert error.page_number == 2
        assert error.kind is PdfErrorKind.PAGE_TOO_LARGE
        assert not error.kind.fatal
        assert [r.page_number for r in results] == [1, 2, 3]

    def test_the_minimum_is_the_callers(self):
        """With min_dpi=20 the same page fits, at about 30 DPI."""
        with PdfDocumentHandle.open(_pdf([(14400, 14400)])) as handle:
            [image] = list(iter_page_images(handle, dpi=72, min_dpi=20))
        expected = max(d for d in range(20, 73) if _pixels(14400, 14400, d) <= 36_000_000)
        assert image.dpi_used == expected
        assert expected in (29, 30)
        side = math.ceil(14400 * (expected / 72))
        assert image.pixels.shape[:2] == (side, side)


# ────────────────────────────────────────────────────────────── memory ──
class TestMemory:
    def test_pixels_are_an_owned_read_only_copy(self, synth):
        with _open(synth, "s1_baseline.pdf") as handle:
            [image] = list(iter_page_images(handle))
        assert image.pixels.flags["OWNDATA"]
        assert not image.pixels.flags["WRITEABLE"]
        with pytest.raises(ValueError):
            image.pixels[0, 0, 0] = 1

    def test_pixels_survive_the_document_closing(self, synth):
        with _open(synth, "s2_mixed_rotation.pdf") as handle:
            seen = [(img.pixels, int(img.pixels.sum()), img.pixels[::97, ::89].copy())
                    for img in iter_page_images(handle, dpi=72)]
        # Every page's buffer is still what it was, after every bitmap, page
        # and the document itself were freed.
        for pixels, total, sample in seen:
            assert int(pixels.sum()) == total
            assert np.array_equal(pixels[::97, ::89], sample)
        assert len({total for _p, total, _s in seen}) > 1

    def test_at_most_one_page_and_one_bitmap_are_open(self, synth, monkeypatch):
        state = {"pages": 0, "bitmaps": 0, "max_pages": 0, "max_bitmaps": 0}
        real_get_page = pypdfium2.PdfDocument.get_page
        real_render = pypdfium2.PdfPage.render

        def tracked(obj, key):
            real_close = obj.close

            def close(*a, **k):
                if not getattr(obj, "_spy_closed", False):
                    obj._spy_closed = True
                    state[key] -= 1
                return real_close(*a, **k)
            obj.close = close
            state[key] += 1
            state["max_" + key] = max(state["max_" + key], state[key])
            return obj

        monkeypatch.setattr(pypdfium2.PdfDocument, "get_page",
                            lambda self, i: tracked(real_get_page(self, i), "pages"))
        monkeypatch.setattr(pypdfium2.PdfPage, "render",
                            lambda self, *a, **k: tracked(real_render(self, *a, **k), "bitmaps"))
        with _open(synth, "s2_mixed_rotation.pdf") as handle:
            count = 0
            for image in iter_page_images(handle, dpi=72):
                # Nothing of pdfium's is open while the caller holds a page.
                assert state["pages"] == 0 and state["bitmaps"] == 0
                count += 1
        assert count == 6
        assert state["max_pages"] == 1 and state["max_bitmaps"] == 1

    def test_breaking_out_early_leaves_nothing_open(self, synth, monkeypatch):
        opened, closed = [], []
        real_get_page = pypdfium2.PdfDocument.get_page

        def get_page(self, i):
            page = real_get_page(self, i)
            real_close = page.close
            opened.append(i)

            def close(*a, **k):
                closed.append(i)
                return real_close(*a, **k)
            page.close = close
            return page

        monkeypatch.setattr(pypdfium2.PdfDocument, "get_page", get_page)
        with _open(synth, "s2_mixed_rotation.pdf") as handle:
            images = iter_page_images(handle, dpi=72)
            next(images)
            images.close()
        assert opened == [0] and closed == [0]


# ────────────────────────────────────────────────────── a page error ──
class TestAPageErrorNeverEndsTheDocument:
    def test_a_page_that_will_not_load(self, synth, monkeypatch):
        real_get_page = pypdfium2.PdfDocument.get_page

        def get_page(self, i):
            if i == 1:
                raise pypdfium2.PdfiumError("Failed to load page.")
            return real_get_page(self, i)

        monkeypatch.setattr(pypdfium2.PdfDocument, "get_page", get_page)
        with _open(synth, "s3_rotate_flag.pdf") as handle:
            results = list(iter_page_images(handle, dpi=72))
        assert [type(r) for r in results] == [PageImage, PageError, PageImage]
        assert results[1].page_number == 2
        assert results[1].kind is PdfErrorKind.PAGE_LOAD_FAILED
        assert results[1].detail

    def test_a_page_that_will_not_render(self, synth, monkeypatch):
        real_render = pypdfium2.PdfPage.render
        calls = []

        def render(self, *a, **k):
            calls.append(1)
            if len(calls) == 1:
                raise pypdfium2.PdfiumError("Failed to render.")
            return real_render(self, *a, **k)

        monkeypatch.setattr(pypdfium2.PdfPage, "render", render)
        with _open(synth, "s3_rotate_flag.pdf") as handle:
            results = list(iter_page_images(handle, dpi=72))
        assert [type(r) for r in results] == [PageError, PageImage, PageImage]
        assert results[0].kind is PdfErrorKind.RENDER_FAILED

    def test_an_incomplete_document_still_renders(self, synth):
        """Operator decision: pypdf could not read it, the pages are scanned anyway."""
        data = pdf_corpus.tail_cut((synth[0] / "s1_baseline.pdf").read_bytes())
        with PdfDocumentHandle.open(data) as handle:
            assert not handle.complete
            [image] = list(iter_page_images(handle, dpi=72))
        assert isinstance(image, PageImage)


# ──────────────────────────────────────────────────────── page selection ──
class TestPageSelection:
    def test_all_pages_in_order_by_default(self, synth):
        with _open(synth, "s2_mixed_rotation.pdf") as handle:
            numbers = [r.page_number for r in iter_page_images(handle, dpi=72)]
        assert numbers == [1, 2, 3, 4, 5, 6]

    def test_chosen_pages_numbered_from_one(self, synth):
        with _open(synth, "s2_mixed_rotation.pdf") as handle:
            numbers = [r.page_number for r in iter_page_images(handle, dpi=72, pages=[5, 2])]
        assert numbers == [5, 2]

    @pytest.mark.parametrize("kwargs", [
        {"pages": [0]}, {"pages": [7]}, {"dpi": 60}, {"min_dpi": 0, "dpi": 72},
        {"max_pixels": 0},
    ])
    def test_nonsense_is_refused_before_anything_renders(self, synth, kwargs):
        with _open(synth, "s2_mixed_rotation.pdf") as handle:
            with pytest.raises(ValueError):
                iter_page_images(handle, **kwargs)

    @pytest.mark.parametrize("pages", [[1, 1], [1.7], [True], "12", 2])
    def test_page_lists_that_used_to_slip_through_are_refused(self, synth, pages):
        """Before commit 0: [1, 1] rendered page 1 twice, [1.7] and [True]
        became page 1, and "12" became pages 1 and 2."""
        with _open(synth, "s2_mixed_rotation.pdf") as handle:
            with pytest.raises(ValueError):
                iter_page_images(handle, dpi=72, pages=pages)

    def test_an_empty_page_list_renders_nothing(self, synth, monkeypatch):
        loads = []
        real_get_page = pypdfium2.PdfDocument.get_page
        monkeypatch.setattr(pypdfium2.PdfDocument, "get_page",
                            lambda self, i: loads.append(i) or real_get_page(self, i))
        with _open(synth, "s2_mixed_rotation.pdf") as handle:
            assert list(iter_page_images(handle, dpi=72, pages=[])) == []
        assert loads == []

    def test_a_closed_document_is_refused(self, synth):
        handle = _open(synth, "s1_baseline.pdf")
        handle.close()
        with pytest.raises(ValueError):
            iter_page_images(handle)
