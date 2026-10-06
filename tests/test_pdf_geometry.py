"""PDF pipeline 2b-3 -- one coordinate frame, and exact conversions into it.

Three frames meet on a PDF page: the text layer and annotations are in PDF
user space (points, y up, unrotated); the render is in pixels of the page as
displayed (``/Rotate`` applied, cropped to the visible box, y down); and Phase
3 will OCR a copy turned once more. :class:`PageGeometry` converts between the
render and **PDF user space**, the canonical frame, in closed form.

It is checked three ways: exact corners for every rotation; agreement with
pdfium's own converter (``FPDF_PageToDevice``) on real pages; and S10, the
synthetic page with every complication at once, whose text-layer boxes must
land on the ink of its scan.
"""
from __future__ import annotations

import itertools
import math
import random

import numpy as np
import pytest

pypdfium2 = pytest.importorskip("pypdfium2")
pytest.importorskip("pypdf")
pytest.importorskip("reportlab")

import pdf_corpus  # noqa: E402
from deid_lab.pdf.document import PdfDocumentHandle, PdfErrorKind  # noqa: E402
from deid_lab.pdf.geometry import PageGeometry  # noqa: E402
from deid_lab.pdf.render import PageError, PageImage, iter_page_images  # noqa: E402

ROTATIONS = (0, 90, 180, 270)


@pytest.fixture(scope="module")
def synth(tmp_path_factory):
    return pdf_corpus.synth_corpus(tmp_path_factory)


def _s10(synth):
    out, manifest = synth
    [doc] = [d for d in manifest["documents"] if d["set"] == "S10"]
    return out / doc["file"], doc["pages"][0]


def _geometry(box, rotate, extra=0, scale=2.0):
    """A PageGeometry sized as pdfium would size the bitmap."""
    x0, y0, x1, y1 = box
    w, h = x1 - x0, y1 - y0
    if (rotate + extra) % 180:
        w, h = h, w
    return PageGeometry(box, rotate, math.ceil(w * scale), math.ceil(h * scale), extra)


# ─────────────────────────────────────────────────────── closed form ──
class TestExactCorners:
    BOX = (10.0, 20.0, 110.0, 220.0)          # 100 wide, 200 tall, off the origin

    @pytest.mark.parametrize("rotate", ROTATIONS)
    def test_each_rotation_puts_each_corner_where_it_belongs(self, rotate):
        g = _geometry(self.BOX, rotate)
        W, H = g.width_px, g.height_px
        x0, y0, x1, y1 = self.BOX
        # The visible box's top-left corner, as stored, is displayed at:
        expected_top_left = {0: (0, 0), 90: (W, 0), 180: (W, H), 270: (0, H)}[rotate]
        expected_bottom_right = {0: (W, H), 90: (0, H), 180: (0, 0), 270: (W, 0)}[rotate]
        expected_bottom_left = {0: (0, H), 90: (0, 0), 180: (W, 0), 270: (W, H)}[rotate]
        for point, expected in (((x0, y1), expected_top_left),
                                ((x1, y0), expected_bottom_right),
                                ((x0, y0), expected_bottom_left),
                                (((x0 + x1) / 2, (y0 + y1) / 2), (W / 2, H / 2))):
            got = g.to_pixels(*point)
            assert got == pytest.approx(expected, abs=1e-9), (rotate, point)
            back = g.to_points(*expected)
            assert back == pytest.approx(point, abs=1e-9), (rotate, expected)

    @pytest.mark.parametrize("rotate, extra", list(itertools.product(ROTATIONS, ROTATIONS)))
    def test_extra_rotation_adds_to_the_page_rotation(self, rotate, extra):
        combined = _geometry(self.BOX, rotate, extra)
        single = _geometry(self.BOX, (rotate + extra) % 360)
        assert (combined.width_px, combined.height_px) == (single.width_px, single.height_px)
        for point in ((10, 20), (110, 220), (35.5, 199.25)):
            assert combined.to_pixels(*point) == pytest.approx(single.to_pixels(*point),
                                                                abs=1e-9)

    def test_width_and_height_scale_separately(self):
        """pdfium stretches the box over a bitmap whose sides are ceilings,
        so the two axes' scales differ slightly; both are honoured."""
        g = PageGeometry((0, 0, 100, 100), 0, 201, 300)
        assert g.to_pixels(100, 0) == pytest.approx((201, 300))
        assert g.to_pixels(50, 50) == pytest.approx((100.5, 150))

    def test_points_outside_the_box_map_outside_the_bitmap(self):
        g = PageGeometry((100, 100, 200, 300), 0, 100, 200)
        assert g.to_pixels(50, 350) == pytest.approx((-50, -50))
        assert g.to_pixels(250, 50) == pytest.approx((150, 250))

    @pytest.mark.parametrize("bad", [
        dict(rotate=45), dict(rotate=-90), dict(extra_rotation=30),
        dict(visible_box=(10, 10, 10, 50)), dict(visible_box=(10, 50, 60, 20)),
        dict(width_px=0), dict(height_px=-3),
    ])
    def test_nonsense_is_refused(self, bad):
        args = dict(visible_box=(0, 0, 100, 100), rotate=0, width_px=100, height_px=100)
        args.update(bad)
        with pytest.raises(ValueError):
            PageGeometry(**args)


class TestRoundTrips:
    @pytest.mark.parametrize("rotate, extra", list(itertools.product(ROTATIONS, (0, 90))))
    def test_float_round_trip_is_exact(self, rotate, extra):
        g = _geometry((-12.5, 7.25, 600.0, 800.5), rotate, extra, scale=200 / 72)
        rng = random.Random(rotate * 7 + extra)
        for _ in range(200):
            x, y = rng.uniform(-50, 650), rng.uniform(0, 850)
            assert g.to_points(*g.to_pixels(x, y)) == pytest.approx((x, y), abs=1e-6)

    @pytest.mark.parametrize("dpi", [72, 200])
    @pytest.mark.parametrize("rotate", ROTATIONS)
    def test_through_whole_pixels_within_half_a_point(self, rotate, dpi):
        g = _geometry((30, 21, 660, 843), rotate, scale=dpi / 72)
        rng = random.Random(dpi + rotate)
        for _ in range(200):
            x, y = rng.uniform(30, 660), rng.uniform(21, 843)
            px, py = g.to_pixels(x, y)
            back = g.to_points(round(px), round(py))
            assert max(abs(back[0] - x), abs(back[1] - y)) <= 0.5 * 72 / dpi + 1e-9


# ─────────────────────────────────────────── agreement with pdfium itself ──
def _agree_with_pdfium(page, extra, scale=200 / 72):
    """Largest disagreement, in pixels, with FPDF_PageToDevice / DeviceToPage."""
    bitmap = page.render(scale=scale, rotation=extra)
    try:
        conv = bitmap.get_posconv(page)
        g = PageGeometry(page.get_bbox(), page.get_rotation(), bitmap.width, bitmap.height,
                         extra)
        x0, y0, x1, y1 = page.get_bbox()
        worst = 0.0
        for fx, fy in itertools.product((0, 0.13, 0.5, 0.77, 1), repeat=2):
            x, y = x0 + fx * (x1 - x0), y0 + fy * (y1 - y0)
            ours = g.to_pixels(x, y)
            theirs = conv.to_bitmap(x, y)
            worst = max(worst, abs(ours[0] - theirs[0]), abs(ours[1] - theirs[1]))
        for px, py in ((0, 0), (bitmap.width, bitmap.height), (bitmap.width // 3, 17)):
            ours = g.to_points(px, py)
            theirs = conv.to_page(px, py)
            worst = max(worst, abs(ours[0] - theirs[0]) * scale,
                        abs(ours[1] - theirs[1]) * scale)
        return worst
    finally:
        bitmap.close()


class TestAgreesWithPdfium:
    @pytest.mark.parametrize("extra", ROTATIONS)
    @pytest.mark.parametrize("number", [1, 2, 3, 4])
    def test_corpus_09_every_page_every_extra_rotation(self, number, extra):
        """09: /Rotate 0/90/180/270, crop boxes off the origin, scaled content."""
        path = pdf_corpus.corpus_file("09_cropped-rotated-scaled.pdf")
        with PdfDocumentHandle.open(path) as handle:
            page = handle.pdfium[number - 1]
            assert page.get_rotation() == (0, 90, 180, 270)[number - 1]
            assert _agree_with_pdfium(page, extra) <= 0.5 + 1e-6
            page.close()

    @pytest.mark.parametrize("extra", ROTATIONS)
    def test_s10(self, synth, extra):
        path, _page = _s10(synth)
        with PdfDocumentHandle.open(path) as handle:
            page = handle.pdfium[0]
            assert _agree_with_pdfium(page, extra) <= 0.5 + 1e-6
            page.close()

    @pytest.mark.parametrize("extra", ROTATIONS)
    def test_boxes_inherited_from_the_page_tree(self, extra):
        with PdfDocumentHandle.open(pdf_corpus.inherited_boxes_pdf()) as handle:
            page = handle.pdfium[0]
            assert page.get_cropbox(fallback_ok=False) is None
            assert list(page.get_bbox()) == pdf_corpus.INHERITED_CROPBOX
            assert page.get_rotation() == pdf_corpus.INHERITED_ROTATE
            assert _agree_with_pdfium(page, extra) <= 0.5 + 1e-6
            page.close()


# ─────────────────────────────────────────── geometry on every PageImage ──
class TestEveryPageImageCarriesItsGeometry:
    def test_the_geometry_matches_the_pixels(self, synth):
        with PdfDocumentHandle.open(synth[0] / "s3_rotate_flag.pdf") as handle:
            images = list(iter_page_images(handle, dpi=72))
        for image in images:
            g = image.geometry
            assert (g.height_px, g.width_px) == image.pixels.shape[:2]
            assert g.extra_rotation == 0

    def test_render_size_swaps_for_rotate_90_and_270(self, synth):
        """S3: sideways pages stored landscape, displayed portrait."""
        with PdfDocumentHandle.open(synth[0] / "s3_rotate_flag.pdf") as handle:
            images = list(iter_page_images(handle, dpi=72))
        for image in images:
            x0, y0, x1, y1 = image.geometry.visible_box
            stored_landscape = (x1 - x0) > (y1 - y0)
            assert stored_landscape == (image.geometry.rotate in (90, 270))
            assert image.pixels.shape[:2] == (792, 612)

    @pytest.mark.parametrize("number", [2, 4])
    def test_corpus_09_sideways_pages_swap(self, number):
        path = pdf_corpus.corpus_file("09_cropped-rotated-scaled.pdf")
        with PdfDocumentHandle.open(path) as handle:
            [image] = list(iter_page_images(handle, pages=[number]))
        x0, y0, x1, y1 = image.geometry.visible_box
        assert image.pixels.shape[:2] == (math.ceil((x1 - x0) * 200 / 72),
                                          math.ceil((y1 - y0) * 200 / 72))

    def test_s10_swaps(self, synth):
        path, page = _s10(synth)
        with PdfDocumentHandle.open(path) as handle:
            [image] = list(iter_page_images(handle))
        cx0, cy0, cx1, cy1 = page["cropbox"]
        assert image.geometry.visible_box == tuple(page["cropbox"])
        assert image.geometry.rotate == 90
        assert image.pixels.shape[:2] == (math.ceil((cx1 - cx0) * 200 / 72),
                                          math.ceil((cy1 - cy0) * 200 / 72))


class TestS10TextLandsOnInk:
    """S10's text layer is invisible; its scan image is not. Mapping a
    text-layer box (user space) into the render must land on printed text."""

    @staticmethod
    def _darkness(pixels, g, box):
        x_min, y_min, x_max, y_max = box
        corners = [g.to_pixels(x, y) for x in (x_min, x_max) for y in (y_min, y_max)]
        left = max(0, int(math.floor(min(c[0] for c in corners))))
        right = min(pixels.shape[1], int(math.ceil(max(c[0] for c in corners))))
        top = max(0, int(math.floor(min(c[1] for c in corners))))
        bottom = min(pixels.shape[0], int(math.ceil(max(c[1] for c in corners))))
        assert right - left > 3 and bottom - top > 3, (left, right, top, bottom)
        crop = pixels[top:bottom, left:right].astype(np.float32).mean(axis=2)
        return float(255 - crop.mean())

    def test_every_text_layer_box_is_on_ink(self, synth):
        path, page = _s10(synth)
        with PdfDocumentHandle.open(path) as handle:
            [image] = list(iter_page_images(handle))
        g = image.geometry
        layer = [x for x in page["planted"] if x["layer"] == "text_layer" and x["font_pt"] >= 10]
        assert len(layer) >= 10
        # A blank stretch of the scan: the same box, slid into the right margin.
        for item in layer:
            x_min, y_min, x_max, y_max = item["bbox_user_pt"]
            ink = self._darkness(image.pixels, g, item["bbox_user_pt"])
            blank = self._darkness(image.pixels, g, (60, y_min, 60 + min(x_max - x_min, 40),
                                                     y_max))
            assert ink > 3 * blank + 15, (item["text"], ink, blank)

    def test_the_same_box_without_the_rotation_misses(self, synth):
        """Guard on the guard: ignoring /Rotate lands the boxes on paper."""
        path, page = _s10(synth)
        with PdfDocumentHandle.open(path) as handle:
            [image] = list(iter_page_images(handle))
        wrong = PageGeometry(image.geometry.visible_box, 0, image.pixels.shape[1],
                             image.pixels.shape[0])
        layer = [x for x in page["planted"] if x["layer"] == "text_layer" and x["font_pt"] >= 10]
        right = [self._darkness(image.pixels, image.geometry, x["bbox_user_pt"]) for x in layer]
        wrong_d = []
        for x in layer:
            try:
                wrong_d.append(self._darkness(image.pixels, wrong, x["bbox_user_pt"]))
            except AssertionError:
                wrong_d.append(0.0)      # mapped off the bitmap entirely
        assert np.mean(right) > 2 * np.mean(wrong_d)


class TestTextOutsideTheVisibleBox:
    def test_corpus_09_off_crop_text_maps_outside_and_is_not_clipped(self):
        """09 p1's text runs from x=30 to x=601 while its crop box is 132-516."""
        path = pdf_corpus.corpus_file("09_cropped-rotated-scaled.pdf")
        with PdfDocumentHandle.open(path) as handle:
            page = handle.pdfium[0]
            tp = page.get_textpage()
            boxes = [tp.get_charbox(i) for i in range(tp.count_chars())]
            tp.close()
            page.close()
            [image] = list(iter_page_images(handle, pages=[1]))
        g = image.geometry
        x0, y0, x1, y1 = g.visible_box
        lefts = [b[0] for b in boxes if b[2] > b[0]]
        rights = [b[2] for b in boxes if b[2] > b[0]]
        assert min(lefts) < x0 and max(rights) > x1     # the fact this test rests on
        outside = [b for b in boxes if b[2] > b[0] and (b[0] < x0 or b[2] > x1)]
        assert outside
        sx = g.width_px / (x1 - x0)
        for left, bottom, right, top in outside:
            px_left, _ = g.to_pixels(left, top)
            px_right, _ = g.to_pixels(right, bottom)
            assert px_left == pytest.approx((left - x0) * sx, abs=1e-9)
            assert px_right == pytest.approx((right - x0) * sx, abs=1e-9)
            assert px_left < 0 or px_right > g.width_px


# ──────────────────────────────────────────────────────── the self-check ──
class TestTheSelfCheck:
    def test_a_disagreement_with_pdfium_is_a_bad_geometry_page_error(
            self, synth, monkeypatch):
        """A visible box 10 pt off: every mapping is ~28 px wrong at 200 DPI."""
        real = pypdfium2.PdfPage.get_bbox

        def shifted(self):
            x0, y0, x1, y1 = real(self)
            return (x0 + 10, y0, x1 + 10, y1)

        monkeypatch.setattr(pypdfium2.PdfPage, "get_bbox", shifted)
        with PdfDocumentHandle.open(synth[0] / "s3_rotate_flag.pdf") as handle:
            results = list(iter_page_images(handle, dpi=72))
        assert [type(r) for r in results] == [PageError] * 3
        assert {r.kind for r in results} == {PdfErrorKind.BAD_GEOMETRY}
        assert all("px" in r.detail for r in results)

    def test_an_unusable_box_is_a_bad_geometry_page_error(self, synth, monkeypatch):
        monkeypatch.setattr(pypdfium2.PdfPage, "get_bbox", lambda self: (0, 0, 0, 0))
        with PdfDocumentHandle.open(synth[0] / "s1_baseline.pdf") as handle:
            [result] = list(iter_page_images(handle, dpi=72))
        assert isinstance(result, PageError)
        assert result.kind is PdfErrorKind.BAD_GEOMETRY

    def test_a_good_page_passes(self, synth):
        with PdfDocumentHandle.open(synth[0] / "s10_rotate_crop_content.pdf") as handle:
            [result] = list(iter_page_images(handle, dpi=72))
        assert isinstance(result, PageImage)

    def test_both_directions_are_checked(self, synth, monkeypatch):
        """A wrong inverse with a right forward mapping is still caught:
        OCR boxes travel pixels -> points, so to_points is the direction
        every recorded position goes through."""
        from deid_lab.pdf import render as render_module

        real = render_module.PageGeometry.to_points
        monkeypatch.setattr(render_module.PageGeometry, "to_points",
                            lambda self, x, y: (real(self, x, y)[0] + 3.0, real(self, x, y)[1]))
        with PdfDocumentHandle.open(synth[0] / "s1_baseline.pdf") as handle:
            [result] = list(iter_page_images(handle, dpi=72))
        assert isinstance(result, PageError)
        assert result.kind is PdfErrorKind.BAD_GEOMETRY

    def test_the_tolerance_is_one_pixel(self, synth, monkeypatch):
        """Half a pixel of disagreement passes; a pixel and a half does not."""
        from deid_lab.pdf import render as render_module

        real = render_module.PageGeometry.to_pixels
        for shift, ok in ((0.4, True), (1.6, False)):
            monkeypatch.setattr(render_module.PageGeometry, "to_pixels",
                                lambda self, x, y, s=shift: tuple(v + s for v in real(self, x, y)))
            with PdfDocumentHandle.open(synth[0] / "s1_baseline.pdf") as handle:
                [result] = list(iter_page_images(handle, dpi=72))
            assert isinstance(result, PageImage) is ok, shift
