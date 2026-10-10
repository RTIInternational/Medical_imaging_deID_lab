"""PDF pipeline 3-3: positions found on an upright copy, back in PDF points.

The image scan (4b) reads each page turned upright --
``upright_pixels(page.pixels, rotation)`` -- so every box it finds is in the
upright copy's pixels. ``page.geometry.upright(rotation)`` describes that
copy, and ``box_to_points`` takes a box from it to PDF user space, the one
frame every recorded position is kept in.

Checked four ways: against pdfium's own converter for a render turned the
same way (``render(rotation=...)``), pixel for pixel against ``np.rot90``,
S10's planted boxes (whose user-space positions the generator records)
round-tripped, and exact corners on a page whose two axes scale differently.
"""
from __future__ import annotations

import math

import numpy as np
import pytest

pypdfium2 = pytest.importorskip("pypdfium2")
pytest.importorskip("pypdf")
pytest.importorskip("reportlab")

import pdf_corpus  # noqa: E402
from deid_lab.pdf.document import PdfDocumentHandle  # noqa: E402
from deid_lab.pdf.geometry import PageGeometry, pdfium_disagreement  # noqa: E402
from deid_lab.pdf.orient import upright_pixels  # noqa: E402
from deid_lab.pdf.render import iter_page_images  # noqa: E402

ROTATIONS = (0, 90, 180, 270)
FILES = ("s10_rotate_crop_content.pdf", "s2_mixed_rotation.pdf", "s3_rotate_flag.pdf")


@pytest.fixture(scope="module")
def synth(tmp_path_factory):
    return pdf_corpus.synth_corpus(tmp_path_factory)


def _pages(folder, name, dpi=72):
    with PdfDocumentHandle.open(folder / name) as handle:
        return list(iter_page_images(handle, dpi=dpi))


# ─────────────────────────────────────────────── agreement with pdfium ──
class TestUprightAgreesWithPdfium:
    """pdfium's ``render(rotation=x)`` turns the bitmap clockwise by x; the
    upright copy of a page displayed turned by r is that render with
    x = (360 - r) % 360. Its converter is the reference."""

    @pytest.mark.parametrize("rotation", ROTATIONS)
    @pytest.mark.parametrize("name", FILES)
    def test_every_page_every_turn(self, synth, name, rotation):
        folder, _manifest = synth
        scale = 100 / 72
        with PdfDocumentHandle.open(folder / name) as handle:
            for index in range(handle.page_count):
                page = handle.pdfium[index]
                plain = page.render(scale=scale)
                geometry = PageGeometry(page.get_bbox(), page.get_rotation(),
                                        plain.width, plain.height)
                plain.close()
                turned = page.render(scale=scale, rotation=(360 - rotation) % 360)
                try:
                    upright = geometry.upright(rotation)
                    assert (upright.width_px, upright.height_px) == (turned.width,
                                                                     turned.height)
                    assert pdfium_disagreement(upright, turned.get_posconv(page)) <= 0.5 + 1e-6
                finally:
                    turned.close()
                    page.close()

    @pytest.mark.parametrize("rotation", ROTATIONS)
    def test_corpus_09(self, rotation):
        """/Rotate 0/90/180/270 under crop boxes off the origin."""
        path = pdf_corpus.corpus_file("09_cropped-rotated-scaled.pdf")
        with PdfDocumentHandle.open(path) as handle:
            images = list(iter_page_images(handle))
            for image in images:
                page = handle.pdfium[image.page_number - 1]
                turned = page.render(scale=image.dpi_used / 72,
                                     rotation=(360 - rotation) % 360)
                try:
                    upright = image.geometry.upright(rotation)
                    assert (upright.width_px, upright.height_px) == (turned.width,
                                                                     turned.height)
                    assert pdfium_disagreement(upright, turned.get_posconv(page)) <= 0.5 + 1e-6
                finally:
                    turned.close()
                    page.close()


# ──────────────────────────────────────────── pixel for pixel with rot90 ──
class TestUprightMatchesTheTurnedPixels:
    @pytest.mark.parametrize("rotation", ROTATIONS)
    @pytest.mark.parametrize("name", FILES)
    def test_each_pixel_lands_where_rot90_put_it(self, synth, name, rotation):
        folder, _manifest = synth
        for image in _pages(folder, name):
            pixels, g = image.pixels, image.geometry
            h, w = pixels.shape[:2]
            turned = upright_pixels(pixels, rotation)
            g2 = g.upright(rotation)
            assert turned.shape[:2] == (g2.height_px, g2.width_px)
            index = np.arange(h * w).reshape(h, w)
            where = np.rot90(index, k=rotation // 90)
            for y, x in ((0, 0), (h - 1, 0), (0, w - 1), (h - 1, w - 1), (h // 3, w // 5)):
                uy, ux = map(int, np.argwhere(where == index[y, x])[0])
                assert np.array_equal(turned[uy, ux], pixels[y, x])
                point = g.to_points(x + 0.5, y + 0.5)
                assert g2.to_pixels(*point) == pytest.approx((ux + 0.5, uy + 0.5), abs=1e-6)

    def test_upright_pixels_is_an_owned_read_only_copy(self, synth):
        folder, _manifest = synth
        [image] = _pages(folder, "s10_rotate_crop_content.pdf")
        for rotation in ROTATIONS:
            turned = upright_pixels(image.pixels, rotation)
            assert not np.shares_memory(turned, image.pixels)
            assert turned.flags["C_CONTIGUOUS"] and turned.flags["OWNDATA"]
            assert not turned.flags["WRITEABLE"]

    def test_turning_back_and_forth(self):
        a = np.arange(24, dtype=np.uint8).reshape(4, 6)
        for rotation in ROTATIONS:
            back = (360 - rotation) % 360
            assert np.array_equal(upright_pixels(upright_pixels(a, rotation), back), a)


# ────────────────────────────────────────────────── box_to_points, exact ──
class TestBoxToPoints:
    #: 100 x 200 pt, off the origin, drawn onto 300 x 200 px: x scales by 3,
    #: y by 1, so swapping the two scales cannot go unnoticed.
    BOX = (10.0, 20.0, 110.0, 220.0)

    def test_unturned(self):
        g = PageGeometry(self.BOX, 0, 300, 200)
        assert g.box_to_points(30, 50, 60, 20) == pytest.approx((20.0, 150.0, 40.0, 170.0))

    def test_turned_ninety(self):
        """Displayed 200 x 100 pt; the bitmap 400 x 100 px (x by 2, y by 1)."""
        g = PageGeometry(self.BOX, 90, 400, 100)
        # Turned 90 clockwise, pixel x is the distance up from the box's
        # bottom edge (scaled by 2) and pixel y the distance in from its left.
        assert g.box_to_points(40, 10, 20, 30) == pytest.approx((20.0, 40.0, 50.0, 50.0))

    @pytest.mark.parametrize("rotate", ROTATIONS)
    def test_always_ordered(self, rotate):
        w, h = (300, 200) if rotate in (0, 180) else (200, 300)
        g = PageGeometry(self.BOX, rotate, w, h)
        x_min, y_min, x_max, y_max = g.box_to_points(5, 7, 40, 25)
        assert x_min < x_max and y_min < y_max

    @pytest.mark.parametrize("rotate", ROTATIONS)
    def test_the_whole_bitmap_is_the_visible_box(self, rotate):
        w, h = (300, 200) if rotate in (0, 180) else (200, 300)
        g = PageGeometry(self.BOX, rotate, w, h)
        assert g.box_to_points(0, 0, w, h) == pytest.approx(self.BOX)

    def test_upright_refuses_other_angles(self):
        g = PageGeometry(self.BOX, 0, 300, 200)
        for bad in (45, -90, 360, None):
            with pytest.raises(ValueError):
                g.upright(bad)

    @pytest.mark.parametrize("rotate", ROTATIONS)
    @pytest.mark.parametrize("rotation", ROTATIONS)
    def test_upright_of_upright(self, rotate, rotation):
        """Turning by r and then by 360 - r is the page again."""
        w, h = (300, 200) if rotate in (0, 180) else (200, 300)
        g = PageGeometry(self.BOX, rotate, w, h)
        back = g.upright(rotation).upright((360 - rotation) % 360)
        assert back == g


# ─────────────────────────────────────────────── S10's planted positions ──
def _s10_upright_pixel_boxes(folder, manifest):
    """S10's page, and each planted item's box in its upright copy's pixels.

    Worked out from the generator's constants, not from PageGeometry: the
    content is drawn turned 180 degrees about the origin and moved by
    (e, f) = (648, 828), so a content point ``(x, top)`` is user point
    ``(648 - x, 36 + top)``. The page displays turned 270 degrees; upright,
    user space is turned 180 under the crop box (x0, y0, x1, y1), so the
    point sits ``(x1 - X, Y - y0)`` from the upright copy's top-left corner --
    ``(x + 12, top + 15)`` -- scaled by pixels per point of the crop box.
    """
    import pdf_synth

    [doc] = [d for d in manifest["documents"] if d["set"] == "S10"]
    [page] = doc["pages"]
    assert page["displayed_rotation"] == 270
    with PdfDocumentHandle.open(folder / doc["file"]) as handle:
        [image] = list(iter_page_images(handle))
    cx0, cy0, cx1, cy1 = pdf_synth.S10_CROPBOX
    e, f = pdf_synth.S10_CONTENT_MATRIX[4:]
    ox, oy = cx1 - e, (f - pdf_synth.PAGE_H) - cy0
    assert (ox, oy) == (12, 15)
    up_h, up_w = image.pixels.shape[1], image.pixels.shape[0]     # turned: swapped
    sx, sy = up_w / (cx1 - cx0), up_h / (cy1 - cy0)
    boxes = []
    for item in page["planted"]:
        x0, top, x1, bottom = item["bbox_pt"]
        boxes.append((item, ((x0 + ox) * sx, (top + oy) * sy, (x1 - x0) * sx,
                             (bottom - top) * sy)))
    return image, boxes


class TestS10RoundTrip:
    """S10 records each planted box twice: in the upright page (points, top
    left origin) and in PDF user space (``bbox_user_pt``). A box in the
    upright copy's pixels must come back to the recorded user-space box."""

    def test_every_planted_box(self, synth):
        image, boxes = _s10_upright_pixel_boxes(*synth)
        g = image.geometry.upright(270)
        tolerance = 72 / image.dpi_used                 # one pixel, in points
        assert len(boxes) >= 20
        for item, box in boxes:
            got = g.box_to_points(*box)
            assert got == pytest.approx(item["bbox_user_pt"], abs=tolerance), item["text"]

    def test_the_page_geometry_would_not_do(self, synth):
        """Guard on the guard: the displayed page's geometry is not the
        upright copy's -- the same pixel box lands somewhere else."""
        image, boxes = _s10_upright_pixel_boxes(*synth)
        g = image.geometry
        assert math.isclose(g.upright(270).width_px, g.height_px)
        wrong = [max(abs(a - b) for a, b in zip(g.box_to_points(*box), item["bbox_user_pt"]))
                 for item, box in boxes]
        assert np.median(wrong) > 20
