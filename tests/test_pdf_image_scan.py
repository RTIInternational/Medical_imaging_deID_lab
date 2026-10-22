"""PDF pipeline 4b-2: reading a page for the image scan -- ink, merging, states.

No PaddleOCR. Pages are drawn: each "line of text" is a bar whose grey level
is its number (10 x n) with a black **marker at the end its reading starts**
-- the left end when upright. Detection is real (OpenCV contours of the
bars, on the canvas the memory policy hands over); recognition is a fake
that reads a crop's number from its grey level and its turn from where the
marker is, then looks the pair up in a table the test gives. So a wrong
turn, a wrong crop, a box mapped through the wrong frame or a reading lost
on the way is caught without OCR.

The orientation the scan reads is given directly (``scan_rotations``).
S10's geometry -- ``/Rotate 90``, an offset crop box, content upside down --
is the coordinate check: boxes found on the upright copy must land on the
planted items' boxes in PDF points, and back on the page as rendered.
"""
from __future__ import annotations

import difflib
import math

import cv2
import numpy as np
import pytest

from deid_lab.pdf import image_scan
from deid_lab.pdf.geometry import PageGeometry
from deid_lab.pdf.image_scan import (
    INK_DELTA, INK_MIN_FRACTION, LOW_CONFIDENCE, MERGE_OVERLAP, MERGE_SIMILARITY, OcrBox,
    OcrReading, PageReading, ReadingFailed, ink_fraction, merge_readings, read_page)
from deid_lab.pdf.memory import MemoryPolicy
from deid_lab.pdf.ocr_engines import OcrEngineCache
from deid_lab.pdf.orient import PageOrientation
from deid_lab.pdf.render import PageImage
from deid_lab.redaction.ocr_pii import OCRFailed

PAPER = 255
POLICY = MemoryPolicy()


# ───────────────────────────────────────────────────────────── the fakes ──
def bar(img, box, number, start="left"):
    """A bar for line *number* over ``(x0, y0, x1, y1)``, end-exclusive, with
    the black marker at its *start* end (``left`` when the line is upright)."""
    x0, y0, x1, y1 = box
    img[y0:y1, x0:x1] = 10 * number
    w, h = x1 - x0, y1 - y0
    mw, mh = max(2, w // 8), max(2, h // 8)
    if start == "left":
        img[y0:y1, x0:x0 + mw] = 0
    elif start == "right":
        img[y0:y1, x1 - mw:x1] = 0
    elif start == "top":
        img[y0:y0 + mh, x0:x1] = 0
    else:
        img[y1 - mh:y1, x0:x1] = 0


def read_crop(crop):
    """``(number, turn)``: the bar's number and the clockwise turn of its
    content in the crop (0 marker left, 90 top, 180 right, 270 bottom)."""
    gray = crop[..., 0] if crop.ndim == 3 else crop
    body = gray[(gray >= 5) & (gray < 200)]
    marker = np.argwhere(gray < 5)
    if body.size == 0 or marker.size == 0:
        return None, None
    number = int(round(float(np.median(body)) / 10))
    cy, cx = marker.mean(axis=0)
    dy, dx = cy - (gray.shape[0] - 1) / 2, cx - (gray.shape[1] - 1) / 2
    if abs(dx) >= abs(dy):
        return number, 0 if dx < 0 else 180
    return number, 90 if dy < 0 else 270


class BarEngine:
    """Contour detection; reading by table: ``{(number, turn): (text, conf)}``.
    Anything not in the table reads as ``("~", 0.2)`` -- no letter or digit."""

    def __init__(self, table, fail_on_call=None, **kwargs):
        self.table = table
        self.kwargs = kwargs
        self.detected = []
        self.recognised = []
        self.widths = []
        self.released = 0
        self.fail_on_call = fail_on_call

    def detect_text_regions(self, image):
        self.detected.append(image.shape)
        gray = image[..., 0] if image.ndim == 3 else image
        ink = (gray < 200).astype(np.uint8)
        contours, _ = cv2.findContours(ink, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        boxes = []
        for contour in contours:
            x, y, w, h = cv2.boundingRect(contour)
            boxes.append((float(x), float(y), float(x + w - 1), float(y + h - 1)))
        return sorted(boxes, key=lambda b: (b[1], b[0]))

    def detect_text_quads(self, image):
        """Each bar's smallest enclosing rectangle, turned with the bar,
        corners in an arbitrary order (the code under test orders them)."""
        self.detected.append(image.shape)
        gray = image[..., 0] if image.ndim == 3 else image
        ink = (gray < 200).astype(np.uint8)
        contours, _ = cv2.findContours(ink, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        quads = []
        for contour in contours:
            corners = cv2.boxPoints(cv2.minAreaRect(contour))
            quads.append(tuple((float(x), float(y)) for x, y in corners))
        return sorted(quads, key=lambda q: (min(p[1] for p in q), min(p[0] for p in q)))

    def recognize_crops(self, crops):
        self.recognised.append(len(crops))
        self.widths.append([c.shape[1] / max(1, c.shape[0]) for c in crops])
        if self.fail_on_call is not None and len(self.recognised) == self.fail_on_call:
            raise OCRFailed("Text recognition failed: stub")
        return [self.table.get(read_crop(c), ("~", 0.2)) for c in crops]

    def release_workspace(self):
        self.released += 1


def cache_for(table, **engine_kwargs):
    built = []

    def factory(**kwargs):
        engine = BarEngine(table, **engine_kwargs, **kwargs)
        built.append(engine)
        return engine

    return OcrEngineCache(factory=factory), built


def page_image(gray, geometry=None, number=1):
    pixels = np.ascontiguousarray(np.repeat(gray[:, :, None], 3, axis=2))
    pixels.setflags(write=False)
    h, w = gray.shape
    geometry = geometry or PageGeometry((0, 0, w, h), 0, w, h)     # 72 DPI: 1 px = 1 pt
    return PageImage(number, pixels, 72, 72, max(h, w) + 32, geometry)


def orientation(*rotations, number=1):
    return PageOrientation(
        page_number=number, rotation=rotations[0], state="text", margin=None,
        flagged=len(rotations) > 1, reason="", vertical_fraction=None, text_regions=0,
        boxes_recognised=0, candidates_scored=(), orientation_scores={}, early_exit=False,
        first_candidate_confidence=None, scan_rotations=tuple(rotations),
        orientation_seconds=0.0)


def turned(upright, rotation):
    """*upright* as rendered with its content turned clockwise by *rotation*:
    ``upright_pixels(turned(u, r), r)`` is *u* again."""
    return np.ascontiguousarray(np.rot90(upright, k=-(rotation // 90)))


def reading(text, conf, rotation=0, box=(100, 100, 200, 120)):
    return OcrReading(rotation=rotation, text=text, confidence=conf,
                      points=tuple(map(float, box)), pixels=tuple(map(float, box)))


class TestTheFakesThemselves:
    @pytest.mark.parametrize("rotation", [0, 90, 180, 270])
    def test_a_bar_reads_its_number_and_its_turn(self, rotation):
        img = np.full((60, 200), PAPER, np.uint8)
        bar(img, (20, 20, 180, 40), 7)
        crop = turned(img, rotation)[5:-5, 5:-5]
        assert read_crop(crop) == (7, rotation)


# ───────────────────────────────────────────────────────────────── ink ──
def noisy(shape, level, sigma, seed=1):
    rng = np.random.default_rng(seed)
    return np.clip(rng.normal(level, sigma, shape), 0, 255).astype(np.uint8)


class TestInkFraction:
    def test_the_approved_numbers(self):
        assert (INK_DELTA, INK_MIN_FRACTION) == (16, 1e-4)
        assert (MERGE_OVERLAP, MERGE_SIMILARITY, LOW_CONFIDENCE) == (0.5, 0.8, 0.5)

    def test_a_blank_scan_has_none(self):
        assert ink_fraction(noisy((800, 600), 246, 3)) == 0.0

    def test_a_dust_speck_is_blurred_away(self):
        page = np.full((800, 600), 246, np.uint8)
        page[400, 300] = 0
        page[100, 100:102] = 0
        assert ink_fraction(page) == 0.0

    def test_a_photo_is_mostly_ink(self):
        rng = np.random.default_rng(3)
        coarse = rng.uniform(30, 220, (12, 10)).astype(np.uint8)
        photo = cv2.resize(coarse, (600, 800), interpolation=cv2.INTER_CUBIC)
        assert ink_fraction(photo) > 0.1

    def test_faint_text_on_paper_is_ink(self):
        page = np.full((800, 600), 246, np.uint8)
        page[100:110, 50:250] = 228                    # 18 grey levels below
        assert ink_fraction(page) == pytest.approx(2000 / 480_000, rel=0.02)
        assert ink_fraction(page) > INK_MIN_FRACTION

    def test_against_the_page_median_not_a_fixed_grey(self):
        """A dark scan: paper at 100, text at 70. Against mid-grey every
        pixel would be ink; against the page's own median only the text is."""
        page = np.full((800, 600), 100, np.uint8)
        page[200:220, 50:350] = 70
        assert ink_fraction(page) == pytest.approx(6000 / 480_000, rel=0.02)

    def test_sixteen_levels_darker_counts_and_fifteen_does_not(self):
        page = np.full((400, 400), 200, np.uint8)
        page[100:150, 100:300] = 184
        assert ink_fraction(page) == pytest.approx(10_000 / 160_000, rel=0.02)
        page[100:150, 100:300] = 185
        assert ink_fraction(page) == 0.0

    def test_lighter_marks_are_not_ink(self):
        page = np.full((400, 400), 150, np.uint8)
        page[100:150, 100:300] = 250
        assert ink_fraction(page) == 0.0

    def test_colour_and_grey_agree(self):
        page = np.full((400, 400), 246, np.uint8)
        page[100:120, 50:300] = 200
        colour = np.repeat(page[:, :, None], 3, axis=2)
        assert ink_fraction(colour) == ink_fraction(page) > 0


# ───────────────────────────────────────────────────────────── merging ──
class TestMergeReadings:
    def test_the_same_line_at_two_rotations_is_one_box(self):
        [box] = merge_readings([reading("Maria Gonzalez", 0.9, 0),
                                reading("Maria Gonzalez", 0.8, 180)])
        assert isinstance(box, OcrBox)
        assert (box.text, box.confidence, box.rotation) == ("Maria Gonzalez", 0.9, 0)
        assert box.rotations_read == (0, 180) and box.readings_merged == 2
        assert [r.rotation for r in box.readings] == [0, 180]

    def test_the_most_confident_reading_is_kept_whichever_rotation(self):
        """The rotation orientation chose comes first; it is not preferred."""
        [box] = merge_readings([reading("Maria Gonza1ez", 0.61, 0),
                                reading("Maria Gonzalez", 0.97, 180)])
        assert (box.text, box.confidence, box.rotation) == ("Maria Gonzalez", 0.97, 180)
        assert [r.text for r in box.readings] == ["Maria Gonzalez", "Maria Gonza1ez"]

    def test_one_rotation_never_merges_with_itself(self):
        boxes = merge_readings([reading("Maria Gonzalez", 0.9, 0),
                                reading("Maria Gonzalez", 0.8, 0)])
        assert len(boxes) == 2 and all(b.readings_merged == 1 for b in boxes)

    def test_overlap_is_of_the_smaller_box(self):
        """A short reading inside a long one: all of the smaller is covered,
        though the union is five times its size."""
        boxes = merge_readings([reading("MRN 22618841", 0.9, 0, (100, 100, 600, 120)),
                                reading("MRN 22618841", 0.8, 90, (300, 100, 400, 120))])
        assert len(boxes) == 1
        assert boxes[0].points == (100.0, 100.0, 600.0, 120.0)

    def test_under_half_of_the_smaller_is_two_boxes(self):
        boxes = merge_readings([reading("MRN 22618841", 0.9, 0, (100, 100, 200, 120)),
                                reading("MRN 22618841", 0.8, 90, (160, 100, 260, 120))])
        assert len(boxes) == 2

    def test_exactly_half_merges(self):
        boxes = merge_readings([reading("MRN 22618841", 0.9, 0, (100, 100, 200, 120)),
                                reading("MRN 22618841", 0.8, 90, (150, 100, 250, 120))])
        assert len(boxes) == 1

    def test_text_less_than_80_percent_alike_is_two_boxes(self):
        a, b = "Maria Gonzalez", "Maria Gonzalez 04/05/1966"
        ratio = difflib.SequenceMatcher(None, a.casefold(), b.casefold()).ratio()
        assert 0.5 < ratio < 0.8                       # the case the threshold decides
        assert len(merge_readings([reading(a, 0.9, 0), reading(b, 0.8, 180)])) == 2

    def test_text_80_percent_alike_merges(self):
        a, b = "Maria Gonzalez", "Maria Gonza1ex"
        assert difflib.SequenceMatcher(None, a.casefold(), b.casefold()).ratio() >= 0.8
        assert len(merge_readings([reading(a, 0.9, 0), reading(b, 0.8, 180)])) == 1

    def test_case_and_spacing_do_not_count(self):
        boxes = merge_readings([reading("MARIA  GONZALEZ", 0.9, 0),
                                reading("maria gonzalez", 0.8, 180)])
        assert len(boxes) == 1

    def test_four_rotations_one_line(self):
        boxes = merge_readings([reading("Maria Gonzalez", c, r)
                                for r, c in ((0, 0.5), (90, 0.3), (180, 0.95), (270, 0.4))])
        [box] = boxes
        assert box.rotation == 180 and box.rotations_read == (0, 90, 180, 270)
        assert box.readings_merged == 4
        assert [r.confidence for r in box.readings] == [0.95, 0.5, 0.4, 0.3]

    def test_a_missing_confidence_is_the_least(self):
        [box] = merge_readings([reading("Maria Gonzalez", None, 0),
                                reading("Maria Gonzalez", 0.1, 180)])
        assert box.rotation == 180

    def test_the_box_covers_every_merged_reading(self):
        [box] = merge_readings([
            OcrReading(0, "Maria Gonzalez", 0.9, (100.0, 100.0, 200.0, 120.0),
                       (10.0, 20.0, 30.0, 40.0)),
            OcrReading(180, "Maria Gonzalez", 0.8, (105.0, 98.0, 210.0, 119.0),
                       (12.0, 18.0, 33.0, 39.0))])
        assert box.points == (100.0, 98.0, 210.0, 120.0)
        assert box.pixels == (10.0, 18.0, 33.0, 40.0)

    def test_order_is_by_first_reading(self):
        boxes = merge_readings([reading("first line", 0.5, 0, (0, 0, 100, 20)),
                                reading("second line", 0.9, 0, (0, 50, 100, 70)),
                                reading("only at 180", 0.99, 180, (0, 90, 100, 110))])
        assert [b.text for b in boxes] == ["first line", "second line", "only at 180"]

    def test_nothing_is_nothing(self):
        assert merge_readings([]) == []


# ─────────────────────────────────────────────────────────── read_page ──
#: Three lines on a 600 x 800 page (upright), numbered 1-3.
LINES = {1: (50, 60, 400, 80), 2: (50, 120, 300, 140), 3: (50, 180, 500, 200)}
TEXTS = {1: "Patient Name: Maria Gonzalez", 2: "MRN: 22618841", 3: "DOB 04/05/1966"}


def lines_page(rotation=0, lines=LINES, size=(800, 600)):
    upright = np.full(size, PAPER, np.uint8)
    for n, box in lines.items():
        bar(upright, box, n)
    return turned(upright, rotation)


def upright_table(conf=0.95):
    return {(n, 0): (text, conf) for n, text in TEXTS.items()}


class TestReadPage:
    def test_one_rotation(self):
        cache, built = cache_for(upright_table())
        result = read_page(page_image(lines_page()), cache, orientation(0), policy=POLICY)
        assert isinstance(result, PageReading)
        assert result.state == "text" and result.page_number == 1
        assert [b.text for b in result.boxes] == [TEXTS[1], TEXTS[2], TEXTS[3]]
        assert [b.rotations_read for b in result.boxes] == [(0,)] * 3
        assert result.rotations_scanned == (0,)
        assert (result.readings, result.empty_readings, result.merged,
                result.low_confidence) == (3, 0, 0, 0)
        # 72 DPI and no turn: pixel x is point x, point y is 800 - pixel y.
        x0, y0, x1, y1 = LINES[1]
        px = result.boxes[0].pixels
        assert px == pytest.approx((x0, y0, x1, y1), abs=1.01)
        assert result.boxes[0].points == pytest.approx((x0, 800 - y1, x1, 800 - y0), abs=1.01)

    def test_one_engine_at_the_policy_limit_and_released_after(self):
        cache, built = cache_for(upright_table())
        read_page(page_image(lines_page()), cache, orientation(0, 180), policy=POLICY)
        [engine] = built
        assert engine.kwargs["det_limit_side_len"] == POLICY.engine_limit
        assert engine.released == 1
        assert set(engine.detected) == {(POLICY.tile_side, POLICY.tile_side, 3)}

    def test_a_reading_with_no_letter_or_digit_is_counted_not_kept(self):
        table = upright_table()
        table[(2, 0)] = ("-- :", 0.9)
        cache, _built = cache_for(table)
        result = read_page(page_image(lines_page()), cache, orientation(0), policy=POLICY)
        assert [b.text for b in result.boxes] == [TEXTS[1], TEXTS[3]]
        assert result.empty_readings == 1 and result.readings == 2

    def test_only_empty_readings_is_ink_no_text(self):
        cache, _built = cache_for({})                  # every bar reads "~"
        result = read_page(page_image(lines_page()), cache, orientation(0), policy=POLICY)
        assert result.boxes == () and result.empty_readings == 3
        assert result.state == "ink_no_text"

    def test_low_confidence_readings_are_kept_and_counted(self):
        table = upright_table()
        table[(1, 0)] = (TEXTS[1], 0.3)
        table[(3, 0)] = (TEXTS[3], None)
        cache, _built = cache_for(table)
        result = read_page(page_image(lines_page()), cache, orientation(0), policy=POLICY)
        assert [b.confidence for b in result.boxes] == [0.3, 0.95, None]
        assert result.low_confidence == 2 and result.state == "text"

    def test_a_blank_page_is_no_text(self):
        page = page_image(noisy((800, 600), 246, 3))
        cache, built = cache_for({})
        result = read_page(page, cache, orientation(0), policy=POLICY)
        assert (result.state, result.boxes, result.empty_readings) == ("no_text", (), 0)
        assert result.ink_fraction == 0.0
        assert built[0].recognised == []               # nothing to read, nothing asked

    def test_ink_with_nothing_detected_is_ink_no_text(self):
        """A photo: plenty of ink, and the detector found no text in it."""
        rng = np.random.default_rng(3)
        coarse = rng.uniform(30, 220, (12, 10)).astype(np.uint8)
        photo = cv2.resize(coarse, (600, 800), interpolation=cv2.INTER_CUBIC)
        cache, built = cache_for({})
        built_engine = cache.for_limit(POLICY.engine_limit)
        built_engine.detect_text_quads = lambda image: []
        result = read_page(page_image(photo), cache, orientation(0), policy=POLICY)
        assert result.state == "ink_no_text" and result.ink_fraction > 0.1
        assert result.boxes == () and result.empty_readings == 0

    def test_faint_ink_just_over_the_threshold_is_ink_no_text(self):
        page = np.full((800, 600), 246, np.uint8)
        page[400:404, 300:315] = 225                   # 56 px after the blur: 1.2e-4
        cache, built = cache_for({})
        cache.for_limit(POLICY.engine_limit).detect_text_quads = lambda image: []
        result = read_page(page_image(page), cache, orientation(0), policy=POLICY)
        assert result.ink_fraction > INK_MIN_FRACTION
        assert result.state == "ink_no_text"

    def test_two_rotations_merge_and_keep_the_better_reading(self):
        """Scanned at 0 and 180: each line is read twice; at 180 the markers
        are on the right. Line 2 reads better upside down."""
        table = upright_table(0.9)
        table.update({(1, 180): ("Patient Name: Maria Gonza1ez", 0.6),
                      (2, 180): ("MRN: 22618841", 0.99),
                      (3, 180): ("q961/90/40 BOQ", 0.4)})        # unalike: its own box
        cache, _built = cache_for(table)
        result = read_page(page_image(lines_page()), cache, orientation(0, 180), policy=POLICY)
        assert result.rotations_scanned == (0, 180)
        assert result.readings == 6 and len(result.boxes) == 4 and result.merged == 2
        by_text = {b.text: b for b in result.boxes}
        assert by_text[TEXTS[1]].rotation == 0 and by_text[TEXTS[1]].readings_merged == 2
        assert by_text[TEXTS[2]].rotation == 180 and by_text[TEXTS[2]].confidence == 0.99
        assert by_text["q961/90/40 BOQ"].rotations_read == (180,)
        # Both readings of line 2 are the same place on the page as rendered.
        x0, y0, x1, y1 = LINES[2]
        assert by_text[TEXTS[2]].pixels == pytest.approx((x0, y0, x1, y1), abs=1.01)
        for r in by_text[TEXTS[2]].readings:
            assert r.pixels == pytest.approx((x0, y0, x1, y1), abs=1.01)

    def test_boxes_come_in_the_first_rotations_reading_order(self):
        """Top to bottom as the first rotation scanned stands the page up --
        orientation's best guess -- not in the order they were read."""
        table = upright_table(0.5)
        table[(3, 180)] = (TEXTS[3], 0.99)
        cache, _built = cache_for(table)
        up = read_page(page_image(lines_page()), cache, orientation(0, 180), policy=POLICY)
        assert [b.text for b in up.boxes] == [TEXTS[1], TEXTS[2], TEXTS[3]]
        # Scanned 180 first: lines 1 and 2 read "~" there and come from 0,
        # yet the order is the 180 copy's, where line 3 is on top.
        down = read_page(page_image(lines_page()), cache, orientation(180, 0), policy=POLICY)
        assert [b.text for b in down.boxes] == [TEXTS[3], TEXTS[2], TEXTS[1]]

    @pytest.mark.parametrize("rotation", [90, 180, 270])
    def test_a_turned_page_maps_back_to_where_it_was_rendered(self, rotation):
        cache, _built = cache_for(upright_table())
        page = page_image(lines_page(rotation))
        result = read_page(page, cache, orientation(rotation), policy=POLICY)
        assert [b.text for b in result.boxes] == [TEXTS[1], TEXTS[2], TEXTS[3]]
        for n, box in zip((1, 2, 3), result.boxes):
            u = np.zeros((800, 600), bool)
            x0, y0, x1, y1 = LINES[n]
            u[y0:y1, x0:x1] = True
            ys, xs = np.nonzero(turned(u, rotation))
            assert box.pixels == pytest.approx((xs.min(), ys.min(), xs.max() + 1, ys.max() + 1),
                                               abs=1.01)
            # points: the page geometry's own mapping of the rendered box
            pts = page.geometry.box_to_points(*box.pixels[:2], box.pixels[2] - box.pixels[0],
                                              box.pixels[3] - box.pixels[1])
            assert box.points == pytest.approx(pts, abs=1e-6)

    def test_the_orientation_must_be_this_page(self):
        cache, _built = cache_for({})
        with pytest.raises(ValueError, match="page"):
            read_page(page_image(lines_page()), cache, orientation(0, number=2), policy=POLICY)

    def test_a_tiled_page(self):
        """A page bigger than the canvas: tiles plus an overview, one box per line."""
        small = MemoryPolicy(max_detection_pixels=300_000, engine_limit=640, tile_side=512,
                             tile_overlap=64)
        cache, built = cache_for(upright_table())
        result = read_page(page_image(lines_page()), cache, orientation(0), policy=small)
        assert [b.text for b in result.boxes] == [TEXTS[1], TEXTS[2], TEXTS[3]]
        assert set(built[0].detected) == {(512, 512, 3)}


def slanted_bar(img, start, length, height, degrees, number):
    """A bar for line *number* from *start* (its top-left), *degrees* below
    level to the right, its black marker at the left end."""
    a = math.radians(degrees)
    along, across = np.array([math.cos(a), math.sin(a)]), np.array([-math.sin(a), math.cos(a)])
    p0 = np.array(start, dtype=float)

    def poly(a0, a1):
        corners = [p0 + a0 * along, p0 + a1 * along, p0 + a1 * along + height * across,
                   p0 + a0 * along + height * across]
        return np.round(np.array(corners)).astype(np.int32)

    cv2.fillPoly(img, [poly(0, length)], 10 * number)
    cv2.fillPoly(img, [poly(0, length / 8)], 0)


class TestQuadCrops:
    """4b-2b: each line is cut out along its own quadrilateral."""

    def test_a_skewed_page_reads_each_line_alone(self):
        """Lines slanting 4 degrees, 30 px apart over 700 px: each line's
        upright box takes in its neighbours, its quadrilateral does not."""
        upright = np.full((800, 900), PAPER, np.uint8)
        for n in (1, 2, 3):
            slanted_bar(upright, (60, 100 + 30 * n), 700, 16, 4.0, n)
        boxes = BarEngine({}).detect_text_regions(upright)
        assert len(boxes) == 3
        assert boxes[0][3] > boxes[1][1] and boxes[1][3] > boxes[2][1]   # they overlap
        cache, _built = cache_for(upright_table())
        result = read_page(page_image(upright), cache, orientation(0), policy=POLICY)
        assert [b.text for b in result.boxes] == [TEXTS[1], TEXTS[2], TEXTS[3]]
        assert result.empty_readings == 0

    def test_the_corner_order_does_not_matter(self):
        img = np.full((100, 300), PAPER, np.uint8)
        slanted_bar(img, (20, 30), 250, 20, 3.0, 4)
        [quad] = BarEngine({}).detect_text_quads(img)
        tl, tr, br, bl = image_scan._clockwise(quad)
        ordered = image_scan._warp_crop(img, (tuple(tl), tuple(tr), tuple(br), tuple(bl)))
        for scrambled in ((bl, tr, tl, br), (br, bl, tr, tl), (tr, tl, bl, br)):
            crop = image_scan._warp_crop(img, tuple(tuple(p) for p in scrambled))
            assert np.array_equal(crop, ordered)
        assert read_crop(ordered) == (4, 0)                      # level, marker at the left
        assert ordered.shape[1] > 4 * ordered.shape[0]

    def test_a_tall_crop_is_turned_to_read_along_its_length(self):
        img = np.full((400, 200), PAPER, np.uint8)
        bar(img, (80, 40, 100, 360), 5, start="top")             # text running downwards
        cache, _built = cache_for({(5, 0): ("Maria Gonzalez", 0.9)})
        result = read_page(page_image(img), cache, orientation(0), policy=POLICY)
        assert [b.text for b in result.boxes] == ["Maria Gonzalez"]

    def test_crops_go_to_recognition_by_width_and_come_back_in_order(self):
        lines = {1: (50, 60, 300, 80), 2: (50, 120, 550, 140), 3: (50, 180, 120, 200),
                 4: (50, 240, 420, 260)}
        texts = {1: "one Maria", 2: "two Gonzalez", 3: "three 22618841", 4: "four Durham"}
        cache, built = cache_for({(n, 0): (t, 0.9) for n, t in texts.items()})
        result = read_page(page_image(lines_page(lines=lines)), cache, orientation(0),
                           policy=POLICY)
        [handed] = built[0].widths
        assert handed == sorted(handed) and len(handed) == 4
        assert [b.text for b in result.boxes] == [texts[1], texts[2], texts[3], texts[4]]


class TestFailures:
    def test_an_ocr_failure_keeps_what_was_read(self):
        """The second rotation fails: OCRFailed propagates, carrying the
        reading of the first, and the engine's memory is still released."""
        cache, built = cache_for(upright_table(), fail_on_call=2)
        with pytest.raises(OCRFailed) as info:
            read_page(page_image(lines_page()), cache, orientation(0, 180), policy=POLICY)
        assert isinstance(info.value, ReadingFailed)
        assert isinstance(info.value.__cause__, OCRFailed)
        partial = info.value.partial
        assert partial.state == "error" and partial.rotations_scanned == (0,)
        assert [b.text for b in partial.boxes] == [TEXTS[1], TEXTS[2], TEXTS[3]]
        assert info.value.rotation == 180
        assert built[0].released == 1

    def test_a_failure_on_the_first_rotation_has_nothing(self):
        cache, _built = cache_for(upright_table(), fail_on_call=1)
        with pytest.raises(ReadingFailed) as info:
            read_page(page_image(lines_page()), cache, orientation(0), policy=POLICY)
        assert info.value.partial.boxes == () and info.value.partial.state == "error"

    def test_a_reply_with_the_wrong_count_is_a_failure(self):
        cache, _built = cache_for(upright_table())
        cache.for_limit(POLICY.engine_limit).recognize_crops = lambda crops: []
        with pytest.raises(ReadingFailed):
            read_page(page_image(lines_page()), cache, orientation(0), policy=POLICY)


# ─────────────────────────────────────────────────────────────── S10 ──
def s10_planted():
    pytest.importorskip("reportlab")
    import pdf_synth

    spec = pdf_synth.form_page_spec(0, "S10-1")
    _, planted = pdf_synth.vector_form_pdf(spec)
    for item in planted:
        x0, top, x1, bottom = item["bbox_pt"]
        item["bbox_user_pt"] = [648 - x1, 36 + top, 648 - x0, 36 + bottom]
    return planted


def s10_geometry():
    import pdf_synth

    x0, y0, x1, y1 = pdf_synth.S10_CROPBOX
    return PageGeometry(tuple(pdf_synth.S10_CROPBOX), 90, round(y1 - y0), round(x1 - x0))


class TestS10:
    """/Rotate 90, an offset crop box, content stored upside down: the
    content displays turned 270 degrees. Every planted item is drawn where it
    is in PDF points; read at 270 it must come back there."""

    @staticmethod
    def drawn(rotation_read=270):
        planted = s10_planted()
        geometry = s10_geometry()
        upright_geometry = geometry.upright(270)
        upright = np.full((upright_geometry.height_px, upright_geometry.width_px), PAPER,
                          np.uint8)
        table = {}
        for n, item in enumerate(planted, start=1):
            ux0, uy0, ux1, uy1 = item["bbox_user_pt"]
            corners = [upright_geometry.to_pixels(x, y) for x in (ux0, ux1) for y in (uy0, uy1)]
            box = (math.floor(min(c[0] for c in corners)), math.floor(min(c[1] for c in corners)),
                   math.ceil(max(c[0] for c in corners)), math.ceil(max(c[1] for c in corners)))
            bar(upright, box, n)
            table[(n, 0)] = (f"item {n} {item['text']}", 0.9)
            table[(n, 180)] = (f"item {n} {item['text']}", 0.95)
        return planted, page_image(turned(upright, 270), geometry), table

    def test_every_item_lands_on_its_planted_box(self):
        planted, page, table = self.drawn()
        assert page.pixels.shape[:2] == (630, 822)
        cache, _built = cache_for(table)
        result = read_page(page, cache, orientation(270), policy=POLICY)
        assert len(result.boxes) == len(planted) == 15
        for box in result.boxes:
            n = int(box.text.split()[1])
            assert box.points == pytest.approx(planted[n - 1]["bbox_user_pt"], abs=1.5)

    def test_and_on_the_page_as_rendered(self):
        planted, page, table = self.drawn()
        cache, _built = cache_for(table)
        result = read_page(page, cache, orientation(270), policy=POLICY)
        for box in result.boxes:
            n = int(box.text.split()[1])
            x0, y0, x1, y1 = planted[n - 1]["bbox_user_pt"]
            corners = [page.geometry.to_pixels(x, y) for x in (x0, x1) for y in (y0, y1)]
            expected = (min(c[0] for c in corners), min(c[1] for c in corners),
                        max(c[0] for c in corners), max(c[1] for c in corners))
            assert box.pixels == pytest.approx(expected, abs=1.5)

    def test_read_at_two_rotations_each_item_is_one_box(self):
        """At 90 the copy is upside down: the markers are on the right, and
        the table reads those better. Both readings land on the same box."""
        planted, page, table = self.drawn()
        cache, _built = cache_for(table)
        result = read_page(page, cache, orientation(270, 90), policy=POLICY)
        assert len(result.boxes) == 15 and result.merged == 15
        assert {b.rotation for b in result.boxes} == {90}
        assert {b.rotations_read for b in result.boxes} == {(90, 270)}
        for box in result.boxes:
            n = int(box.text.split()[1])
            assert box.points == pytest.approx(planted[n - 1]["bbox_user_pt"], abs=1.5)
