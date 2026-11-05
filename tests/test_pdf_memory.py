"""PDF pipeline 4b-M: ``MemoryPolicy`` -- a memory budget for text detection.

Measured (Windows commit charge, not RSS): detection reserves ~0.62 GB per
megapixel, and PaddleOCR keeps that reservation **per input shape** -- so
every detection pass goes on one fixed canvas. Shrinking a page costs
recall; full-resolution tiles keep it, so a page bigger than the canvas is
tiled, plus one overview pass that fills in what the tiles did not see.

No PaddleOCR here. The plan is pure arithmetic. Detection uses a fake engine
that finds dark bars by their contours in whatever image it is handed -- a
tile, the overview or the whole page, each on its canvas -- so a box cut by
a tile edge, a tile offset not added back, or an overview not scaled back
shows up as a wrong page-level box. The merge rules are also checked on
hand-made boxes.
"""
from __future__ import annotations

import dataclasses

import cv2
import numpy as np
import pytest

from deid_lab.pdf import memory
from deid_lab.pdf.memory import DetectionPlan, MemoryPolicy, available_memory, on_canvas
from deid_lab.pdf.ocr_engines import OcrEngineCache

POLICY = MemoryPolicy()
RATE = memory.DETECTION_BYTES_PER_PIXEL
TILT = 2.0
CANVAS = 2432
CANVAS_BYTES = CANVAS * CANVAS * RATE


# ───────────────────────────────────────────────────────────── the fakes ──
class ContourEngine:
    """Detection by the bounding boxes of dark blobs; records every image."""

    def __init__(self, **kwargs):
        self.kwargs = kwargs
        self.images = []
        self.released = 0

    def detect_text_regions(self, image):
        self.images.append(image)
        gray = image.mean(axis=2) if image.ndim == 3 else image
        ink = (gray < 128).astype(np.uint8)
        contours, _ = cv2.findContours(ink, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        boxes = []
        for contour in contours:
            x, y, w, h = cv2.boundingRect(contour)
            boxes.append((float(x), float(y), float(x + w), float(y + h)))
        return sorted(boxes, key=lambda b: (b[1], b[0]))

    def detect_text_quads(self, image):
        """The same regions as quadrilaterals, the top edge leaning down by
        ``TILT`` px to the right -- a slant, so a quad turned into a
        rectangle somewhere shows."""
        return [((x0, y0), (x1, y0 + TILT), (x1, y1), (x0, y1 - TILT))
                for x0, y0, x1, y1 in self.detect_text_regions(image)]

    def release_workspace(self):
        self.released += 1


class Factory:
    def __init__(self):
        self.built = []

    def __call__(self, **kwargs):
        engine = ContourEngine(**kwargs)
        self.built.append(engine)
        return engine


def page(height, width, bars):
    """A white BGR page with black bars ``(x0, y0, x1, y1)``, end-exclusive."""
    pixels = np.full((height, width, 3), 255, np.uint8)
    for x0, y0, x1, y1 in bars:
        pixels[y0:y1, x0:x1] = 0
    return pixels


def detect(pixels, policy=POLICY):
    factory = Factory()
    cache = OcrEngineCache(factory=factory)
    plan = policy.plan(*pixels.shape[:2])
    regions = policy.detect(cache, pixels, plan)
    return regions, plan, factory


def close(boxes, expected, tol):
    """Each found box matches an expected one within *tol* px, one for one."""
    assert len(boxes) == len(expected), (boxes, expected)
    remaining = list(expected)
    for box in boxes:
        match = [e for e in remaining if all(abs(a - b) <= tol for a, b in zip(box, e))]
        assert match, (box, remaining)
        remaining.remove(match[0])


# ────────────────────────────────────────────────────────────── the canvas ──
class TestOnCanvas:
    def test_top_left_and_the_median_colour_around(self):
        image = np.full((30, 50, 3), 200, np.uint8)
        image[5:10, 5:40] = 0                                   # a little ink
        canvas = on_canvas(image, 64)
        assert canvas.shape == (64, 64, 3) and canvas.dtype == np.uint8
        assert np.array_equal(canvas[:30, :50], image)
        assert (canvas[30:] == 200).all() and (canvas[:, 50:] == 200).all()

    def test_greyscale(self):
        canvas = on_canvas(np.full((10, 20), 7, np.uint8), 32)
        assert canvas.shape == (32, 32) and (canvas == 7).all()

    def test_already_the_shape_is_returned_as_is(self):
        image = np.zeros((32, 32, 3), np.uint8)
        assert on_canvas(image, 32) is image

    @pytest.mark.parametrize("shape", [(33, 10, 3), (10, 33, 3)])
    def test_too_big_is_refused(self, shape):
        with pytest.raises(ValueError, match="canvas"):
            on_canvas(np.zeros(shape, np.uint8), 32)

    def test_a_read_only_view_is_fine(self):
        image = np.full((100, 100, 3), 255, np.uint8)
        image.setflags(write=False)
        assert on_canvas(image[10:40, 20:90], 128).shape == (128, 128, 3)


# ──────────────────────────────────────────────────────────────── the plan ──
class TestTheDefaults:
    def test_the_numbers(self):
        assert (POLICY.max_detection_pixels, POLICY.engine_limit, POLICY.tile_side,
                POLICY.tile_overlap) == (6_000_000, 4128, CANVAS, 128)
        assert RATE == 620                             # 0.62 GB per megapixel
        assert CANVAS % 32 == 0 and CANVAS ** 2 <= 6_000_000 < (CANVAS + 32) ** 2

    @pytest.mark.parametrize("name, size", [
        ("letter", (2200, 1700)), ("A4", (2339, 1654)), ("letter sideways", (1700, 2200)),
        ("A4 sideways", (1654, 2339)), ("CMS-1500 as rendered", (2400, 1900))])
    def test_pages_at_200_dpi_are_whole(self, name, size):
        assert POLICY.plan(*size).mode == "whole"

    def test_legal_at_200_dpi_is_tiled(self):
        assert POLICY.plan(2800, 1700).mode == "tiled"


class TestWholeOrTiled:
    def test_a_whole_page(self):
        plan = POLICY.plan(2200, 1700)
        assert plan == DetectionPlan(
            height=2200, width=1700, mode="whole", det_limit_side_len=4128, canvas=CANVAS,
            windows=((0, 0, 1700, 2200),), overview_scale=None, det_side_used=2200,
            det_reduced=False, tiles=0, estimated_bytes=CANVAS_BYTES)
        assert plan.overview_size is None

    @pytest.mark.parametrize("height, width", [(2432, 2432), (2432, 1000), (1000, 2432)])
    def test_exactly_the_canvas_is_whole(self, height, width):
        assert POLICY.plan(height, width).mode == "whole"

    @pytest.mark.parametrize("height, width", [(2433, 1000), (1000, 2433), (2433, 2433)])
    def test_one_pixel_over_is_tiled(self, height, width):
        assert POLICY.plan(height, width).mode == "tiled"

    @pytest.mark.parametrize("size", [(100, 100), (2200, 1700), (6000, 6000), (1000, 3000)])
    def test_the_estimate_is_the_canvas_whatever_the_page(self, size):
        """One shape for every pass is the point: the estimate never moves."""
        assert POLICY.plan(*size).estimated_bytes == CANVAS_BYTES
        assert POLICY.plan(*size).ledger_fields()["det_est_mb"] == 3667


class TestTiles:
    def test_corpus_04_page_2(self):
        """6000 x 6000 at 200 DPI: three tiles a side, the last moved back."""
        plan = POLICY.plan(6000, 6000)
        starts = [0, 2304, 3568]
        assert plan.windows == tuple((x, y, x + CANVAS, y + CANVAS)
                                     for y in starts for x in starts)
        assert plan.mode == "tiled" and plan.tiles == 9
        assert plan.overview_scale == pytest.approx(CANVAS / 6000)
        assert plan.overview_size == (CANVAS, CANVAS)
        assert plan.det_side_used == CANVAS and plan.det_reduced is False
        assert plan.estimated_bytes == CANVAS_BYTES
        assert plan.det_limit_side_len == 4128 and plan.canvas == CANVAS

    def test_the_ledger_fields(self):
        assert POLICY.plan(6000, 6000).ledger_fields() == {
            "det_mode": "tiled", "det_side_used": CANVAS, "det_reduced": False,
            "tiles": 9, "det_est_mb": 3667}
        assert POLICY.plan(2200, 1700).ledger_fields() == {
            "det_mode": "whole", "det_side_used": 2200, "det_reduced": False,
            "tiles": 0, "det_est_mb": 3667}

    def test_1040_at_370_dpi(self):
        plan = POLICY.plan(4070, 3145)
        assert plan.mode == "tiled" and plan.tiles == 4
        assert sorted({w[0] for w in plan.windows}) == [0, 713]
        assert sorted({w[1] for w in plan.windows}) == [0, 1638]
        assert plan.overview_size == (1879, CANVAS)

    def test_a_short_side_is_one_tile_deep(self):
        plan = POLICY.plan(1000, 6500)
        assert {(y0, y1) for _x0, y0, _x1, y1 in plan.windows} == {(0, 1000)}
        assert [w[0] for w in plan.windows] == [0, 2304, 4068]
        assert plan.det_side_used == CANVAS

    @pytest.mark.parametrize("height, width", [
        (6000, 6000), (4070, 3145), (2433, 1000), (1000, 6500), (4737, 4737),
        (4736, 4736), (3000, 12000), (7777, 4321), (36_000, 1000)])
    def test_the_tiles_cover_the_page_and_overlap(self, height, width):
        plan = POLICY.plan(height, width)
        covered = np.zeros((height, width), bool)
        for x0, y0, x1, y1 in plan.windows:
            assert 0 <= x0 < x1 <= width and 0 <= y0 < y1 <= height
            assert x1 - x0 <= CANVAS and y1 - y0 <= CANVAS
            covered[y0:y1, x0:x1] = True
        assert covered.all()
        assert max(w[2] for w in plan.windows) == width       # reaches the far edge
        assert max(w[3] for w in plan.windows) == height
        for axis in (0, 1):
            starts = sorted({w[axis] for w in plan.windows})
            ends = sorted({w[axis + 2] for w in plan.windows})
            for end, start in zip(ends, starts[1:]):
                assert end - start >= 128                      # neighbours overlap
        assert plan.tiles == len(plan.windows)

    @pytest.mark.parametrize("height, width", [(6000, 6000), (3000, 12000), (36_000, 1000),
                                               (2433, 1000), (4070, 3145), (7777, 4321)])
    def test_the_overview_fits_the_canvas(self, height, width):
        ow, oh = POLICY.plan(height, width).overview_size
        assert max(ow, oh) == CANVAS and min(ow, oh) <= CANVAS
        assert abs(ow / oh - width / height) < 0.01 * width / height + 1 / min(ow, oh)

    def test_reduced_only_when_the_engine_is_smaller_than_the_canvas(self):
        small = MemoryPolicy(engine_limit=2048)
        assert small.plan(3000, 3000).det_reduced is True
        assert small.plan(1000, 1500).det_reduced is True    # its canvas is shrunk too
        assert MemoryPolicy(engine_limit=2464).plan(3000, 3000).det_reduced is False


class TestValidation:
    @pytest.mark.parametrize("bad", [0, -5, True, 1.5, "100", None])
    def test_a_bad_size(self, bad):
        with pytest.raises(ValueError):
            POLICY.plan(bad, 100)
        with pytest.raises(ValueError):
            POLICY.plan(100, bad)

    def test_numpy_sizes(self):
        assert POLICY.plan(np.int64(2200), np.int32(1700)).height == 2200

    @pytest.mark.parametrize("kwargs", [
        {"tile_overlap": 1216}, {"tile_overlap": -1}, {"tile_side": 2464},
        {"max_detection_pixels": 0}, {"engine_limit": 32}, {"tile_overlap": True},
        {"max_detection_pixels": 5_000_000}])
    def test_a_bad_policy(self, kwargs):
        with pytest.raises(ValueError):
            MemoryPolicy(**kwargs)

    def test_frozen(self):
        with pytest.raises(dataclasses.FrozenInstanceError):
            POLICY.tile_side = 1024


# ────────────────────────────────────────────────────────────── detecting ──
class TestWholeDetection:
    def test_one_pass_on_the_canvas(self):
        pixels = page(2200, 1700, [(100, 100, 600, 130), (100, 300, 900, 340)])
        regions, _plan, factory = detect(pixels)
        [engine] = factory.built
        assert engine.kwargs["det_limit_side_len"] == 4128
        [seen] = engine.images
        assert seen.shape == (CANVAS, CANVAS, 3)
        assert np.array_equal(seen[:2200, :1700], pixels)
        assert (seen[2200:] == 255).all() and (seen[:, 1700:] == 255).all()
        assert regions == ((100.0, 100.0, 600.0, 130.0), (100.0, 300.0, 900.0, 340.0))
        assert isinstance(regions, tuple)

    def test_the_plan_must_fit_the_pixels(self):
        cache = OcrEngineCache(factory=Factory())
        with pytest.raises(ValueError, match="plan"):
            POLICY.detect(cache, page(100, 200, []), POLICY.plan(200, 100))

    def test_one_engine_and_one_shape_for_every_page(self):
        factory = Factory()
        cache = OcrEngineCache(factory=factory)
        for size in ((2200, 1700), (6000, 6000), (1000, 1000), (1700, 2200), (1000, 6500)):
            POLICY.detect(cache, page(*size, []), POLICY.plan(*size))
        [engine] = factory.built
        assert {img.shape for img in engine.images} == {(CANVAS, CANVAS, 3)}


#: A 6000 x 6000 page (tiles start at 0, 2304 and 3568 each way) with text
#: placed on purpose: inside one tile, inside an overlap (seen whole twice),
#: across one tile edge, across two, and the full width.
TILED_SIZE = (6000, 6000)
BARS = [
    (300, 300, 900, 340),          # one tile
    (2320, 500, 2410, 530),        # inside the first overlap: whole in two tiles
    (1800, 1000, 2800, 1040),      # across x = 2432 (tile 1's right edge)
    (1500, 1500, 4500, 1536),      # across two tile edges
    (50, 3000, 5950, 3040),        # the full width
    (500, 2340, 1500, 2400),       # inside the horizontal overlap band
    (4000, 5900, 5000, 5960),      # by the bottom edge of the page
]


class TestTiledDetection:
    def test_tiles_then_one_overview(self):
        pixels = page(*TILED_SIZE, BARS)
        _regions, plan, factory = detect(pixels)
        [engine] = factory.built
        assert [img.shape for img in engine.images] == [(CANVAS, CANVAS, 3)] * 10
        x0, y0, x1, y1 = plan.windows[4]
        assert np.array_equal(engine.images[4], pixels[y0:y1, x0:x1])
        overview = cv2.resize(pixels, plan.overview_size, interpolation=cv2.INTER_AREA)
        assert np.array_equal(engine.images[9], overview)              # the last pass

    def test_the_page_level_boxes(self):
        """Every bar comes back once, where it is on the page: offsets added,
        pieces joined, duplicates dropped, the overview's copies dropped."""
        regions, _plan, _factory = detect(page(*TILED_SIZE, BARS))
        close(regions, [tuple(map(float, b)) for b in BARS], tol=0)

    def test_sorted_top_to_bottom(self):
        regions, _plan, _factory = detect(page(*TILED_SIZE, BARS))
        assert list(regions) == sorted(regions, key=lambda b: (b[1], b[0]))

    def test_what_the_tiles_miss_comes_from_the_overview(self):
        """Type too big for a tile: the tiles see only specks of it (the fake
        is handed a page with the word erased but for three dots), while the
        overview -- the tenth pass -- sees the word whole."""
        word = (1000, 1800, 4800, 3400)                # 3800 x 1600 px, crosses tiles
        pixels = page(*TILED_SIZE, [word])
        specks = page(*TILED_SIZE, [(1200, 2000, 1220, 2020), (2500, 2600, 2520, 2620),
                                    (4000, 3000, 4020, 3020)])
        factory = Factory()
        cache = OcrEngineCache(factory=factory)
        plan = POLICY.plan(*TILED_SIZE)
        engine = cache.for_limit(plan.det_limit_side_len)
        real, calls = engine.detect_text_regions, []

        def tiles_see_specks(image):
            calls.append(image.shape)
            if len(calls) == plan.tiles + 1:
                small = cv2.resize(pixels, plan.overview_size, interpolation=cv2.INTER_AREA)
                return real(on_canvas(small, plan.canvas))
            return real(image)

        engine.detect_text_regions = tiles_see_specks
        regions = POLICY.detect(cache, specks, plan)
        assert len(regions) == 1, regions               # the word, not three specks
        [only] = regions
        assert all(abs(a - b) <= 3 for a, b in zip(only, word))


class TestMergeRules:
    """``_merge`` on hand-made boxes, one rule at a time. Two tiles side by
    side on a 2000 x 4100 page: x 0-2432 and 1668-4100. Tile boxes are in
    each tile's own pixels; overview boxes are given in page pixels."""

    @staticmethod
    def plan():
        plan = POLICY.plan(2000, 4100)
        assert plan.windows == ((0, 0, 2432, 2000), (1668, 0, 4100, 2000))
        return plan

    def merge(self, left, right, overview=()):
        plan = self.plan()
        sx, sy = plan.overview_size[0] / plan.width, plan.overview_size[1] / plan.height
        wide = [(b[0] * sx, b[1] * sy, b[2] * sx, b[3] * sy) for b in overview]
        return memory._merge(plan, [left, right], wide)

    def test_a_cut_box_inside_a_whole_one_is_dropped(self):
        # Left tile cuts a word at its right edge; the right tile sees it whole.
        merged = self.merge([(2200, 100, 2431, 130)], [(532, 100, 900, 130)])
        assert merged == ((2200.0, 100.0, 2568.0, 130.0),)

    def test_two_whole_copies_are_one(self):
        merged = self.merge([(1950, 100, 2150, 130)], [(282, 101, 482, 129)])
        assert merged == ((1950.0, 100.0, 2150.0, 130.0),)       # the larger

    def test_a_small_overlap_is_two_boxes(self):
        merged = self.merge([(1950, 100, 2150, 130)], [(432, 100, 700, 130)])
        assert len(merged) == 2

    def test_whole_boxes_from_one_tile_are_never_merged(self):
        merged = self.merge([(100, 100, 300, 130), (120, 105, 280, 125)], [])
        assert len(merged) == 2

    def test_pieces_of_one_line_are_joined(self):
        merged = self.merge([(1500, 100, 2431, 130)], [(0, 102, 1132, 131)])
        assert merged == ((1500.0, 100.0, 2800.0, 131.0),)

    def test_pieces_of_two_lines_are_not(self):
        merged = self.merge([(1500, 100, 2431, 130)], [(0, 120, 1132, 150)])
        assert len(merged) == 2

    def test_pieces_apart_are_not(self):
        merged = self.merge([(1500, 100, 2431, 130)], [(1000, 100, 1200, 130)])
        assert len(merged) == 2

    def test_page_edges_do_not_cut(self):
        """Two copies on the bottom edge of the page are whole, so the
        duplicate rule keeps one of them -- not the union of two pieces."""
        merged = self.merge([(1950, 1975, 2150, 2000)], [(272, 1975, 472, 2000)])
        assert merged == ((1940.0, 1975.0, 2140.0, 2000.0),)    # same size: leftmost

    def test_an_overview_box_the_tiles_barely_saw_replaces_their_fragments(self):
        merged = self.merge([(1000, 500, 1100, 560), (1800, 700, 1850, 760)], [],
                            overview=[(990, 490, 2500, 910)])
        close(merged, [(990.0, 490.0, 2500.0, 910.0)], tol=0.01)

    def test_an_overview_box_the_tiles_read_is_dropped(self):
        merged = self.merge([(100, 100, 600, 130)], [], overview=[(98, 99, 602, 131)])
        assert merged == ((100.0, 100.0, 600.0, 130.0),)

    def test_word_boxes_covering_a_line_are_kept(self):
        """Corpus 04 page 2: the tiles' word boxes read better than the
        overview's line box; they cover most of it, so they stay."""
        words = [(100, 100, 300, 140), (320, 100, 500, 140), (520, 100, 700, 140)]
        merged = self.merge(words, [], overview=[(95, 95, 705, 145)])
        assert merged == tuple(tuple(map(float, w)) for w in words)

    def test_an_overview_box_the_tiles_missed_is_kept(self):
        merged = self.merge([(100, 100, 600, 130)], [], overview=[(100, 800, 900, 900)])
        close(merged, [(100.0, 100.0, 600.0, 130.0), (100.0, 800.0, 900.0, 900.0)], tol=0.01)


# ──────────────────────────────────────────────────────────────── quads ──
def bbox(quad):
    xs, ys = [p[0] for p in quad], [p[1] for p in quad]
    return (min(xs), min(ys), max(xs), max(ys))


def quads_of(pixels, policy=POLICY):
    factory = Factory()
    cache = OcrEngineCache(factory=factory)
    plan = policy.plan(*pixels.shape[:2])
    return policy.detect_quads(cache, pixels, plan), plan, factory


class TestDetectQuads:
    """4b-2b: the same passes and merge, each region's quadrilateral kept."""

    def test_a_whole_page_keeps_every_quad_as_given(self):
        pixels = page(2200, 1700, [(100, 100, 600, 130), (100, 300, 900, 340)])
        quads, _plan, factory = quads_of(pixels)
        [engine] = factory.built
        assert [img.shape for img in engine.images] == [(CANVAS, CANVAS, 3)]
        assert quads == (((100.0, 100.0), (600.0, 102.0), (600.0, 130.0), (100.0, 128.0)),
                         ((100.0, 300.0), (900.0, 302.0), (900.0, 340.0), (100.0, 338.0)))

    def test_tiled_their_boxes_are_detects_boxes(self):
        pixels = page(*TILED_SIZE, BARS)
        quads, _plan, _factory = quads_of(pixels)
        regions, _plan, _factory = detect(pixels)
        assert tuple(bbox(q) for q in quads) == regions

    def test_a_quad_seen_whole_in_a_tile_moves_with_the_tile_and_keeps_its_slant(self):
        pixels = page(*TILED_SIZE, BARS)
        quads, _plan, _factory = quads_of(pixels)
        [inside] = [q for q in quads if bbox(q) == (300.0, 300.0, 900.0, 340.0)]
        assert inside == ((300.0, 300.0), (900.0, 302.0), (900.0, 340.0), (300.0, 338.0))
        # seen whole only by the bottom-right tile (3568, 3568): moved back to the page
        [corner] = [q for q in quads if bbox(q) == (4000.0, 5900.0, 5000.0, 5960.0)]
        assert corner == ((4000.0, 5900.0), (5000.0, 5902.0), (5000.0, 5960.0), (4000.0, 5958.0))

    def test_pieces_joined_across_a_tile_edge_are_the_rectangle(self):
        pixels = page(*TILED_SIZE, BARS)
        quads, _plan, _factory = quads_of(pixels)
        [joined] = [q for q in quads if bbox(q) == (50.0, 3000.0, 5950.0, 3040.0)]
        assert joined == ((50.0, 3000.0), (5950.0, 3000.0), (5950.0, 3040.0), (50.0, 3040.0))

    def test_an_overview_quad_is_scaled_back_to_the_page(self):
        word = (1000, 1800, 4800, 3400)
        pixels = page(*TILED_SIZE, [word])
        specks = page(*TILED_SIZE, [(1200, 2000, 1220, 2020)])
        factory = Factory()
        cache = OcrEngineCache(factory=factory)
        plan = POLICY.plan(*TILED_SIZE)
        engine = cache.for_limit(plan.det_limit_side_len)
        real, calls = engine.detect_text_quads, []

        def tiles_see_specks(image):
            calls.append(image.shape)
            if len(calls) == plan.tiles + 1:
                small = cv2.resize(pixels, plan.overview_size, interpolation=cv2.INTER_AREA)
                return real(on_canvas(small, plan.canvas))
            return real(image)

        engine.detect_text_quads = tiles_see_specks
        [quad] = POLICY.detect_quads(cache, specks, plan)
        scale = plan.overview_size[0] / TILED_SIZE[1]
        assert all(abs(a - b) <= 3 for a, b in zip(bbox(quad), word))
        # the slant is scaled back too: TILT overview pixels
        assert quad[1][1] - quad[0][1] == pytest.approx(TILT / scale, rel=1e-6)

    def test_the_plan_must_fit_the_pixels(self):
        with pytest.raises(ValueError, match="plan"):
            POLICY.detect_quads(OcrEngineCache(factory=Factory()), page(100, 200, []),
                                POLICY.plan(200, 100))

    def test_the_box_merge_is_unchanged(self):
        """``_merge`` on boxes alone gives what it gave before quads existed."""
        plan = POLICY.plan(2000, 4100)
        merged = memory._merge(plan, [[(1500, 100, 2431, 130)], [(0, 102, 1132, 131)]], [])
        assert merged == ((1500.0, 100.0, 2800.0, 131.0),)


# ─────────────────────────────────────────────────────────── after a page ──
class TestAfterPage:
    def test_every_engine_releases_its_workspace(self):
        factory = Factory()
        cache = OcrEngineCache(factory=factory)
        cache.for_limit(1056)
        cache.for_limit(4128)
        POLICY.after_page(cache)
        assert [e.released for e in factory.built] == [1, 1]

    def test_nothing_built_is_nothing_to_do(self):
        POLICY.after_page(OcrEngineCache(factory=Factory()))


# ──────────────────────────────────────────────────────────── preflight ──
class TestPreflight:
    def test_the_estimate(self):
        expected = (memory.IMPORT_BYTES + memory.ENGINE_BYTES + memory.THUMBNAIL_BYTES
                    + CANVAS_BYTES + memory.RECOGNITION_BYTES + memory.GLINER_BYTES)
        assert POLICY.estimate_peak_bytes() == expected
        assert POLICY.estimate_peak_bytes(gliner=False) == expected - memory.GLINER_BYTES
        assert memory.GLINER_BYTES > 0 and memory.THUMBNAIL_BYTES == 1024 * 1024 * RATE
        smaller = MemoryPolicy(tile_side=2208)
        assert (POLICY.estimate_peak_bytes() - smaller.estimate_peak_bytes()
                == (CANVAS ** 2 - 2208 ** 2) * RATE)

    def test_the_text_scans_term(self):
        """5-11: GLiNER's working memory in the text-layer, metadata and
        annotation scans, by their batch: 0.3 GB a text plus 0.3 GB. At 4
        that is 1.5 GB (measured +1.32), at 16 5.1 GB (measured +4.49)."""
        assert memory.text_scan_bytes(4) == 1_500_000_000
        assert memory.text_scan_bytes(16) == 5_100_000_000
        assert memory.text_scan_bytes(4) >= 1_320_000_000 * 1.1
        assert memory.text_scan_bytes(16) >= 4_490_000_000 * 1.1
        with pytest.raises(ValueError):
            memory.text_scan_bytes(0)

    @pytest.mark.parametrize("image, gliner, text, expected", [
        (True, True, True, "image+text"), (True, True, False, "image"),
        (True, False, True, "image_no_gliner"), (False, True, True, "load+text"),
        (False, True, False, "load"), (False, False, True, "import")])
    def test_a_runs_estimate(self, image, gliner, text, expected):
        """The image scan's peak (or the imports and GLiNER loaded), plus the
        text scans' term when GLiNER reads them."""
        term = memory.text_scan_bytes(4)
        want = {"image+text": POLICY.estimate_peak_bytes() + term,
                "image": POLICY.estimate_peak_bytes(),
                "image_no_gliner": POLICY.estimate_peak_bytes(gliner=False),
                "load+text": memory.IMPORT_BYTES + memory.GLINER_BYTES + term,
                "load": memory.IMPORT_BYTES + memory.GLINER_BYTES,
                "import": memory.IMPORT_BYTES}[expected]
        assert memory.run_estimate_bytes(image_scan=image, gliner=gliner, text_scans=text,
                                         text_batch_size=4) == want

    def test_available_memory_is_a_number_of_bytes(self):
        free = available_memory()
        assert free is None or (isinstance(free, int) and free > 0)

    def test_available_memory_on_linux(self, monkeypatch, tmp_path):
        meminfo = tmp_path / "meminfo"
        meminfo.write_text("MemTotal: 16000000 kB\nMemAvailable:    2048 kB\n", encoding="ascii")
        real_open = open
        monkeypatch.setattr(memory.sys, "platform", "linux")
        monkeypatch.setattr("builtins.open", lambda path, *a, **k: real_open(
            meminfo if path == "/proc/meminfo" else path, *a, **k))
        assert available_memory() == 2048 * 1024

    def test_available_memory_unreadable_is_none(self, monkeypatch):
        def refuse(*args, **kwargs):
            raise OSError("no /proc here")

        monkeypatch.setattr(memory.sys, "platform", "linux")
        monkeypatch.setattr("builtins.open", refuse)
        assert available_memory() is None

    def test_the_peak_commit_is_this_processes_and_only_grows(self):
        """5-10: what the run reports beside the estimate."""
        first = memory.peak_commit_bytes()
        assert isinstance(first, int) and first > 10 ** 7
        block = bytearray(64 * 1024 * 1024)
        second = memory.peak_commit_bytes()
        del block
        assert second >= first and memory.peak_commit_bytes() >= second

    def test_the_peak_on_linux(self, monkeypatch, tmp_path):
        status = tmp_path / "status"
        status.write_text("Name: python\nVmHWM:\t  4096 kB\nVmRSS: 100 kB\n", encoding="ascii")
        real_open = open
        monkeypatch.setattr(memory.sys, "platform", "linux")
        monkeypatch.setattr("builtins.open", lambda path, *a, **k: real_open(
            status if path == "/proc/self/status" else path, *a, **k))
        assert memory.peak_commit_bytes() == 4096 * 1024
