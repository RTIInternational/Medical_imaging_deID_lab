"""PDF pipeline 3-2: ``orient_page`` -- which way up a page is, and how sure.

No PaddleOCR. Pages are drawn: each "line of text" is a dark bar, and a bar
that stands for real text has a bright **notch near its left end**, so it
reads the right way only when it is upright -- a 180-degree turn puts the
notch on the right, a 90-degree turn makes the bar tall. Detection is real
(OpenCV contours of the bars on the thumbnail ``orient_page`` hands over);
recognition is a fake that reads a crop by where its notch is. So a wrong
turn direction, a wrong candidate pair or a wrong crop is caught without OCR.

The fake reads a crop as:

* ``up``   -- wide, notch at the left: the crop is upright;
* ``down`` -- wide, notch at the right: upside down;
* ``junk`` -- tall, square, or wide without a notch.

and each test chooses what text and confidence each of those returns.
"""
from __future__ import annotations

import dataclasses

import cv2
import numpy as np
import pytest

from deid_lab.pdf import orient
from deid_lab.pdf.geometry import PageGeometry
from deid_lab.pdf.ocr_engines import OcrEngineCache
from deid_lab.pdf.orient import PageOrientation, orient_page, upright_pixels
from deid_lab.pdf.render import PageImage

INK, PAPER = 20, 245
ALL = (0, 90, 180, 270)

#: Default readings. The upright one is below the early-exit confidence (0.9),
#: so these tests see every candidate scored.
UP = ("UPRIGHTTEXT1", 0.85)        # 12 characters
DOWN = ("dn", 0.5)
JUNK = ("x", 0.2)


# ─────────────────────────────────────────────────────────── drawing pages ──
def draw(bars, size=(1000, 800)):
    """A grey page with dark bars ``(x, y, w, h, notch)``."""
    img = np.full(size, PAPER, np.uint8)
    for x, y, w, h, notch in bars:
        img[y:y + h, x:x + w] = INK
        if notch:
            nh = max(2, h // 3)
            top = y + (h - nh) // 2
            img[top:top + nh, x + 6:x + 6 + max(8, w // 12)] = PAPER
    return img


def turned(upright, rotation):
    """*upright* as displayed with its content turned clockwise by *rotation*."""
    return np.ascontiguousarray(np.rot90(upright, k=-(rotation // 90)))


def page_image(gray, number=1, dpi=200):
    pixels = np.ascontiguousarray(np.repeat(gray[:, :, None], 3, axis=2))
    pixels.setflags(write=False)
    h, w = gray.shape
    geometry = PageGeometry((0, 0, w * 72 / dpi, h * 72 / dpi), 0, w, h)
    return PageImage(number, pixels, dpi, dpi, max(h, w) + 32, geometry)


#: Ten lines of text, upright: three lengths, notched.
LINES = [(60, 60 + i * 80, 300 + (i % 3) * 60, 24, True) for i in range(10)]
#: Mixed: three notched lines across, nine plain bars standing up, so the
#: tall area is 0.6 of the elongated area -- inside the weak band.
WEAK = ([(60, 100 + i * 100, 400, 24, True) for i in range(3)]
        + [(60 + k * 60, 450, 20, 240, False) for k in range(9)])
#: Eight notched lines, four long thin rules, six small blocks: the largest
#: eight are the lines, the widest eight are not, the smallest eight are not.
RULED = ([(60, 60 + i * 60, 300, 24, True) for i in range(8)]
         + [(60, 560 + i * 40, 600, 6, False) for i in range(4)]
         + [(60 + i * 80, 760, 30, 12, False) for i in range(6)])
SQUARES = [(60 + i * 100, 100, 40, 40, False) for i in range(5)]


# ───────────────────────────────────────────────────────────── the fakes ──
class FakeEngine:
    """Detection by contours; recognition by where each crop's notch is."""

    def __init__(self, reads):
        self.reads = reads
        self.detected = []          # shapes handed to detection
        self.batches = []           # crop shapes per recognition call

    def detect_text_regions(self, image):
        self.detected.append(image.shape)
        gray = image.mean(axis=2) if image.ndim == 3 else image
        ink = (gray < 128).astype(np.uint8)
        contours, _ = cv2.findContours(ink, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        boxes = []
        for contour in contours:
            x, y, w, h = cv2.boundingRect(contour)
            boxes.append((float(x), float(y), float(x + w - 1), float(y + h - 1)))
        return boxes

    def recognize_crops(self, crops):
        self.batches.append([c.shape for c in crops])
        return [self.reads[read_kind(c)] for c in crops]


def read_kind(crop):
    gray = crop.mean(axis=2) if crop.ndim == 3 else crop.astype(float)
    h, w = gray.shape
    if w < 1.3 * h:
        return "junk"
    band = gray[h // 3: max(h // 3 + 1, h - h // 3)]
    fifth = max(1, w // 5)
    left, right = band[:, :fifth].mean(), band[:, w - fifth:].mean()
    if left - right > 15:
        return "up"
    if right - left > 15:
        return "down"
    return "junk"


class Factory:
    def __init__(self, up=UP, down=DOWN, junk=JUNK):
        self.reads = {"up": up, "down": down, "junk": junk}
        self.built = []

    def __call__(self, **kwargs):
        engine = FakeEngine(self.reads)
        engine.kwargs = kwargs
        self.built.append(engine)
        return engine


def run(gray, rotation=0, **reads):
    factory = Factory(**reads)
    result = orient_page(page_image(turned(gray, rotation)), OcrEngineCache(factory=factory))
    return result, factory.built[0]


def margin_of(result):
    ranked = sorted(result.orientation_scores.values(), reverse=True)
    return (ranked[0] - ranked[1]) / ranked[0]


# ───────────────────────────────────────────────────── the fakes, checked ──
class TestTheFakesThemselves:
    """Guard on the guard: the drawn page reads as intended at each turn."""

    def test_an_upright_bar_reads_up_and_turned_ones_do_not(self):
        page = draw([(10, 10, 300, 24, True)], size=(60, 330))
        bar = page[10:34, 10:310]
        assert read_kind(bar) == "up"
        assert read_kind(np.rot90(bar, 2)) == "down"
        assert read_kind(np.rot90(bar, 1)) == "junk"
        assert read_kind(np.rot90(bar, 3)) == "junk"

    def test_detection_finds_each_bar(self):
        assert len(FakeEngine({}).detect_text_regions(draw(LINES))) == len(LINES)
        assert len(FakeEngine({}).detect_text_regions(draw(WEAK))) == len(WEAK)


# ───────────────────────────────────────────────────────── the decisions ──
class TestEachRotationIsFound:
    @pytest.mark.parametrize("rotation", ALL)
    def test_lines(self, rotation):
        result, _engine = run(draw(LINES), rotation)
        assert result.rotation == rotation
        assert result.state == "text" and not result.flagged and result.reason == ""
        pair = (0, 180) if rotation in (0, 180) else (90, 270)
        assert result.candidates_scored == pair
        assert result.scan_rotations == (rotation,)
        other = pair[1] if rotation == pair[0] else pair[0]
        assert result.orientation_scores == {
            rotation: pytest.approx(8 * 12 * 0.85), other: pytest.approx(8 * 2 * 0.5)}
        assert result.margin == pytest.approx((81.6 - 8.0) / 81.6)
        assert result.text_regions == 10 and result.boxes_recognised == 8

    @pytest.mark.parametrize("rotation", ALL)
    def test_vertical_fraction(self, rotation):
        result, _engine = run(draw(LINES), rotation)
        assert result.vertical_fraction == (0.0 if rotation in (0, 180) else 1.0)

    @pytest.mark.parametrize("rotation", ALL)
    def test_a_weak_shape_tries_all_four_and_is_flagged(self, rotation):
        result, _engine = run(draw(WEAK), rotation)
        assert 0.35 <= result.vertical_fraction <= 0.65
        assert result.vertical_fraction == pytest.approx(0.6 if rotation in (0, 180) else 0.4,
                                                         abs=0.02)
        assert result.candidates_scored == ALL
        assert result.rotation == rotation
        assert result.flagged and result.reason == "weak_shape"
        assert result.scan_rotations == ALL

    def test_the_margin_is_against_the_second_best(self):
        result, _engine = run(draw(WEAK), 0)
        scores = result.orientation_scores
        # 3 lines read up + 5 standing bars read as junk; 180: 3 down + 5 junk.
        assert scores[0] == pytest.approx(3 * 12 * 0.85 + 5 * 0.2)
        assert scores[180] == pytest.approx(3 * 2 * 0.5 + 5 * 0.2)
        assert scores[90] == scores[270] == pytest.approx(8 * 0.2)
        assert result.margin == pytest.approx((scores[0] - scores[180]) / scores[0])

    @pytest.mark.parametrize("rotation", ALL)
    def test_every_margin_is_best_against_second(self, rotation):
        for page in (LINES, WEAK, RULED):
            result, _engine = run(draw(page), rotation)
            assert result.margin == pytest.approx(margin_of(result))

    def test_no_elongated_region_is_a_weak_shape(self):
        result, _engine = run(draw(SQUARES))
        assert result.vertical_fraction is None
        assert result.candidates_scored == ALL
        assert result.flagged and result.reason == "weak_shape"


class TestTheMargin:
    def test_exactly_the_threshold_is_not_flagged(self):
        result, _engine = run(draw(LINES[:3]), up=("ABCDE", 1.0), down=("AB", 1.0))
        assert result.orientation_scores == {0: 15.0, 180: 6.0}
        assert result.margin == 0.6 == orient.FLAG_MARGIN
        assert not result.flagged and result.scan_rotations == (0,)

    def test_just_below_is_flagged_and_keeps_both(self):
        result, _engine = run(draw(LINES[:3]), up=("ABCDE", 1.0), down=("AB", 1.01))
        assert result.margin < 0.6
        assert result.rotation == 0
        assert result.flagged and result.reason == "low_margin"
        assert result.scan_rotations == (0, 180)

    @pytest.mark.parametrize("rotation", [180, 270])
    def test_a_flagged_page_scans_best_first(self, rotation):
        result, _engine = run(draw(LINES), rotation, up=("ABCD", 0.6), down=("ABC", 0.6))
        pair = (0, 180) if rotation == 180 else (90, 270)
        other = pair[0]
        assert result.rotation == rotation and result.reason == "low_margin"
        assert result.scan_rotations == (rotation, other)

    @pytest.mark.parametrize("rotation", [0, 180])
    def test_a_tie_goes_to_the_lower_angle(self, rotation):
        result, _engine = run(draw(LINES), rotation, up=("ABCD", 0.7), down=("ABCD", 0.7))
        assert result.orientation_scores[0] == result.orientation_scores[180]
        assert result.rotation == 0
        assert result.margin == 0.0 and result.reason == "low_margin"
        assert result.scan_rotations == (0, 180)

    def test_the_score_is_weighted_by_characters(self):
        """Twelve characters at 0.6 beat two at 0.9."""
        result, _engine = run(draw(LINES), 0, up=("UPRIGHTTEXT1", 0.6), down=("dn", 0.9))
        assert result.rotation == 0
        assert result.orientation_scores[0] == pytest.approx(8 * 12 * 0.6)

    def test_only_letters_and_digits_count(self):
        result, _engine = run(draw(LINES), 0, up=("A-B.C D!", 0.5), down=("--..!!??", 0.99))
        assert result.orientation_scores == {0: pytest.approx(8 * 4 * 0.5), 180: 0.0}
        assert result.rotation == 0 and result.margin == 1.0

    def test_nothing_readable_is_no_score(self):
        nothing = ("...", 0.9)
        result, _engine = run(draw(LINES), 0, up=nothing, down=nothing, junk=nothing)
        assert result.state == "text" and result.rotation is None
        assert result.margin is None
        assert result.flagged and result.reason == "no_score"
        assert result.scan_rotations == ALL
        assert result.first_candidate_confidence is None

    def test_a_missing_confidence_scores_nothing(self):
        result, _engine = run(draw(LINES), 0, up=("ABCDEFGH", None), down=("AB", 0.5))
        assert result.orientation_scores[0] == 0.0
        assert result.rotation == 180


class TestWhichBoxesAreRead:
    def test_the_largest_eight(self):
        result, engine = run(draw(RULED))
        assert result.text_regions == len(RULED)
        assert result.boxes_recognised == 8
        # All eight notched lines: the widest eight would include the four
        # rules, the smallest eight the blocks.
        assert result.orientation_scores[0] == pytest.approx(8 * 12 * 0.85)
        assert len(engine.batches[0]) == 8

    def test_fewer_regions_than_eight_reads_them_all(self):
        result, engine = run(draw(LINES[:5]))
        assert result.boxes_recognised == 5
        assert [len(b) for b in engine.batches] == [5, 5]

    def test_one_batch_per_candidate(self):
        result, engine = run(draw(WEAK))
        assert len(engine.batches) == 4 and all(len(b) == 8 for b in engine.batches)


class TestTooLittleOrNoText:
    def test_a_blank_page(self):
        result, engine = run(draw([]))
        assert result.state == "no_text"
        assert result.rotation is None
        assert not result.flagged and result.reason == ""
        assert result.scan_rotations == (0,)
        assert result.text_regions == 0 and result.boxes_recognised == 0
        assert result.candidates_scored == () and result.orientation_scores == {}
        assert result.margin is None and result.first_candidate_confidence is None
        assert engine.batches == []

    @pytest.mark.parametrize("count", [1, 2])
    def test_one_or_two_regions(self, count):
        result, engine = run(draw(LINES[:count]))
        assert result.state == "too_little_text"
        assert result.rotation is None
        assert result.flagged and result.reason == "too_little_text"
        assert result.scan_rotations == ALL
        assert result.text_regions == count and result.boxes_recognised == 0
        assert engine.batches == []

    def test_three_regions_are_enough(self):
        assert orient.MIN_REGIONS == 3
        result, _engine = run(draw(LINES[:3]))
        assert result.state == "text" and result.rotation == 0


class TestTheEngineAndTheThumbnail:
    def test_a_small_page_gets_at_least_the_thumbnail_engine(self):
        _result, engine = run(draw(LINES))                  # 1000 px: limit 1032
        assert engine.kwargs["det_limit_side_len"] == 1056
        assert engine.kwargs["strict"] is True and engine.kwargs["drop_score"] == 0.0

    def test_a_big_page_gets_its_own_engine(self):
        big = cv2.resize(draw(LINES), (1700, 2200), interpolation=cv2.INTER_NEAREST)
        factory = Factory()
        orient_page(page_image(big), OcrEngineCache(factory=factory))
        [engine] = factory.built
        assert engine.kwargs["det_limit_side_len"] == 2240
        assert engine.detected == [(1024, 1024, 3)]

    def test_a_given_limit_shares_the_one_engine(self):
        """4b-M: the memory policy builds one engine (4128) for every page,
        and orientation uses it rather than one sized to each page."""
        factory = Factory()
        cache = OcrEngineCache(factory=factory)
        big = cv2.resize(draw(LINES), (1700, 2200), interpolation=cv2.INTER_NEAREST)
        orient_page(page_image(big), cache, limit=4128)
        orient_page(page_image(draw(LINES)), cache, limit=4128)
        [engine] = factory.built
        assert engine.kwargs["det_limit_side_len"] == 4128
        assert engine.detected == [(1024, 1024, 3), (1024, 1024, 3)]

    def test_a_given_limit_is_never_below_the_thumbnail(self):
        factory = Factory()
        orient_page(page_image(draw(LINES)), OcrEngineCache(factory=factory), limit=500)
        assert factory.built[0].kwargs["det_limit_side_len"] == 1056

    def test_the_result_does_not_depend_on_the_limit(self):
        mine, _engine = run(draw(LINES), 90)
        factory = Factory()
        shared = orient_page(page_image(turned(draw(LINES), 90)),
                             OcrEngineCache(factory=factory), limit=4128)
        drop = lambda r: {k: v for k, v in r.as_row().items() if k != "orientation_seconds"}
        assert drop(shared) == drop(mine)

    def test_detection_sees_the_thumbnail_on_its_canvas(self):
        """4b-M: every thumbnail goes on one 1024 x 1024 canvas (PaddleOCR
        keeps memory per input shape), filled with the page's own colour."""
        class Keeping(FakeEngine):
            def detect_text_regions(self, image):
                self.image = image
                return super().detect_text_regions(image)

        factory = Factory()
        factory_engine = []

        def build(**kwargs):
            engine = Keeping(factory.reads)
            engine.kwargs = kwargs
            factory_engine.append(engine)
            return engine

        orient_page(page_image(draw(LINES)), OcrEngineCache(factory=build))
        [engine] = factory_engine
        assert engine.detected == [(1024, 1024, 3)]
        thumb = cv2.resize(np.repeat(draw(LINES)[:, :, None], 3, axis=2), (819, 1024),
                           interpolation=cv2.INTER_AREA)
        assert np.array_equal(engine.image[:, :819], thumb)
        assert (engine.image[:, 819:] == PAPER).all()

    def test_engines_are_shared_across_pages(self):
        factory = Factory()
        cache = OcrEngineCache(factory=factory)
        for number in (1, 2, 3):
            orient_page(page_image(draw(LINES), number=number), cache)
        assert len(factory.built) == 1

    def test_the_page_is_not_changed(self):
        page = page_image(draw(LINES))
        before = page.pixels.copy()
        orient_page(page, OcrEngineCache(factory=Factory()))
        assert np.array_equal(page.pixels, before)

    def test_an_ocr_failure_reaches_the_caller(self):
        from deid_lab.redaction.ocr_pii import OCRFailed

        class Failing(FakeEngine):
            def recognize_crops(self, crops):
                raise OCRFailed("boom")

        cache = OcrEngineCache(factory=lambda **kw: Failing(Factory().reads))
        with pytest.raises(OCRFailed):
            orient_page(page_image(draw(LINES)), cache)


class TestTheRecord:
    def test_as_row(self):
        result, _engine = run(draw(LINES), 90)
        row = result.as_row()
        seconds = row.pop("orientation_seconds")
        assert row == {
            "page_number": 1, "rotation": 90, "state": "text", "margin": 0.902,
            "flagged": False, "reason": "", "vertical_fraction": 1.0,
            "text_regions": 10, "boxes_recognised": 8, "candidates_scored": "90;270",
            "orientation_scores": "90:81.6;270:8.0", "early_exit": False,
            "first_candidate_confidence": 0.85, "scan_rotations": "90",
        }
        assert isinstance(seconds, float) and 0 <= seconds < 5

    def test_as_row_with_nothing_decided(self):
        result, _engine = run(draw([]))
        row = result.as_row()
        assert row["rotation"] == "" and row["margin"] == ""
        assert row["vertical_fraction"] == "" and row["first_candidate_confidence"] == ""
        assert row["candidates_scored"] == "" and row["orientation_scores"] == ""
        assert row["scan_rotations"] == "0"

    def test_frozen(self):
        result, _engine = run(draw(LINES))
        with pytest.raises(dataclasses.FrozenInstanceError):
            result.rotation = 180

    def test_first_candidate_confidence_is_character_weighted(self):
        result, _engine = run(draw(WEAK), 0)
        # First candidate 0: three readings of 12 chars at 0.85, five of 1 at 0.2.
        assert result.first_candidate_confidence == pytest.approx(
            (3 * 12 * 0.85 + 5 * 0.2) / (3 * 12 + 5))
        assert result.early_exit is False

    def test_the_constants(self):
        assert (orient.THUMB_SIDE, orient.MIN_REGIONS, orient.BOXES_RECOGNISED,
                orient.FLAG_MARGIN, orient.SHAPE_BAND, orient.ELONGATION) == (
            1024, 3, 8, 0.6, (0.35, 0.65), 1.3)


class TestUprightPixels:
    @pytest.mark.parametrize("rotation", ALL)
    def test_undoes_a_clockwise_turn(self, rotation):
        upright = draw(LINES)
        assert np.array_equal(upright_pixels(turned(upright, rotation), rotation), upright)

    def test_ninety_is_counter_clockwise(self):
        a = np.arange(6).reshape(2, 3)
        assert upright_pixels(a, 90).tolist() == [[2, 5], [1, 4], [0, 3]]

    @pytest.mark.parametrize("bad", [45, -90, 360, "90", None])
    def test_other_angles_are_refused(self, bad):
        with pytest.raises(ValueError):
            upright_pixels(np.zeros((2, 2)), bad)


# ─────────────────────────────────────────────────────────── early exit ──
#: Two notched lines and one plain bar: two "up" readings and one "junk".
TWO_AND_ONE = [(60, 60, 300, 24, True), (60, 140, 300, 24, True), (60, 220, 300, 24, False)]


class TestEarlyExit:
    """3-4: stop after the first candidate when it reads confidently.

    Measured in planning: an exit at character-weighted confidence >= 0.9
    over >= 20 characters took 81 of 96 text pages early, none wrongly, and
    cut orientation from 4.04 to 3.30 s/page. Only in two-candidate mode: a
    weak shape always scores all four.
    """

    def test_a_confident_first_candidate_stops_there(self):
        result, engine = run(draw(LINES), 0, up=("UPRIGHTTEXT1", 0.95))
        assert len(engine.batches) == 1
        assert result.early_exit is True
        assert result.rotation == 0 and result.candidates_scored == (0,)
        assert result.orientation_scores == {0: pytest.approx(8 * 12 * 0.95)}
        assert result.margin is None
        assert not result.flagged and result.reason == ""
        assert result.scan_rotations == (0,)
        assert result.first_candidate_confidence == pytest.approx(0.95)

    def test_sideways_pages_exit_on_ninety(self):
        result, engine = run(draw(LINES), 90, up=("UPRIGHTTEXT1", 0.95))
        assert len(engine.batches) == 1
        assert result.early_exit and result.rotation == 90
        assert result.candidates_scored == (90,)

    def test_exactly_the_threshold_exits(self):
        result, engine = run(draw(LINES[:3]), 0, up=("ABCDEFGHIJ", 0.9))
        assert result.first_candidate_confidence == 0.9 == orient.EARLY_EXIT_CONFIDENCE
        assert result.early_exit and len(engine.batches) == 1

    def test_just_below_the_threshold_scores_both(self):
        result, engine = run(draw(LINES), 0, up=("UPRIGHTTEXT1", 0.89))
        assert len(engine.batches) == 2
        assert result.early_exit is False
        assert result.candidates_scored == (0, 180)
        assert result.margin == pytest.approx(margin_of(result))

    def test_nineteen_characters_are_not_enough(self):
        result, engine = run(draw(TWO_AND_ONE), 0, up=("ABCDEFGHI", 0.95), junk=("x", 0.95))
        assert result.first_candidate_confidence == pytest.approx(0.95)
        assert len(engine.batches) == 2 and result.early_exit is False

    def test_twenty_are(self):
        result, engine = run(draw(TWO_AND_ONE), 0, up=("ABCDEFGHI", 0.95), junk=("xy", 0.95))
        assert orient.EARLY_EXIT_MIN_CHARS == 20
        assert len(engine.batches) == 1 and result.early_exit is True

    def test_the_confidence_is_weighted_by_characters(self):
        """24 characters at 0.95 and one at 0.2: weighted 0.92, plain mean 0.70."""
        result, engine = run(draw(TWO_AND_ONE), 0, up=("ABCDEFGHIJKL", 0.95), junk=("x", 0.2))
        assert result.first_candidate_confidence == pytest.approx((24 * 0.95 + 0.2) / 25)
        assert result.early_exit and len(engine.batches) == 1

    def test_an_upside_down_page_reads_badly_first_and_scores_both(self):
        result, engine = run(draw(LINES), 180, up=("UPRIGHTTEXT1", 0.95))
        assert len(engine.batches) == 2
        assert result.early_exit is False and result.rotation == 180

    @pytest.mark.parametrize("rotation", ALL)
    def test_never_with_a_weak_shape(self, rotation):
        result, engine = run(draw(WEAK), rotation, up=("UPRIGHTTEXT1", 0.99),
                             junk=("JUNKJUNK", 0.99))
        assert len(engine.batches) == 4
        assert result.early_exit is False and result.reason == "weak_shape"
        assert result.candidates_scored == ALL

    def test_never_without_an_elongated_region(self):
        result, engine = run(draw(SQUARES), 0, junk=("JUNKJUNKJUNK", 0.99))
        assert result.vertical_fraction is None
        assert len(engine.batches) == 4 and result.early_exit is False

    def test_as_row_after_an_exit(self):
        result, _engine = run(draw(LINES), 0, up=("UPRIGHTTEXT1", 0.95))
        row = result.as_row()
        assert row["early_exit"] is True and row["margin"] == ""
        assert row["candidates_scored"] == "0" and row["orientation_scores"] == "0:91.2"
        assert row["scan_rotations"] == "0" and row["first_candidate_confidence"] == 0.95

    def test_the_constants(self):
        assert (orient.EARLY_EXIT_CONFIDENCE, orient.EARLY_EXIT_MIN_CHARS) == (0.9, 20)
