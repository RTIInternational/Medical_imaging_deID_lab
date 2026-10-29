"""``pdf/page_images.py`` -- a review image of each page worth a look.

PDF pipeline, Phase 5-9. No PaddleOCR, no GLiNER: synthetic pixels and
image-scan rows built by hand. These images show detected PHI, so the tests
care as much about *where* a file goes and *what it is called* as about what
is drawn: a page that needs no look gets no file, the name is the document's
number and the page's, never an identity or detected text, the folder is the
run's, inside the review folder and never inside a git checkout, and no
detected text is drawn -- only the PII label.

DICOM's drawing code is shared and must not change: its defaults and a pixel
hash of its output on a fixed input are pinned here.
"""
from __future__ import annotations

import hashlib
import inspect
import pathlib
import re
import shutil

import cv2
import numpy as np
import pytest

from deid_lab.pdf import page_images
from deid_lab.pdf.image_scan import IMAGE_SCAN_COLUMNS
from deid_lab.pdf.page_images import MAX_SIDE, PageImageFile, write_page_image
from deid_lab.triage.render import COLOR_PII, COLOR_TEXT, BoxAnnotation, annotate_frame
from deid_lab.utils.output_guard import OutputInsideRepositoryError
from deid_lab.utils.run_stamp import RUN_ID_RE, new_run_id, stamped

PKG_ROOT = pathlib.Path(__file__).resolve().parents[1]
WHITE = 250
INK = 40

#: The name and the text a finding carries -- PHI. Neither may reach a path
#: or a pixel.
IDENTITY = "Fairbanks_labs_2019.pdf"
DETECTED = "Maria Fairbanks"


# ───────────────────────────────────────────────────────────── fixtures ──
def page(height=400, width=300, *, grey=False):
    """A white page with three dark lines of 'text' near the top."""
    pixels = np.full((height, width), WHITE, dtype=np.uint8)
    for top in (20, 50, 80):
        pixels[top:top + 12, 20:min(width - 20, 200)] = INK
    if grey:
        return pixels
    return cv2.cvtColor(pixels, cv2.COLOR_GRAY2BGR)


def row(box_number, px, *, label="NAME", page_number=1, rotation=0, rotations_read="0",
        readings_merged=1, text=DETECTED, matched="Maria"):
    """One image-scan row (every IMAGE_SCAN_COLUMNS key), plus the tool's
    ``document`` column, for a finding on *box_number* at pixels *px*."""
    found = {column: None for column in IMAGE_SCAN_COLUMNS}
    found.update(page_number=page_number, box_number=box_number, text=text, confidence=0.97,
                 rotation=rotation, rotations_read=rotations_read,
                 readings_merged=readings_merged, dpi=200,
                 px_x0=px[0], px_y0=px[1], px_x1=px[2], px_y1=px[3],
                 x0=1.0, y0=2.0, x1=3.0, y1=4.0, gliner="ran", label=label,
                 matched=matched, start=0, end=len(matched), source="pattern")
    found["document"] = IDENTITY
    return found


@pytest.fixture
def review(tmp_path):
    return tmp_path / "review"


@pytest.fixture
def run_id():
    return new_run_id()


@pytest.fixture
def inside_checkout():
    """A review folder inside this checkout. Removed afterwards should a
    broken guard have written into it, so one failure is not the next test's."""
    inside = PKG_ROOT / "tests" / "page_images_out"
    assert not inside.exists(), f"{inside} is left over from an earlier run"
    yield inside
    if inside.exists():
        shutil.rmtree(inside)


def write(review, run_id, rows, *, pixels=None, doc_index=3, page_number=1, flagged=False,
          first_rotation=0, **kwargs):
    return write_page_image(page() if pixels is None else pixels, rows, review_dir=review,
                            run_id=run_id, doc_index=doc_index, page_number=page_number,
                            flagged=flagged, first_rotation=first_rotation, **kwargs)


def read_png(path) -> np.ndarray:
    return cv2.imdecode(np.fromfile(str(path), dtype=np.uint8), cv2.IMREAD_COLOR)


def band_height(image: np.ndarray, pixels: np.ndarray) -> int:
    """The header band is what sits above the page: image height - page height."""
    return image.shape[0] - pixels.shape[0]


def has_colour(region: np.ndarray, colour) -> bool:
    return bool(np.all(region.reshape(-1, 3) == np.array(colour, dtype=np.uint8),
                       axis=1).any())


# ─────────────────────────────────────────────────── which pages get one ──
class TestWhichPages:
    def test_an_unflagged_page_with_no_finding_gets_no_file(self, review, run_id):
        assert write(review, run_id, []) is None
        assert not review.exists(), "nothing is created for a page that needs no look"

    def test_rows_without_a_finding_are_not_findings(self, review, run_id):
        """``detect_all_text`` adds a row per box with no finding: label None."""
        assert write(review, run_id, [row(1, (20, 20, 200, 32), label=None)]) is None
        assert write(review, run_id, [row(1, (20, 20, 200, 32), label="")]) is None
        assert not review.exists()

    def test_a_page_with_a_finding_gets_one(self, review, run_id):
        written = write(review, run_id, [row(1, (20, 20, 200, 32))])
        assert isinstance(written, PageImageFile)
        assert written.path.is_file() and written.boxes == 1

    def test_a_flagged_page_with_no_finding_gets_one(self, review, run_id):
        """Orientation was unsure: a person checks the page, findings or not."""
        written = write(review, run_id, [], flagged=True)
        assert written is not None and written.path.is_file() and written.boxes == 0

    def test_rows_of_another_page_are_refused(self, review, run_id):
        with pytest.raises(ValueError, match="page 2"):
            write(review, run_id, [row(1, (20, 20, 200, 32), page_number=2)])
        assert not review.exists()

    def test_an_ink_no_text_page_gets_one(self, review, run_id):
        """Decided 2026-10-28: ink and no text read (a photo, a signature, a
        stamp) is a page a person must look at -- it gets an image."""
        written = write(review, run_id, [], ink_no_text=True)
        assert written is not None and written.path.is_file() and written.boxes == 0
        assert "ink" in page_images._header_lines(
            doc_index=3, page_number=1, flagged=False, first=0, other=0, amber=0, scale=1.0,
            ink_no_text=True, detect_all_text=False)[0]


# ──────────────────────────────────────────── detect_all_text, in amber ──
class TestBoxesWithoutAFinding:
    """Decided 2026-10-28: with ``detect_all_text``, a box read with no finding
    is drawn in amber -- distinct from a finding (red) and another rotation's
    reading (dashed blue) -- and the legend counts them. Without it, nothing
    of such a row is drawn."""

    def _rows(self):
        return [row(1, (40, 300, 160, 340)),
                row(2, (40, 200, 160, 240), label=None, matched="")]

    def test_drawn_in_amber_with_detect_all_text(self, review, run_id):
        pixels = page()
        written = write(review, run_id, self._rows(), pixels=pixels, detect_all_text=True)
        assert (written.boxes, written.text_boxes) == (1, 1)
        image = read_png(written.path)
        top = band_height(image, pixels)
        assert tuple(image[top + 220, 40]) == COLOR_TEXT           # the amber box's edge
        assert tuple(image[top + 320, 40]) == COLOR_PII            # the finding's, red

    def test_not_drawn_without_it(self, review, run_id):
        pixels = page()
        written = write(review / "a", run_id, self._rows(), pixels=pixels)
        alone = write(review / "b", run_id, self._rows()[:1], pixels=pixels)
        assert written.text_boxes == 0
        assert written.path.read_bytes() == alone.path.read_bytes()
        image = read_png(written.path)
        top = band_height(image, pixels)
        assert not has_colour(image[top:], COLOR_TEXT)

    def test_the_legend_counts_them(self):
        lines = page_images._header_lines(doc_index=3, page_number=1, flagged=False, first=1,
                                          other=0, amber=2, scale=1.0, ink_no_text=False,
                                          detect_all_text=True)
        assert any("2 read with no finding (amber)" in line for line in lines)
        off = page_images._header_lines(doc_index=3, page_number=1, flagged=False, first=1,
                                        other=0, amber=0, scale=1.0, ink_no_text=False,
                                        detect_all_text=False)
        assert not any("amber" in line for line in off)

    def test_alone_they_give_no_image(self, review, run_id):
        """A page whose only boxes have no finding needs no look by that alone."""
        assert write(review, run_id, self._rows()[1:], detect_all_text=True) is None


# ──────────────────────────────────────────────────── where, and its name ──
class TestWhereAndName:
    def test_the_name_is_the_document_number_and_the_page(self, review, run_id):
        written = write(review, run_id, [row(1, (20, 20, 200, 32), page_number=7)],
                        doc_index=12, page_number=7)
        assert written.path.name == "12_p7.png"

    def test_numpy_integers_are_numbers(self, review, run_id):
        written = write(review, run_id, [row(1, (20, 20, 200, 32), page_number=2)],
                        doc_index=np.int64(5), page_number=np.int32(2))
        assert written.path.name == "5_p2.png"

    def test_the_name_carries_no_identity_and_no_text(self, review, run_id):
        written = write(review, run_id, [row(1, (20, 20, 200, 32))])
        for part in written.path.relative_to(review).parts:
            for secret in (IDENTITY, pathlib.Path(IDENTITY).stem, "Fairbanks", "Maria",
                           DETECTED):
                assert secret not in part
        assert [p.name for p in written.path.parent.iterdir()] == ["3_p1.png"]

    def test_the_folder_is_the_runs_inside_the_review_folder(self, review, run_id):
        written = write(review, run_id, [row(1, (20, 20, 200, 32))])
        assert written.path.parent == (review / stamped(run_id, "page_images")).resolve()
        assert RUN_ID_RE.match(written.path.parent.name).group(1) == run_id

    def test_two_runs_do_not_share_a_folder(self, review):
        first = write(review, new_run_id(), [row(1, (20, 20, 200, 32))])
        second = write(review, new_run_id(), [row(1, (20, 20, 200, 32))])
        assert first.path.parent != second.path.parent
        assert first.path.is_file() and second.path.is_file()

    @pytest.mark.parametrize("bad", ["", "run1", "../x", "20260927_143005_a1b2c3d4/..",
                                     "x20260927_143005_a1b2c3d4", None])
    def test_a_run_id_not_minted_by_new_run_id_is_refused(self, review, bad):
        with pytest.raises(ValueError, match="run_id"):
            write(review, bad, [row(1, (20, 20, 200, 32))])
        assert not review.exists()

    @pytest.mark.parametrize("field, bad", [("doc_index", 0), ("doc_index", "3"),
                                            ("doc_index", IDENTITY), ("doc_index", True),
                                            ("page_number", 0), ("page_number", 1.0)])
    def test_numbers_must_be_whole_and_positive(self, review, run_id, field, bad):
        """The name is built from these two, so neither may be anything else."""
        kwargs = {"doc_index": 3, "page_number": 1, field: bad}
        with pytest.raises(ValueError):
            write(review, run_id, [row(1, (20, 20, 200, 32))], **kwargs)
        assert not review.exists()

    def test_inside_a_git_checkout_is_refused(self, run_id, inside_checkout):
        with pytest.raises(OutputInsideRepositoryError):
            write(inside_checkout, run_id, [row(1, (20, 20, 200, 32))])
        assert not inside_checkout.exists()

    def test_a_relative_review_folder_is_resolved_before_the_check(self, run_id,
                                                                   monkeypatch,
                                                                   inside_checkout):
        """Defect #25: the walk for ``.git`` must start from the resolved path."""
        monkeypatch.chdir(inside_checkout.parent)
        with pytest.raises(OutputInsideRepositoryError):
            write(pathlib.Path(inside_checkout.name), run_id, [row(1, (20, 20, 200, 32))])
        assert not inside_checkout.exists()


# ──────────────────────────────────────────────── overwrite, determinism ──
class TestDeterministic:
    def test_the_same_input_gives_the_same_bytes(self, review, run_id):
        rows = [row(1, (20, 20, 200, 32)), row(2, (20, 50, 200, 62), label="DATE")]
        first = write(review, run_id, rows).path.read_bytes()
        again = write(review, run_id, list(reversed(rows))).path.read_bytes()
        other = write(review / "elsewhere", run_id, rows).path.read_bytes()
        assert first == again == other

    def test_writing_again_replaces_the_file(self, review, run_id):
        one = write(review, run_id, [row(1, (20, 20, 200, 32))])
        before = one.path.read_bytes()
        two = write(review, run_id, [row(1, (20, 50, 200, 62))])
        assert two.path == one.path
        assert two.path.read_bytes() != before
        assert [p.name for p in two.path.parent.iterdir()] == ["3_p1.png"], \
            "no second copy and no temporary file left behind"


# ─────────────────────────────────────────────────────── what is drawn ──
class TestDrawing:
    def test_the_box_is_drawn_where_the_row_says_in_red(self, review, run_id):
        pixels = page()
        written = write(review, run_id, [row(1, (40, 200, 160, 240))], pixels=pixels)
        image = read_png(written.path)
        top = band_height(image, pixels)
        assert top > 0
        assert tuple(image[top + 220, 40]) == COLOR_PII            # left edge
        assert tuple(image[top + 220, 160]) == COLOR_PII           # right edge
        assert tuple(image[top + 220, 100]) == (WHITE,) * 3        # inside: untouched

    def test_the_page_outside_the_boxes_is_untouched(self, review, run_id):
        """And so DICOM's header -- "would be redacted" -- never lands on it."""
        pixels = page()
        written = write(review, run_id, [row(1, (40, 300, 160, 340))], pixels=pixels)
        image = read_png(written.path)
        top = band_height(image, pixels)
        assert np.array_equal(image[top:top + 250], pixels[:250])

    def test_the_header_is_the_reviews_own(self, review, run_id):
        """The band holds the review's header and its legend, and nothing else.

        ``annotate_frame`` writes "N would be redacted (red) ..." unless it is
        given a header -- right for DICOM, wrong for a review that redacts
        nothing. The band is exactly what the review's header drawing makes
        alone."""
        pixels = page()
        rows = [row(1, (40, 300, 160, 340)), row(2, (40, 350, 160, 380), rotation=180,
                                                 rotations_read="180")]
        written = write(review, run_id, rows, pixels=pixels, flagged=True)
        image = read_png(written.path)
        top = band_height(image, pixels)
        alone = page_images._header_band(
            pixels.shape[1], pixels.shape[0], doc_index=3, page_number=1, flagged=True,
            first=1, other=1, amber=0, scale=1.0, ink_no_text=False, detect_all_text=False)
        assert alone.shape[0] == top
        assert np.array_equal(image[:top], alone)

    def test_annotate_frame_draws_the_review_header_itself(self, review, run_id, monkeypatch):
        """No band painted over DICOM's header (the 5-9 workaround): the
        header text is annotate_frame's own argument, titled "review"."""
        calls = []
        real = page_images.annotate_frame

        def spy(display, annotations, **kwargs):
            calls.append(kwargs)
            return real(display, annotations, **kwargs)

        monkeypatch.setattr(page_images, "annotate_frame", spy)
        write(review, run_id, [row(1, (40, 300, 160, 340))], flagged=True)
        assert len(calls) == 1
        header = calls[0]["header"]
        assert header.startswith("review  |  document 3, page 1")
        assert "redacted" not in header and calls[0]["label_text"] is False

    @pytest.mark.parametrize("shape", [(30, 30), (60, 1400), (2200, 1700), (3000, 400),
                                       (400, 3000)])
    def test_annotate_frames_header_always_fits_in_the_band(self, review, run_id, shape):
        """Whatever the page's shape, the band covers annotate_frame's header:
        the page's own pixels, away from any box, are unchanged."""
        pixels = np.full(shape + (3,), WHITE, dtype=np.uint8)
        h, w = shape
        box = (w - 12, h - 6, w - 2, h - 1)
        written = write(review, run_id, [row(1, box)], pixels=pixels)
        image = read_png(written.path)
        top = band_height(image, pixels)
        keep = max(1, h // 2 - 10)
        assert np.array_equal(image[top:top + keep, : max(1, w // 2 - 10)],
                              pixels[:keep, : max(1, w // 2 - 10)])

    def test_the_label_is_drawn_and_the_detected_text_is_not(self, review, run_id):
        """Two pages whose rows differ only in the text read are byte-identical;
        a different label is not."""
        px = (40, 200, 160, 240)
        one = write(review / "a", run_id, [row(1, px, text="Maria Fairbanks",
                                               matched="Maria Fairbanks")])
        two = write(review / "b", run_id, [row(1, px, text="Jo", matched="Jo")])
        three = write(review / "c", run_id, [row(1, px, text="Jo", matched="Jo",
                                                 label="PHONE")])
        assert one.path.read_bytes() == two.path.read_bytes()
        assert one.path.read_bytes() != three.path.read_bytes()

    def test_a_grey_page_is_drawn_in_colour(self, review, run_id):
        pixels = page(grey=True)
        written = write(review, run_id, [row(1, (40, 200, 160, 240))], pixels=pixels)
        image = read_png(written.path)
        assert image.shape[1] == pixels.shape[1] and image.ndim == 3

    def test_a_box_off_the_page_is_clamped(self, review, run_id):
        written = write(review, run_id, [row(1, (-5.0, -3.5, 400.2, 500.9))])
        assert written.boxes == 1 and written.path.is_file()

    def test_coordinates_read_back_from_a_csv_are_accepted(self, review, run_id):
        """The rows may come back from ``image_scan.csv``: every value a string."""
        as_text = {k: ("" if v is None else str(v))
                   for k, v in row(1, (40.0, 200.5, 160.25, 240.0)).items()}
        direct = write(review / "a", run_id, [row(1, (40.0, 200.5, 160.25, 240.0))])
        text = write(review / "b", run_id, [as_text])
        assert direct.path.read_bytes() == text.path.read_bytes()


# ──────────────────────────────────────────── two rotations, one reading ──
class TestRotations:
    """Decided 2026-10-26: a confidently wrong orientation is still read at
    both rotations, so a box found only at another rotation than the first
    is drawn differently (dashed, blue) and the legend says so."""

    def _colours(self, written, pixels, px):
        image = read_png(written.path)
        top = band_height(image, pixels)
        x0, y0, x1, y1 = px
        edge = image[top + y0 - 1:top + y0 + 2, x0:x1 + 1]
        return (has_colour(edge, COLOR_PII),
                has_colour(edge, page_images._OTHER_ROTATION_COLOR))

    def test_a_box_found_only_at_another_rotation_is_marked(self, review, run_id):
        pixels = page()
        px = (40, 200, 160, 240)
        written = write(review, run_id, [row(1, px, rotation=180, rotations_read="180")],
                        pixels=pixels, flagged=True, first_rotation=0)
        assert (written.boxes, written.other_rotation_boxes) == (1, 1)
        assert self._colours(written, pixels, px) == (False, True)

    def test_a_box_found_at_the_first_rotation_is_not(self, review, run_id):
        pixels = page()
        px = (40, 200, 160, 240)
        written = write(review, run_id, [row(1, px, rotation=180, rotations_read="180")],
                        pixels=pixels, flagged=True, first_rotation=180)
        assert (written.boxes, written.other_rotation_boxes) == (1, 0)
        assert self._colours(written, pixels, px) == (True, False)

    def test_the_other_rotation_is_drawn_dashed(self, review, run_id):
        """Not only another colour: a gap along the edge, for a colour-blind eye
        and a grey print."""
        pixels = page()
        px = (40, 200, 260, 240)
        written = write(review, run_id, [row(1, px, rotation=90, rotations_read="90")],
                        pixels=pixels, flagged=True)
        image = read_png(written.path)
        top = band_height(image, pixels)
        edge = image[top + 200, 40:261]
        other = np.all(edge == np.array(page_images._OTHER_ROTATION_COLOR, np.uint8), axis=1)
        assert other.any() and not other.all()

    def test_a_merged_reading_is_drawn_once(self, review, run_id):
        """Read at 0 and 180 and merged into one box -- it was found at the
        first rotation, so it is one solid box, not a solid and a dashed one;
        its two findings (one per reading) are one box with both labels."""
        pixels = page()
        px = (40, 200, 160, 240)
        rows = [row(1, px, rotation=180, rotations_read="0;180", readings_merged=2,
                    matched="Maria"),
                row(1, px, rotation=180, rotations_read="0;180", readings_merged=2,
                    matched="Mar1a", label="NAME"),
                row(1, px, rotation=180, rotations_read="0;180", readings_merged=2,
                    matched="12/03/1961", label="DATE")]
        written = write(review, run_id, rows, pixels=pixels, flagged=True,
                        first_rotation=0)
        assert (written.boxes, written.other_rotation_boxes) == (1, 0)
        assert self._colours(written, pixels, px) == (True, False)

    def test_rotations_read_as_an_int_or_a_tuple(self, review, run_id):
        px = (40, 200, 160, 240)
        a = write(review / "a", run_id, [row(1, px, rotations_read="90")], flagged=True)
        b = write(review / "b", run_id, [row(1, px, rotations_read=90)], flagged=True)
        c = write(review / "c", run_id, [row(1, px, rotations_read=(90,))], flagged=True)
        assert a.other_rotation_boxes == b.other_rotation_boxes == c.other_rotation_boxes == 1
        assert a.path.read_bytes() == b.path.read_bytes() == c.path.read_bytes()

    def test_first_rotation_must_be_a_right_angle(self, review, run_id):
        with pytest.raises(ValueError, match="first_rotation"):
            write(review, run_id, [row(1, (40, 200, 160, 240))], first_rotation=45)


# ───────────────────────────────────────────────────────────── the cap ──
class TestCap:
    def test_a_large_page_is_downscaled_to_the_cap(self, review, run_id):
        pixels = np.full((5000, 3000, 3), WHITE, dtype=np.uint8)
        written = write(review, run_id, [row(1, (1000, 4000, 2000, 4400))], pixels=pixels)
        image = read_png(written.path)
        assert written.scale == pytest.approx(MAX_SIDE / 5000)
        assert written.downscaled
        assert image.shape[1] == 2400
        assert image.shape[0] - page_images._band_height(2400, 4000) == MAX_SIDE

    def test_the_box_is_scaled_with_the_page(self, review, run_id):
        pixels = np.full((800, 600, 3), WHITE, dtype=np.uint8)
        written = write(review, run_id, [row(1, (100, 400, 500, 600))], pixels=pixels,
                        max_side=400)
        image = read_png(written.path)
        top = image.shape[0] - 400
        assert written.scale == 0.5
        assert tuple(image[top + 250, 50]) == COLOR_PII            # x 100 -> 50, y 500 -> 250

    def test_a_page_within_the_cap_is_not_scaled(self, review, run_id):
        pixels = page()
        written = write(review, run_id, [row(1, (40, 200, 160, 240))], pixels=pixels)
        assert written.scale == 1.0 and not written.downscaled
        assert read_png(written.path).shape[1] == pixels.shape[1]

    def test_the_default_cap(self):
        assert MAX_SIDE == 4000
        assert inspect.signature(write_page_image).parameters["max_side"].default == MAX_SIDE


# ───────────────────────────────────────────── DICOM's drawing, unchanged ──
class TestDicomsDrawingIsUnchanged:
    """``annotate_frame`` is shared with the DICOM triage. The page images
    call it and must not change it: its defaults, and its output on a fixed
    input, pinned."""

    @staticmethod
    def _fixed():
        display = np.full((120, 220, 3), 200, dtype=np.uint8)
        display[30:50, 10:120] = 30
        boxes = [BoxAnnotation(x=10, y=30, width=110, height=20, text="JOHN SMITH",
                               pii_type="NAME"),
                 BoxAnnotation(x=10, y=70, width=60, height=14, text="1996")]
        return display, boxes

    def test_the_defaults(self):
        params = inspect.signature(annotate_frame).parameters
        assert params["title"].default == ""
        assert params["label_text"].default is True
        assert params["max_label_chars"].default == 28
        assert params["header"].default is None
        assert params["header"].kind is inspect.Parameter.KEYWORD_ONLY
        assert list(params) == ["display", "annotations", "title", "label_text",
                                "max_label_chars", "header"]

    def test_the_header_argument_replaces_dicoms_wording(self):
        """Decided 2026-10-28: an optional header text, for the page images'
        "review" -- DICOM, which never passes it, draws exactly as before."""
        display, boxes = self._fixed()
        default = annotate_frame(display, boxes)
        given = annotate_frame(display, boxes, header="review  |  document 1, page 1")
        assert not np.array_equal(default, given)
        assert np.array_equal(given, annotate_frame(display, boxes, title="grp  a.dcm",
                                                    header="review  |  document 1, page 1"))
        assert np.array_equal(default, annotate_frame(display, boxes, header=None))
        # outside the header's plate the two are the same drawing
        assert np.array_equal(default[60:], given[60:])

    def test_the_default_call_is_the_explicit_one(self):
        """Version-independent: a changed default changes the default call."""
        display, boxes = self._fixed()
        assert np.array_equal(annotate_frame(display, boxes),
                              annotate_frame(display, boxes, title="", label_text=True,
                                             max_label_chars=28))

    #: sha256 of the three calls DICOM makes, on :meth:`_fixed`, recorded
    #: with OpenCV 4.11.0 before the page images existed.
    PINNED = {
        "4.11.0": {
            "default": "d06b82b16113e82f85a2f58e6f19da062f6d1f8cab95c268fe2d03299197f7cc",
            "titled": "a7e2364e66da6c9c05882754c7c7d591ddbf8bf28eede708edda6644ff545eb8",
            "plain": "e56926b1de60de2ec88ab6b39545395884909ee1b7426dec7d7134bd981e71ea",
        },
    }

    def test_the_output_on_a_fixed_input(self):
        pinned = self.PINNED.get(cv2.__version__)
        if pinned is None:
            pytest.skip(f"pixel hashes recorded for OpenCV {sorted(self.PINNED)}, "
                        f"not {cv2.__version__}")
        display, boxes = self._fixed()
        got = {
            "default": annotate_frame(display, boxes),
            "titled": annotate_frame(display, boxes, title="grp  a.dcm  frame 0"),
            "plain": annotate_frame(display, boxes, title="grp  a.dcm  frame 0",
                                    label_text=False),
        }
        assert {k: hashlib.sha256(v.tobytes()).hexdigest() for k, v in got.items()} == pinned


# ────────────────────────────────────────────────────────────── the logs ──
class TestLogs:
    def test_logs_carry_counts_only(self, review, run_id, caplog):
        caplog.set_level("DEBUG", logger="deid_lab.pdf.page_images")
        write(review, run_id, [row(1, (40, 200, 160, 240))])
        text = caplog.text
        for secret in (IDENTITY, "Fairbanks", "Maria", str(review), run_id, "3_p1"):
            assert secret not in text
        assert re.search(r"\d", text) or text == ""
