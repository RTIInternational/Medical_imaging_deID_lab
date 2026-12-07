"""The tag-based-box path ``DICOMProcessor`` actually uses (Phase 5a).

``tests/test_tag_based_boxes.py`` covers that module's public surface --
``evaluate_rules``, ``draw_boxes``, ``box_audit_entries`` -- and covers it
well. It does not cover ``DICOMProcessor._apply_tag_based_boxes``, the 72-line
method that production calls, and before this file nothing did:
``grep -l bounding_box_rules tests/`` returned nothing.

That gap is how **bug #15** survived. ``evaluate_and_draw``'s docstring said
"this is the main entry point used by :class:`DICOMProcessor`" and
``DICOMProcessor`` never called it -- ``_apply_tag_based_boxes`` re-implements
its body inline. The inline copy called ``draw_boxes(pixel_array, matched)``
where ``evaluate_and_draw`` called ``draw_boxes(image, matched, dcm)``, so the
fill resolved with no photometric context. Bug #11's fix landed in the
well-tested function and never reached the one that runs.

**9c deleted ``evaluate_and_draw``**, and the arithmetic is the point: every
one of its five test references was a duplicate of something here, so the
function with twenty tests and no callers cost nothing to remove.

These tests are written against the processor's own entry points --
``process_bytes`` and ``process_file`` -- rather than by calling the private
method, because "the rules reach the pixels" is the property that was never
checked. Fill *values* are specified separately in
``TestFillResolvesInTheImagesOwnSpace``; everything here holds both before and
after 5a's fix.
"""
from __future__ import annotations

import io

import numpy as np
import pydicom
import pytest
from pydicom.uid import RLELossless

from conftest import build_processor, dataset_bytes, make_dataset, write_dataset
from deid_lab.types import (
    BoundingBoxRule,
    BoxMode,
    Coordinate,
    PredicateComparison,
)

# A box in the top-left corner, away from the centre so a test can assert that
# pixels *outside* it were left alone.
BOX = (0, 0, 8, 6)


def predicate(operator, tag, value=None) -> PredicateComparison:
    return PredicateComparison(operator=operator, tag_name=tag, value=value)


def rule(
    *,
    name="banner",
    tag="Modality",
    value="US",
    boxes=(BOX,),
    mode=BoxMode.FILLED,
    color=(255, 255, 255),
    thickness=2,
    conditions=None,
) -> BoundingBoxRule:
    """A rule matching ``make_dataset``'s default ``Modality = "US"``."""
    if conditions is None:
        conditions = [[predicate("equals", tag, value)]]
    return BoundingBoxRule(
        name=name,
        conditions=conditions,
        boxes=[Coordinate(x=x, y=y, width=w, height=h) for x, y, w, h in boxes],
        mode=mode,
        color=color,
        thickness=thickness,
    )


def processor(*rules, **kwargs):
    """A processor with OCR off, so tag-based boxes are the only pixel writer."""
    return build_processor(
        enable_ocr=False, bounding_box_rules=list(rules), **kwargs
    )


def read_back(payload: bytes):
    return pydicom.dcmread(io.BytesIO(payload), force=True)


def raw_pixels(ds, shape, dtype=np.uint16):
    """The stored bytes, unmasked.

    ``ds.pixel_array`` applies a ``BitsStored`` mask, which silently rescues an
    out-of-range value -- see ``TestFillResolvesInTheImagesOwnSpace``. These
    tests need what was actually written.
    """
    return np.frombuffer(ds.PixelData, dtype=dtype).reshape(shape)


# ───────────────────────────────────────────────────────────────────────────
# The rules reach the pixels at all
# ───────────────────────────────────────────────────────────────────────────
class TestRulesReachThePixels:
    def test_a_matching_rule_fills_its_box_and_leaves_the_rest(self):
        ds = make_dataset(rows=16, cols=16)
        audit, payload = processor(rule()).process_bytes(
            dataset_bytes(ds), "unit.dcm"
        )

        out = read_back(payload).pixel_array
        assert (out[0:6, 0:8] != 0).all(), "the box was not drawn"
        assert (out[8:, 8:] == 0).all(), "pixels outside the box changed"
        assert audit.success is True

    def test_process_file_draws_them_too(self, tmp_path):
        """Both entry points, because 0b found them diverging once already."""
        src = write_dataset(make_dataset(rows=16, cols=16), tmp_path / "in.dcm")
        dst = tmp_path / "out.dcm"

        processor(rule()).process_file(src, str(dst))

        out = pydicom.dcmread(str(dst), force=True).pixel_array
        assert (out[0:6, 0:8] != 0).all()

    def test_no_rules_at_all_leaves_pixels_untouched(self):
        ds = make_dataset(rows=16, cols=16)
        before = ds.pixel_array.copy()

        audit, payload = processor().process_bytes(dataset_bytes(ds), "unit.dcm")

        assert np.array_equal(read_back(payload).pixel_array, before)
        assert audit.tag_based_boxes_drawn == []

    def test_a_rule_that_does_not_match_draws_nothing(self):
        """Byte-compared against a no-rules run, not just pixel-compared.

        The method returns False when nothing matched, and that return value
        feeds ``tag_modified``, which decides whether the processor treats the
        pixels as already-decompressed and rewrites ``PixelData``. A mutation
        returning True leaves the pixels identical and still rewrites the
        file -- so a pixel comparison passes and the defect walks through.
        """
        ds = make_dataset(rows=16, cols=16)

        audit, payload = processor(
            rule(value="CT")
        ).process_bytes(dataset_bytes(ds), "unit.dcm")
        _baseline_audit, baseline = processor().process_bytes(
            dataset_bytes(ds), "unit.dcm"
        )

        assert payload == baseline, "a non-matching rule still rewrote the file"
        assert audit.tag_based_boxes_drawn == []

    def test_a_non_matching_rule_does_not_claim_the_pixels_are_raw(self):
        """Compressed input: the no-match return value has to be False.

        ``_apply_tag_based_boxes``' return feeds ``pixel_already_raw``, which
        tells ``_decompress_if_needed`` that ``PixelData`` already holds raw
        bytes. Claim that about a file nothing touched and the encapsulated
        bytes get relabelled as uncompressed instead of decoded -- a file that
        declares Explicit VR Little Endian and contains RLE fragments.

        Needs a genuinely compressed fixture: over an already-uncompressed
        file the flag changes nothing, so an uncompressed test passes either
        way. A mutation returning True survived until this existed.
        """
        arr = np.arange(256, dtype=np.uint8).reshape(16, 16)
        ds = make_dataset(rows=16, cols=16)
        ds.PixelData = arr.tobytes()
        ds.compress(RLELossless)

        _audit, payload = processor(rule(value="CT")).process_bytes(
            dataset_bytes(ds), "unit.dcm"
        )

        assert np.array_equal(read_back(payload).pixel_array, arr), (
            "pixel data did not survive a no-match run over compressed input"
        )

    def test_only_the_matching_rule_of_two_is_drawn(self):
        ds = make_dataset(rows=16, cols=16)

        audit, _ = processor(
            rule(name="hit"),
            rule(name="miss", value="CT", boxes=((10, 10, 4, 4),)),
        ).process_bytes(dataset_bytes(ds), "unit.dcm")

        assert [e["rule_name"] for e in audit.tag_based_boxes_drawn] == ["hit"]

    def test_a_predicate_less_rule_matches_every_file(self):
        """The Phase 6 hazard, pinned at the consumer rather than the engine.

        ``engine.py`` ends ``return len(rule.predicates) == 0``, so a rule with
        no conditions draws on everything. Phase 6 must make the parser reject
        these and the engine return False; this asserts the *current* reach, so
        that change cannot land without a failure here naming the consumer.
        """
        ds = make_dataset(rows=16, cols=16, extra={"Modality": "XA"})

        audit, _ = processor(
            rule(name="unconditional", conditions=[])
        ).process_bytes(dataset_bytes(ds), "unit.dcm")

        assert [e["rule_name"] for e in audit.tag_based_boxes_drawn] == [
            "unconditional"
        ]


# ───────────────────────────────────────────────────────────────────────────
# Every frame, whatever the layout
# ───────────────────────────────────────────────────────────────────────────
class TestFrameLayouts:
    def test_multi_frame_grayscale_gets_the_box_on_every_frame(self):
        ds = make_dataset(rows=16, cols=16, frames=4, frame_fill=lambda i: 10 + i)

        _audit, payload = processor(rule()).process_bytes(
            dataset_bytes(ds), "unit.dcm"
        )

        out = read_back(payload).pixel_array
        assert out.shape == (4, 16, 16)
        for frame in range(4):
            assert (out[frame, 0:6, 0:8] == 255).all(), f"frame {frame} missed"
            assert (out[frame, 8:, 8:] == 10 + frame).all(), "frame body changed"

    def test_multi_frame_rgb_is_four_dimensional_and_still_covered(self):
        """Also asserts what is *not* filled, which is the load-bearing half.

        If the 4-D check stops recognising a cine, the whole array goes to
        ``draw_boxes`` at once and ``result[0:6, 0:8]`` indexes *frames* and
        rows -- filling every frame's first eight rows end to end. That covers
        the box region, so a box-only assertion passes while the image is
        wrecked. A mutation proved it.
        """
        ds = make_dataset(rows=16, cols=16, frames=3, samples=3)

        _audit, payload = processor(rule()).process_bytes(
            dataset_bytes(ds), "unit.dcm"
        )

        out = read_back(payload).pixel_array
        assert out.shape == (3, 16, 16, 3)
        for frame in range(3):
            assert (out[frame, 0:6, 0:8, :] == 255).all(), f"frame {frame} missed"
            assert (out[frame, 0:6, 10:, :] == 0).all(), (
                f"frame {frame}: fill ran past the box's width"
            )
            assert (out[frame, 8:, :, :] == 0).all(), (
                f"frame {frame}: fill ran past the box's height"
            )

    def test_single_frame_rgb_is_three_dimensional_not_multi_frame(self):
        """``ndim == 3`` is multi-frame only when the last axis is not 3 or 4."""
        ds = make_dataset(rows=16, cols=16, samples=3)

        _audit, payload = processor(rule()).process_bytes(
            dataset_bytes(ds), "unit.dcm"
        )

        out = read_back(payload).pixel_array
        assert out.shape == (16, 16, 3)
        assert (out[0:6, 0:8, :] == 255).all()

    def test_a_file_with_no_pixel_data_is_left_alone(self):
        ds = make_dataset(rows=16, cols=16)
        del ds.PixelData

        audit, _payload = processor(rule()).process_bytes(
            dataset_bytes(ds), "unit.dcm"
        )

        assert audit.success is True
        assert audit.tag_based_boxes_drawn == []


# ───────────────────────────────────────────────────────────────────────────
# What lands in the audit
# ───────────────────────────────────────────────────────────────────────────
class TestTheAudit:
    def test_one_entry_per_box_with_geometry_and_colour(self):
        ds = make_dataset(rows=16, cols=16)

        audit, _ = processor(
            rule(name="two-box", boxes=((1, 2, 3, 4), (5, 6, 7, 8)),
                 color=(0, 0, 0))
        ).process_bytes(dataset_bytes(ds), "unit.dcm")

        assert audit.tag_based_boxes_drawn == [
            {"rule_name": "two-box", "mode": "filled",
             "x": 1, "y": 2, "width": 3, "height": 4, "color": [0, 0, 0]},
            {"rule_name": "two-box", "mode": "filled",
             "x": 5, "y": 6, "width": 7, "height": 8, "color": [0, 0, 0]},
        ]

    def test_entries_are_rule_major_then_box_order(self):
        """Two matching rules, two boxes each -- the only shape that pins order.

        With one rule, rule-major and box-major orderings are the same list, so
        a mutation swapping the two loops survives. This is the case that tells
        them apart, and ``audit/logger.py`` writes the list in order.
        """
        ds = make_dataset(rows=16, cols=16)

        audit, _ = processor(
            rule(name="first", boxes=((0, 0, 2, 2), (1, 1, 2, 2))),
            rule(name="second", tag="PatientID", value="PT001234",
                 boxes=((2, 2, 2, 2), (3, 3, 2, 2))),
        ).process_bytes(dataset_bytes(ds), "unit.dcm")

        assert [(e["rule_name"], e["x"]) for e in audit.tag_based_boxes_drawn] == [
            ("first", 0), ("first", 1), ("second", 2), ("second", 3),
        ]

    # 9c: removed. It asserted that ``dicom.py`` and
    # ``tag_based_boxes.py`` built the same seven-key dict, so that
    # 5a's collapse into ``box_audit_entries`` was provably not a
    # rewrite. The collapse landed; there is one builder now, and
    # ``evaluate_and_draw`` -- the other half of the comparison --
    # was deleted in this phase.

    def test_outline_mode_is_recorded_as_outline(self):
        ds = make_dataset(rows=16, cols=16)

        audit, _ = processor(
            rule(mode=BoxMode.OUTLINE, thickness=1)
        ).process_bytes(dataset_bytes(ds), "unit.dcm")

        assert [e["mode"] for e in audit.tag_based_boxes_drawn] == ["outline"]

    def test_a_failure_inside_the_step_is_absorbed_not_raised(self, monkeypatch):
        """The method swallows exceptions and returns False.

        Deliberate -- a malformed rule should not fail a de-identification run
        -- but it means a broken rule set is invisible except in the log, so the
        absorbing branch needs a test of its own.

        Patched on ``processors.dicom``, not on ``tag_based_boxes``: 5a moved
        that import to module scope, so the name the method calls is the one
        bound here. Patching the defining module would silently do nothing.
        """
        from deid_lab.processors import dicom as dicom_module

        def boom(*_args, **_kwargs):
            raise ValueError("bad rule")

        monkeypatch.setattr(dicom_module, "evaluate_rules", boom)
        ds = make_dataset(rows=16, cols=16)

        audit, _payload = processor(rule()).process_bytes(
            dataset_bytes(ds), "unit.dcm"
        )

        assert audit.success is True, "the run continued"
        assert audit.tag_based_boxes_drawn == []


# ───────────────────────────────────────────────────────────────────────────
# Bug #15 -- the fill must resolve in the image's own pixel space
# ───────────────────────────────────────────────────────────────────────────
class TestFillResolvesInTheImagesOwnSpace:
    """These are specifications, and they failed before 5a's fix.

    ``_apply_tag_based_boxes`` dropped the ``dcm`` argument, so every fill was
    resolved as if the image were MONOCHROME2 at full dtype width. Measured
    across (photometric x bit depth x requested colour), **11 of 18
    combinations wrote the wrong bytes**:

    * **MONOCHROME1 at every bit depth, both colours** -- six cases. 0 is
      white, so asking for white wrote ``dtype max`` and drew the box *black*,
      and asking for black drew it white. Polarity inverted.
    * **YBR, both colours.** White is ``(max, mid, mid)``; an
      all-channels-max fill is a coloured cast, not white. Ultrasound -- which
      is what tag-based banner rules exist for -- is routinely YBR.
      ⚠️ Revised 2026-12-07: pydicom's ``pixel_array`` hands back *RGB* for
      YBR, so the box is drawn on an RGB array and the file is written back
      labelled RGB. The ``(max, mid, mid)`` this test used to expect was
      salmon on that array. See ``test_ybr_write_back.py``.
    * **MONOCHROME2 with ``BitsStored`` narrower than ``BitsAllocated``**:
      65535 written into a 12-bit image, out of the declared range.

    Ten of the eleven are still wrong when read back. The exception is that
    last one, and only by arithmetic accident: ``65535 & 0x0FFF == 4095``,
    which is exactly the correct white, so pydicom's ``BitsStored`` mask
    rescues it. Relying on that would be unwise -- the mask is the reader's
    choice, not the format's -- and it does not extend to MONOCHROME1, where
    the correct white is 0 and the masked value is still ``2**n - 1``.

    These assert on the **stored bytes** via ``raw_pixels`` rather than on
    ``pixel_array``, so the mask cannot hide a wrong write.
    """

    def _mono(self, photometric, bits_stored, bits_allocated):
        dtype = np.uint16 if bits_allocated == 16 else np.uint8
        ds = make_dataset(rows=16, cols=16, dtype=dtype,
                          photometric=photometric)
        ds.BitsStored = bits_stored
        ds.HighBit = bits_stored - 1
        return ds, dtype

    @pytest.mark.parametrize(
        "photometric,bits_stored,bits_allocated,color,expected",
        [
            # MONOCHROME2: max is white. Never broken, pinned as the control.
            ("MONOCHROME2", 16, 16, (255, 255, 255), 65535),
            ("MONOCHROME2", 16, 16, (0, 0, 0), 0),
            ("MONOCHROME2", 12, 16, (255, 255, 255), 4095),
            ("MONOCHROME2", 8, 8, (255, 255, 255), 255),
            # MONOCHROME1 inverts: 0 is white. Every row here was wrong.
            ("MONOCHROME1", 16, 16, (255, 255, 255), 0),
            ("MONOCHROME1", 16, 16, (0, 0, 0), 65535),
            ("MONOCHROME1", 12, 16, (255, 255, 255), 0),
            ("MONOCHROME1", 12, 16, (0, 0, 0), 4095),
            ("MONOCHROME1", 8, 8, (255, 255, 255), 0),
            ("MONOCHROME1", 8, 8, (0, 0, 0), 255),
        ],
    )
    def test_monochrome_fill(
        self, photometric, bits_stored, bits_allocated, color, expected
    ):
        ds, dtype = self._mono(photometric, bits_stored, bits_allocated)

        _audit, payload = processor(rule(color=color)).process_bytes(
            dataset_bytes(ds), "unit.dcm"
        )

        written = raw_pixels(read_back(payload), (16, 16), dtype)
        assert written[0, 0] == expected, (
            f"{photometric}/{bits_stored} asked for {color}, "
            f"wrote {written[0, 0]}, expected {expected}"
        )

    @pytest.mark.parametrize(
        "photometric,color,expected",
        [
            ("RGB", (255, 255, 255), (255, 255, 255)),
            ("RGB", (0, 0, 0), (0, 0, 0)),
            # YBR decodes to RGB, is drawn on as RGB and written back as RGB:
            # white is all-channels-max *in that array*, not (max, mid, mid).
            ("YBR_FULL", (255, 255, 255), (255, 255, 255)),
            ("YBR_FULL", (0, 0, 0), (0, 0, 0)),
        ],
    )
    def test_colour_fill(self, photometric, color, expected):
        ds = make_dataset(rows=16, cols=16, samples=3,
                          photometric=photometric)

        _audit, payload = processor(rule(color=color)).process_bytes(
            dataset_bytes(ds), "unit.dcm"
        )

        out = read_back(payload)
        written = raw_pixels(out, (16, 16, 3), np.uint8)
        assert tuple(written[0, 0]) == expected, (
            f"{photometric} asked for {color}, wrote {tuple(written[0, 0])}, "
            f"expected {expected}"
        )
        assert out.PhotometricInterpretation == "RGB", "labelled as written"

    def test_undecodable_pixel_data_skips_the_step_rather_than_failing(self):
        """``YBR_FULL_422`` is chroma-subsampled, so full-size data is invalid.

        pydicom refuses to decode it, and the step absorbs that and moves on --
        the file still gets its header actions and the run still succeeds. This
        is also why 422 has no fill case above: a valid fixture needs
        two-thirds-size pixel data, which ``make_dataset`` does not build. The
        chroma arithmetic itself is covered in ``resolve_rgb``'s own tests.
        """
        ds = make_dataset(rows=16, cols=16, samples=3,
                          photometric="YBR_FULL_422")

        audit, _payload = processor(rule()).process_bytes(
            dataset_bytes(ds), "unit.dcm"
        )

        assert audit.success is True
        assert audit.tag_based_boxes_drawn == []

    def test_outline_mode_resolves_the_same_way(self):
        """``_outline_rect`` resolves through the same helper as ``_fill_rect``.

        Worth its own case: the two draw with different code -- slicing versus
        ``cv2.rectangle`` -- and only the fill path had a test.
        """
        ds, _ = self._mono("MONOCHROME1", 16, 16)

        _audit, payload = processor(
            rule(mode=BoxMode.OUTLINE, thickness=2, color=(255, 255, 255))
        ).process_bytes(dataset_bytes(ds), "unit.dcm")

        written = raw_pixels(read_back(payload), (16, 16), np.uint16)
        assert written[0, 0] == 0, "outline drew MONOCHROME1 white as max"

    def test_every_frame_of_a_cine_resolves_identically(self):
        """The multi-frame branch calls ``draw_boxes`` once per frame.

        So it has its own chance to drop the dataset, and a fix applied to the
        single-frame call alone would leave cines broken -- which is the shape
        bug #15 already had once.
        """
        ds = make_dataset(rows=16, cols=16, frames=3, dtype=np.uint16,
                          photometric="MONOCHROME1")

        _audit, payload = processor(
            rule(color=(255, 255, 255))
        ).process_bytes(dataset_bytes(ds), "unit.dcm")

        written = raw_pixels(read_back(payload), (3, 16, 16), np.uint16)
        assert (written[:, 0:6, 0:8] == 0).all(), "a frame kept the wrong fill"
