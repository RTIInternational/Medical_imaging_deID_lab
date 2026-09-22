"""``processors/frames.py`` -- the two frame-selection policies (Phase 5d).

``detect_layout_transitions`` already had coverage in
``test_smart_frame_sampling.py`` and moved here unchanged. What had none is
the *selection* built on top of it, because it lived inline at two sites 180
lines apart inside a 417-line method.

The headline property is that **the two policies disagree, on purpose for now
and by defect in the end**:

    scan_windows        [t - margin .. t] per transition; reports what it saw
    redaction_segments  contiguous ranges covering every frame

A scan-then-redact workflow therefore reports detections on frames the
redaction pass never OCR'd. Phase 7 aligns them. Until then the divergence is
asserted here rather than merely known, so aligning it breaks a test that says
what changed instead of silently altering output.
"""
from __future__ import annotations

import numpy as np
import pytest

from deid_lab.processors import frames


# ───────────────────────────────────────────────────────────────────────────
# scan_windows
# ───────────────────────────────────────────────────────────────────────────
class TestScanWindows:
    def test_a_window_runs_from_margin_before_the_transition_to_it(self):
        assert frames.scan_windows([6], pre_margin=1) == [5, 6]
        assert frames.scan_windows([6], pre_margin=3) == [3, 4, 5, 6]

    def test_a_zero_margin_scans_only_the_transition_frame(self):
        assert frames.scan_windows([0, 6], pre_margin=0) == [0, 6]

    def test_the_window_is_clamped_at_frame_zero(self):
        """Transition 0 with a margin would otherwise index from -2."""
        assert frames.scan_windows([0], pre_margin=2) == [0]

    def test_overlapping_windows_are_deduplicated_and_sorted(self):
        """Adjacent transitions share frames; OCRing one twice is waste."""
        assert frames.scan_windows([4, 5, 6], pre_margin=2) == [2, 3, 4, 5, 6]

    def test_no_transitions_means_no_frames(self):
        assert frames.scan_windows([], pre_margin=1) == []


# ───────────────────────────────────────────────────────────────────────────
# redaction_segments
# ───────────────────────────────────────────────────────────────────────────
class TestRedactionSegments:
    def test_the_first_segment_starts_at_its_own_transition(self):
        """There is nothing before it to shift the margin into."""
        segments = frames.redaction_segments([0, 6], pre_margin=1, n_frames=12)

        assert segments[0][0] == 0
        assert segments[0][1].start == 0

    def test_later_segments_start_a_margin_early(self):
        """So frames just before a layout change get the *upcoming* boxes."""
        segments = frames.redaction_segments([0, 6], pre_margin=1, n_frames=12)

        assert segments[1] == (6, range(5, 12))
        assert segments[0] == (0, range(0, 5))

    def test_every_frame_is_covered_exactly_once_at_the_default_margin(self):
        """The property redaction has and scanning does not.

        A frame no segment covers is a frame whose burned-in text survives, so
        this is the invariant that matters most in this module. It holds at
        ``pre_transition_frames = 1``, the default -- and **only** there; see
        ``TestDefectSixteen`` below.
        """
        n_frames = 20
        segments = frames.redaction_segments(
            [0, 5, 11, 17], pre_margin=1, n_frames=n_frames
        )

        covered = [f for _rep, r in segments for f in r]
        assert sorted(covered) == list(range(n_frames))
        assert len(covered) == len(set(covered)), "a frame was redacted twice"

    def test_no_transitions_means_no_segments(self):
        assert frames.redaction_segments([], pre_margin=1, n_frames=9) == []


class TestDefectSixteen:
    """⚠️ A margin wider than a gap drops frames out of every segment.

    Found in 5d by asking whether segments always tile the clip. They do not:
    ``seg_end = transitions[i + 1] - pre_margin`` can fall *below* the next
    segment's start, and the frames in between belong to no segment at all.
    They are never OCR'd and never redacted, and the run reports success --
    the same failure mode as bug #13, which is what ``min_segment_length``'s
    default was changed for in Phase 2d.

    **Latent at the default.** Enumerated exhaustively over every transition
    set for clips up to 13 frames: ``pre_margin = 1`` is *never* holey, while
    margins 2 and 3 are, in 1161 of the cases tried. So it needs someone to
    set ``pre_transition_frames`` to 2 or more -- which is a documented,
    tunable key in ``smart_sampling_config``.

    These pin the broken behaviour rather than the fixed one, deliberately, in
    the same way Phase 0 pinned eight defects as tripwires. Whoever fixes #16
    will see these fail, and the failure names what changed.
    """

    def test_frames_fall_between_segments_when_the_margin_exceeds_a_gap(self):
        segments = frames.redaction_segments([0, 5, 6], pre_margin=3,
                                             n_frames=10)

        covered = {f for _rep, r in segments for f in r}

        assert sorted(set(range(10)) - covered) == [3, 4], (
            "defect #16 changed shape -- frames 3 and 4 used to be dropped"
        )

    def test_the_default_margin_is_safe(self):
        """Same transitions, margin 1: no hole. This is why #16 is latent."""
        segments = frames.redaction_segments([0, 5, 6], pre_margin=1,
                                             n_frames=10)

        covered = {f for _rep, r in segments for f in r}

        assert covered == set(range(10))

    def test_a_segment_range_can_come_out_inverted(self):
        """``range(4, -4)`` -- empty, silently, and nothing notices."""
        segments = frames.redaction_segments([4, 6], pre_margin=10, n_frames=8)

        assert segments[0][1] == range(4, -4)
        assert list(segments[0][1]) == []


# ───────────────────────────────────────────────────────────────────────────
# The divergence, asserted
# ───────────────────────────────────────────────────────────────────────────
class TestScanAndRedactDisagree:
    """Phase 7's tripwire. Delete these when the two are aligned, not before.

    Same transitions, same margin, different answers -- and the numbers here
    are the ones the plan has been quoting since Rev. 4.
    """

    TRANSITIONS = [0, 6]
    MARGIN = 1
    N_FRAMES = 12

    def test_scan_visits_three_frames_and_redact_ocrs_two(self):
        scanned = frames.scan_windows(self.TRANSITIONS, self.MARGIN)
        ocrd = [rep for rep, _r in frames.redaction_segments(
            self.TRANSITIONS, self.MARGIN, self.N_FRAMES)]

        assert scanned == [0, 5, 6]
        assert ocrd == [0, 6]

    def test_scan_examines_a_frame_redaction_never_ocrs(self):
        """Frame 5: reported by a scan, and redacted using frame 0's boxes.

        This is the concrete harm. An operator reviewing a scan sees text on
        frame 5; the redaction pass covered frame 5 from frame 0's OCR, which
        may not contain it.
        """
        scanned = set(frames.scan_windows(self.TRANSITIONS, self.MARGIN))
        ocrd = {rep for rep, _r in frames.redaction_segments(
            self.TRANSITIONS, self.MARGIN, self.N_FRAMES)}

        assert scanned - ocrd == {5}

    def test_redaction_covers_frames_a_scan_never_looks_at(self):
        scanned = set(frames.scan_windows(self.TRANSITIONS, self.MARGIN))
        covered = {f for _rep, r in frames.redaction_segments(
            self.TRANSITIONS, self.MARGIN, self.N_FRAMES) for f in r}

        assert covered == set(range(self.N_FRAMES))
        assert len(covered - scanned) == 9


# ───────────────────────────────────────────────────────────────────────────
# transitions_and_margin
# ───────────────────────────────────────────────────────────────────────────
class TestTransitionsAndMargin:
    @staticmethod
    def stack(n=12, change_at=6):
        return np.array([
            np.full((16, 16), 10 if i < change_at else 200, dtype=np.uint8)
            for i in range(n)
        ])

    def test_the_margin_defaults_when_the_config_omits_it(self):
        _transitions, margin = frames.transitions_and_margin(self.stack(), {})

        assert margin == frames.PRE_TRANSITION_FRAMES_DEFAULT == 1

    def test_the_config_overrides_the_margin(self):
        _transitions, margin = frames.transitions_and_margin(
            self.stack(), {"pre_transition_frames": 4}
        )

        assert margin == 4

    def test_no_config_at_all_is_accepted(self):
        transitions, margin = frames.transitions_and_margin(self.stack(), None)

        assert transitions == [0, 6]
        assert margin == 1

    def test_the_config_is_splatted_into_the_detector(self):
        """Which is why an unknown key raises -- ``validate()`` warns first."""
        with pytest.raises(TypeError):
            frames.transitions_and_margin(self.stack(), {"nonsense": 1})

    def test_dropped_transitions_are_appended_to_the_caller_s_list(self):
        """The audit list is passed in and mutated, not returned.

        That is how a dropped transition becomes reportable rather than only
        logged -- bug #13's remedy. ``min_segment_length`` above 1 is what
        drops them.
        """
        dropped: list = []

        frames.transitions_and_margin(
            self.stack(n=12, change_at=2),
            {"min_segment_length": 8},
            dropped,
        )

        assert dropped, "nothing recorded"
        assert set(dropped[0]) == {"frame", "frames_since_kept",
                                   "covered_by_frame"}

    def test_pre_transition_frames_is_read_here_and_ignored_by_the_detector(
        self,
    ):
        """It is a parameter of the detector only to absorb the splatted key.

        Three mentions of one setting became one in 5d. The detector accepting
        and ignoring it is the remaining oddity, kept because
        ``smart_sampling_config`` is splatted wholesale.
        """
        wide = frames.detect_layout_transitions(
            self.stack(), pre_transition_frames=9
        )
        none = frames.detect_layout_transitions(self.stack())

        assert wide == none, "the detector used the margin after all"


class TestFrameStack:
    """The layout classification both pixel branches used to duplicate.

    ``_apply_tag_based_boxes`` and ``_apply_pixel_redaction`` each carried a
    verbatim copy of this derivation. It is duplication *inside* two
    functions, which the package's duplication scan compares whole functions
    and therefore cannot see -- so it survived until 5e went looking.
    """

    @pytest.mark.parametrize(
        "shape,multi,n",
        [
            ((16, 16), False, 1),               # single grayscale
            ((16, 16, 3), False, 1),            # single RGB
            ((16, 16, 4), False, 1),            # single RGBA
            ((5, 16, 16), True, 5),             # grayscale cine
            ((5, 16, 16, 3), True, 5),          # RGB cine
            ((5, 16, 16, 4), True, 5),          # RGBA cine
            ((1, 16, 16), True, 1),             # a one-frame cine is still 3-D
        ],
    )
    def test_layouts(self, shape, multi, n):
        stack = frames.FrameStack.of(np.zeros(shape, dtype=np.uint8))

        assert stack.multi_frame is multi
        assert stack.n_frames == n

    def test_a_four_channel_frame_is_not_mistaken_for_a_cine(self):
        """``(3, 4)`` in the channel test, not ``(3,)``.

        RGBA is rare in DICOM and nothing else covers it; a mutation
        narrowing the check to ``(3,)`` turned every RGBA image into a
        four-frame cine and the suite did not notice.
        """
        stack = frames.FrameStack.of(np.zeros((16, 16, 4), dtype=np.uint8))

        assert stack.multi_frame is False
        assert stack.sample.shape == (16, 16, 4)

    def test_sample_is_frame_zero_of_a_cine_and_the_image_otherwise(self):
        cine = frames.FrameStack.of(
            np.stack([np.full((8, 8), i, np.uint8) for i in range(4)])
        )
        single = frames.FrameStack.of(np.full((8, 8), 9, np.uint8))

        assert cine.sample.shape == (8, 8)
        assert (cine.sample == 0).all(), "not frame zero"
        assert (single.sample == 9).all()
