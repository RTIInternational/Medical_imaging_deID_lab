"""Phase 7l -- the frame-sampling axis, from every surface down to the plan.

Written because the first mutation campaign left **five survivors against the
whole suite**, and four of them were one gap: nothing constructed a processor
or a pipeline with an explicit ``frame_sampling`` and checked what it did. The
config layer was covered by ``test_run_config.py`` and
``test_surface_equivalence.py``; the two layers below it were not.

⚠️ The campaign's *first* run reported eight survivors, and three of those
were an artefact of its own test list -- it omitted
``test_pixel_redaction_all_frames.py``, ``test_pixel_redaction_frame0.py``,
``test_smart_frame_sampling.py`` and ``test_mark_pii_mode.py``, which are
exactly the files that reach ``_coverage_plan``. **A narrow test list makes a
mutation campaign invent holes**, which is the same failure as one that
reports none. Run the whole suite unless it is unaffordable.
"""
from __future__ import annotations

import numpy as np
import pytest

from deid_lab.pipeline.batch import BatchPipeline
from deid_lab.processors import frames
from deid_lab.processors.dicom import DICOMProcessor
from deid_lab.types import FileAuditLog, FrameSampling

RECIPE = "%header\nBLANK PatientName\n"


@pytest.fixture
def recipe(tmp_path):
    path = tmp_path / "r.dicom"
    path.write_text(RECIPE, encoding="utf-8")
    return str(path)


def a_cine(n=6):
    return frames.FrameStack.of(
        np.stack([np.full((8, 8), i, np.uint8) for i in range(n)]))


def an_audit():
    return FileAuditLog(file_path="x", file_type="dicom", input_hash="")


# ───────────────────────────────────────────────────────────────────────────
class TestTheAxisMapsBothWays:
    """``from_legacy`` and ``as_legacy``, every state, in both directions."""

    @pytest.mark.parametrize("flags,expected", [
        ({"ocr_all_frames": False, "smart_frame_sampling": False},
         FrameSampling.FIRST_FRAME),
        ({"ocr_all_frames": True, "smart_frame_sampling": False},
         FrameSampling.ALL_FRAMES),
        ({"ocr_all_frames": False, "smart_frame_sampling": True},
         FrameSampling.SMART),
        # The precedence case. ``_coverage_plan`` tested ocr_all_frames first
        # and returned, so both-set was always an all-frames run and the
        # second flag was dead. Reversing the order in ``from_legacy``
        # survived a campaign that had no test for this combination.
        ({"ocr_all_frames": True, "smart_frame_sampling": True},
         FrameSampling.ALL_FRAMES),
    ])
    def test_from_legacy(self, flags, expected):
        assert FrameSampling.from_legacy(**flags) is expected

    @pytest.mark.parametrize("sampling,flags", [
        (FrameSampling.FIRST_FRAME,
         {"ocr_all_frames": False, "smart_frame_sampling": False}),
        (FrameSampling.ALL_FRAMES,
         {"ocr_all_frames": True, "smart_frame_sampling": False}),
        (FrameSampling.SMART,
         {"ocr_all_frames": False, "smart_frame_sampling": True}),
    ])
    def test_as_legacy(self, sampling, flags):
        """Both keys and both values.

        A mutation pinning ``smart_frame_sampling`` to ``False`` survived the
        whole suite, because every existing assertion happened to be about a
        mode where it *is* False.
        """
        assert sampling.as_legacy() == flags

    def test_the_both_flags_case_does_not_round_trip(self):
        """Deliberate, and pinned so it is not "fixed" by accident.

        ``(True, True)`` resolves to ALL_FRAMES and comes back
        ``(True, False)``. The run is unchanged -- the second flag was
        already dead in that combination -- and the config now says so.
        """
        both = {"ocr_all_frames": True, "smart_frame_sampling": True}
        resolved = FrameSampling.from_legacy(**both)

        assert resolved.as_legacy() != both
        assert resolved.as_legacy() == {"ocr_all_frames": True,
                                        "smart_frame_sampling": False}


class TestTheProcessorHonoursAnExplicitAxis:
    def _processor(self, recipe, **kwargs):
        return DICOMProcessor(recipe, enable_ocr=False, **kwargs)

    @pytest.mark.parametrize("sampling", list(FrameSampling))
    def test_an_explicit_axis_is_kept(self, recipe, sampling):
        assert self._processor(
            recipe, frame_sampling=sampling).frame_sampling is sampling

    @pytest.mark.parametrize("sampling,flags", [
        (FrameSampling.FIRST_FRAME, (False, False)),
        (FrameSampling.ALL_FRAMES, (True, False)),
        (FrameSampling.SMART, (False, True)),
    ])
    def test_the_legacy_attributes_are_written_back(self, recipe, sampling,
                                                    flags):
        """Vestigial since 7l -- nothing reads them -- but public, and
        documented in CLAUDE.md's parameter list. A caller inspecting the
        processor must not see a pair that contradicts the axis."""
        proc = self._processor(recipe, frame_sampling=sampling)

        assert (proc.ocr_all_frames, proc.smart_frame_sampling) == flags

    @pytest.mark.parametrize("sampling,expected", [
        (FrameSampling.FIRST_FRAME, [0]),
        (FrameSampling.ALL_FRAMES, [0, 1, 2, 3, 4, 5]),
    ])
    def test_the_plan_follows_the_axis(self, recipe, sampling, expected):
        """Down to ``_coverage_plan``, the only place the axis is read."""
        proc = self._processor(recipe, frame_sampling=sampling)

        plan = proc._coverage_plan(a_cine(6), an_audit())

        assert [index for index, _ in plan] == expected

    def test_first_frame_still_covers_the_whole_clip(self, recipe):
        """One frame read, every frame covered -- or redaction misses them."""
        proc = self._processor(recipe, frame_sampling=FrameSampling.FIRST_FRAME)

        (index, covered), = proc._coverage_plan(a_cine(6), an_audit())

        assert index == 0
        assert sorted(covered) == [0, 1, 2, 3, 4, 5]

    def test_a_single_frame_image_reads_frame_zero_whatever_the_axis(
            self, recipe):
        """⚠️ The ``not stack.multi_frame`` early return is **provably
        redundant**, and a mutation removing it survives the whole suite.

        With one frame ``range(n_frames)`` is ``range(1)``, and the
        all-frames comprehension is ``[(0, (0,))]`` -- all three branches
        already cover frame 0 and nothing else. The guard is kept because it
        states the intent once instead of leaving three branches to coincide;
        this test records that the coincidence is real, so the survivor is
        explained rather than open.
        """
        stack = frames.FrameStack.of(np.zeros((8, 8), dtype=np.uint8))

        for sampling in FrameSampling:
            proc = self._processor(recipe, frame_sampling=sampling)
            plan = proc._coverage_plan(stack, an_audit())

            assert [i for i, _ in plan] == [0], sampling
            assert [sorted(c) for _, c in plan] == [[0]], sampling


class TestThePipelineForwardsTheAxis:
    """``BatchPipeline(frame_sampling=...)`` must reach the processor.

    Not covered at the config level: ``RunConfig`` writes the axis back onto
    the two booleans, so a pipeline that dropped the forward still derived the
    right answer *from the flags* and nothing noticed. The caller who breaks
    is the one who sets only the axis -- the same exposure as defect #26, and
    a mutation deleting the forward survived the whole suite until this.
    """

    @pytest.mark.parametrize("sampling", list(FrameSampling))
    def test_an_axis_with_no_legacy_flags_survives_the_pipeline(
            self, recipe, sampling):
        pipeline = BatchPipeline(recipe_path=recipe, enable_ocr=False,
                                 frame_sampling=sampling)

        assert pipeline.dicom_processor.frame_sampling is sampling

    @pytest.mark.parametrize("sampling", list(FrameSampling))
    def test_the_axis_beats_a_contradicting_legacy_flag(self, recipe,
                                                        sampling):
        """Explicit wins, as with the 7d axes."""
        pipeline = BatchPipeline(
            recipe_path=recipe, enable_ocr=False,
            ocr_all_frames=True, smart_frame_sampling=True,
            frame_sampling=sampling)

        assert pipeline.dicom_processor.frame_sampling is sampling
