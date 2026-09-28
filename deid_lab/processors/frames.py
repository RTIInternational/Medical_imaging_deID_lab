"""Which frames to look at, and which frames a look covers.

Lifted out of ``processors/dicom.py`` in Phase 5d by AST span.
``detect_layout_transitions`` moved unchanged -- it was already a static,
pure function over a frame stack, and its vectorised block-means are the
reason smart sampling is affordable at all.

What is *new* here is that the two frame-selection policies now sit side by
side. They were 180 lines apart inside a 417-line method, which is why their
divergence was hard to see:

    redaction_segments  (representative frame, every frame it covers)

**They genuinely differ, and 5d preserves that.** On the same twelve-frame
file with transitions at [0, 6], scan mode OCRs frames [0, 5, 6] and redact
mode OCRs [0, 6] -- three calls against two, and different frames. Scan mode
reports what it saw; redact mode has to *cover* every frame, so each OCR'd
frame's boxes are applied across the segment it represents.

That asymmetry is a known defect, not a design: a scan-then-redact workflow
reports detections on frames the redaction pass never examined. **Phase 7
aligns them**, deliberately and as a behaviour change. Putting both policies
in one module with one shared source of transitions is what makes that a
small change rather than an archaeology exercise.

⚠️ ``pre_transition_frames`` is read **here**, once. It is accepted by
``detect_layout_transitions`` only to absorb the splatted
``smart_sampling_config`` key -- that function does not use it, and never
did. Before 5d the two call sites each re-read it out of the config dict,
which is three mentions of one setting and no single place to change it.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

logger = logging.getLogger(__name__)

#: Frames of backward coverage before each transition. A layout usually
#: appears a frame or two before the detector notices it, so the frame *at*
#: the transition is not always the first one carrying the new text.
PRE_TRANSITION_FRAMES_DEFAULT = 1

__all__ = [
    "PRE_TRANSITION_FRAMES_DEFAULT",
    "FrameStack",
    "detect_layout_transitions",
    "transitions_and_margin",
    "redaction_segments",
]


@dataclass(frozen=True)
class FrameStack:
    """A decoded pixel array, plus whether it is a cine and how long.

    Three values that are always derived together and always travel together.
    ``_apply_tag_based_boxes`` and ``_apply_pixel_redaction`` each carried a
    verbatim copy of the derivation -- duplication *inside* two functions,
    which is precisely what a function-level duplication scan cannot see.

    ⚠️ **A 3-D array is ambiguous, and the tie-break is the last axis.**
    ``(N, H, W)`` is a grayscale cine and ``(H, W, 3)`` is one RGB frame;
    nothing but that trailing axis tells them apart, because a colour *cine*
    is 4-D. So: last axis of 3 or 4 means colour, anything else means frames.

    The tie-break is a heuristic, and it has a failure case: a grayscale cine
    only **three or four pixels wide** reads as a single colour frame. No
    real image is that narrow, which is why this has never bitten -- but it
    is a guess about content, not a fact from the header, and
    ``NumberOfFrames`` is right there in the dataset. Worth revisiting if a
    synthetic fixture ever behaves impossibly.
    """

    array: "np.ndarray"
    multi_frame: bool
    n_frames: int

    @classmethod
    def of(cls, array: "np.ndarray") -> "FrameStack":
        """Classify *array*'s layout."""
        if array.ndim == 4:
            # Multi-frame + multi-channel (e.g. N x H x W x 3 RGB cine)
            return cls(array, True, array.shape[0])
        if array.ndim == 3 and array.shape[-1] not in (3, 4):
            # Multi-frame grayscale (N x H x W)
            return cls(array, True, array.shape[0])
        return cls(array, False, 1)

    @property
    def sample(self):
        """One representative frame, for deciding things about the whole clip.

        Frame 0 of a cine, or the image itself. Used to resolve the fill
        colour, which needs a real frame's dtype and channel count rather than
        the stack's.

        This replaced a general ``frame(index)`` accessor: it had one call
        site passing ``0`` or ``None``, so a mutation returning ``array[0]``
        regardless of the index survived. An accessor whose parameter is never
        exercised is worse than no accessor.
        """
        return self.array[0] if self.multi_frame else self.array


def transitions_and_margin(
    frames: "np.ndarray",
    config: Optional[Dict] = None,
    dropped: Optional[List] = None,
) -> Tuple[List[int], int]:
    """Detect transitions and read the pre-transition margin, together.

    The two call sites did exactly this, five lines each, and then diverged.
    Returning both means ``pre_transition_frames`` is read in one place and
    the config is splatted in one place.

    Args:
        frames: the multi-frame pixel array.
        config: ``smart_sampling_config``; splatted into
            :func:`detect_layout_transitions`, so its keys must be that
            function's parameter names. An unknown key raises ``TypeError``,
            which ``RunConfig.validate`` reports at preflight.
        dropped: the audit's ``transitions_dropped`` list, appended to in
            place. Passing it is how a dropped transition becomes reportable
            rather than merely logged.

    Returns:
        ``(transitions, pre_margin)``.
    """
    config = config or {}
    transitions = detect_layout_transitions(
        frames, dropped_transitions=dropped, **config
    )
    margin = config.get("pre_transition_frames", PRE_TRANSITION_FRAMES_DEFAULT)
    return transitions, margin


# ⚠️ 9c: ``scan_windows`` removed, and the reason is 7e.
#
# Scan mode used to pick frames with this function while redaction used
# :func:`redaction_segments`, so the same file at the same settings had two
# different sets of frames examined -- a scan reported detections on frames
# the redaction pass never OCR'd. 7d-iii collapsed both onto one policy and
# left this behind, exported and uncalled. Deleting it is what makes the
# parity structural rather than a convention.


def redaction_segments(
    transitions: Sequence[int], pre_margin: int, n_frames: int
) -> List[Tuple[int, range]]:
    """``(frame to OCR, frames its boxes apply to)`` covering the whole clip.

    Each transition owns frames until the next one, shifted back by
    *pre_margin* so the frames just before a layout change get the *upcoming*
    layout's boxes rather than the outgoing one's. The first segment starts at
    its own transition -- there is nothing before it to shift into.

    The ranges are contiguous and cover ``0..n_frames``: a frame nobody
    covers is a frame whose burned-in text survives. Scan mode once used a
    looser policy of its own -- ``scan_windows``, removed in 9c -- and the
    divergence meant a scan reported detections on frames redaction never
    examined. 7d-iii put both on this one.
    """
    segments: List[Tuple[int, range]] = []
    for index, t in enumerate(transitions):
        start = t if index == 0 else max(transitions[index - 1], t - pre_margin)
        if index + 1 < len(transitions):
            end = transitions[index + 1] - pre_margin
        else:
            end = n_frames
        segments.append((t, range(start, end)))
    return segments


def detect_layout_transitions(
    frames: "np.ndarray",
    grid: tuple = (8, 8),
    threshold: float = 30.0,
    min_segment_length: int = 1,
    min_changed_fraction: float = 0.10,
    anchor_to_transition: bool = False,
    lookback: int = 10,
    pre_transition_frames: int = 1,
    dropped_transitions: Optional[list] = None,
) -> list:
    """Detect frame indices where the image layout changes significantly.

    Divides each frame into a spatial grid of blocks, computes the mean
    pixel intensity per block, and flags frames where a sufficient
    *fraction* of blocks differ by more than *threshold*.

    Using a fraction-of-blocks criterion (rather than a single-block
    max) distinguishes real layout changes — which affect many blocks
    simultaneously (text overlays, panel rearrangements) — from
    localised cardiac motion that only changes a few blocks per frame.

    The default comparison mode uses a **lookback window**: each frame
    is compared against the *average* of the preceding *lookback*
    frames (with the history reset after each detected transition).
    This detects gradual transitions (spread over several frames)
    that would be missed by single-frame consecutive comparison,
    while remaining immune to slow cardiac-motion drift.

    Alternative modes (selected via *anchor_to_transition*):
    - ``anchor_to_transition=True``: compare against the last
      confirmed transition frame (anchor mode).
    - ``lookback=1``: equivalent to consecutive-frame comparison.

    After initial detection, transitions that create segments shorter
    than *min_segment_length* frames are merged into the preceding
    segment to suppress noise.

    Args:
        frames: Pixel array of shape ``(N, H, W)`` or ``(N, H, W, C)``.
        grid: ``(rows, cols)`` block grid for spatial comparison.
        threshold: Per-block mean-intensity difference above which a
            block is considered "changed".  Default 30 is calibrated
            for 8-bit (0-255) pixel data.  Block-mean differences are
            automatically scaled to the 8-bit range regardless of the
            input dtype (e.g. uint16 values are divided by 257 before
            comparison).
        min_segment_length: Minimum number of frames between one kept
            transition and the next.  A candidate closer than this to the
            last kept transition is discarded, merging its frames into the
            preceding segment.  **Default 1, i.e. keep everything.**

            The trade is badly asymmetric: keeping a spurious transition
            costs one OCR call, while dropping a real one means a layout
            is never OCR'd and its frames inherit the previous layout's
            boxes -- so burned-in PHI that appears only in that layout is
            missed, and the run still reports success.  The default was 5,
            which silently discarded genuine layout changes on short
            clips.  Duration-based noise suppression belongs in
            *threshold* and *min_changed_fraction*, which decide whether a
            change is real in the first place.
        dropped_transitions: Optional list; each discarded transition is
            appended to it as a dict, for the caller to record in the
            audit.  Left as an out-parameter so the return type stays a
            plain list of frame indices.
        min_changed_fraction: Minimum fraction of grid blocks that must
            exceed *threshold* for a frame to be flagged as a layout
            transition.  Default 0.10 (i.e. at least 10% of blocks
            must change significantly).  Higher values make detection
            less sensitive to localised motion.
        anchor_to_transition: If True, compare each frame against the
            last confirmed transition frame (anchor mode).  If False
            (default), use the lookback-window averaging mode.
        lookback: Number of preceding frames to average as the
            reference when *anchor_to_transition* is False.  After
            each detected transition the history resets so the new
            reference reflects the new layout.  Default 10.  Set to 1
            for strict consecutive-frame comparison.

    Returns:
        Sorted list of frame indices where layout transitions occur.
        Always includes frame 0.
    """
    n_frames = frames.shape[0]
    if n_frames <= 1:
        return [0]

    # Scale block-mean differences to 8-bit range so that the
    # threshold works consistently regardless of input bit depth.
    if np.issubdtype(frames.dtype, np.integer):
        scale = 255.0 / max(np.iinfo(frames.dtype).max, 1)
    else:
        scale = 1.0

    logger.debug(
        "Smart frame sampling: dtype=%s, scale=%.6f, min_changed_fraction=%.2f, "
        "anchor_to_transition=%s, lookback=%d",
        frames.dtype, scale, min_changed_fraction, anchor_to_transition, lookback,
    )

    from collections import deque

    h, w = frames.shape[1], frames.shape[2]
    gr, gc = grid
    bh, bw = h // gr, w // gc
    n_blocks = gr * gc

    # Pre-compute block-means for ALL frames in one vectorized pass
    if frames.ndim == 4:
        gray = frames[:, : gr * bh, : gc * bw].mean(axis=3)
    else:
        gray = frames[:, : gr * bh, : gc * bw].astype(np.float64)
    all_block_means = gray.reshape(n_frames, gr, bh, gc, bw).mean(axis=(2, 4))

    transitions = [0]
    first_block = all_block_means[0]
    # Bounded history of block-means since last transition (for lookback averaging)
    history: deque = deque([first_block], maxlen=lookback)
    # For anchor mode, keep a single reference frame
    anchor = first_block
    # Track top candidate fractions for diagnostic logging
    top_candidates: list[tuple[int, float]] = []

    for i in range(1, n_frames):
        curr = all_block_means[i]

        if anchor_to_transition:
            # Anchor mode: compare against last transition frame
            ref = anchor
        else:
            # Lookback window mode: compare against average of recent history
            ref = np.mean(list(history), axis=0)

        block_diffs = np.abs(curr - ref) * scale
        changed_fraction = np.sum(block_diffs > threshold) / n_blocks
        if changed_fraction >= min_changed_fraction:
            logger.debug(
                "Smart frame sampling: transition at frame %d "
                "(changed_fraction=%.3f, max_block_diff=%.1f)",
                i, changed_fraction, block_diffs.max(),
            )
            transitions.append(i)
            # Reset references for new segment
            anchor = curr
            history = deque([curr], maxlen=lookback)
        else:
            if not anchor_to_transition:
                history.append(curr)
            # Keep top-5 near-miss frames for diagnostics
            if len(top_candidates) < 5 or changed_fraction > top_candidates[-1][1]:
                top_candidates.append((i, changed_fraction))
                top_candidates.sort(key=lambda x: x[1], reverse=True)
                top_candidates = top_candidates[:5]

    if top_candidates:
        near_miss_str = ", ".join(
            f"frame {f}={frac:.3f}" for f, frac in top_candidates
        )
        logger.debug(
            "Smart frame sampling: top near-miss fractions: %s",
            near_miss_str,
        )

    # Merge segments shorter than min_segment_length
    if min_segment_length > 1 and len(transitions) > 1:
        merged = [transitions[0]]
        for t in transitions[1:]:
            # Measured from the last transition we KEPT, not from the next
            # candidate.  The old form looked forward into the original
            # list, so a candidate that was itself about to be dropped
            # still shortened its predecessor's measurement -- raw
            # [0, 5, 8] over 40 frames kept 8 and dropped 5, when 5 is the
            # transition that actually starts a long enough segment.
            seg_len = t - merged[-1]
            if seg_len >= min_segment_length:
                merged.append(t)
            else:
                # A dropped transition is a layout that never gets OCR'd:
                # its frames inherit the previous layout's boxes.  Loud,
                # and recorded, because the cost is missed PHI.
                logger.warning(
                    "Smart frame sampling: dropping transition at frame %d "
                    "(%d frames since the last kept transition, "
                    "min_segment_length=%d). Frames %d-%d will be covered "
                    "by frame %d's boxes.",
                    t, seg_len, min_segment_length, t, t + seg_len - 1,
                    merged[-1],
                )
                if dropped_transitions is not None:
                    dropped_transitions.append(
                        {
                            "frame": int(t),
                            "frames_since_kept": int(seg_len),
                            "covered_by_frame": int(merged[-1]),
                        }
                    )
        transitions = merged

    logger.debug(
        "Smart frame sampling: final transitions: %s (%d segments in %d frames)",
        transitions,
        len(transitions),
        n_frames,
    )
    return transitions
