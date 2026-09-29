"""Sample each layout, read it, and say what a redaction run would do.

Phase 7h. This was 158 lines inside ``tools/inspect_batch.py:main()`` -- the
only place the pieces 6a put in the package were actually assembled. A
notebook wanting the same answer had two options: import from a ``tools/``
script that is not installed, or write the 158 lines again in a cell. The
second is what this project calls a backend defect, so the assembly moves
here and both surfaces become thin drivers.

**Computing and writing are separate on purpose.** :func:`review_batch`
returns everything it found and touches no disk; :func:`write_review` puts it
in a directory. A notebook that only wants the numbers does not have to
produce a directory of PNGs to get them, and the guard that keeps renders out
of a repository has one place to live.

⚠️ **Nothing here can tell you PHI is gone.** Text OCR never read is
indistinguishable, to this code, from text that is not there. Every record
keeps *read it* apart from *never read it*, and the second category is the one
for the eye. That separation is the whole value of the report; a tool that
merged them would be worse than no tool, because it would look like assurance.
"""
from __future__ import annotations

import csv
import logging
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence

from deid_lab.triage.candidates import (
    BoxCandidate,
    cluster_boxes,
    rule_for_group,
    write_rules_json,
)
from deid_lab.triage.grouping import LayoutGroup
from deid_lab.triage.render import (
    BoxAnnotation,
    annotate_frame,
    frame_for_display,
    save_png,
)
from deid_lab.utils.output_guard import refuse_if_in_git_repo
from deid_lab.utils.run_stamp import new_run_id

logger = logging.getLogger(__name__)

#: Columns of ``triage.csv``, in order. One row per text box, not per file:
#: the unit of review is a region, and a file with eighty of them is exactly
#: the case a per-file summary would hide.
CSV_COLUMNS = (
    "group", "file", "frame", "rows", "cols", "n_frames",
    "x", "y", "width", "height", "text", "pii_type", "verdict",
)

#: What a box's verdict means. ``left-on-image`` is the one to read first: OCR
#: found the text and the classifier said nothing, so a redaction run leaves
#: it there.
WOULD_REDACT = "would-redact"
LEFT_ON_IMAGE = "left-on-image"

__all__ = [
    "CSV_COLUMNS",
    "FrameReview",
    "GroupReview",
    "LEFT_ON_IMAGE",
    "TriageReview",
    "WOULD_REDACT",
    "format_review",
    "iter_frames",
    "review_batch",
    "write_review",
]


# ───────────────────────────────────────────────────────────────────────────
@dataclass
class FrameReview:
    """What one frame of one sampled file turned out to hold."""

    name: str
    frame_index: int
    n_frames: int
    rows: Any
    cols: Any
    annotations: List[BoxAnnotation] = field(default_factory=list)
    #: The frame prepared for a human to look at -- MONOCHROME1 inverted,
    #: YBR converted. Kept so a caller can render without re-reading the file.
    display: Any = None
    seconds: float = 0.0

    @property
    def short(self) -> str:
        return Path(str(self.name)).name

    @property
    def would_redact(self) -> List[BoxAnnotation]:
        return [a for a in self.annotations if a.is_pii]

    @property
    def left_on_image(self) -> List[BoxAnnotation]:
        """Read, and classified as nothing. The category worth the eye."""
        return [a for a in self.annotations if not a.is_pii]


@dataclass
class GroupReview:
    """One layout: the files sampled from it and what they held."""

    label: str
    group: LayoutGroup
    frames: List[FrameReview] = field(default_factory=list)
    candidates: List[BoxCandidate] = field(default_factory=list)
    errors: List[str] = field(default_factory=list)
    #: Set when the layout was not sampled at all, with the reason. A
    #: DICOMDIR or a structured report has no pixels to look at, which is an
    #: ordinary outcome in an exported study rather than a failure.
    skipped: str = ""


@dataclass
class TriageReview:
    """Everything one triage pass found. Holds no files open and writes none."""

    groups: List[GroupReview] = field(default_factory=list)

    @property
    def boxes(self) -> int:
        return sum(len(f.annotations) for g in self.groups for f in g.frames)

    @property
    def rules(self) -> List[Dict]:
        """Candidate bounding-box rules, ready for ``write_rules_json``."""
        return [
            rule_for_group(f"{g.label} {g.group.key.label}",
                           g.group.key.as_dict(), g.candidates)
            for g in self.groups if g.candidates
        ]

    def records(self) -> Iterable[Dict[str, Any]]:
        """One flat row per box, in :data:`CSV_COLUMNS` order."""
        for group in self.groups:
            for frame in group.frames:
                for ann in frame.annotations:
                    yield {
                        "group": group.label,
                        "file": frame.name,
                        "frame": frame.frame_index,
                        "rows": frame.rows,
                        "cols": frame.cols,
                        "n_frames": frame.n_frames,
                        "x": ann.x, "y": ann.y,
                        "width": ann.width, "height": ann.height,
                        "text": ann.text,
                        "pii_type": ann.pii_type or "",
                        "verdict": WOULD_REDACT if ann.is_pii else LEFT_ON_IMAGE,
                    }


# ───────────────────────────────────────────────────────────────────────────
def iter_frames(dcm, wanted: Sequence[int]):
    """Yield ``(index, frame, n_frames)`` for the *wanted* frame indices.

    An index past the end is skipped rather than raising: a sample drawn
    across a layout will meet single-frame files in a group whose others are
    cines, and that is not an error.
    """
    array = dcm.pixel_array
    multi = array.ndim == 4 or (array.ndim == 3 and array.shape[-1] not in (3, 4))
    n_frames = array.shape[0] if multi else 1
    for index in wanted:
        if index >= n_frames:
            continue
        yield index, (array[index] if multi else array), n_frames


def review_batch(
    groups: Sequence[LayoutGroup],
    loader: Callable[[str], Any],
    engine,
    detector,
    *,
    samples_per_group: int = 3,
    frames_per_file: Sequence[int] = (0,),
    max_groups: Optional[int] = None,
    match_patient_tags: bool = False,
    propose_boxes: bool = True,
    cluster_gap: int = 12,
    on_event: Optional[Callable[..., None]] = None,
) -> TriageReview:
    """Sample each layout, OCR the sampled frames, classify what was read.

    *loader* turns a name into a ``Dataset`` **with pixels** -- unlike the
    survey's header reader, which deliberately does not fetch them. Only the
    sampled files go through it.

    *on_event* is called with ``(kind, **details)`` as the pass proceeds, so a
    driver can print progress without this module deciding how. Nothing here
    prints; a library that writes to stdout cannot be used from a notebook
    that wants to format its own output.

    A file that cannot be read or decoded is recorded on the group's
    ``errors`` and skipped. One undecodable file must not end a survey of
    thousands -- ``YBR_FULL_422`` with full-size pixel data does this, and so
    does any transfer syntax with no plugin installed.
    """
    # Imported here rather than at module scope: DICOMProcessor pulls in the
    # OCR stack, and `import deid_lab.triage` should stay cheap for a caller
    # that only wants the grouping.
    from deid_lab.processors.dicom import DICOMProcessor
    from deid_lab.processors.pixels import normalize_to_uint8
    from deid_lab.redaction.ocr_pii import PixelRedactor

    emit = on_event or (lambda *a, **k: None)
    review = TriageReview()
    selected = groups[:max_groups] if max_groups else list(groups)

    for position, group in enumerate(selected, 1):
        label = f"group{position:02d}"
        entry = GroupReview(label=label, group=group)
        review.groups.append(entry)
        emit("group_start", label=label, group=group,
             position=position, total=len(selected))

        if not group.key.has_pixels:
            entry.skipped = f"{group.size} file(s) with no pixel data"
            emit("group_skipped", label=label, reason=entry.skipped)
            continue

        unclassified: List[BoxAnnotation] = []
        unclassified_text: List[str] = []

        for name in group.sample(samples_per_group):
            try:
                dcm = loader(name)
            except Exception as exc:                        # noqa: BLE001
                entry.errors.append(f"read {name}: {type(exc).__name__}: {exc}")
                emit("file_error", label=label, name=name, error=exc)
                continue
            try:
                frames = list(iter_frames(dcm, frames_per_file))
            except Exception as exc:                        # noqa: BLE001
                entry.errors.append(
                    f"decode {name}: {type(exc).__name__}: {str(exc)[:90]}")
                emit("file_error", label=label, name=name, error=exc)
                continue

            for index, frame, n_frames in frames:
                started = time.perf_counter()  # defect #28
                ocr_frame = (frame if frame.dtype == "uint8"
                             else normalize_to_uint8(frame))
                boxes = engine.extract_text_boxes(ocr_frame)
                if match_patient_tags:
                    # The same two calls the processor makes, in the same
                    # order: tag matching pre-sets pii_type, then the
                    # classifier fills in whatever is still None.
                    tokens = DICOMProcessor._extract_patient_tokens(dcm)
                    DICOMProcessor._apply_patient_tag_matching(boxes, tokens)
                PixelRedactor.classify_boxes(boxes, detector)

                annotations = [BoxAnnotation.from_text_box(b) for b in boxes]
                found = FrameReview(
                    name=str(name),
                    frame_index=index,
                    n_frames=n_frames,
                    rows=dcm.get("Rows", ""),
                    cols=dcm.get("Columns", ""),
                    annotations=annotations,
                    display=frame_for_display(frame, dcm),
                    seconds=time.perf_counter() - started,
                )
                entry.frames.append(found)
                emit("frame_done", label=label, frame=found)

                for ann in found.left_on_image:
                    if ann.text.strip():
                        unclassified.append(ann)
                        unclassified_text.append(ann.text)

        if propose_boxes and unclassified:
            entry.candidates = cluster_boxes(
                unclassified, gap=cluster_gap, texts=unclassified_text)
            emit("candidates", label=label, candidates=entry.candidates,
                 regions=len(unclassified))

    emit("done", review=review)
    return review


# ───────────────────────────────────────────────────────────────────────────
def write_review(review: TriageReview, out_dir, *,
                 run_id: str = None) -> Dict[str, str]:
    """Write renders, the CSV and the candidate rules for one triage pass.

    Everything goes under ``<out_dir>/<run_id>/``, so a second pass into the
    same directory cannot overwrite the first. Returns the paths written,
    keyed by what they are; ``renders`` is the pass directory itself.

    **A directory per pass, not a prefix per file.** The audit log stamps
    filenames because :class:`~deid_lab.audit.logger.ReportGenerator` has to
    *merge* runs, and globbing a suffix is the whole implementation. Nothing
    merges triage passes -- each is looked at on its own -- and a pass writes
    two renders per sampled frame under a directory per layout, so prefixing
    several hundred PNGs individually would be noise where the pass is the
    unit anyone actually handles.

    ⚠️ Everything here is derived from patient pixels -- a render is a picture
    of a burned-in banner and the CSV is the text OCR read off it. The
    directory the **caller named** is what is checked against
    :func:`~deid_lab.utils.output_guard.refuse_if_in_git_repo`, before the
    pass directory is created inside it, so a relative path typed in a hurry
    cannot put a patient banner somewhere it can be committed. Checking the
    pass directory instead would be checking a path that does not exist yet.

    Two renders per frame. A form screen runs to eighty-five boxes and the
    labels then cover the image they describe: the unlabelled copy is the one
    to scan for *where is the PHI*, the labelled one answers *what did it
    think that was*.
    """
    # The guard runs on what the operator named; the pass directory is made
    # inside it afterwards.
    root = refuse_if_in_git_repo(out_dir, what="triage output")
    out = root / (run_id or new_run_id())
    out.mkdir(parents=True, exist_ok=True)
    written: Dict[str, str] = {}

    for group in review.groups:
        for found in group.frames:
            if found.display is None:
                continue
            stem = out / group.label / f"{Path(found.short).stem}_f{found.frame_index}"
            title = f"{group.label}  {found.short}  frame {found.frame_index}"
            save_png(f"{stem}.png",
                     annotate_frame(found.display, found.annotations,
                                    title=title))
            save_png(f"{stem}_plain.png",
                     annotate_frame(found.display, found.annotations,
                                    title=title, label_text=False))

    csv_path = out / "triage.csv"
    with open(csv_path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(CSV_COLUMNS),
                                extrasaction="ignore")
        writer.writeheader()
        for row in review.records():
            writer.writerow(row)
    written["csv"] = str(csv_path)

    rules = review.rules
    if rules:
        written["rules"] = write_rules_json(out / "candidate_boxes.json", rules)
    written["renders"] = str(out)
    return written


def format_review(review: TriageReview) -> str:
    """The terminal summary, as text. Printing is the caller's business."""
    lines: List[str] = []
    for group in review.groups:
        lines.append(f"[{group.label}] {group.group.key.label}")
        if group.skipped:
            lines.append(f"     skipped: {group.skipped}")
            lines.append("")
            continue
        for found in group.frames:
            lines.append(
                f"     {found.short:<24} frame {found.frame_index:<4} "
                f"{len(found.annotations):>3} boxes  "
                f"{len(found.would_redact):>3} would redact  "
                f"{len(found.left_on_image):>3} left on image  "
                f"{found.seconds:.1f}s"
            )
        for problem in group.errors:
            lines.append(f"     ERROR {problem}")
        if group.candidates:
            lines.append(f"     -> {len(group.candidates)} candidate box(es)")
        lines.append("")

    lines.append("=" * 70)
    lines.append(f"  {review.boxes:,} text box(es) recorded")
    if review.rules:
        lines.append(f"  {len(review.rules)} candidate rule(s)")
    lines.append("")
    lines.append("  Read the AMBER boxes first: OCR read them and the classifier")
    lines.append("  said nothing, so a redaction run leaves them on the image.")
    lines.append("  Then look for text the renders do NOT box at all -- that is")
    lines.append("  what OCR never read, and no report here can list it.")
    return "\n".join(lines)
