"""
Check bounding-box rules against real files before using them
=============================================================
You have a rule file -- written by hand, or produced by inspect_batch.py, or
converted from a recipe. This says whether the boxes land where you think.

For each sampled file it reports, per rule:

  covers   OCR text wholly inside a box.                      The rule working.
  GRAZES   text the box clips or nearly touches.              THE NEAR MISS.
  empty    a box covering no detected text.                   Suspicious.
  OUTSIDE  a box that falls off this frame entirely.          Draws nothing.

and writes a render per file with the rule boxes in GREEN over the OCR boxes,
because a box that misses by twenty pixels reads as a box that works in every
report and is obvious in the picture.

Edge-anchored boxes -- a negative x or y, CTP's way of anchoring to the right
or bottom edge -- are resolved against each frame's own size, so the same rule
can be checked against several geometries at once. That is the point of
writing them that way.

⚠️ THIS MEASURES TEXT OCR READ. A box covering burned-in text the OCR never
detected reports as covering nothing. Look at the render.

⚠️ OUTPUT CARRIES BURNED-IN TEXT. OUT_DIR must be outside any git repository.

Nothing is written to S3, no DICOM is written, and no pixels are modified.

Usage: python check_box_rules.py
"""

import sys
from pathlib import Path

import numpy as np
import pydicom

# ============================================================
# CONFIGURATION - edit before running
# ============================================================

RULES_JSON = r"C:\path\to\candidate_boxes.json"

# A directory of DICOMs, or a single file. Every file is checked; use
# MAX_FILES to keep a first pass short.
INPUT = r"C:\path\to\a\batch"
MAX_FILES = 10

# ⚠️ Outside any git repository -- renders carry burned-in text.
OUT_DIR = r"C:\path\to\rule-check-output"

FRAMES_PER_FILE = [0]

# Text within this many pixels of a box edge counts as a near miss rather than
# a clean miss. Roughly a line height on a 1000px frame.
MARGIN = 20

USE_GPU = False
ENHANCED_SMALL_TEXT = False
CUSTOM_PII_PATTERNS_PATH = None

# Also convert a recipe's coordinate rules and check those. None to skip.
# ⚠️ Six of the production recipe's 105 coordinate rules are narrowed by the
# parser's missing || support; conformance names them.
RECIPE_TO_CONVERT = None

# ============================================================

from deid_lab.redaction.tag_based_boxes import (                # noqa: E402
    evaluate_rules,
    load_rules_from_json,
)
from deid_lab.triage import (                                   # noqa: E402
    BoxAnnotation,
    annotate_frame,
    check_rule_coverage,
    draw_rule_boxes,
    format_report,
    frame_for_display,
    save_png,
)
from deid_lab.utils.output_guard import (                       # noqa: E402
    OutputInsideRepositoryError,
    refuse_if_in_git_repo,
)


def _frames(dcm):
    array = dcm.pixel_array
    multi = array.ndim == 4 or (array.ndim == 3 and array.shape[-1] not in (3, 4))
    n_frames = array.shape[0] if multi else 1
    for index in FRAMES_PER_FILE:
        if index >= n_frames:
            continue
        yield index, (array[index] if multi else array)


def main():
    # Renders of rule boxes over a patient banner. Same guard as
    # inspect_batch.py, and now the same code -- the two copies this replaces
    # had already drifted in wording before they drifted in behaviour.
    try:
        out = refuse_if_in_git_repo(OUT_DIR, what="rule-check output")
    except OutputInsideRepositoryError as exc:
        sys.exit(str(exc))
    out.mkdir(parents=True, exist_ok=True)

    rules = list(load_rules_from_json(RULES_JSON))
    print(f"{len(rules)} rule(s) from {RULES_JSON}")

    if RECIPE_TO_CONVERT:
        from deid_lab.recipe.parser import RecipeParser
        from deid_lab.triage import rules_from_recipe
        from deid_lab.redaction.tag_based_boxes import _parse_rule_entry

        converted = rules_from_recipe(RecipeParser().parse(RECIPE_TO_CONVERT))
        rules += [_parse_rule_entry(e) for e in converted]
        print(f"  + {len(converted)} converted from {RECIPE_TO_CONVERT}")

    edge = [b for r in rules for b in r.boxes if b.is_edge_anchored]
    if edge:
        print(f"  {len(edge)} box(es) are edge-anchored and resolve per frame")

    from deid_lab.runner.discovery import discover_local_files

    source = Path(INPUT)
    if source.is_file():
        files = [str(source)]
    else:
        files, _archives = discover_local_files(str(source))
        files = sorted(files)[:MAX_FILES]
    print(f"{len(files)} file(s) to check\n")

    print("Loading OCR and the PII classifier ...")
    from deid_lab.redaction.ocr_pii import OCREngine, PIIDetector, PixelRedactor

    engine = OCREngine(use_gpu=USE_GPU, enhanced_small_text=ENHANCED_SMALL_TEXT)
    detector = PIIDetector(custom_patterns_path=CUSTOM_PII_PATTERNS_PATH)
    print()

    flagged = 0
    for path in files:
        short = Path(path).name
        try:
            dcm = pydicom.dcmread(path, force=True)
            frames = list(_frames(dcm))
        except Exception as exc:                                # noqa: BLE001
            print(f"{short}: ERROR {type(exc).__name__}: {str(exc)[:80]}")
            continue
        if not frames:
            continue

        matched = [r.name for r in evaluate_rules(dcm, rules)]
        for index, frame in frames:
            ocr_frame = frame
            if frame.dtype != np.uint8:
                from deid_lab.processors.pixels import normalize_to_uint8
                ocr_frame = normalize_to_uint8(frame)
            boxes = engine.extract_text_boxes(ocr_frame)
            PixelRedactor.classify_boxes(boxes, detector)

            report = check_rule_coverage(rules, boxes, frame.shape,
                                         matched_names=matched, margin=MARGIN)
            print(f"{short}  frame {index}")
            print(format_report(report))
            if not report.clean:
                flagged += 1

            display = frame_for_display(frame, dcm)
            marked = annotate_frame(
                display, [BoxAnnotation.from_text_box(b) for b in boxes],
                title=f"{short} frame {index}  (green = rule boxes)",
                label_text=False)
            resolved = [c.box for r in report.rules for c in r.boxes]
            labels = [r.rule_name for r in report.rules for _ in r.boxes]
            save_png(out / f"{Path(short).stem}_f{index}_rules.png",
                     draw_rule_boxes(marked, resolved, labels=labels))
            print()

    print("=" * 70)
    print(f"  {flagged} frame(s) with something to look at  ->  {out}")
    print("  GRAZES is the one that matters: the box clips the text and leaves")
    print("  the rest legible, while every report calls the region redacted.")


if __name__ == "__main__":
    main()
