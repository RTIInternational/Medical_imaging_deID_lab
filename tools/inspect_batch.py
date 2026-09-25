"""
Triage an unseen batch of DICOM files
=====================================
Answers "what am I looking at, and would OCR catch it" *before* a redaction
run, so the decision between OCR/NLP and pre-defined bounding boxes is made
per layout with the evidence in front of you.

What it does, in order:

  1. Discovers the files -- a local directory or an s3:// prefix -- through
     the library's own discovery, so extension-less DICOMs are found the same
     way a real run finds them.
  2. Groups them by layout from header reads alone: manufacturer, model,
     modality, geometry, photometric interpretation, ImageType and whether the
     file is a cine. Four thousand files usually collapse to five or six.
  3. Samples each group deterministically and runs the real OCR and PII
     classifier over it.
  4. Writes a labelled PNG per sampled frame: red boxes would be redacted,
     amber boxes were read and classified as nothing, so they stay on the
     image.
  5. Proposes bounding-box rules for the amber boxes, as JSON that
     `deid_lab.redaction.tag_based_boxes.load_rules_from_json` loads and
     `DICOMProcessor(bounding_box_rules_path=...)` accepts.

⚠️ THIS CANNOT TELL YOU PHI IS GONE. Text the OCR never read is
indistinguishable, here, from text that is not there -- which is exactly how a
redaction run reports success while leaving a date of birth on the image. The
renders are for your eyes; treat a clean report as "nothing was found", never
as "nothing is there".

⚠️ OUTPUT CARRIES BURNED-IN TEXT. The PNGs are pictures of patient banners and
the CSV lists what was read. OUT_DIR must be outside any git repository.

Nothing is written to S3, no DICOM is written, and no pixels are modified.

Requirements: deid_lab, opencv, pydicom (+ boto3 for s3://)
Usage:        python inspect_batch.py
"""

import csv
import sys
import time
from io import BytesIO
from pathlib import Path

import numpy as np
import pydicom

# ============================================================
# CONFIGURATION - edit before running
# ============================================================

# A local directory, or "s3://bucket/prefix/".
INPUT = r"C:\path\to\a\batch"

# Where renders, the CSV and the candidate rules go.
# ⚠️ Outside any git repository -- these files carry burned-in text.
OUT_DIR = r"C:\path\to\triage-output"

SAMPLES_PER_GROUP = 3        # files opened per layout. Start small.
FRAMES_PER_FILE = [0]        # which frames of a cine to look at
MAX_GROUPS = None            # None for all; useful on a very mixed batch

# OCR settings. The enhanced path is slower and finds more small text; it has
# no CLI option, which is why this is set here.
USE_GPU = False
ENHANCED_SMALL_TEXT = False
ENHANCED_CONFIG = None       # None uses the library default when enhanced

# Fuzzy-match OCR text against PatientName/PatientID from the same file.
# ⚠️ Known not to fire on a multi-word box -- defect #20 -- so a name read as
# one box scores below threshold and stays amber. Left available so the effect
# is visible rather than assumed.
MATCH_PATIENT_TAGS = False

CUSTOM_PII_PATTERNS_PATH = None

# Propose a box for every amber (read, unclassified) region. Turn off to get
# renders and the CSV without candidate rules.
PROPOSE_BOXES = True
CLUSTER_GAP = 12             # px; boxes closer than this merge into one

# S3 only
AWS_REGION = "us-east-1"
EXCLUDE_DIR = None
PROBE_MAGIC = True

# ============================================================

from deid_lab.triage import (                               # noqa: E402
    BoxAnnotation,
    annotate_frame,
    cluster_boxes,
    frame_for_display,
    group_by_layout,
    rule_for_group,
    save_png,
    write_rules_json,
)
from deid_lab.triage.survey import (                        # noqa: E402
    local_header_reader,
    s3_header_reader,
)
from deid_lab.utils.output_guard import (                   # noqa: E402
    OutputInsideRepositoryError,
    refuse_if_in_git_repo,
)

CSV_COLUMNS = [
    "group", "file", "frame", "rows", "cols", "n_frames",
    "x", "y", "width", "height", "text", "pii_type", "verdict",
]


def _discover(where):
    """Return ``(loader, names, label)`` for a local dir or an s3:// prefix."""
    if str(where).startswith("s3://"):
        import boto3
        from deid_lab.runner.discovery import list_s3_objects

        rest = str(where)[len("s3://"):]
        bucket, _, prefix = rest.partition("/")
        client = boto3.client("s3", region_name=AWS_REGION)
        loose, archives, skipped = list_s3_objects(
            bucket, prefix, EXCLUDE_DIR, client, probe_magic=PROBE_MAGIC)
        print(f"  {len(loose):,} DICOM key(s), {len(archives):,} archive(s), "
              f"{skipped:,} skipped as non-DICOM")
        if archives:
            print("  NOTE: archives are not opened by this tool.")

        def load(key):
            body = client.get_object(Bucket=bucket, Key=key)["Body"].read()
            return pydicom.dcmread(BytesIO(body), force=True)

        # Headers come by range request, not by downloading the object:
        # grouping a batch of multi-frame ultrasound the other way pulls
        # hundreds of gigabytes to read a few tags. `load` stays for the
        # sampled files whose pixels we actually need.
        return (load, sorted(loose), f"s3://{bucket}/{prefix}",
                s3_header_reader(client, bucket))

    from deid_lab.runner.discovery import discover_local_files

    dicom, archives = discover_local_files(str(where))
    print(f"  {len(dicom):,} DICOM file(s), {len(archives):,} archive(s)")
    if archives:
        print("  NOTE: archives are not opened by this tool.")
    return ((lambda p: pydicom.dcmread(p, force=True)), sorted(dicom),
            str(where), local_header_reader())


def _frames(dcm):
    """Yield ``(index, frame)`` for FRAMES_PER_FILE, plus the total count."""
    array = dcm.pixel_array
    multi = array.ndim == 4 or (array.ndim == 3 and array.shape[-1] not in (3, 4))
    n_frames = array.shape[0] if multi else 1
    for index in FRAMES_PER_FILE:
        if index >= n_frames:
            continue
        yield index, (array[index] if multi else array), n_frames


def main():
    # A render of a patient banner must not land somewhere it can be
    # committed. The check lives in the library (see its module docstring for
    # why it resolves first -- the copy that used to be here passed every
    # relative path, defect #25).
    try:
        out = refuse_if_in_git_repo(OUT_DIR, what="triage output")
    except OutputInsideRepositoryError as exc:
        sys.exit(str(exc))
    out.mkdir(parents=True, exist_ok=True)

    print(f"Discovering {INPUT} ...")
    load, names, label, header_reader = _discover(INPUT)
    if not names:
        print("  nothing to inspect")
        return

    print("\nGrouping by layout (headers only) ...")
    # ⚠️ reader= is not optional for S3. Without it every key is handed to a
    # local dcmread, every field falls back to (none), and the batch collapses
    # into one group -- defect #22, which this tool is how anyone would hit.
    groups = group_by_layout(names, reader=header_reader)
    print(f"  {len(names):,} file(s) -> {len(groups)} layout(s)\n")
    for i, group in enumerate(groups, 1):
        print(f"  [{i}] {group.size:>5} file(s)  {group.key.label}")
        for tag, values in group.variations.items():
            if len(values) > 1:
                shown = ", ".join(values[:4]) + (" ..." if len(values) > 4 else "")
                print(f"            varies: {tag} = {shown}")
    print()

    if MAX_GROUPS:
        groups = groups[:MAX_GROUPS]

    print("Loading OCR and the PII classifier ...")
    from deid_lab.processors.dicom import DICOMProcessor
    from deid_lab.redaction.ocr_pii import OCREngine, PIIDetector, PixelRedactor

    engine_kwargs = {"use_gpu": USE_GPU, "enhanced_small_text": ENHANCED_SMALL_TEXT}
    if ENHANCED_SMALL_TEXT and ENHANCED_CONFIG:
        engine_kwargs["enhanced_config"] = ENHANCED_CONFIG
    engine = OCREngine(**engine_kwargs)
    detector = PIIDetector(custom_patterns_path=CUSTOM_PII_PATTERNS_PATH)
    print(f"  GLiNER active: {detector.use_gliner}")
    print(f"  enhanced small text: {ENHANCED_SMALL_TEXT}")
    print(f"  match patient tags : {MATCH_PATIENT_TAGS}\n")

    n_boxes, rules = 0, []
    csv_path = out / "triage.csv"
    with open(csv_path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=CSV_COLUMNS, extrasaction="ignore")
        writer.writeheader()

        for gi, group in enumerate(groups, 1):
            gname = f"group{gi:02d}"
            print(f"[{gi}/{len(groups)}] {group.key.label}")

            if not group.key.has_pixels:
                # A DICOMDIR, a structured report, a presentation state. Real
                # DICOM with nothing to look at -- and common in an exported
                # study, so this is an ordinary outcome, not an error.
                print(f"     skipped: {group.size} file(s) with no pixel data\n")
                continue

            sample = group.sample(SAMPLES_PER_GROUP)
            group_boxes, group_texts = [], []

            for name in sample:
                try:
                    dcm = load(name)
                except Exception as exc:                    # noqa: BLE001
                    print(f"     ERROR reading {name}: {type(exc).__name__}: {exc}")
                    continue
                short = Path(str(name)).name
                try:
                    frames = list(_frames(dcm))
                except Exception as exc:                    # noqa: BLE001
                    # One undecodable file must not end a survey of thousands.
                    # YBR_FULL_422 with full-size pixel data does this, and so
                    # does any file whose transfer syntax has no plugin here.
                    print(f"     ERROR decoding {short}: {type(exc).__name__}: "
                          f"{str(exc)[:90]}")
                    continue
                for index, frame, n_frames in frames:
                    started = time.time()
                    if frame.dtype != np.uint8:
                        from deid_lab.processors.pixels import normalize_to_uint8
                        ocr_frame = normalize_to_uint8(frame)
                    else:
                        ocr_frame = frame
                    boxes = engine.extract_text_boxes(ocr_frame)
                    if MATCH_PATIENT_TAGS:
                        # The same two calls the processor makes, in the same
                        # order: tag matching pre-sets pii_type, then the
                        # classifier fills in whatever is still None.
                        tokens = DICOMProcessor._extract_patient_tokens(dcm)
                        DICOMProcessor._apply_patient_tag_matching(boxes, tokens)
                    PixelRedactor.classify_boxes(boxes, detector)
                    elapsed = time.time() - started

                    annotations = [BoxAnnotation.from_text_box(b) for b in boxes]
                    display = frame_for_display(frame, dcm)
                    title = f"{gname}  {short}  frame {index}"
                    stem = out / gname / f"{Path(short).stem}_f{index}"
                    save_png(f"{stem}.png",
                             annotate_frame(display, annotations, title=title))
                    # A form screen runs to 85 boxes and the labels then cover
                    # the image they describe. The unlabelled copy is the one
                    # to scan for "where is the PHI"; the labelled one answers
                    # "what did it think that was".
                    save_png(f"{stem}_plain.png",
                             annotate_frame(display, annotations, title=title,
                                            label_text=False))

                    n_pii = sum(1 for a in annotations if a.is_pii)
                    n_left = len(annotations) - n_pii
                    print(f"     {short:<24} frame {index:<4} "
                          f"{len(boxes):>3} boxes  "
                          f"{n_pii:>3} would redact  "
                          f"{n_left:>3} left on image  {elapsed:.1f}s")

                    for ann in annotations:
                        n_boxes += 1
                        writer.writerow({
                            "group": gname, "file": str(name), "frame": index,
                            "rows": dcm.get("Rows", ""), "cols": dcm.get("Columns", ""),
                            "n_frames": n_frames,
                            "x": ann.x, "y": ann.y,
                            "width": ann.width, "height": ann.height,
                            "text": ann.text, "pii_type": ann.pii_type or "",
                            "verdict": "would-redact" if ann.is_pii else "left-on-image",
                        })
                        if not ann.is_pii and ann.text.strip():
                            group_boxes.append(ann)
                            group_texts.append(ann.text)
                    handle.flush()

            if PROPOSE_BOXES and group_boxes:
                candidates = cluster_boxes(group_boxes, gap=CLUSTER_GAP,
                                           texts=group_texts)
                rules.append(rule_for_group(
                    f"{gname} {group.key.label}",
                    group.key.as_dict(),
                    candidates,
                ))
                print(f"     -> {len(candidates)} candidate box(es) "
                      f"from {len(group_boxes)} unclassified region(s)")
            print()

    if rules:
        write_rules_json(out / "candidate_boxes.json", rules)

    print("=" * 70)
    print(f"  {n_boxes:,} text box(es) recorded  ->  {csv_path}")
    print(f"  renders                             ->  {out}")
    if rules:
        print(f"  {len(rules)} candidate rule(s)                ->  "
              f"{out / 'candidate_boxes.json'}")
    print()
    print("  Read the AMBER boxes first: OCR read them and the classifier said")
    print("  nothing, so a redaction run leaves them on the image.")
    print("  Then look for text the renders do NOT box at all -- that is what")
    print("  OCR never read, and no report here can list it.")


if __name__ == "__main__":
    main()
