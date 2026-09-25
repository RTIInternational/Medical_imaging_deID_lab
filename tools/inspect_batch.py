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

import sys
from io import BytesIO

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

from deid_lab.triage import group_by_layout                 # noqa: E402
from deid_lab.triage.review import (                        # noqa: E402
    format_review,
    review_batch,
    write_review,
)
from deid_lab.triage.survey import (                        # noqa: E402
    local_header_reader,
    s3_header_reader,
)
from deid_lab.utils.output_guard import (                   # noqa: E402
    OutputInsideRepositoryError,
    refuse_if_in_git_repo,
)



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

    print("Loading OCR and the PII classifier ...")
    from deid_lab.redaction.ocr_pii import OCREngine, PIIDetector

    engine_kwargs = {"use_gpu": USE_GPU, "enhanced_small_text": ENHANCED_SMALL_TEXT}
    if ENHANCED_SMALL_TEXT and ENHANCED_CONFIG:
        engine_kwargs["enhanced_config"] = ENHANCED_CONFIG
    engine = OCREngine(**engine_kwargs)
    detector = PIIDetector(custom_patterns_path=CUSTOM_PII_PATTERNS_PATH)
    print(f"  GLiNER active: {detector.use_gliner}")
    print(f"  enhanced small text: {ENHANCED_SMALL_TEXT}")
    print(f"  match patient tags : {MATCH_PATIENT_TAGS}\n")

    def progress(kind, **info):
        """Print as the pass proceeds. The library decides nothing about this."""
        if kind == "group_start":
            print(f"[{info['position']}/{info['total']}] "
                  f"{info['group'].key.label}")
        elif kind == "group_skipped":
            print(f"     skipped: {info['reason']}\n")
        elif kind == "file_error":
            exc = info["error"]
            print(f"     ERROR {info['name']}: {type(exc).__name__}: "
                  f"{str(exc)[:90]}")
        elif kind == "frame_done":
            f = info["frame"]
            print(f"     {f.short:<24} frame {f.frame_index:<4} "
                  f"{len(f.annotations):>3} boxes  "
                  f"{len(f.would_redact):>3} would redact  "
                  f"{len(f.left_on_image):>3} left on image  {f.seconds:.1f}s")
        elif kind == "candidates":
            print(f"     -> {len(info['candidates'])} candidate box(es) "
                  f"from {info['regions']} unclassified region(s)\n")

    review = review_batch(
        groups, load, engine, detector,
        samples_per_group=SAMPLES_PER_GROUP,
        frames_per_file=FRAMES_PER_FILE,
        max_groups=MAX_GROUPS,
        match_patient_tags=MATCH_PATIENT_TAGS,
        propose_boxes=PROPOSE_BOXES,
        cluster_gap=CLUSTER_GAP,
        on_event=progress,
    )

    written = write_review(review, out)
    print()
    print(format_review(review))
    print()
    for what, where in written.items():
        print(f"  {what:<8} -> {where}")


if __name__ == "__main__":
    main()
