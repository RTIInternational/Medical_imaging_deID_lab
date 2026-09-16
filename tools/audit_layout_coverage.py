"""
Audit the layout coverage lost to min_segment_length (bugs #3 and #13)
======================================================================
``min_segment_length`` defaulted to 5 before Phase 2.  A layout transition
closer than that to the last kept one was discarded, so a layout was never
OCR'd and its frames inherited the *previous* layout's boxes.  Burned-in text
appearing only in the dropped layout was missed, and the run still reported
success.  The default is now 1, and every drop is logged and recorded in
``audit.transitions_dropped``.

That fixes it going forward.  This tool answers the retrospective question:
**how much did past runs actually lose?**  It runs the real detector twice
over the same frames -- once at the old default, once at the new one -- and
compares the two transition lists.

Two different losses are reported, because they are not the same number:

  unscanned_frames   frames the new settings OCR but the old ones never did.
                     Direct OCR-coverage loss.
  mis_covered_frames frames whose *covering layout* differs between the two
                     runs.  Larger, and the one that matters: these frames
                     were redacted using boxes found in a different layout.

Verdicts, per file:

  NO_LOSS       old and new agree -- nothing was dropped
  COVERAGE_LOST transitions were dropped; frames carried the wrong layout
  PHI_MISSED    OCR_DROPPED_FRAMES=True found PII on a dropped transition
                frame                                    <- the real finding
  SINGLE_FRAME  not multi-frame, so smart sampling never applied
  ERROR         see the error column

Detection is pure pixel analysis, so the default (fast) mode needs no OCR
model and no GLiNER -- only pydicom and numpy.  Set OCR_DROPPED_FRAMES=True
to also read the dropped frames and report whether anything on them
classifies as PII.  That is much slower and loads the models.

Nothing is written back to S3 and no pixels are modified -- this only reads.

Requirements: pydicom, numpy, deid_lab (boto3 only for SOURCE="s3")
Usage:        python audit_layout_coverage.py
"""

import csv
import logging
import os
import sys
import time
from io import BytesIO

import numpy as np
import pydicom

# ============================================================
# CONFIGURATION - edit before running
# ============================================================

SOURCE = "s3"                        # "s3" or "local"

# ---- SOURCE="s3" ----
BUCKET = "your-bucket-name"
PREFIX = "path/to/files/"            # trailing slash recommended
AWS_ACCESS_KEY_ID = os.environ.get("AWS_ACCESS_KEY_ID", "")
AWS_SECRET_ACCESS_KEY = os.environ.get("AWS_SECRET_ACCESS_KEY", "")
AWS_REGION = "us-east-1"

# ---- SOURCE="local" ----
LOCAL_ROOT = "/path/to/dicom/tree"

MAX_FILES = 50                       # None for everything. START SMALL.

OUTPUT_CSV = "layout_coverage_audit.csv"
RESUME = True                        # skip keys already present in OUTPUT_CSV

# The old default, i.e. what the runs being audited used.  Set this to
# whatever those runs actually passed; 5 was the library default.
OLD_MIN_SEGMENT_LENGTH = 5
NEW_MIN_SEGMENT_LENGTH = 1           # the current default

# Everything else from the run being audited, EXCEPT min_segment_length --
# this tool supplies both values of that key itself.  Keys must match
# _detect_layout_transitions' parameter names exactly; an unknown key raises
# TypeError.  {} means library defaults: grid (8,8), threshold 30.0,
# min_changed_fraction 0.10, lookback 10, pre_transition_frames 1.
SMART_SAMPLING_CONFIG = {}

# ---- deep mode: was anything actually missed? --------------------------
# Reads every dropped transition frame and reports whether it carries PII.
# Loads PaddleOCR and (unless disabled) GLiNER, so expect seconds per frame.
OCR_DROPPED_FRAMES = False
CUSTOM_PII_PATTERNS_PATH = None      # same pattern file the run used
USE_GLINER = True
USE_BUILTIN_PATTERNS = True          # False for measurement-dense imagery
ENHANCED_SMALL_TEXT = False          # True also needs ENHANCED_CONFIG below
ENHANCED_CONFIG = None               # see TESTED_SMALL_TEXT_CONFIG in ocr_pii

VERBOSE = False                      # True to see each drop as it happens

MIN_DICOM_BYTES = 132                # 128-byte preamble + "DICM"
EXTENSION = ".dcm"
INCLUDE_NO_EXTENSION = True

# Matched against the portion of the key BELOW PREFIX -- not the whole key.
# Matching the whole key self-excludes everything whenever PREFIX itself
# contains the string.  None disables it.
EXCLUDE_DIR = None

_SKIP_EXTENSIONS = {
    ".txt", ".xml", ".json", ".csv", ".pdf", ".html", ".log",
    ".zip", ".tar", ".gz", ".tgz", ".png", ".jpg", ".jpeg",
    ".bmp", ".tiff", ".gif", ".mp4", ".avi", ".mov", ".xlsx",
    ".xls", ".doc", ".docx", ".pptx", ".py", ".sh", ".bat",
    ".md", ".yaml", ".yml", ".ini", ".cfg",
}

# ============================================================
from deid_lab.logging_config import configure_logging      # noqa: E402
from deid_lab.processors.dicom import DICOMProcessor        # noqa: E402
from deid_lab.utils.date_text import looks_like_date        # noqa: E402


def setup_logging():
    """Quiet the per-drop WARNING, which this tool provokes on purpose.

    ``_detect_layout_transitions`` logs one WARNING per dropped transition --
    correct for a real run, where a drop is a coverage gap someone must see.
    Here we are deliberately re-running at the old default to count those
    drops, so thousands of them would bury the output.  They are captured
    structurally instead, via the ``dropped_transitions`` out-parameter.
    """
    library = configure_logging(verbosity=2 if VERBOSE else 0)
    if not VERBOSE:
        library.setLevel(logging.ERROR)
    return library


# ============================================================
def s3_client():
    import boto3
    from botocore.config import Config

    kwargs = {"region_name": AWS_REGION,
              "config": Config(retries={"max_attempts": 5, "mode": "adaptive"})}
    if AWS_ACCESS_KEY_ID and AWS_SECRET_ACCESS_KEY:
        kwargs["aws_access_key_id"] = AWS_ACCESS_KEY_ID
        kwargs["aws_secret_access_key"] = AWS_SECRET_ACCESS_KEY
    return boto3.client("s3", **kwargs)


def _accept(name, size):
    """Shared filter for both sources. Returns a drop reason or None."""
    if size < MIN_DICOM_BYTES:
        return "too_small"
    ext = os.path.splitext(name)[1].lower()
    if ext in _SKIP_EXTENSIONS:
        return "skip_extension"
    if ext != EXTENSION.lower() and not INCLUDE_NO_EXTENSION:
        return "wrong_extension"
    return None


def list_s3_keys(client):
    """List candidate DICOM keys, tallying why each rejection happened.

    The tally exists so a zero result explains itself: a silent empty list is
    almost always a misconfigured filter rather than an empty prefix.
    """
    paginator = client.get_paginator("list_objects_v2")
    keys = []
    drops = {"listed": 0, "folder_marker": 0, "too_small": 0,
             "excluded_dir": 0, "skip_extension": 0, "wrong_extension": 0}

    for page in paginator.paginate(Bucket=BUCKET, Prefix=PREFIX):
        for obj in page.get("Contents", []):
            key, size = obj["Key"], obj["Size"]
            drops["listed"] += 1

            if key.endswith("/"):
                drops["folder_marker"] += 1
                continue
            remainder = key[len(PREFIX):] if key.startswith(PREFIX) else key
            if EXCLUDE_DIR and EXCLUDE_DIR in remainder:
                drops["excluded_dir"] += 1
                continue

            reason = _accept(key.rsplit("/", 1)[-1], size)
            if reason:
                drops[reason] += 1
            else:
                keys.append(key)

    _report_drops(drops)
    return sorted(keys)


def list_local_paths():
    """Walk LOCAL_ROOT with the same filters as the S3 listing."""
    paths = []
    drops = {"listed": 0, "folder_marker": 0, "too_small": 0,
             "excluded_dir": 0, "skip_extension": 0, "wrong_extension": 0}

    for root, _dirs, files in os.walk(LOCAL_ROOT):
        for name in files:
            full = os.path.join(root, name)
            drops["listed"] += 1
            remainder = os.path.relpath(full, LOCAL_ROOT)
            if EXCLUDE_DIR and EXCLUDE_DIR in remainder:
                drops["excluded_dir"] += 1
                continue
            try:
                size = os.path.getsize(full)
            except OSError:
                drops["too_small"] += 1
                continue
            reason = _accept(name, size)
            if reason:
                drops[reason] += 1
            else:
                paths.append(full)

    _report_drops(drops)
    return sorted(paths)


def _report_drops(drops):
    """Print the listing tally, and explain a zero result rather than hiding it."""
    print(f"  objects listed        : {drops['listed']:,}")
    causes = (
        ("folder markers", "folder_marker"),
        (f"smaller than {MIN_DICOM_BYTES}B", "too_small"),
        (f"EXCLUDE_DIR={EXCLUDE_DIR!r}", "excluded_dir"),
        ("non-DICOM extension", "skip_extension"),
        (f"extension != {EXTENSION}", "wrong_extension"),
    )
    for label, field in causes:
        if drops[field]:
            print(f"    dropped, {label:<26} {drops[field]:,}")

    dropped_total = sum(drops[field] for _, field in causes)
    if drops["listed"] and dropped_total == drops["listed"]:
        print("\n  !! objects exist under the prefix but every one was filtered out.")
        label, field = max(causes, key=lambda c: drops[c[1]])
        print(f"     Largest cause: {label} rejected {drops[field]:,}.")
        if drops["excluded_dir"]:
            print("     EXCLUDE_DIR is matched against the key BELOW PREFIX; set it")
            print("     to None if you are deliberately scanning that directory.")


# ============================================================
def load_frames(reader):
    """Return ``(frames, n_frames, multi_frame)`` for one file.

    The array is returned **raw**, exactly as ``_apply_pixel_redaction``
    passes it to the detector: block-mean differences are scaled to the
    8-bit range inside the detector, so normalising here would change the
    result.  The multi-frame test is the same one the processor uses.
    """
    ds = pydicom.dcmread(BytesIO(reader()), force=True)
    frames = DICOMProcessor._safe_pixel_array(ds)
    if frames is None or frames.size == 0:
        raise ValueError("no pixel data")

    multi_frame = frames.ndim == 4 or (
        frames.ndim == 3 and frames.shape[-1] not in (3, 4)
    )
    n_frames = frames.shape[0] if multi_frame else 1
    return frames, n_frames, multi_frame


def detect(frames, min_segment_length, config):
    """Run the real detector at one min_segment_length. Returns (kept, dropped)."""
    dropped = []
    kept = DICOMProcessor._detect_layout_transitions(
        frames,
        min_segment_length=min_segment_length,
        dropped_transitions=dropped,
        **config,
    )
    return kept, dropped


def frames_scanned(transitions, pre_margin, n_frames):
    """The frame set the processor would OCR, including the backward margin.

    Mirrors ``_apply_pixel_redaction``: for each transition ``t`` it scans
    ``t - pre_transition_frames`` through ``t``.
    """
    return {
        f
        for t in transitions
        for f in range(max(0, t - pre_margin), min(t + 1, n_frames))
    }


def covering_transition(transitions, frame):
    """The transition whose boxes cover *frame*: the last one at or before it."""
    covering = None
    for t in transitions:
        if t <= frame:
            covering = t
        else:
            break
    return covering


def mis_covered(old_transitions, new_transitions, n_frames):
    """Frames whose covering layout differs between the two settings.

    Computed from the two transition lists rather than from the drop records,
    so a run of consecutive drops is attributed correctly instead of being
    counted once per drop.
    """
    old_sorted, new_sorted = sorted(old_transitions), sorted(new_transitions)
    return {
        f
        for f in range(n_frames)
        if covering_transition(old_sorted, f) != covering_transition(new_sorted, f)
    }


# ============================================================
COLUMNS = [
    "key", "n_frames", "rows", "cols", "dtype",
    "n_transitions_old", "n_transitions_new", "n_dropped",
    "transitions_old", "transitions_new", "dropped_detail",
    "unscanned_frames", "mis_covered_frames", "mis_covered_pct",
    "ocr_frames", "ocr_boxes", "ocr_pii", "ocr_pii_detail", "ocr_date_like",
    "verdict", "sec", "error",
]


def blank_row(key):
    return {c: "" for c in COLUMNS} | {"key": key}


def scan_dropped_frames(frames, dropped_frame_indices, engine, detector):
    """OCR the frames whose layout was never sampled. Returns a dict of columns."""
    from deid_lab.redaction.ocr_pii import PixelRedactor

    boxes_total = 0
    pii_rows = []
    date_like = []

    for fi in sorted(dropped_frame_indices):
        frame = frames[fi]
        if frame.dtype != np.uint8:
            frame = DICOMProcessor._normalize_to_uint8(frame)
        boxes = engine.extract_text_boxes(frame)
        PixelRedactor.classify_boxes(boxes, detector)
        boxes_total += len(boxes)
        for b in boxes:
            if b.pii_type:
                pii_rows.append(f"{fi}:{b.pii_type}:{b.text}")
            # Reported separately: the known leak shape here is a date, and
            # the classifier does not always label one as PII.
            if looks_like_date(b.text):
                date_like.append(f"{fi}:{b.text}")

    return {
        "ocr_frames": len(dropped_frame_indices),
        "ocr_boxes": boxes_total,
        "ocr_pii": len(pii_rows),
        "ocr_pii_detail": " | ".join(pii_rows),
        "ocr_date_like": " | ".join(date_like),
    }


def main():
    if SOURCE not in ("s3", "local"):
        sys.exit(f"SOURCE must be 's3' or 'local', got {SOURCE!r}")

    config = dict(SMART_SAMPLING_CONFIG)
    if "min_segment_length" in config:
        print("warning: min_segment_length removed from SMART_SAMPLING_CONFIG; "
              f"this tool compares {OLD_MIN_SEGMENT_LENGTH} against "
              f"{NEW_MIN_SEGMENT_LENGTH}")
        config.pop("min_segment_length")
    pre_margin = config.get("pre_transition_frames", 1)

    setup_logging()

    client = None
    if SOURCE == "s3":
        if not PREFIX.endswith("/"):
            print("warning: PREFIX does not end with '/'")
        client = s3_client()
        print(f"Listing s3://{BUCKET}/{PREFIX} ...")
        items = list_s3_keys(client)
    else:
        print(f"Walking {LOCAL_ROOT} ...")
        items = list_local_paths()
    print(f"  {len(items):,} candidate DICOM object(s)")

    done = set()
    if RESUME and os.path.exists(OUTPUT_CSV):
        with open(OUTPUT_CSV, newline="", encoding="utf-8") as fh:
            done = {r["key"] for r in csv.DictReader(fh)}
        if done:
            print(f"  resuming: {len(done):,} already processed")
    items = [k for k in items if k not in done]
    if MAX_FILES:
        items = items[:MAX_FILES]
    print(f"  processing {len(items):,}\n")
    if not items:
        return

    engine = detector = None
    if OCR_DROPPED_FRAMES:
        print("Loading OCR + PII models (OCR_DROPPED_FRAMES=True)...")
        from deid_lab.redaction.ocr_pii import OCREngine, PIIDetector

        detector = PIIDetector(
            custom_patterns_path=CUSTOM_PII_PATTERNS_PATH,
            use_gliner=USE_GLINER,
            use_builtin_patterns=USE_BUILTIN_PATTERNS,
        )
        print(f"  GLiNER active: {detector.use_gliner}")
        engine = OCREngine(
            use_gpu=False,
            enhanced_small_text=ENHANCED_SMALL_TEXT,
            enhanced_config=ENHANCED_CONFIG,
        )
        print()

    new_file = not os.path.exists(OUTPUT_CSV)
    fh = open(OUTPUT_CSV, "a", newline="", encoding="utf-8")
    writer = csv.DictWriter(fh, fieldnames=COLUMNS, extrasaction="ignore")
    if new_file:
        writer.writeheader()

    tally = {"NO_LOSS": 0, "COVERAGE_LOST": 0, "PHI_MISSED": 0,
             "SINGLE_FRAME": 0, "ERROR": 0}
    worst = []                 # (mis_covered, key) for the summary
    total_unscanned = 0
    total_mis_covered = 0
    total_frames = 0
    all_pii = []
    all_date_like = []

    for i, key in enumerate(items, 1):
        t0 = time.time()
        row = blank_row(key)
        try:
            if SOURCE == "s3":
                def reader(k=key):
                    return client.get_object(Bucket=BUCKET, Key=k)["Body"].read()
            else:
                def reader(k=key):
                    with open(k, "rb") as src:
                        return src.read()

            frames, n_frames, multi_frame = load_frames(reader)
            row["n_frames"] = n_frames
            row["dtype"] = str(frames.dtype)
            sample = frames[0] if multi_frame else frames
            row["rows"], row["cols"] = sample.shape[0], sample.shape[1]

            if not multi_frame or n_frames <= 1:
                row["verdict"] = "SINGLE_FRAME"
                tally["SINGLE_FRAME"] += 1
            else:
                old_kept, old_dropped = detect(
                    frames, OLD_MIN_SEGMENT_LENGTH, config)
                new_kept, _ = detect(frames, NEW_MIN_SEGMENT_LENGTH, config)

                unscanned = (frames_scanned(new_kept, pre_margin, n_frames)
                             - frames_scanned(old_kept, pre_margin, n_frames))
                bad = mis_covered(old_kept, new_kept, n_frames)

                row["n_transitions_old"] = len(old_kept)
                row["n_transitions_new"] = len(new_kept)
                row["n_dropped"] = len(old_dropped)
                row["transitions_old"] = " ".join(map(str, old_kept))
                row["transitions_new"] = " ".join(map(str, new_kept))
                row["dropped_detail"] = " | ".join(
                    f"{d['frame']}<-{d['covered_by_frame']}"
                    f"(+{d['frames_since_kept']})" for d in old_dropped
                )
                row["unscanned_frames"] = len(unscanned)
                row["mis_covered_frames"] = len(bad)
                row["mis_covered_pct"] = f"{100.0 * len(bad) / n_frames:.1f}"

                total_unscanned += len(unscanned)
                total_mis_covered += len(bad)
                total_frames += n_frames

                if not old_dropped and not bad:
                    row["verdict"] = "NO_LOSS"
                    tally["NO_LOSS"] += 1
                else:
                    worst.append((len(bad), key))
                    row["verdict"] = "COVERAGE_LOST"
                    tally["COVERAGE_LOST"] += 1

                    if OCR_DROPPED_FRAMES and unscanned:
                        row.update(
                            scan_dropped_frames(frames, unscanned, engine, detector)
                        )
                        if row["ocr_pii_detail"]:
                            all_pii.append((key, row["ocr_pii_detail"]))
                        if row["ocr_date_like"]:
                            all_date_like.append((key, row["ocr_date_like"]))
                        if row["ocr_pii"] or row["ocr_date_like"]:
                            row["verdict"] = "PHI_MISSED"
                            tally["COVERAGE_LOST"] -= 1
                            tally["PHI_MISSED"] += 1

        except Exception as e:
            row["verdict"] = "ERROR"
            row["error"] = f"{type(e).__name__}: {e}"
            tally["ERROR"] += 1

        row["sec"] = f"{time.time() - t0:.2f}"
        writer.writerow(row)
        fh.flush()
        print(f"  [{i}/{len(items)}] {row['verdict']:<13} "
              f"{row['mis_covered_frames'] or 0:>4} mis-covered  {key}")

    fh.close()

    # ---- summary ----
    print("\n" + "=" * 60)
    print("VERDICTS")
    for name, count in tally.items():
        if count:
            print(f"  {name:<14} {count:,}")

    multi = tally["NO_LOSS"] + tally["COVERAGE_LOST"] + tally["PHI_MISSED"]
    print(f"\n  multi-frame files audited : {multi:,}")
    if multi:
        lost = tally["COVERAGE_LOST"] + tally["PHI_MISSED"]
        print(f"  files that lost coverage  : {lost:,} "
              f"({100.0 * lost / multi:.1f}%)")
    print(f"  frames never OCR'd        : {total_unscanned:,}")
    print(f"  frames mis-covered        : {total_mis_covered:,}"
          + (f" of {total_frames:,} ({100.0 * total_mis_covered / total_frames:.1f}%)"
             if total_frames else ""))

    if worst:
        print("\n  Worst affected:")
        for count, key in sorted(worst, reverse=True)[:10]:
            print(f"    {count:>5} frames  {key}")

    if OCR_DROPPED_FRAMES:
        print(f"\n  PII found on never-OCR'd frames : {len(all_pii):,} file(s)")
        for key, detail in all_pii[:20]:
            print(f"    {key}\n      {detail}")
        print(f"  date-like text on those frames  : {len(all_date_like):,} file(s)")
        for key, detail in all_date_like[:20]:
            print(f"    {key}\n      {detail}")
        if not all_pii and not all_date_like:
            print("    none -- coverage was lost but the dropped layouts were clean")
    elif tally["COVERAGE_LOST"]:
        print("\n  Coverage was lost. Whether PHI was actually missed is unanswered:")
        print("  re-run with OCR_DROPPED_FRAMES=True to read those frames.")

    print(f"\n  Per-file detail -> {os.path.abspath(OUTPUT_CSV)}")


if __name__ == "__main__":
    main()
