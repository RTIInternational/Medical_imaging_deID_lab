"""
Validate enhanced small-text OCR against the current default
============================================================
Runs BOTH OCR paths over the same files from an S3 prefix and reports whether
the enhanced path actually helps -- and what it costs.

For every file it records, per path:
  - how many text boxes were detected
  - how many classified as PII
  - whether anything date-like was found (by label, and by month text)

then assigns a verdict:

  FIXED       baseline missed a date, enhanced found it        <- the win
  REGRESSION  baseline found a date, enhanced missed it        <- investigate
  BOTH_OK     both found it
  BOTH_MISS   neither found it                                 <- still failing

It also reports EXTRA PII found only by the enhanced path. That is the
false-positive proxy: on ultrasound overlays the enhanced path detects far
more text, and over-redaction can obscure measurements and annotations.
A config that fixes a few files while blacking out clinical text is a net loss.

Nothing is written to S3 and no pixels are modified -- this only reads.

Requirements: boto3, pydicom, deid_lab
Usage:        python validate_enhanced_ocr.py
"""

import csv
import os
import time
from io import BytesIO

import boto3
import cv2
import numpy as np
import pydicom
from botocore.config import Config

# ============================================================
# CONFIGURATION - edit before running
# ============================================================

BUCKET = "your-bucket-name"
PREFIX = "path/to/files/"            # trailing slash recommended

AWS_ACCESS_KEY_ID = os.environ.get("AWS_ACCESS_KEY_ID", "")
AWS_SECRET_ACCESS_KEY = os.environ.get("AWS_SECRET_ACCESS_KEY", "")
AWS_REGION = "us-east-1"

MAX_FILES = 50                       # None for everything. START SMALL.
FRAMES_PER_FILE = [0]                # date is on every frame, so 0 suffices

# Same custom pattern file the pipeline run used. None to skip.
CUSTOM_PII_PATTERNS_PATH = None

# Settings for the enhanced path. The library's own defaults are NEUTRAL
# (no upscale, no inversion, one plain variant), so this must be supplied
# for the enhanced path to do anything useful.
#
# Below are the settings calibrated on 640x480 ultrasound frames with
# ~100x10px light-on-dark date overlays. Measured per-variant success:
#     lanczos+otsu       4/4 files
#     cubic+otsu         3/4
#     lanczos+paddlebin  2/4
#     nearest            1/4
#     plain lanczos / plain cubic / no-invert   0/4
# Binarising before any resampling is the decisive step. One file succeeded
# on lanczos+otsu alone, so the union of variants is load-bearing.
#
# Equivalent to deid_lab.redaction.ocr_pii.TESTED_SMALL_TEXT_CONFIG, spelled
# out here so individual values can be tuned without editing the library.
#
# det_upscale=3.0 was tuned for 640x480; 5x lost detection entirely. If your
# validation set has larger frames, correlate the rows/cols columns in the
# output CSV against the verdicts before trusting this factor.
ENHANCED_CONFIG = dict(
    det_upscale=3.0,
    det_invert=True,
    det_drop_score=0.1,
    rec_pad=3,
    rec_variants=(
        {"name": "lanczos+otsu", "interp": cv2.INTER_LANCZOS4, "otsu": True},
        {"name": "cubic+otsu", "interp": cv2.INTER_CUBIC, "otsu": True},
        {"name": "lanczos+paddlebin", "interp": cv2.INTER_LANCZOS4,
         "paddle_bin": True},
    ),
)

OUTPUT_CSV = "enhanced_ocr_validation.csv"
RESUME = True                        # skip keys already present in OUTPUT_CSV

MIN_DICOM_BYTES = 132                # 128-byte preamble + "DICM"
EXTENSION = ".dcm"
INCLUDE_NO_EXTENSION = True

# Skip keys containing this substring, matched against the portion of the key
# BELOW PREFIX -- not the whole key. Matching the whole key self-excludes
# everything whenever PREFIX itself contains the string (e.g. scanning
# "deID/output_.../" with EXCLUDE_DIR="deID" silently yields zero files).
# None disables it. Default None here because this tool is normally pointed
# at de-identified output.
EXCLUDE_DIR = None

_SKIP_EXTENSIONS = {
    ".txt", ".xml", ".json", ".csv", ".pdf", ".html", ".log",
    ".zip", ".tar", ".gz", ".tgz", ".png", ".jpg", ".jpeg",
    ".bmp", ".tiff", ".gif", ".mp4", ".avi", ".mov", ".xlsx",
    ".xls", ".doc", ".docx", ".pptx", ".py", ".sh", ".bat",
    ".md", ".yaml", ".yml", ".ini", ".cfg",
}

# ---- what counts as "date-like" ----------------------------------------
# The criterion now lives in the library so it can be unit-tested without AWS
# or a model load; see tests/test_date_criterion.py for the fixture set.
#
# It replaces an earlier version that produced 10 false flags out of 13:
#
#   NUMERIC_DATE_RE = r"\b\d{1,4}[-/.]\d{1,2}[-/.]\d{1,4}\b"
#   is_date = is_date_label(label) or is_date_text(text)
#
# Two problems. The numeric pattern allowed different separators on either
# side, so the measurement "1.8/3.6" parsed as a date. And the label arm
# trusted GLiNER, which labels "5.08" and "2.13" as dates -- OR-ed in, a bad
# label alone was enough to flag a box.
#
# looks_like_date() takes text only. label_hints_date() is kept for reporting
# so the label/text disagreement stays visible, but it does not vote.
from deid_lab.utils.date_text import (          # noqa: E402
    date_match_reason,
    label_hints_date,
    looks_like_date,
)


# ============================================================
def s3_client():
    kwargs = {"region_name": AWS_REGION,
              "config": Config(retries={"max_attempts": 5, "mode": "adaptive"})}
    if AWS_ACCESS_KEY_ID and AWS_SECRET_ACCESS_KEY:
        kwargs["aws_access_key_id"] = AWS_ACCESS_KEY_ID
        kwargs["aws_secret_access_key"] = AWS_SECRET_ACCESS_KEY
    return boto3.client("s3", **kwargs)


def list_dicom_keys(client):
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
            if size < MIN_DICOM_BYTES:
                drops["too_small"] += 1
                continue
            # Match only BELOW the prefix, so a prefix containing the
            # excluded string cannot exclude its own contents.
            remainder = key[len(PREFIX):] if key.startswith(PREFIX) else key
            if EXCLUDE_DIR and EXCLUDE_DIR in remainder:
                drops["excluded_dir"] += 1
                continue

            name = key.rsplit("/", 1)[-1]
            ext = os.path.splitext(name)[1].lower()
            if ext in _SKIP_EXTENSIONS:
                drops["skip_extension"] += 1
                continue
            if ext == EXTENSION.lower() or INCLUDE_NO_EXTENSION:
                keys.append(key)
            else:
                drops["wrong_extension"] += 1

    print(f"  objects listed        : {drops['listed']:,}")
    for label, count in (
        ("folder markers", drops["folder_marker"]),
        (f"smaller than {MIN_DICOM_BYTES}B", drops["too_small"]),
        (f"EXCLUDE_DIR={EXCLUDE_DIR!r}", drops["excluded_dir"]),
        ("non-DICOM extension", drops["skip_extension"]),
        (f"extension != {EXTENSION}", drops["wrong_extension"]),
    ):
        if count:
            print(f"    dropped, {label:<26} {count:,}")

    if drops["listed"] and not keys:
        print("\n  !! objects exist under the prefix but every one was filtered out.")
        biggest = max(
            (("EXCLUDE_DIR", drops["excluded_dir"]),
             ("MIN_DICOM_BYTES", drops["too_small"]),
             ("_SKIP_EXTENSIONS", drops["skip_extension"]),
             ("EXTENSION", drops["wrong_extension"])),
            key=lambda kv: kv[1],
        )
        print(f"     Largest cause: {biggest[0]} rejected {biggest[1]:,}.")
        if drops["excluded_dir"]:
            print("     EXCLUDE_DIR is matched against the key BELOW PREFIX; set it")
            print("     to None if you are deliberately scanning that directory.")
    return sorted(keys)


def load_frames(client, key, frame_indices):
    """Yield (frame_index, uint8 frame, dataset). One download per file."""
    from deid_lab.processors.dicom import DICOMProcessor

    body = client.get_object(Bucket=BUCKET, Key=key)["Body"].read()
    ds = pydicom.dcmread(BytesIO(body), force=True)
    arr = ds.pixel_array
    multi = arr.ndim == 4 or (arr.ndim == 3 and arr.shape[-1] not in (3, 4))
    n_frames = arr.shape[0] if multi else 1
    for fi in frame_indices:
        if fi >= n_frames:
            continue
        frame = arr[fi] if multi else arr
        if frame.dtype != np.uint8:
            frame = DICOMProcessor._normalize_to_uint8(frame)
        yield fi, frame, ds, n_frames


def scan_with(engine, detector, frame):
    """Return (n_boxes, pii_rows) where pii_rows are (text, label)."""
    from deid_lab.redaction.ocr_pii import PixelRedactor

    boxes = engine.extract_text_boxes(frame)
    PixelRedactor.classify_boxes(boxes, detector)
    pii = [(b.text, b.pii_type) for b in boxes if b.pii_type]
    return boxes, pii


COLUMNS = [
    "key", "frame", "rows", "cols", "n_frames",
    "base_boxes", "base_pii", "base_date", "base_date_text", "base_sec",
    "enh_boxes", "enh_pii", "enh_date", "enh_date_text", "enh_sec",
    "extra_pii", "verdict", "error",
]


def main():
    if not PREFIX.endswith("/"):
        print("warning: PREFIX does not end with '/'")

    from deid_lab.redaction.ocr_pii import OCREngine, PIIDetector

    client = s3_client()
    print(f"Listing s3://{BUCKET}/{PREFIX} ...")
    keys = list_dicom_keys(client)
    print(f"  {len(keys):,} candidate DICOM object(s)")

    done = set()
    if RESUME and os.path.exists(OUTPUT_CSV):
        with open(OUTPUT_CSV, newline="", encoding="utf-8") as fh:
            done = {r["key"] for r in csv.DictReader(fh)}
        if done:
            print(f"  resuming: {len(done):,} already processed")
    keys = [k for k in keys if k not in done]
    if MAX_FILES:
        keys = keys[:MAX_FILES]
    print(f"  processing {len(keys):,}\n")
    if not keys:
        return

    print("Initialising detectors (one PII detector, two OCR engines)...")
    detector = PIIDetector(custom_patterns_path=CUSTOM_PII_PATTERNS_PATH)
    print(f"  GLiNER active: {detector.use_gliner}")
    print(f"  custom patterns: {sorted(detector.custom_pii_patterns) or 'none'}")
    baseline = OCREngine(use_gpu=False, enhanced_small_text=False)
    # One dict, not splatted kwargs: 4b07917 collapsed det_upscale/det_invert/
    # rec_* into a single enhanced_config parameter and this call was not
    # updated, so it raised TypeError before reading a file.
    enhanced = OCREngine(use_gpu=False, enhanced_small_text=True,
                         enhanced_config=ENHANCED_CONFIG)
    print()

    new_file = not os.path.exists(OUTPUT_CSV)
    fh = open(OUTPUT_CSV, "a", newline="", encoding="utf-8")
    writer = csv.DictWriter(fh, fieldnames=COLUMNS, extrasaction="ignore")
    if new_file:
        writer.writeheader()

    tally = {"FIXED": 0, "REGRESSION": 0, "BOTH_OK": 0, "BOTH_MISS": 0, "ERROR": 0}
    regressions, fixes, extra_total = [], [], 0

    for i, key in enumerate(keys, 1):
        try:
            for fi, frame, ds, n_frames in load_frames(client, key, FRAMES_PER_FILE):
                t0 = time.time()
                b_boxes, b_pii = scan_with(baseline, detector, frame)
                b_sec = time.time() - t0

                t0 = time.time()
                e_boxes, e_pii = scan_with(enhanced, detector, frame)
                e_sec = time.time() - t0

                b_date = any(looks_like_date(t) for t, _l in b_pii)
                e_date = any(looks_like_date(t) for t, _l in e_pii)
                b_dtext = "|".join(f"{t} [{date_match_reason(t)}]"
                                   for t, _l in b_pii if looks_like_date(t))
                e_dtext = "|".join(f"{t} [{date_match_reason(t)}]"
                                   for t, _l in e_pii if looks_like_date(t))

                # Boxes the detector called a date but the criterion did not.
                # These are what the old label-trusting version flagged; kept
                # visible so a disagreement can be reviewed rather than hidden.
                disputed = [t for t, l in e_pii
                            if label_hints_date(l) and not looks_like_date(t)]
                if disputed:
                    print(f"    label/text disagreement on {len(disputed)}: "
                          f"{', '.join(repr(t) for t in disputed[:5])}")

                # PII the enhanced path found that the baseline did not:
                # the false-positive proxy
                b_texts = {t for t, _l in b_pii}
                extra = [t for t, _l in e_pii if t not in b_texts]
                extra_total += len(extra)

                if b_date and e_date:
                    verdict = "BOTH_OK"
                elif not b_date and e_date:
                    verdict = "FIXED"
                    fixes.append((key, e_dtext))
                elif b_date and not e_date:
                    verdict = "REGRESSION"
                    regressions.append((key, b_dtext))
                else:
                    verdict = "BOTH_MISS"
                tally[verdict] += 1

                writer.writerow({
                    "key": key, "frame": fi,
                    "rows": getattr(ds, "Rows", ""), "cols": getattr(ds, "Columns", ""),
                    "n_frames": n_frames,
                    "base_boxes": len(b_boxes), "base_pii": len(b_pii),
                    "base_date": b_date, "base_date_text": b_dtext,
                    "base_sec": f"{b_sec:.2f}",
                    "enh_boxes": len(e_boxes), "enh_pii": len(e_pii),
                    "enh_date": e_date, "enh_date_text": e_dtext,
                    "enh_sec": f"{e_sec:.2f}",
                    "extra_pii": "|".join(extra[:20]),
                    "verdict": verdict, "error": "",
                })
                fh.flush()
                print(f"  [{i}/{len(keys)}] {verdict:<11} "
                      f"boxes {len(b_boxes)}->{len(e_boxes)}  "
                      f"pii {len(b_pii)}->{len(e_pii)}  "
                      f"{b_sec:.1f}s->{e_sec:.1f}s  "
                      f"{os.path.basename(key)[:40]}")
        except Exception as exc:                       # noqa: BLE001
            tally["ERROR"] += 1
            writer.writerow({"key": key, "verdict": "ERROR",
                             "error": f"{type(exc).__name__}: {exc}"})
            fh.flush()
            print(f"  [{i}/{len(keys)}] ERROR       {type(exc).__name__}: "
                  f"{str(exc)[:60]}  {os.path.basename(key)[:40]}")

    fh.close()

    # ---- summary ------------------------------------------------------
    print(f"\n{'=' * 70}")
    print("  SUMMARY")
    print(f"{'=' * 70}")
    for k in ("FIXED", "BOTH_OK", "BOTH_MISS", "REGRESSION", "ERROR"):
        print(f"  {k:<12} {tally[k]:>6}")
    print(f"\n  extra PII strings found only by enhanced: {extra_total:,}")
    print("    ^ false-positive proxy -- inspect the extra_pii column before")
    print("      enabling enhanced_small_text on a large set.")

    if regressions:
        print(f"\n  !! {len(regressions)} REGRESSION(S) -- baseline found a date, "
              f"enhanced did not:")
        for key, txt in regressions[:10]:
            print(f"       {key}  (baseline saw {txt!r})")
        print("     These matter more than the fixes. Investigate before adopting.")

    if fixes:
        print(f"\n  {len(fixes)} file(s) newly catching a date:")
        for key, txt in fixes[:10]:
            print(f"       {key}  -> {txt!r}")

    print(f"\n  Per-file detail -> {os.path.abspath(OUTPUT_CSV)}")
    print("  NOTE: this compares DETECTION+CLASSIFICATION only. It does not")
    print("        write redacted pixels; box coverage should still be checked")
    print("        visually on a sample.")


if __name__ == "__main__":
    main()
