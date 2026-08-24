"""
S3 Patient ID Catalogue (with sampled header verification)
==========================================================
Catalogues every distinct patient ID under an S3 prefix.

IDs are derived from the *folder names* directly beneath ``PREFIX`` -- fast,
because it needs only a handful of LIST calls. That assumption is then
**verified** by sampling a few DICOM files inside each folder and comparing
their ``PatientID`` header against the folder-derived ID.

Folder names carry a suffix that is stripped to obtain the ID, e.g.::

    001234(2009-01-01)   ->   id=001234   suffix=2009-01-01

Because each folder's suffix differs (it is a visit date), **one patient ID
may legitimately span several folders**. The catalogue aggregates accordingly;
multiple folders per ID is reported as a count, not an error.

Suffix handling is driven by ``SUFFIX_RULES`` / ``DATE_FORMATS`` -- add entries
there to support new suffix shapes or date formats without touching any logic.

Outputs
-------
  patient_id_catalogue.csv   one row per DISTINCT patient ID  (the deliverable)
  folder_id_audit.csv        one row per folder, with verification status
  id_discrepancies.csv       non-matching rows only, for review

NOTE ON LEADING ZEROS
    IDs are treated as strings throughout and never coerced to int, so
    "001234" keeps its padding. Be aware that Excel strips leading zeros when
    opening a CSV -- "001234" will display as 1234. Import as text, or read the
    files with pandas (dtype=str), when reviewing.

Requirements: boto3, pydicom
Usage:        python s3_patient_id_catalogue.py
"""

import csv
import os
import re
import sys
import threading
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from io import BytesIO

import boto3
import pydicom
from botocore.config import Config

# ============================================================
# CONFIGURATION - edit these before running
# ============================================================

BUCKET = "your-bucket-name"
PREFIX = "VISIT01/"                 # trailing slash required

AWS_ACCESS_KEY_ID = os.environ.get("AWS_ACCESS_KEY_ID", "")
AWS_SECRET_ACCESS_KEY = os.environ.get("AWS_SECRET_ACCESS_KEY", "")
AWS_REGION = "us-east-1"

# ------------------------------------------------------------
# Folder-name -> patient ID
#
# Rules are tried IN ORDER; the first match wins, so put the most specific
# first. Group 1 of the pattern is the captured suffix payload. To broaden
# support, uncomment or add entries -- no logic changes needed.
# ------------------------------------------------------------
SUFFIX_RULES = [
    {"name": "paren_iso_date", "pattern": r"\s*\((\d{4}-\d{2}-\d{2})\)\s*$"},
    # {"name": "paren_us_date",  "pattern": r"\s*\((\d{2}/\d{2}/\d{4})\)\s*$"},
    # {"name": "paren_compact",  "pattern": r"\s*\((\d{8})\)\s*$"},
    # {"name": "paren_any",      "pattern": r"\s*\(([^)]*)\)\s*$"},   # generic catch-all
    # {"name": "dash_c",         "pattern": r"(-[Cc])$"},             # legacy -C suffix
]

# strptime formats tried against the captured suffix, in order.
# A suffix that matches no format is still recorded, just not parsed.
DATE_FORMATS = ["%Y-%m-%d"]

# True  -> a folder whose name matches no SUFFIX_RULE is flagged as a finding
# False -> the whole folder name is taken as the patient ID
SUFFIX_REQUIRED = True

# ------------------------------------------------------------
# Verification
# ------------------------------------------------------------
# 0     -> skip verification entirely (catalogue from folder names only, LIST-only)
# 1..n  -> sample this many DICOM files per folder
# None  -> full scan: read every DICOM in every folder
SAMPLE_PER_FOLDER = 5

# How the header PatientID is compared with the folder-derived ID.
#   "exact"               strict string equality
#   "strip_leading_zeros" ignore zero padding      (001234 == 1234)
#   "casefold"            ignore case
#   "both"                ignore padding AND case
# A loose comparison always runs alongside "exact"; when exact fails but loose
# succeeds the status is match_normalised rather than mismatch, so padding or
# casing inconsistencies are visible without being reported as real errors.
ID_COMPARISON = "exact"

# Bytes to range-read per file when looking for the header, escalating in
# order. DICOM headers sit before pixel data, so the first step usually
# suffices; a full fetch is the last resort.
HEADER_PROBE_LADDER = (16384, 131072)

# A Part-10 DICOM cannot be smaller than 132 bytes (128-byte preamble + "DICM").
# This also skips S3's zero-byte folder-marker objects.
MIN_DICOM_BYTES = 132

WORKERS = 32                        # folders are processed concurrently

# ------------------------------------------------------------
# Lookup table (optional; leave None to skip)
# ------------------------------------------------------------
LOOKUP_TABLE_PATH = None            # e.g. "/path/to/lookup_table.csv"
LOOKUP_ID_COLUMN = "PatientID"
LOOKUP_MAPPED_COLUMN = "BlindedID"

# ------------------------------------------------------------
# Output
# ------------------------------------------------------------
CATALOGUE_CSV = "patient_id_catalogue.csv"
FOLDER_AUDIT_CSV = "folder_id_audit.csv"
DISCREPANCY_CSV = "id_discrepancies.csv"

# Opt-in. When True, the reports are uploaded to the bucket root. Off by
# default -- writing into the bucket you are auditing should be deliberate.
UPLOAD_REPORTS_TO_S3 = False

# Filenames that are definitely not DICOM
_SKIP_EXTENSIONS = {
    ".txt", ".xml", ".json", ".csv", ".pdf", ".html", ".log",
    ".zip", ".tar", ".gz", ".tgz", ".png", ".jpg", ".jpeg",
    ".bmp", ".tiff", ".gif", ".mp4", ".avi", ".mov", ".xlsx",
    ".xls", ".doc", ".docx", ".pptx", ".py", ".sh", ".bat",
    ".md", ".yaml", ".yml", ".ini", ".cfg",
}


# ============================================================
# S3 clients (thread-local: client construction is not guaranteed thread-safe)
# ============================================================

_local = threading.local()
_client_lock = threading.Lock()
_cfg = Config(
    max_pool_connections=max(WORKERS, 10),   # botocore defaults to 10
    retries={"max_attempts": 5, "mode": "adaptive"},
)


def s3_client():
    if not hasattr(_local, "client"):
        with _client_lock:
            _local.client = boto3.client(
                "s3",
                region_name=AWS_REGION,
                aws_access_key_id=AWS_ACCESS_KEY_ID or None,
                aws_secret_access_key=AWS_SECRET_ACCESS_KEY or None,
                config=_cfg,
            )
    return _local.client


# ============================================================
# 1. Lookup table (unchanged from s3_id_lookup_check.py)
# ============================================================

def load_lookup_table(path, id_col, mapped_col):
    """Load a CSV or TSV lookup table into a dict: original_id -> mapped_id.

    Delimiter is auto-detected with csv.Sniffer, falling back to comma.
    Values are kept as strings so zero-padded IDs survive intact.
    """
    with open(path, newline="", encoding="utf-8-sig") as f:
        sample = f.read(4096)
    try:
        dialect = csv.Sniffer().sniff(sample, delimiters="\t,;|")
    except csv.Error:
        dialect = None

    lookup = {}
    with open(path, newline="", encoding="utf-8-sig") as f:
        if dialect:
            reader = csv.DictReader(f, dialect=dialect)
        else:
            reader = csv.DictReader(f, delimiter="\t" if "\t" in sample else ",")

        available = reader.fieldnames or []
        if id_col not in available:
            raise ValueError(f"Column '{id_col}' not found. Available: {available}")
        for row in reader:
            orig = (row.get(id_col) or "").strip()
            mapped = (row.get(mapped_col) or "").strip() if mapped_col in available else ""
            if orig:
                lookup[orig] = mapped
    return lookup


# ============================================================
# 2. Folder enumeration (unchanged from s3_id_lookup_check.py)
# ============================================================

def list_s3_folders(bucket, prefix):
    """Return the top-level folder names directly beneath *prefix*."""
    paginator = s3_client().get_paginator("list_objects_v2")
    folders = []
    for page in paginator.paginate(Bucket=bucket, Prefix=prefix, Delimiter="/"):
        for cp in page.get("CommonPrefixes", []):
            name = cp["Prefix"][len(prefix):].rstrip("/")
            if name:
                folders.append(name)
    return sorted(folders)


# ============================================================
# 3. Folder name -> (patient_id, suffix, parsed date, rule)
# ============================================================

def split_folder_name(name):
    """Split a folder name into its patient ID and suffix.

    Returns (patient_id, suffix_raw, date_parsed, rule_name). rule_name is
    "(none)" when no SUFFIX_RULE matched.
    """
    for rule in SUFFIX_RULES:
        match = re.search(rule["pattern"], name)
        if not match:
            continue
        patient_id = name[:match.start()].strip()
        payload = match.group(1)
        parsed = ""
        for fmt in DATE_FORMATS:
            try:
                parsed = datetime.strptime(payload, fmt).date().isoformat()
                break
            except ValueError:
                continue
        return patient_id, payload, parsed, rule["name"]
    return name.strip(), "", "", "(none)"


def _loose(value):
    """Normalise an ID for the tolerant comparison."""
    if value is None:
        return None
    out = str(value).strip()
    if ID_COMPARISON in ("strip_leading_zeros", "both"):
        out = out.lstrip("0") or "0"
    if ID_COMPARISON in ("casefold", "both"):
        out = out.casefold()
    return out


# ============================================================
# 4. Sampling and header reads
# ============================================================

def _skip_extension(key):
    ext = os.path.splitext(key.rsplit("/", 1)[-1])[1].lower()
    return ext in _SKIP_EXTENSIONS


def _candidate_keys(objects, folder_prefix):
    return [
        o["Key"] for o in objects
        if not o["Key"].endswith("/")
        and o["Size"] >= MIN_DICOM_BYTES
        and not _skip_extension(o["Key"])
    ]


def sample_keys(bucket, folder_prefix, k):
    """Pick up to *k* candidate DICOM keys, spread across the folder.

    Depth-agnostic: a single flat listing returns objects at any level, which
    are then grouped by their first path segment below *folder_prefix* and
    sampled round-robin across those groups. Sampling adjacent files would be
    a weak check -- they are usually the same series and agree trivially.

    k=None means every candidate (full scan).
    Returns (picked_keys, n_candidates_seen, truncated).
    """
    client = s3_client()

    if k is None:
        paginator = client.get_paginator("list_objects_v2")
        keys = []
        for page in paginator.paginate(Bucket=bucket, Prefix=folder_prefix):
            keys.extend(_candidate_keys(page.get("Contents", []), folder_prefix))
        return keys, len(keys), False

    resp = client.list_objects_v2(Bucket=bucket, Prefix=folder_prefix, MaxKeys=1000)
    keys = _candidate_keys(resp.get("Contents", []), folder_prefix)
    truncated = bool(resp.get("IsTruncated", False))
    if not keys or k <= 0:
        return [], len(keys), truncated

    groups = defaultdict(list)
    for key in keys:
        remainder = key[len(folder_prefix):]
        segment = remainder.split("/", 1)[0] if "/" in remainder else "(files)"
        groups[segment].append(key)

    picked = []
    if len(groups) > 1:
        buckets = [list(groups[g]) for g in sorted(groups)]
        while len(picked) < k:
            progressed = False
            for b in buckets:
                if b and len(picked) < k:
                    picked.append(b.pop(0))
                    progressed = True
            if not progressed:
                break
    elif len(keys) <= k:
        picked = list(keys)
    else:
        step = len(keys) / float(k)
        picked = [keys[int(i * step)] for i in range(k)]

    return picked[:k], len(keys), truncated


def _clean(value):
    if value is None:
        return None
    text = str(value).strip()
    return text or None


def read_header(bucket, key):
    """Range-read a DICOM header and pull the ID tags.

    Escalates through HEADER_PROBE_LADDER, then a full fetch. Validity is
    judged by a successful tag read rather than the DICM magic bytes: files
    written without the 128-byte preamble fail that test yet parse fine.
    """
    client = s3_client()
    last_error = ""
    for want in list(HEADER_PROBE_LADDER) + [None]:
        try:
            if want is None:
                body = client.get_object(Bucket=bucket, Key=key)["Body"].read()
            else:
                body = client.get_object(
                    Bucket=bucket, Key=key, Range=f"bytes=0-{want - 1}"
                )["Body"].read()

            ds = pydicom.dcmread(BytesIO(body), force=True, stop_before_pixels=True)
            patient_id = _clean(getattr(ds, "PatientID", None))
            patient_name = _clean(getattr(ds, "PatientName", None))

            # Nothing usable parsed out -- try a bigger read before giving up.
            if patient_id is None and getattr(ds, "Rows", None) is None:
                last_error = "header incomplete"
                continue

            return {"key": key, "patient_id": patient_id,
                    "patient_name": patient_name, "error": ""}
        except Exception as exc:                      # noqa: BLE001
            last_error = f"{exc.__class__.__name__}: {exc}"
            continue

    return {"key": key, "patient_id": None, "patient_name": None,
            "error": last_error or "unreadable"}


# ============================================================
# 5. Per-folder audit
# ============================================================

def audit_folder(folder):
    """Derive the ID from *folder* and verify it against sampled headers."""
    patient_id, suffix, date_parsed, rule = split_folder_name(folder)
    folder_prefix = f"{PREFIX}{folder}/"

    row = {
        "folder_name": folder,
        "patient_id": patient_id,
        "date_suffix": suffix,
        "date_parsed": date_parsed,
        "suffix_rule": rule,
        "objects_seen": 0,
        "sampled": 0,
        "header_ids": "",
        "header_names": "",
        "truncated_listing": False,
        "status": "",
        "detail": "",
    }

    if not patient_id:
        row["status"] = "empty_id_after_strip"
        return row
    if rule == "(none)" and SUFFIX_REQUIRED:
        row["status"] = "no_suffix_matched"
        return row

    if SAMPLE_PER_FOLDER == 0:
        row["status"] = "not_verified"
        return row

    try:
        keys, n_seen, truncated = sample_keys(BUCKET, folder_prefix, SAMPLE_PER_FOLDER)
    except Exception as exc:                          # noqa: BLE001
        row["status"] = "read_error"
        row["detail"] = f"listing failed: {exc.__class__.__name__}: {exc}"
        return row

    row["objects_seen"] = n_seen
    row["truncated_listing"] = truncated

    if not keys:
        row["status"] = "no_dicom_found"
        return row

    reads = [read_header(BUCKET, k) for k in keys]
    row["sampled"] = len(reads)

    errors = [r["error"] for r in reads if r["error"]]
    header_ids = [r["patient_id"] for r in reads if r["patient_id"]]
    header_names = {r["patient_name"] for r in reads if r["patient_name"]}
    distinct = sorted(set(header_ids))

    row["header_ids"] = "|".join(distinct)
    row["header_names"] = "|".join(sorted(header_names))

    # A failed read must never masquerade as a data mismatch.
    if not header_ids:
        if errors:
            row["status"] = "read_error"
            row["detail"] = errors[0][:200]
        else:
            row["status"] = "missing_patient_id"
        return row

    if len(distinct) > 1:
        row["status"] = "multiple_ids_in_folder"
        row["detail"] = f"{len(distinct)} distinct header IDs sampled"
        return row

    header_id = distinct[0]
    if header_id == patient_id:
        row["status"] = "match"
    elif _loose(header_id) == _loose(patient_id):
        row["status"] = "match_normalised"
        row["detail"] = f"exact compare failed; equal under {ID_COMPARISON!r}"
    else:
        row["status"] = "mismatch"
        row["detail"] = f"folder={patient_id!r} header={header_id!r}"

    if errors:
        row["detail"] = (row["detail"] + " | " if row["detail"] else "") + \
                        f"{len(errors)} sampled file(s) unreadable"
    return row


# ============================================================
# 6. Main
# ============================================================

def main():
    if not PREFIX.endswith("/"):
        sys.exit("PREFIX must end with '/'")

    lookup = {}
    if LOOKUP_TABLE_PATH:
        print(f"Loading lookup table: {LOOKUP_TABLE_PATH}")
        lookup = load_lookup_table(LOOKUP_TABLE_PATH, LOOKUP_ID_COLUMN, LOOKUP_MAPPED_COLUMN)
        print(f"  {len(lookup):,} IDs loaded")
    else:
        print("No lookup table configured (LOOKUP_TABLE_PATH is None) - skipping cross-check")

    print(f"\nListing folders under s3://{BUCKET}/{PREFIX} ...")
    folders = list_s3_folders(BUCKET, PREFIX)
    print(f"  {len(folders):,} folders found")

    mode = ("names only (no verification)" if SAMPLE_PER_FOLDER == 0
            else "FULL SCAN" if SAMPLE_PER_FOLDER is None
            else f"sampling {SAMPLE_PER_FOLDER} file(s) per folder")
    print(f"  Verification: {mode}   workers={WORKERS}\n")

    rows = []
    with ThreadPoolExecutor(max_workers=WORKERS) as pool:
        for n, row in enumerate(pool.map(audit_folder, folders), 1):
            rows.append(row)
            if n % 100 == 0 or n == len(folders):
                print(f"  audited {n:,}/{len(folders):,}")

    # ---- aggregate into the distinct-ID catalogue ----------------------
    by_id = defaultdict(lambda: {"folders": [], "dates": [], "header_ids": set(),
                                 "statuses": Counter()})
    for r in rows:
        pid = r["patient_id"]
        if not pid:
            continue
        entry = by_id[pid]
        entry["folders"].append(r["folder_name"])
        if r["date_parsed"] or r["date_suffix"]:
            entry["dates"].append(r["date_parsed"] or r["date_suffix"])
        for hid in filter(None, r["header_ids"].split("|")):
            entry["header_ids"].add(hid)
        entry["statuses"][r["status"]] += 1

    # ---- reverse check: one header ID should map to ONE derived ID -----
    header_to_derived = defaultdict(set)
    for r in rows:
        for hid in filter(None, r["header_ids"].split("|")):
            header_to_derived[hid].add(r["patient_id"])
    ambiguous = {h: sorted(d) for h, d in header_to_derived.items() if len(d) > 1}

    # ---- write folder audit -------------------------------------------
    audit_cols = ["folder_name", "patient_id", "date_suffix", "date_parsed",
                  "suffix_rule", "objects_seen", "sampled", "header_ids",
                  "header_names", "truncated_listing", "status", "detail"]
    if lookup:
        audit_cols += ["in_lookup_table", "mapped_id"]
        for r in rows:
            r["in_lookup_table"] = r["patient_id"] in lookup
            r["mapped_id"] = lookup.get(r["patient_id"], "")

    with open(FOLDER_AUDIT_CSV, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=audit_cols, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)

    # ---- write the catalogue (the deliverable) -------------------------
    cat_cols = ["patient_id", "n_folders", "folders", "dates_seen",
                "header_ids_observed", "verification"]
    if lookup:
        cat_cols += ["in_lookup_table", "mapped_id"]

    with open(CATALOGUE_CSV, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cat_cols, extrasaction="ignore")
        w.writeheader()
        for pid in sorted(by_id):
            e = by_id[pid]
            verification = "|".join(f"{k}:{v}" for k, v in sorted(e["statuses"].items()))
            out = {
                "patient_id": pid,
                "n_folders": len(e["folders"]),
                "folders": ";".join(sorted(e["folders"])),
                "dates_seen": ";".join(sorted(e["dates"])),
                "header_ids_observed": ";".join(sorted(e["header_ids"])),
                "verification": verification,
            }
            if lookup:
                out["in_lookup_table"] = pid in lookup
                out["mapped_id"] = lookup.get(pid, "")
            w.writerow(out)

    # ---- discrepancies ------------------------------------------------
    clean_statuses = {"match", "match_normalised", "not_verified"}
    problems = [r for r in rows if r["status"] not in clean_statuses]
    with open(DISCREPANCY_CSV, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=audit_cols, extrasaction="ignore")
        w.writeheader()
        w.writerows(problems)

    # ---- summary ------------------------------------------------------
    counts = Counter(r["status"] for r in rows)
    multi = sum(1 for e in by_id.values() if len(e["folders"]) > 1)

    print(f"\n{'=' * 62}")
    print("  SUMMARY")
    print(f"{'=' * 62}")
    print(f"  Folders audited        : {len(rows):,}")
    print(f"  Distinct patient IDs   : {len(by_id):,}")
    print(f"  IDs in >1 folder       : {multi:,}   (expected - one per visit date)")
    print("\n  Folder status breakdown:")
    for status in sorted(counts):
        print(f"    {status:<24} {counts[status]:,}")

    if ambiguous:
        print(f"\n  !! {len(ambiguous)} header ID(s) map to MORE THAN ONE folder ID")
        print("     (suggests a misnamed folder):")
        for hid, derived in list(ambiguous.items())[:10]:
            print(f"       header {hid!r} -> {derived}")

    if lookup:
        missing = sorted(p for p in by_id if p not in lookup)
        print(f"\n  In lookup table        : {len(by_id) - len(missing):,}")
        print(f"  Missing from lookup    : {len(missing):,}")

    print(f"\n  Catalogue     -> {os.path.abspath(CATALOGUE_CSV)}")
    print(f"  Folder audit  -> {os.path.abspath(FOLDER_AUDIT_CSV)}")
    print(f"  Discrepancies -> {os.path.abspath(DISCREPANCY_CSV)} ({len(problems):,} rows)")

    if SAMPLE_PER_FOLDER not in (0, None):
        print(f"\n  NOTE: verification sampled up to {SAMPLE_PER_FOLDER} file(s) per folder.")
        print("        This proves consistency, not exhaustiveness - a file outside")
        print("        the sample could still differ. Set SAMPLE_PER_FOLDER = None")
        print("        to scan every file.")
    print("  NOTE: IDs are strings; Excel strips leading zeros from CSVs.")

    if UPLOAD_REPORTS_TO_S3:
        client = s3_client()
        for path in (CATALOGUE_CSV, FOLDER_AUDIT_CSV, DISCREPANCY_CSV):
            client.upload_file(path, BUCKET, os.path.basename(path))
            print(f"  uploaded s3://{BUCKET}/{os.path.basename(path)}")


if __name__ == "__main__":
    main()
