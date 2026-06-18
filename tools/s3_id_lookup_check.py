"""
S3 Folder ID vs Lookup Table Matcher
=====================================
Lists top-level folders under an S3 prefix, strips any '-C' suffix,
checks each ID against a CSV/TSV lookup table, and writes a filterable
CSV report. Also uploads an unmatched-only report to the S3 bucket root.

Use this tool to verify that all patient IDs in the S3 data are present
in the lookup table before running the de-identification pipeline.

Requirements: boto3
Usage:        python s3_id_lookup_check.py
"""

import csv
import os
import re

import boto3

# ============================================================
# CONFIGURATION — edit these before running
# ============================================================

# S3 location
BUCKET = "your-bucket-name"
PREFIX = "VISIT01/"  # trailing slash required

# AWS credentials (leave empty to use env vars / IAM role)
AWS_ACCESS_KEY_ID = os.environ.get("AWS_ACCESS_KEY_ID", "")
AWS_SECRET_ACCESS_KEY = os.environ.get("AWS_SECRET_ACCESS_KEY", "")
AWS_REGION = "us-east-1"

# Lookup table (CSV or TSV — auto-detected)
LOOKUP_TABLE_PATH = "/path/to/lookup_table.csv"
LOOKUP_ID_COLUMN = "PatientID"          # column with original IDs
LOOKUP_MAPPED_COLUMN = "BlindedID"      # column with replacement IDs

# Output
OUTPUT_CSV = "s3_id_lookup_report.csv"


# ============================================================
# 1. Load lookup table
# ============================================================

def load_lookup_table(path, id_col, mapped_col):
    """Load CSV or TSV lookup table into a dict: original_id -> mapped_id.

    Auto-detects delimiter using csv.Sniffer. Falls back to comma if
    detection fails.
    """
    # Detect delimiter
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
            delimiter = "\t" if "\t" in sample else ","
            reader = csv.DictReader(f, delimiter=delimiter)

        available_cols = reader.fieldnames or []
        if id_col not in available_cols:
            raise ValueError(
                f"Column '{id_col}' not found. Available: {available_cols}"
            )
        for row in reader:
            orig = row[id_col].strip()
            mapped = row.get(mapped_col, "").strip() if mapped_col in available_cols else ""
            if orig:
                lookup[orig] = mapped
    return lookup


# ============================================================
# 2. List S3 top-level folders
# ============================================================

def list_s3_folders(bucket, prefix):
    """Return list of top-level folder names under the given S3 prefix."""
    s3 = boto3.client(
        "s3",
        region_name=AWS_REGION,
        aws_access_key_id=AWS_ACCESS_KEY_ID or None,
        aws_secret_access_key=AWS_SECRET_ACCESS_KEY or None,
    )
    paginator = s3.get_paginator("list_objects_v2")
    folders = []
    for page in paginator.paginate(Bucket=bucket, Prefix=prefix, Delimiter="/"):
        for cp in page.get("CommonPrefixes", []):
            # cp["Prefix"] looks like "VISIT01/ABC123/"
            folder_name = cp["Prefix"][len(prefix):].rstrip("/")
            if folder_name:
                folders.append(folder_name)
    return sorted(folders)


# ============================================================
# 3. Match and write report
# ============================================================

def strip_c_suffix(folder_name):
    """Strip a trailing '-C' (case-insensitive) from a folder name."""
    return re.sub(r"-[Cc]$", "", folder_name)


def main():
    print(f"Loading lookup table: {LOOKUP_TABLE_PATH}")
    lookup = load_lookup_table(LOOKUP_TABLE_PATH, LOOKUP_ID_COLUMN, LOOKUP_MAPPED_COLUMN)
    print(f"  Loaded {len(lookup)} IDs from lookup table")

    print(f"\nListing folders under s3://{BUCKET}/{PREFIX} ...")
    folders = list_s3_folders(BUCKET, PREFIX)
    print(f"  Found {len(folders)} folders")

    # Build report rows
    rows = []
    matched = 0
    unmatched = 0
    for folder in folders:
        base_id = strip_c_suffix(folder)
        has_c = folder != base_id
        found = base_id in lookup
        mapped_id = lookup.get(base_id, "")
        rows.append({
            "folder_name": folder,
            "base_id": base_id,
            "has_c_suffix": has_c,
            "in_lookup_table": found,
            "mapped_id": mapped_id,
        })
        if found:
            matched += 1
        else:
            unmatched += 1

    # Write full report CSV locally
    fieldnames = ["folder_name", "base_id", "has_c_suffix", "in_lookup_table", "mapped_id"]
    with open(OUTPUT_CSV, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    print(f"\n{'='*50}")
    print(f"SUMMARY")
    print(f"{'='*50}")
    print(f"  Total folders:  {len(folders)}")
    print(f"  Matched:        {matched}")
    print(f"  Unmatched:      {unmatched}")
    print(f"\n  Full report written to: {OUTPUT_CSV}")

    # -----------------------------------------------------------------
    # 4. Write unmatched-only report and upload to S3 bucket root
    # -----------------------------------------------------------------
    unmatched_csv = "unmatched_ids.csv"
    unmatched_rows = [r for r in rows if not r["in_lookup_table"]]

    fieldnames_unmatched = ["folder_name", "base_id", "has_c_suffix"]
    with open(unmatched_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames_unmatched, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(unmatched_rows)

    # Upload to bucket root
    s3 = boto3.client(
        "s3",
        region_name=AWS_REGION,
        aws_access_key_id=AWS_ACCESS_KEY_ID or None,
        aws_secret_access_key=AWS_SECRET_ACCESS_KEY or None,
    )
    s3.upload_file(unmatched_csv, BUCKET, unmatched_csv)
    print(f"  Unmatched report ({len(unmatched_rows)} IDs) uploaded to s3://{BUCKET}/{unmatched_csv}")


if __name__ == "__main__":
    main()
