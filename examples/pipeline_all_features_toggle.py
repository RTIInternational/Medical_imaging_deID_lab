#!/usr/bin/env python
"""Editable example script to run DEID Lab with all feature toggles.

Usage:
1) Edit the CONFIG section below.
2) Run: python examples/pipeline_all_features_toggle.py
"""

from pathlib import Path

from deid_lab.pipeline.batch import BatchPipeline


# ==============================
# EDITABLE CONFIGURATION
# ==============================
CONFIG = {
    # Required paths
    "recipe_path": r"c:\path\to\recipe.dicom",
    "input_dir": r"c:\path\to\input",
    "output_dir": r"c:\path\to\output",
    # Optional audit dir (None -> {output_dir}/audit)
    "audit_dir": None,

    # OCR + pixel processing toggles
    "enable_ocr": True,
    "use_gpu": False,

    # Compression toggle: "none" | "jpeg" | "jpeg2000" | "rle"
    "compression": "jpeg2000",

    # Lookup table toggles (controls header replacement + path ID replacement)
    "use_lookup_table": True,
    "lookup_table_path": r"c:\path\to\lookup_table.tsv",

    # Archive processing toggles
    # If input_dir points to ZIP/TAR archive, these control output format
    # replace_path_ids: Replace patient IDs in archive directory structure
    # preserve_archive_format: Output in same format as input (True) or uncompressed (False)
    "replace_path_ids": False,
    "preserve_archive_format": True,

    # PII handling mode:
    # False -> redact detected PII regions
    # True  -> draw boxes around detected PII regions
    "mark_pii_mode": False,

    # Spreadsheet export for detected PII (CSV)
    # Set to None to disable CSV export
    # Recommended when mark_pii_mode=True
    "pii_output_csv": r"c:\path\to\output\detected_pii.csv",

    # Custom regex PII patterns (JSON object: {"TYPE": "regex"})
    # Useful for site-specific IDs or date formats not captured by GLiNER
    "use_custom_pii_patterns": False,
    "custom_pii_patterns_path": r"c:\path\to\custom_pii_patterns.json",

    # Multi-frame OCR: when True, run OCR on every frame in redact mode
    # (slower but catches text that only appears on certain frames).
    # Scan mode always OCRs all frames regardless of this setting.
    "ocr_all_frames": False,

    # Patient tag matching: fuzzy-match OCR text against the original
    # PatientName and PatientID tags to catch name/ID text burned into pixels.
    "match_patient_tags": False,
}


def _resolve_config(cfg: dict) -> dict:
    """Validate and normalize config values for pipeline usage."""
    recipe_path = Path(cfg["recipe_path"])
    input_dir = Path(cfg["input_dir"])
    output_dir = Path(cfg["output_dir"])

    if not recipe_path.exists():
        raise FileNotFoundError(f"Recipe not found: {recipe_path}")
    if not input_dir.exists():
        raise FileNotFoundError(f"Input directory not found: {input_dir}")

    audit_dir = Path(cfg["audit_dir"]) if cfg["audit_dir"] else None

    lookup_table = None
    if cfg.get("use_lookup_table", False):
        lookup_path_raw = cfg.get("lookup_table_path")
        if not lookup_path_raw:
            raise ValueError("use_lookup_table=True but lookup_table_path is empty")
        lookup_path = Path(lookup_path_raw)
        if not lookup_path.exists():
            raise FileNotFoundError(f"Lookup table not found: {lookup_path}")
        lookup_table = str(lookup_path)

    custom_pii_patterns = None
    if cfg.get("use_custom_pii_patterns", False):
        custom_path_raw = cfg.get("custom_pii_patterns_path")
        if not custom_path_raw:
            raise ValueError(
                "use_custom_pii_patterns=True but custom_pii_patterns_path is empty"
            )
        custom_path = Path(custom_path_raw)
        if not custom_path.exists():
            raise FileNotFoundError(
                f"Custom PII pattern file not found: {custom_path}"
            )
        custom_pii_patterns = str(custom_path)

    mark_pii_mode = bool(cfg.get("mark_pii_mode", False))
    enable_ocr = bool(cfg.get("enable_ocr", True))

    if mark_pii_mode and not enable_ocr:
        raise ValueError("mark_pii_mode=True requires enable_ocr=True")

    pii_output_csv = cfg.get("pii_output_csv")
    if pii_output_csv:
        pii_output_file = str(Path(pii_output_csv))
    elif mark_pii_mode:
        pii_output_file = str(output_dir / "detected_pii.csv")
    else:
        pii_output_file = None

    compression = str(cfg.get("compression", "none")).lower().strip()

    replace_path_ids = bool(cfg.get("replace_path_ids", False))
    preserve_archive_format = bool(cfg.get("preserve_archive_format", True))

    return {
        "recipe_path": str(recipe_path),
        "input_dir": str(input_dir),
        "output_dir": str(output_dir),
        "audit_dir": str(audit_dir) if audit_dir else None,
        "enable_ocr": enable_ocr,
        "use_gpu": bool(cfg.get("use_gpu", False)),
        "compression": compression,
        "lookup_table": lookup_table,
        "custom_pii_patterns": custom_pii_patterns,
        "mark_pii_mode": mark_pii_mode,
        "pii_output_file": pii_output_file,
        "replace_path_ids": replace_path_ids,
        "preserve_archive_format": preserve_archive_format,
        "ocr_all_frames": bool(cfg.get("ocr_all_frames", False)),
        "match_patient_tags": bool(cfg.get("match_patient_tags", False)),
    }


def main() -> None:
    settings = _resolve_config(CONFIG)

    print("DEID Lab pipeline run")
    print("=" * 40)
    for key in (
        "recipe_path",
        "input_dir",
        "output_dir",
        "audit_dir",
        "enable_ocr",
        "use_gpu",
        "compression",
        "lookup_table",
        "custom_pii_patterns",
        "mark_pii_mode",
        "pii_output_file",
        "replace_path_ids",
        "preserve_archive_format",
        "ocr_all_frames",
        "match_patient_tags",
    ):
        print(f"{key}: {settings[key]}")
    print("=" * 40)

    pipeline = BatchPipeline(
        recipe_path=settings["recipe_path"],
        enable_ocr=settings["enable_ocr"],
        use_gpu=settings["use_gpu"],
        compression=settings["compression"],
        lookup_table=settings["lookup_table"],
        custom_pii_patterns=settings["custom_pii_patterns"],
        mark_pii_mode=settings["mark_pii_mode"],
        pii_output_file=settings["pii_output_file"],
        replace_path_ids=settings["replace_path_ids"],
        preserve_archive_format=settings["preserve_archive_format"],
        ocr_all_frames=settings["ocr_all_frames"],
        match_patient_tags=settings["match_patient_tags"],
    )

    job = pipeline.run_job(
        input_dir=settings["input_dir"],
        output_dir=settings["output_dir"],
        audit_dir=settings["audit_dir"],
    )

    print("\nJob finished")
    print("-" * 40)
    print(f"Job ID: {job.job_id}")
    print(f"Status: {job.status}")
    print(f"Total files: {job.total_files}")
    print(f"Processed: {job.processed_files}")
    print(f"Failed: {job.failed_files}")

    if job.errors:
        print("\nErrors:")
        for err in job.errors[:10]:
            print(f"- {err}")


if __name__ == "__main__":
    main()
