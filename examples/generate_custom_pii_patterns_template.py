#!/usr/bin/env python
"""Generate a custom PII regex pattern template JSON file.

This helper creates a JSON file consumable by:
- CLI: --custom-pii-patterns <path>
- Python API: custom_pii_patterns=<path>

Examples:
  python examples/generate_custom_pii_patterns_template.py
  python examples/generate_custom_pii_patterns_template.py --output examples/my_custom_patterns.json
  python examples/generate_custom_pii_patterns_template.py --types SITE_ID ALT_DATE ACCESSION
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List


SUGGESTED_PATTERNS: Dict[str, str] = {
    "SITE_SPECIFIC_ID": r"\\b[A-Z]{2}-\\d{4}-[A-Z]{3}\\b",
    "ALT_DATE_YYYYMMDD": r"\\b(?:19|20)\\d{2}(?:0[1-9]|1[0-2])(?:0[1-9]|[12]\\d|3[01])\\b",
    "ALT_DATE_DD_MON_YYYY": r"\\b(?:0?[1-9]|[12]\\d|3[01])[- ](?:JAN|FEB|MAR|APR|MAY|JUN|JUL|AUG|SEP|OCT|NOV|DEC)[- ](?:19|20)\\d{2}\\b",
    "ACCESSION_CODE": r"\\bACC[- ]?\\d{8}\\b",
    "TRIAL_SUBJECT_ID": r"\\bSUBJ[_-]?\\d{5,7}\\b",
    "MRN_PREFIXED": r"\\bMRN[:\\s-]*\\d{6,12}\\b",
}


def _sanitize_key(value: str) -> str:
    return value.strip().upper().replace(" ", "_")


def build_patterns_from_types(types: List[str]) -> Dict[str, str]:
    """Build a template dictionary for requested custom PII types."""
    patterns: Dict[str, str] = {}

    for raw_type in types:
        key = _sanitize_key(raw_type)
        if not key:
            continue

        if key in SUGGESTED_PATTERNS:
            patterns[key] = SUGGESTED_PATTERNS[key]
        else:
            patterns[key] = r"\\bYOUR_REGEX_HERE\\b"

    return patterns


def interactive_type_collection() -> List[str]:
    """Collect type names from user input."""
    print("Enter custom PII type names, one per line (empty line to finish):")
    collected: List[str] = []

    while True:
        value = input("  PII type: ").strip()
        if not value:
            break
        collected.append(value)

    return collected


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate a custom PII regex JSON template for DEID Lab."
    )
    parser.add_argument(
        "--output",
        default="examples/custom_pii_patterns.generated.json",
        help="Output JSON path (default: examples/custom_pii_patterns.generated.json)",
    )
    parser.add_argument(
        "--types",
        nargs="*",
        default=None,
        help="Custom PII type names (e.g., SITE_SPECIFIC_ID ALT_DATE ACCESSION_CODE)",
    )
    parser.add_argument(
        "--include-suggested",
        action="store_true",
        help="Include all suggested example patterns in addition to requested types.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    output_path = Path(args.output)

    if args.types is None:
        requested_types = interactive_type_collection()
    else:
        requested_types = args.types

    patterns = build_patterns_from_types(requested_types)

    if args.include_suggested:
        for key, value in SUGGESTED_PATTERNS.items():
            patterns.setdefault(key, value)

    if not patterns:
        patterns = {
            "EXAMPLE_CUSTOM_ID": r"\\b[A-Z]{2}-\\d{6}\\b",
            "EXAMPLE_CUSTOM_DATE": r"\\b\\d{2}[./-]\\d{2}[./-]\\d{4}\\b",
        }

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as file_handle:
        json.dump(patterns, file_handle, indent=2)

    print(f"Wrote custom PII regex template: {output_path}")
    print("Use it with:")
    print(f"  python -m deid_lab.cli run ... --custom-pii-patterns \"{output_path}\"")


if __name__ == "__main__":
    main()
