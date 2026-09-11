"""Deciding whether a piece of OCR text looks like a date.

Used by the enhanced-OCR validation harness to judge whether a detection is a
residual burned-in date.  Kept in the library rather than the harness so the
criterion is testable without AWS or a model load, and so anything else that
needs the same judgement uses the same rule.

Why this is stricter than it looks like it should be
---------------------------------------------------
The first version of the criterion was::

    NUMERIC_DATE_RE = re.compile(r"\\b\\d{1,4}[-/.]\\d{1,2}[-/.]\\d{1,4}\\b")
    is_date_text = MONTH_RE.search(text) or NUMERIC_DATE_RE.search(text)
    is_date      = is_date_label(label) or is_date_text(text)

On a validation run over de-identified echo frames that produced **10 false
flags out of 13**, from two causes:

* The numeric pattern allowed *different* separators on either side, so the
  ultrasound measurement ``1.8/3.6`` parsed as a date.
* The label arm trusted GLiNER, which labels short decimals such as ``5.08``
  and ``2.13`` as dates.  Because the two arms were OR-ed, a bad label alone
  was enough to flag a box.

Both are fixed here.  The separator must be consistent, every component must
be a plausible day / month / year, and **the label no longer participates in
the decision** -- see :func:`label_hints_date`.

Also tightened: the month pattern had no trailing boundary, so ``\\bmar``
matched "MARKER" and ``may`` matched "MAYO".
"""
from __future__ import annotations

import re
from typing import Optional, Tuple

__all__ = [
    "looks_like_date",
    "date_match_reason",
    "has_month_token",
    "has_separated_date",
    "has_dicom_date",
    "label_hints_date",
]

# A three-letter abbreviation, optionally completed to the full month name.
#
# Bounded by "not a letter" rather than \b, which is deliberate. A word
# boundary would reject "05NOV03" -- a digit next to a letter is not a
# boundary -- and OCR routinely loses the spaces in "05 NOV 03". Excluding
# only letters still rejects MARKER, MAYO and SEPTAL while allowing a month
# token wedged between digits.
MONTH_RE = re.compile(
    r"(?<![A-Za-z])"
    r"(?:jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|jun(?:e)?|"
    r"jul(?:y)?|aug(?:ust)?|sept?(?:ember)?|oct(?:ober)?|nov(?:ember)?|"
    r"dec(?:ember)?)"
    r"(?![A-Za-z])",
    re.I,
)

# Three numeric components joined by the SAME separator.  The \2 backreference
# is what rejects "1.8/3.6".
SEPARATED_DATE_RE = re.compile(r"\b(\d{1,4})([-/.])(\d{1,2})\2(\d{1,4})\b")

# The DICOM DA form, YYYYMMDD, as it would appear if a header date were burned
# into the pixels.  Ranges are enforced in the pattern itself.
DICOM_DATE_RE = re.compile(
    r"(?<!\d)(?:19|20)\d{2}(?:0[1-9]|1[0-2])(?:0[1-9]|[12]\d|3[01])(?!\d)"
)

# Retained for reporting only.  Not part of the decision.
DATE_LABEL_HINTS = ("date", "dob", "birth")


def _plausible_component(value: str) -> bool:
    """Could this number be a day, a month, or a year?

    Accepts 1-99 (day, month, or two-digit year) and 1900-2099 (four-digit
    year).  Rejects zero, three-digit values, and years outside that window --
    which is what keeps ``1.100.3`` from parsing as a date.
    """
    number = int(value)
    return 1 <= number <= 99 or 1900 <= number <= 2099


def has_month_token(text: str) -> bool:
    """True when the text contains a month name or its abbreviation."""
    return bool(text) and MONTH_RE.search(text) is not None


def has_separated_date(text: str) -> bool:
    """True for three plausible components joined by one consistent separator."""
    if not text:
        return False
    for match in SEPARATED_DATE_RE.finditer(text):
        first, _sep, second, third = match.groups()
        if all(_plausible_component(part) for part in (first, second, third)):
            return True
    return False


def has_dicom_date(text: str) -> bool:
    """True for an 8-digit YYYYMMDD run, the DICOM DA form."""
    return bool(text) and DICOM_DATE_RE.search(text) is not None


def looks_like_date(text: Optional[str]) -> bool:
    """Whether *text* should be treated as a residual date.

    The label is deliberately not an argument: GLiNER's date label on its own
    was the largest single source of false flags.
    """
    if not text:
        return False
    return (
        has_month_token(text)
        or has_separated_date(text)
        or has_dicom_date(text)
    )


def date_match_reason(text: Optional[str]) -> Optional[str]:
    """Which rule fired, for review output.  ``None`` when nothing matched."""
    if not text:
        return None
    if has_month_token(text):
        return "month"
    if has_separated_date(text):
        return "separated"
    if has_dicom_date(text):
        return "dicom_da"
    return None


def label_hints_date(label: Optional[str]) -> bool:
    """Whether a detector *label* suggests a date.

    Kept so a run can still report what the detector thought, and so the
    disagreement between label and text stays visible.  It must not be OR-ed
    into :func:`looks_like_date`: GLiNER labels ``5.08`` and ``2.13`` as dates,
    and doing so is what produced 10 of 13 false flags.
    """
    return bool(label) and any(
        hint in str(label).lower() for hint in DATE_LABEL_HINTS
    )
