"""UID masking from lookup tables: one table per UID tag (``uid_lookup``).

A run may be given any number of ``(tag, table)`` pairs. Each table has two
columns -- original UID, masked UID -- and is read by the patient-ID table's
own parser (:func:`deid_lab.ids.read_lookup_rows`), so the same CSV/TSV
tolerance applies: a header row, columns taken by position, the delimiter
sniffed, a BOM and surrounding spaces ignored.

What the processor does with them (``DICOMProcessor._apply_uid_lookup``):

* **Only tags given a table are touched.** With none, every UID is left
  exactly as it is and the output is byte-identical to a run without this.
* A value **in** the tag's table is replaced by its masked UID.
* A value with **no row** is **blanked** and counted in the audit, and the
  rest of the file is processed as normal. The operator: "it shouldn't occur,
  but if it does it shouldn't stop the processing of the file". The file is
  never skipped for it.
* **Except** ``SOPInstanceUID``: a value with no row gets a newly generated
  UID, counted as generated rather than blanked -- an empty one makes the
  file non-conformant, and pydicom refuses to write it (operator,
  2026-12-02). See :func:`generated_uid` for where the new UID comes from:
  random by default, or derived from the original and the
  ``DEID_UID_SECRET`` environment variable, so it repeats across files and
  runs.
* Whatever happens to ``SOPInstanceUID`` happens to the file meta's
  ``MediaStorageSOPInstanceUID`` too, or the file contradicts itself.
* **Top-level elements only.** A UID inside a sequence -- a referenced study,
  a source image -- is not looked at. The operator's decision; recorded here
  and in the README so nobody assumes otherwise.
* It runs at the start of header processing, after patient-ID resolution and
  before the recipe's BLANK/REPLACE/REMOVE, so a recipe that blanks the tag
  still wins -- as the operator's original pipeline ordered it.

This module is the part that needs no dataset: tag normalisation, the rules
about which tags may carry a table, UID syntax, and loading. The same
problems list feeds preflight (``RunConfig.validate``, check 26) and the
loader, which refuses at construction what preflight reports -- so a run that
ignores preflight still cannot mask from a table that is wrong.

⚠️ Messages name tags, files and row numbers, **never a UID**: an original
UID identifies a study, and the audit and the preflight report travel further
than the tables do.
"""
from __future__ import annotations

import hashlib
import hmac
import os
import re
from types import MappingProxyType
from typing import Dict, List, Mapping, Optional, Tuple

from pydicom.datadict import dictionary_VR, keyword_for_tag, tag_for_keyword
from pydicom.uid import generate_uid

from deid_lab.ids import read_lookup_rows

__all__ = [
    "NO_UID_LOOKUP",
    "FILE_META_FOLLOWERS",
    "GENERATED_WHEN_UNMATCHED",
    "UID_MAX_LENGTH",
    "UID_SECRET_ENV",
    "UID_SECRET_MIN_LENGTH",
    "read_uid_secret",
    "generated_uid",
    "is_valid_uid",
    "normalise_uid_tag",
    "normalise_uid_lookup",
    "uid_lookup_problems",
    "load_uid_tables",
]

#: The default for every ``uid_lookup`` parameter: empty, equal to ``{}``,
#: and immutable -- a ``{}`` default would be one dict shared by every call.
NO_UID_LOOKUP: Mapping[str, str] = MappingProxyType({})

#: A dataset tag whose file-meta twin must change with it.
FILE_META_FOLLOWERS: Mapping[str, str] = MappingProxyType(
    {"SOPInstanceUID": "MediaStorageSOPInstanceUID"})

#: Tags whose unmatched value gets a freshly generated UID rather than being
#: blanked. ``SOPInstanceUID`` only: it is Type 1, and with it the file meta's
#: ``MediaStorageSOPInstanceUID``, which pydicom will not write empty
#: (operator, 2026-12-02). Every other unmatched UID is blanked.
GENERATED_WHEN_UNMATCHED = frozenset({"SOPInstanceUID"})

#: PS3.5 9.1: a UID is at most 64 characters.
UID_MAX_LENGTH = 64

#: The environment variable holding the key a generated ``SOPInstanceUID`` is
#: derived from. Set, the same original UID gives the same new UID in every
#: file and every run that uses the same value; unset or empty, a new UID is
#: random. An environment variable rather than a setting, so the key is never
#: written into a config file, an audit or a log (operator, 2026-12-07).
UID_SECRET_ENV = "DEID_UID_SECRET"

#: Below this many characters preflight warns (check 30): the derived UID is
#: only as hard to work back from as the key is to guess.
UID_SECRET_MIN_LENGTH = 32

# Components of digits separated by dots; a component of more than one digit
# may not start with 0; no empty component.
_UID = re.compile(r"(?:0|[1-9][0-9]*)(?:\.(?:0|[1-9][0-9]*))*")

# 0020000D, 0x0020000D, (0020,000D), 0020,000D -- any case, spaces allowed.
_HEX_TAG = re.compile(
    r"\(?\s*(?:0[xX])?([0-9A-Fa-f]{4})\s*,?\s*([0-9A-Fa-f]{4})\s*\)?")

# UIDs that say what *kind* of thing a file is, or how it is encoded or coded,
# rather than which study, series or instance it is. Masking one identifies
# nobody and breaks every reader that dispatches on it.
_TYPE_UID_KEYWORDS = frozenset({
    "CodingSchemeUID", "ContextUID", "MappingResourceUID",
    "ContextGroupExtensionCreatorUID",
})


def is_valid_uid(value: str) -> bool:
    """Whether *value* is a syntactically valid DICOM UID."""
    return (isinstance(value, str) and 0 < len(value) <= UID_MAX_LENGTH
            and _UID.fullmatch(value) is not None)


def read_uid_secret() -> Optional[bytes]:
    """The ``DEID_UID_SECRET`` key as bytes, or ``None`` when unset or empty.

    ⚠️ Never log, audit or print what this returns.
    """
    value = os.environ.get(UID_SECRET_ENV)
    return value.encode("utf-8") if value else None


def generated_uid(original: str, secret: Optional[bytes]) -> str:
    """A new UID for an unmatched *original*.

    With *secret* ``None``, a random one (``pydicom.uid.generate_uid()``), as
    before 2026-12-07: the same original gets a different UID in every file
    and every run.

    With a *secret*, the UID is derived from ``HMAC-SHA512(secret,
    original)``, formatted under pydicom's prefix by ``generate_uid``. The
    same original and secret always give the same UID, so files sharing an
    original instance UID still share one after masking, and a rerun writes
    the same bytes. Without the secret, the new UID can be neither traced
    back to the original nor checked against a guessed one -- which a plain
    hash of the original would allow, UIDs being far from random.
    """
    if secret is None:
        return generate_uid()
    digest = hmac.new(secret, original.encode("utf-8"),
                      hashlib.sha512).hexdigest()
    return generate_uid(entropy_srcs=[digest])


def normalise_uid_tag(tag) -> str:
    """The pydicom keyword for *tag*, given as a keyword or in hex.

    ``"0020000D"``, ``"(0020,000D)"`` and ``"StudyInstanceUID"`` all give
    ``"StudyInstanceUID"``. Anything that does not resolve comes back as
    given, stripped, for :func:`uid_lookup_problems` to report -- a typo
    belongs with the other preflight findings, not in an exception here.
    """
    text = str(tag).strip()
    if tag_for_keyword(text) is not None:
        return text
    match = _HEX_TAG.fullmatch(text)
    if match:
        keyword = keyword_for_tag(int(match.group(1) + match.group(2), 16))
        if keyword:
            return keyword
    return text


def normalise_uid_lookup(spec: Optional[Mapping]) -> Dict[str, str]:
    """A new ``{keyword: table path}`` dict from whatever the caller gave.

    Raises:
        TypeError: *spec* is not a mapping.
        ValueError: two entries name the same tag with different tables --
            ``StudyInstanceUID`` and ``0020000D``, say. There is no right
            answer to pick, so nothing sensible can run.
    """
    if spec is None:
        return {}
    if not isinstance(spec, Mapping):
        raise TypeError(
            f"uid_lookup must map a UID tag to a table path, e.g. "
            f'{{"StudyInstanceUID": "study_uids.csv"}}; got '
            f"{type(spec).__name__}")
    out: Dict[str, str] = {}
    for tag, path in spec.items():
        keyword = normalise_uid_tag(tag)
        if keyword in out and out[keyword] != path:
            raise ValueError(
                f"uid_lookup names {keyword} twice, with different tables; "
                f"give each tag one table")
        out[keyword] = path
    return out


def _is_type_uid(keyword: str) -> bool:
    return (keyword.endswith("ClassUID") or "TransferSyntaxUID" in keyword
            or keyword in _TYPE_UID_KEYWORDS)


def _tag_problem(keyword: str) -> Optional[Tuple[str, str, str]]:
    """``(check, message, remedy)`` when *keyword* cannot carry a table."""
    if keyword == "MediaStorageSOPInstanceUID":
        return (
            "invalid-uid-lookup-tag",
            "uid_lookup names MediaStorageSOPInstanceUID, which is not "
            "masked on its own: it follows SOPInstanceUID automatically",
            "Give the table to SOPInstanceUID instead.",
        )
    tag = tag_for_keyword(keyword)
    if tag is None or dictionary_VR(tag) != "UI":
        return (
            "invalid-uid-lookup-tag",
            f"uid_lookup names {keyword!r}, which is not a DICOM UID "
            f"attribute (VR UI)",
            "Name a UID attribute by keyword, e.g. StudyInstanceUID, or in "
            "hex, e.g. 0020000D.",
        )
    if _is_type_uid(keyword):
        return (
            "uid-lookup-type-uid",
            f"uid_lookup names {keyword}, which identifies a kind of file, "
            f"encoding or code -- not a patient, study, series or instance. "
            f"Masking it identifies nobody and breaks readers that rely on it",
            "Remove that table; mask instance UIDs such as StudyInstanceUID, "
            "SeriesInstanceUID or SOPInstanceUID.",
        )
    if tag >> 16 == 0x0002:
        return (
            "invalid-uid-lookup-tag",
            f"uid_lookup names {keyword}, a file meta element; only the "
            f"dataset's own elements are masked",
            "Remove that table.",
        )
    return None


def _read(spec: Mapping[str, str]):
    """``(tables, problems)`` for an already-normalised *spec*."""
    tables: Dict[str, Dict[str, str]] = {}
    problems: List[Tuple[str, str, str]] = []
    for keyword, path in spec.items():
        problem = _tag_problem(keyword)
        if problem:
            problems.append(problem)
            continue
        try:
            rows, fieldnames = read_lookup_rows(path)
        except Exception as exc:                            # noqa: BLE001
            problems.append((
                "uid-lookup-unreadable",
                f"the {keyword} table {path!r} could not be read "
                f"({type(exc).__name__})",
                "Correct the path, or check the file is readable CSV or TSV.",
            ))
            continue
        if len(fieldnames) < 2 or not rows:
            problems.append((
                "uid-lookup-unreadable",
                f"the {keyword} table {path!r} has no usable rows: expected "
                f"a header row, then the original UID and the masked UID in "
                f"two columns",
                "Check the file has two columns and one or more data rows.",
            ))
            continue

        invalid = [number for number, _o, masked in rows
                   if not is_valid_uid(masked)]
        if invalid:
            problems.append((
                "invalid-masked-uid",
                f"{len(invalid)} masked value(s) in the {keyword} table are "
                f"not valid UIDs (first at data row {invalid[0]}). A UID is "
                f"digits in dot-separated components, with no empty "
                f"component, no leading zero in a component of two or more "
                f"digits, and at most {UID_MAX_LENGTH} characters",
                "Correct those rows; an invalid UID makes the output file "
                "invalid.",
            ))

        first: Dict[str, str] = {}
        conflicts = set()
        for _number, original, masked in rows:
            if first.setdefault(original, masked) != masked:
                conflicts.add(original)
        if conflicts:
            problems.append((
                "uid-lookup-conflict",
                f"{len(conflicts)} original UID(s) in the {keyword} table "
                f"are listed more than once with different masked values, "
                f"so which one is used would depend on row order",
                "Keep one row per original UID.",
            ))
        tables[keyword] = {original: masked for _n, original, masked in rows}
    return tables, problems


def uid_lookup_problems(spec: Optional[Mapping]) -> List[Tuple[str, str, str]]:
    """Every reason these tables cannot be used, as ``(check, message, remedy)``.

    Empty when every table is usable. Reads the files; loads no model.
    """
    return _read(normalise_uid_lookup(spec))[1]


def load_uid_tables(spec: Optional[Mapping]) -> Dict[str, Dict[str, str]]:
    """``{keyword: {original: masked}}`` for every table in *spec*.

    Raises:
        ValueError: anything :func:`uid_lookup_problems` reports -- a missing
            or empty file included. Refused here as well as at preflight, as
            ``require_usable_table`` does for the patient-ID table.
    """
    tables, problems = _read(normalise_uid_lookup(spec))
    if problems:
        raise ValueError("UID lookup refused: " + "; ".join(
            message for _check, message, _remedy in problems))
    return tables
