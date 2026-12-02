"""Patient-ID resolution: one algorithm, shared by every surface.

The header ``PatientID`` is the source of truth.  A path ID is used only when
the header carries none, and a disagreement between them is resolved in the
header's favour.

This module is deliberately **pure** -- no pydicom, no boto3, no filesystem.
It takes a header ID and a path string and returns a decision.  That is what
makes the decision table testable without a DICOM file, and what keeps the
five separate path-rewriting implementations this replaces from diverging
again.

Why a path ID can never be "found but unmatched"
------------------------------------------------
A path ID is detected *by* resolving components against the lookup table, so
a detected path ID is always in the table.  There is no way to tell "this
path contains no patient ID" from "it contains one the table doesn't know" --
both look like "no component resolved".  The consequence is accepted: the
two cases share one error message.  Distinguishing them would need
pattern-based extraction, i.e. guessing the corpus's folder-naming
convention, which buys only error-message precision.

The seven rules
---------------
Rules 1-7 presuppose a non-empty lookup table.  Rule 0 covers every file when
there is none: nothing can be resolved, so nothing is rewritten, and
``skip_unmatched`` decides whether that counts as a miss.

**With no table and skip_unmatched=True, every file is skipped.**  That is
deliberate.  "Skip files whose PatientID is not in the lookup table" is
literally true of every file when the table is absent, and a run that asked
to be restricted to a cohort should not quietly process everything because
its table failed to arrive -- exporting de-identified files from outside the
cohort is the worse outcome.  It is also loud: every file is reported skipped
carrying ``NO_TABLE_ERROR``, which names the *configuration* rather than the
file, so the cause is in the report rather than inferred from an empty
output directory.  **To process without a table, set skip_unmatched=False.**

  #  Header      Path ID   Behaviour
  0  --          --        no table: nothing rewritten; skip_unmatched decides
  1  in table    absent    replace header; path unchanged
  2  in table    same key  replace header and path
  3  in table    other key CONFLICT, header wins: replace both with the
                           header's value; discrepancy recorded; proceeds
  4  not in tbl  absent    unmatched -> skip_unmatched
  5  not in tbl  present   ALWAYS SKIP -- distinct error
  6  absent      present   replace path only; header stays absent
  7  absent      absent    unidentifiable -> skip_unmatched

Rule 5 is unconditional because processing it would write the file into the
*path* ID's folder while its header names someone else -- a cohort patient's
folder holding another patient's file.  That is linkage corruption, and
materially worse than a plain unmatched file.

Rule 3 changes the output location: the folder becomes the header's blinded
ID, so the file is written to a different key than it was read from.

Rule 6 leaves the header with no PatientID.  Preserving a received file's
integrity beats inferring an identifier for it.

These rules map onto the ten-row table in the refactor plan as: 3->1, 1->2,
8->3, 2 and 4 and 10->4, 9->5, 5->6, 6 and 7->7.  Plan rows 2 and 10 merge
into rule 4 because neither has a path ID the table can see, and rows 6 and 7
merge into rule 7 for the reason given above.

Replacement is gated by two independent booleans, ``replace_header_ids``
(default True, today's behaviour) and ``replace_path_ids`` (default False).
Neither affects which rule fires or whether a file is skipped -- the table is
a cohort filter either way.  Turning both off is the cohort-filter-only mode:
match, skip the unmatched, touch no IDs.
"""

from __future__ import annotations

import csv
import re
from dataclasses import dataclass
from enum import IntEnum
from typing import Dict, List, Mapping, Optional, Tuple

__all__ = [
    "Rule",
    "PathId",
    "IdResolution",
    "NO_TABLE_ERROR",
    "SKIP_UNMATCHED_ERROR",
    "UNIDENTIFIABLE_ERROR",
    "conflict_error",
    "load_lookup_table",
    "read_lookup_rows",
    "require_usable_table",
    "lookup",
    "split_path",
    "find_path_id",
    "rewrite_path",
    "rewrite_for",
    "resolve_ids",
]


# ---------------------------------------------------------------- errors
# Kept verbatim: reports and tests match on it, at both entry points.
SKIP_UNMATCHED_ERROR = "Skipped: PatientID not found in lookup table"

# Rule 0 with skip_unmatched set. Distinct from SKIP_UNMATCHED_ERROR because
# this one is a configuration fault, not a property of the file: every file
# in the run carries it, and the remedy is in the message rather than in the
# data.  Phase 4's validate() should refuse the combination at preflight, so
# that a run does not have to start to find out.
NO_TABLE_ERROR = (
    "Skipped: skip_unmatched is set but no lookup table was supplied, so "
    "nothing can match. Set skip_unmatched=False to process without a table."
)

# Covers rules 7 and the "path ID not in the table" case that cannot be
# distinguished from it.  Worded so it claims no precision it does not have.
UNIDENTIFIABLE_ERROR = (
    "Unidentifiable: no PatientID in header, and no filepath component "
    "matched the lookup table"
)


def conflict_error(path_id: str, header_id: str) -> str:
    """The rule 3 / rule 5 message, naming both IDs so a report can triage."""
    return f"ID conflict: path '{path_id}' vs header '{header_id}'"


def load_lookup_table(path: str) -> Tuple[Dict[str, str], List[str]]:
    """Parse a CSV or TSV lookup table into ``{original: replacement}``.

    The delimiter is sniffed from the first 4 KiB, falling back to tab when
    one is present and comma otherwise. Columns are taken **by position** --
    first is the original PatientID, second the replacement -- so column
    *names* do not matter, only their order.

    Returns:
        ``(mapping, fieldnames)``. ``fieldnames`` is returned so a caller can
        report which columns it used, and because a file with fewer than two
        of them is the caller's to complain about: this returns an empty
        mapping and lets it decide, which is what both callers did before
        this function existed.

    Raises:
        Whatever ``open`` raises -- ``FileNotFoundError`` above all, which is
        load-bearing: a *missing* table must fail the run rather than behave
        like no table. An *empty* one is :func:`require_usable_table`'s job.

    Parsing only. It does not log, and it does not decide what an unusable
    table means -- callers own both, which is how their differing log
    messages survived being merged. ``DICOMProcessor._load_lookup_table`` and
    ``BatchPipeline._load_lookup_table`` held 81%-identical copies of this
    before Phase 5b, and ``RunConfig.validate`` reached the second one by
    building a ``BatchPipeline.__new__`` shell to call it unbound.
    """
    rows, fieldnames = read_lookup_rows(path)
    if len(fieldnames) < 2:
        return {}, fieldnames
    # Later rows win, as they always have; read_lookup_rows keeps the
    # duplicates for a caller that must refuse them (the UID tables).
    return {original: replacement for _n, original, replacement in rows}, \
        fieldnames


def read_lookup_rows(
    path: str,
) -> Tuple[List[Tuple[int, str, str]], List[str]]:
    """The parser behind :func:`load_lookup_table`, with every row kept.

    Returns ``(rows, fieldnames)``: one ``(data_row_number, original,
    replacement)`` per data row whose first column is not empty, in file
    order and **duplicates included** -- which a dict cannot say, and which
    is how :mod:`deid_lab.uid_lookup` refuses an original listed twice with
    different values. Numbers count data rows from 1, so a message can point
    at a row without quoting it. Empty when there are fewer than two columns.
    """
    with open(path, "r", encoding="utf-8-sig") as handle:
        sample = handle.read(4096)

    try:
        dialect: Optional[type] = csv.Sniffer().sniff(sample, delimiters="\t,;|")
    except csv.Error:
        dialect = None

    with open(path, "r", encoding="utf-8-sig", newline="") as handle:
        if dialect:
            reader = csv.DictReader(handle, dialect=dialect)
        else:
            delimiter = "\t" if "\t" in sample else ","
            reader = csv.DictReader(handle, delimiter=delimiter)

        fieldnames = list(reader.fieldnames or [])
        if len(fieldnames) < 2:
            return [], fieldnames

        id_col, mapped_col = fieldnames[0], fieldnames[1]
        rows: List[Tuple[int, str, str]] = []
        for number, row in enumerate(reader, start=1):
            original = (row.get(id_col) or "").strip()
            replacement = (row.get(mapped_col) or "").strip()
            if original:
                rows.append((number, original, replacement))

    return rows, fieldnames


def require_usable_table(
    table: Optional[Mapping[str, str]], source: str
) -> None:
    """Raise when a table was *supplied* but yields nothing to match against.

    A missing lookup-table file already raises out of the loaders.  A file
    that exists, parses, and produces zero entries used to be indistinguishable
    from passing no table at all -- so a header-only CSV, a single-column
    file, or a zero-byte file meant every ID passed through unblinded while
    the run reported success and logged ``Loaded 0 entries`` with a tick.

    There is no reading of "I supplied a table, it has no usable rows, carry
    on" that is worth supporting, and failing here matches what a missing
    file already does.  Rule 0 is then only ever reached when no table was
    asked for, which is what makes ``NO_TABLE_ERROR``'s wording true.

    Raises:
        ValueError: when *table* is empty.
    """
    if table:
        return
    raise ValueError(
        f"Lookup table '{source}' was supplied but contains no usable "
        f"entries. Expected a header row followed by at least one data row, "
        f"with the original PatientID in the first column and the "
        f"replacement in the second. Pass no lookup table to run without "
        f"one."
    )


class Rule(IntEnum):
    """Which row of the decision table fired. Recorded for the audit."""

    NO_TABLE = 0
    HEADER_ONLY = 1
    HEADER_AND_PATH = 2
    CONFLICT_HEADER_WINS = 3
    UNMATCHED = 4
    CONFLICT_UNMATCHED_HEADER = 5
    PATH_ONLY = 6
    UNIDENTIFIABLE = 7


# ---------------------------------------------------------------- lookup
def lookup(
    value: Optional[str],
    table: Optional[Mapping[str, str]],
    *,
    fuzzy: bool = False,
) -> Tuple[Optional[str], Optional[str]]:
    """Resolve *value* against *table*.

    Exact match on the stripped value first; then, when *fuzzy* is set, any
    table key appearing as a case-insensitive substring of it, longest key
    winning.  This is the algorithm that was duplicated in
    ``DICOMProcessor._fuzzy_lookup_match`` and
    ``BatchPipeline._replace_ids_in_path``.

    Returns:
        ``(matched_key, replacement)``, or ``(None, None)`` on no match.
    """
    if not table or value is None:
        return None, None

    text = value.strip()
    if text in table:
        return text, table[text]
    if not fuzzy or not text:
        return None, None

    lowered = text.lower()
    best_key: Optional[str] = None
    for key in table:
        if key.lower() in lowered and (
            best_key is None or len(key) > len(best_key)
        ):
            best_key = key
    if best_key is None:
        return None, None
    return best_key, table[best_key]


# ------------------------------------------------------------------ path
# Captures the separators so they survive the round trip: S3 keys use "/",
# local paths use os.sep, and a path can legitimately mix them.
_SEP = re.compile(r"([/\\])")


def split_path(path: str) -> List[str]:
    """Split *path* into components **and** separators, in order.

    ``split_path("a/b\\c")`` -> ``["a", "/", "b", "\\", "c"]``, so
    ``"".join(...)`` reproduces the input exactly.
    """
    return _SEP.split(path)


@dataclass(frozen=True)
class PathId:
    """A patient ID found in a path, and what it resolves to."""

    text: str            # the component as it appears in the path
    matched_key: str     # the lookup-table key it resolved through
    replacement: str     # that key's value


def find_path_id(
    path: Optional[str],
    table: Optional[Mapping[str, str]],
    *,
    fuzzy: bool = False,
) -> Optional[PathId]:
    """The leftmost *directory* component of *path* that resolves.

    The basename is excluded: a filename is not a patient folder, and in a
    flat layout it is the file's own name rather than the cohort key.  Note
    that ``rewrite_path`` still rewrites a matching basename -- detection and
    rewriting are deliberately different scopes, because leaving an original
    ID in an output filename would be a de-identification gap.
    """
    if not path or not table:
        return None

    components = [t for t in split_path(path) if not _SEP.fullmatch(t)]
    # Drop the basename -- or, for a path ending in a separator, the empty
    # token standing in for it.
    for component in components[:-1]:
        if not component or component in (".", ".."):
            continue
        matched_key, replacement = lookup(component, table, fuzzy=fuzzy)
        if matched_key is not None:
            return PathId(
                text=component.strip(),
                matched_key=matched_key,
                replacement=replacement,
            )
    return None


def rewrite_path(
    path: str,
    table: Optional[Mapping[str, str]],
    *,
    fuzzy: bool = False,
    override_key: Optional[str] = None,
    override_value: Optional[str] = None,
) -> str:
    """Replace every resolving component of *path* with its lookup value.

    Every component is rewritten, the basename included -- an original ID
    left anywhere in the output path is an identifier that escaped.
    Components that resolve through *override_key* are given *override_value*
    instead of that key's own value, which is how rule 3 puts the header's
    blinded ID into a folder named after a different patient.

    With no override this is exactly the old component-wise behaviour of
    ``BatchPipeline._replace_ids_in_path``.  It is **not** the whole-string
    ``str.replace`` that three other call sites used: that one rewrote
    matches inside unrelated components, turning ``21/Visit_21/IM21.dcm``
    into ``BLIND_0001/Visit_BLIND_0001/IMBLIND_0001.dcm``.
    """
    if not path or not table:
        return path

    out = []
    for token in split_path(path):
        if _SEP.fullmatch(token) or not token:
            out.append(token)
            continue
        matched_key, replacement = lookup(token, table, fuzzy=fuzzy)
        if matched_key is None:
            out.append(token)
        elif override_key is not None and matched_key == override_key:
            out.append(override_value if override_value is not None else token)
        else:
            out.append(replacement)
    return "".join(out)


# -------------------------------------------------------------- decision
@dataclass(frozen=True)
class IdResolution:
    """What to do with one file's IDs.

    ``skip`` is the whole answer to "process this file?".  Callers must not
    re-derive it from ``rule`` and ``skip_unmatched``; that is the duplication
    this module exists to remove.
    """

    rule: Rule
    skip: bool
    error: str = ""
    header_id: Optional[str] = None      # stripped; None when absent
    path_id: Optional[str] = None        # None when none was detected
    replacement: Optional[str] = None    # the value to write
    source: str = ""                     # "header" | "path" | ""
    # The table key the authoritative ID resolved through.  Equal to the ID
    # itself on an exact match; under fuzzy matching it is the substring that
    # matched, which is the only way a log line can say *why* a substitution
    # happened.
    matched_key: Optional[str] = None
    rewrite_header: bool = False
    rewrite_path: bool = False
    override_key: Optional[str] = None
    conflict: bool = False

    @property
    def matched(self) -> bool:
        """True when an ID resolved against the table, whatever was rewritten."""
        return self.replacement is not None

    def as_audit_dict(self) -> dict:
        """The JSON-safe record for ``FileAuditLog.id_resolution``.

        ``audit.errors`` already carries the three skip messages, but a report
        that wants to *count* them would have to match on their text.  This
        gives it the rule by name, and the two disagreeing IDs when they
        disagree, which no message format can be relied on to carry.

        The shape lives here rather than in the audit logger so that adding a
        rule cannot quietly stop being reported.
        """
        return {
            "rule": self.rule.name,
            "source": self.source,
            "header_id": self.header_id,
            "path_id": self.path_id,
            "matched_key": self.matched_key,
            "replacement": self.replacement,
            "conflict": self.conflict,
            "skipped": self.skip,
        }


def resolve_ids(
    header_id: Optional[str],
    path: Optional[str],
    table: Optional[Mapping[str, str]],
    *,
    fuzzy: bool = False,
    replace_header_ids: bool = True,
    replace_path_ids: bool = False,
    skip_unmatched: bool = False,
) -> IdResolution:
    """Decide what happens to one file's IDs. See the module docstring.

    Args:
        header_id: The raw ``PatientID`` value, or None when the element is
            absent.  A whitespace-only value counts as **present** and then
            fails to match, which is the existing behaviour: it is a header
            that claims an identity it cannot substantiate, and failing loudly
            beats treating it as anonymous.
        path: The file's path, relative to the input root where the caller
            knows it.  None or "" when there is no meaningful path.
        table: The lookup table, or None/empty for no table.
        fuzzy: Enable substring matching (``fuzzy_lookup``).
        replace_header_ids: Rewrite PatientID / PatientName on a match.
        replace_path_ids: Rewrite matching path components on a match.
        skip_unmatched: Skip files that do not resolve.  With no table that
            is every file -- see rule 0 in the module docstring.  Rule 5
            skips regardless of it.
    """
    if not table:
        return IdResolution(
            rule=Rule.NO_TABLE,
            skip=skip_unmatched,
            error=NO_TABLE_ERROR if skip_unmatched else "",
        )

    has_header = bool(header_id)
    header_text = header_id.strip() if header_id is not None else None
    header_key, header_value = (
        lookup(header_id, table, fuzzy=fuzzy) if has_header else (None, None)
    )
    path_id = find_path_id(path, table, fuzzy=fuzzy)

    # ---- header present and resolved: rules 1, 2, 3
    if header_key is not None:
        conflict = path_id is not None and path_id.matched_key != header_key
        if path_id is None:
            rule = Rule.HEADER_ONLY
        elif conflict:
            rule = Rule.CONFLICT_HEADER_WINS
        else:
            rule = Rule.HEADER_AND_PATH
        return IdResolution(
            rule=rule,
            skip=False,
            error=(
                conflict_error(path_id.text, header_text) if conflict else ""
            ),
            header_id=header_text,
            path_id=path_id.text if path_id else None,
            replacement=header_value,
            source="header",
            matched_key=header_key,
            rewrite_header=replace_header_ids,
            # Rule 1 has no path ID to rewrite, so asking for one is a no-op
            # rather than a special case.
            rewrite_path=replace_path_ids and path_id is not None,
            override_key=path_id.matched_key if conflict else None,
            conflict=conflict,
        )

    # ---- header present but unresolved: rules 4, 5
    if has_header:
        if path_id is not None:
            # Rule 5. Skips whatever skip_unmatched says.
            return IdResolution(
                rule=Rule.CONFLICT_UNMATCHED_HEADER,
                skip=True,
                error=conflict_error(path_id.text, header_text),
                header_id=header_text,
                path_id=path_id.text,
                conflict=True,
            )
        return IdResolution(
            rule=Rule.UNMATCHED,
            skip=skip_unmatched,
            error=SKIP_UNMATCHED_ERROR if skip_unmatched else "",
            header_id=header_text,
        )

    # ---- header absent: rules 6, 7
    if path_id is not None:
        return IdResolution(
            rule=Rule.PATH_ONLY,
            skip=False,
            path_id=path_id.text,
            replacement=path_id.replacement,
            source="path",
            matched_key=path_id.matched_key,
            # The header stays absent; there is nothing there to rewrite.
            rewrite_header=False,
            rewrite_path=replace_path_ids,
        )

    return IdResolution(
        rule=Rule.UNIDENTIFIABLE,
        skip=skip_unmatched,
        error=UNIDENTIFIABLE_ERROR if skip_unmatched else "",
    )


def rewrite_for(
    resolution: IdResolution,
    path: str,
    table: Optional[Mapping[str, str]],
    *,
    fuzzy: bool = False,
) -> str:
    """Apply *resolution* to *path*, or return it unchanged.

    The single place the ``rewrite_path`` flag is consulted, so no surface
    re-implements the condition -- which is how the old code ended up with
    four gates and three algorithms.
    """
    if not resolution.rewrite_path:
        return path
    return rewrite_path(
        path,
        table,
        fuzzy=fuzzy,
        override_key=resolution.override_key,
        override_value=resolution.replacement,
    )
