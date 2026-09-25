"""One cheap header read per file, and the two questions asked of it.

Phase 7g. Before this, :func:`deid_lab.triage.grouping.group_by_layout` took
paths and read them with a local ``dcmread``. Handed S3 *keys* -- which is what
``tools/inspect_batch.py`` did -- every read failed, every field fell back to
``(none)``, and the whole batch collapsed into one group labelled with
nothing::

    12,483 file(s) -> 1 layout(s)

No error, no warning. An operator whose entire workflow is *group, sample,
look* would conclude the batch was homogeneous and sample three arbitrary
files from it. That is **defect #22**, and it passed 6a because the corpus is
local.

Reading is now a *parameter*. A reader turns a name into a ``Dataset`` (or
``None``), and the two reducers below consume rows rather than paths:

    ``group_by_layout``   which layouts are in this batch  -- triage
    ``values_by_tag``     what the recipe's tags hold      -- header review

They are the same pass with different reducers, which is why they live
together: both need "read every header cheaply", and that is the expensive
part on a batch of thousands.

Why a range request, and how wide
---------------------------------
``get_object`` pulls the whole object. Grouping a batch of multi-frame
ultrasound that way downloads hundreds of gigabytes to read a few tags. A
DICOM header is at the front, so a range request is enough.

**4 KB reproduced the full-file grouping on all 34 readable corpus DICOMs**,
against files of 0.9-13 MB. That is ~50 MB rather than ~200 GB on a
12,000-file batch. It is not a guarantee: a header carrying large private
elements before the tags we want will be truncated, so :data:`WIDENING` retries
at larger sizes and finally at the whole object. A file that needs widening
costs one extra request, not a wrong answer.

Measured over the whole corpus through ``moto``: 30 readable DICOMs, **every
one served by the first 4 KB**, producing the same 13 layouts as full local
reads with no per-file field difference.

⚠️ Those files are *examples, not a sample*. The widening exists because 4 KB
is a good first guess, not a proven bound.

⚠️ **An object that is not DICOM costs three requests, not one** -- 4 KB, then
64 KB, then the whole thing, before the reader concludes there is no header.
Eight such files in the corpus accounted for all sixteen extra requests. Filter
with ``probe_magic`` during discovery before surveying a prefix that holds
much else.
"""
from __future__ import annotations

import logging
import os
from collections import Counter
from dataclasses import dataclass, field
from io import BytesIO
from typing import Callable, Dict, Iterable, List, Optional, Sequence, Tuple

import pydicom
from pydicom.dataset import Dataset

from deid_lab.triage.grouping import (
    DEFAULT_KEY_TAGS,
    DEFAULT_REPORT_TAGS,
    LayoutGroup,
    LayoutKey,
    MISSING,
    has_header_evidence,
    read_layout_fields,
)

logger = logging.getLogger(__name__)

#: Bytes to request, in order, until the header parses and yields something.
#: ``None`` means the whole object -- the last resort, and the old behaviour.
WIDENING: Tuple[Optional[int], ...] = (4096, 65536, None)

__all__ = [
    "SurveyRow",
    "WIDENING",
    "dataset_from_bytes",
    "local_header_reader",
    "s3_header_reader",
    "survey_headers",
    "tags_from_recipe",
    "values_by_tag",
    "format_values",
]


# ───────────────────────────────────────────────────────────────────────────
# Readers
# ───────────────────────────────────────────────────────────────────────────
def dataset_from_bytes(data: bytes) -> Optional[Dataset]:
    """Parse a header out of *data*, which may be a truncated prefix.

    Returns ``None`` when nothing usable came back, which the caller reads as
    "try a wider range".
    """
    if not data:
        return None
    try:
        return pydicom.dcmread(BytesIO(data), force=True, stop_before_pixels=True)
    except Exception as exc:                                # noqa: BLE001
        logger.debug("Header parse failed on %d byte(s): %s", len(data), exc)
        return None


def _usable(ds: Optional[Dataset], tags: Sequence[str]) -> bool:
    """Did this parse yield any of the tags we came for?

    The test is deliberately weak -- *any* real tag present. A stricter one
    cannot tell a truncated header from a file that genuinely lacks a tag, and
    widening every file missing ``Manufacturer`` would download the batch. The
    degenerate case is all-absent, and that is what this catches.

    ⚠️ **Derived fields do not count**, which is not a nicety. ``PixelKind``
    and ``FrameKind`` answer ``non-image`` and ``single`` for an *empty*
    dataset, so a 4 KB read that parsed nothing at all still reports two
    fields. Counting those made this return True for every truncated header
    and the widening never fired once -- a test with a padded header is what
    exposed it.
    """
    if ds is None:
        return False
    return has_header_evidence(read_layout_fields(ds, tags=tags))


def local_header_reader() -> Callable[[str], Optional[Dataset]]:
    """Read headers from the filesystem. No range logic; the file is here."""

    def read(name: str) -> Optional[Dataset]:
        try:
            return pydicom.dcmread(str(name), force=True, stop_before_pixels=True)
        except Exception as exc:                            # noqa: BLE001
            logger.debug("Unreadable header for %s: %s", name, exc)
            return None

    return read


def s3_header_reader(
    client,
    bucket: str,
    *,
    tags: Sequence[str] = DEFAULT_KEY_TAGS,
    widening: Sequence[Optional[int]] = WIDENING,
) -> Callable[[str], Optional[Dataset]]:
    """Read headers from S3 by range request, widening only when it has to.

    *client* is a boto3 S3 client. Each returned reader keeps a tally of how
    many requests it made at each size, on ``reader.requests`` -- so a run can
    report what the survey actually cost instead of assuming.
    """
    tally: Counter = Counter()

    def read(key: str) -> Optional[Dataset]:
        for size in widening:
            try:
                if size is None:
                    body = client.get_object(Bucket=bucket, Key=key)
                else:
                    body = client.get_object(
                        Bucket=bucket, Key=key, Range=f"bytes=0-{size - 1}")
                data = body["Body"].read()
            except Exception as exc:                        # noqa: BLE001
                logger.debug("Range read failed for %s at %s: %s",
                             key, size, exc)
                tally["failed"] += 1
                return None
            tally[size if size is not None else "whole"] += 1
            ds = dataset_from_bytes(data)
            if _usable(ds, tags):
                return ds
        # Every width tried and nothing came back. Return the last parse
        # rather than None: a file that really has none of these tags is a
        # legitimate answer, and the caller records it as such.
        return ds

    read.requests = tally                                   # type: ignore[attr-defined]
    return read


# ───────────────────────────────────────────────────────────────────────────
# One pass
# ───────────────────────────────────────────────────────────────────────────
@dataclass
class SurveyRow:
    """One file's header fields, however they were fetched."""

    name: str
    fields: Dict[str, str] = field(default_factory=dict)
    readable: bool = True


def survey_headers(
    names: Iterable[str],
    reader: Callable[[str], Optional[Dataset]],
    *,
    tags: Sequence[str],
) -> List[SurveyRow]:
    """Read *tags* from every name, once.

    Both reducers run off the result, because reading is the expensive part
    and asking twice would double it.

    A file that cannot be read yields every field as ``MISSING`` and
    ``readable=False`` -- recorded rather than dropped, because "we could not
    read 300 of these" is the single most important thing a survey can say and
    silently omitting them is how #22 looked like success.

    ⚠️ **``readable`` means "yielded at least one requested field", not "the
    parse returned an object".** ``pydicom.dcmread(force=True)`` does not
    raise on rubbish: eighteen bytes of ASCII come back as a ``FileDataset``
    carrying one nonsense element. Defining readability as ``ds is not None``
    therefore marked every unreadable file readable, and the count this
    function exists to report was always zero. Same test as the one that
    drives range widening, for the same reason.
    """
    rows: List[SurveyRow] = []
    for name in names:
        ds = reader(name)
        fields = (read_layout_fields(ds, tags=tags) if ds is not None
                  else {tag: MISSING for tag in tags})
        rows.append(SurveyRow(
            name=str(name),
            fields=fields,
            readable=has_header_evidence(fields),
        ))
    unreadable = sum(1 for row in rows if not row.readable)
    if unreadable:
        logger.warning(
            "%d of %d file(s) had no readable header; they are grouped "
            "together and counted, not dropped", unreadable, len(rows))
    return rows


# ───────────────────────────────────────────────────────────────────────────
# Reducer: layouts
# ───────────────────────────────────────────────────────────────────────────
def group_rows(
    rows: Sequence[SurveyRow],
    *,
    key_tags: Sequence[str] = DEFAULT_KEY_TAGS,
    report_tags: Sequence[str] = DEFAULT_REPORT_TAGS,
) -> List[LayoutGroup]:
    """Group already-read rows by layout. The body of ``group_by_layout``.

    Kept separate so the read and the grouping are independently testable,
    and so a caller that has already read the headers -- for a header review,
    say -- does not read them again.
    """
    groups: Dict[LayoutKey, LayoutGroup] = {}
    for row in rows:
        key = LayoutKey(tuple((name, row.fields.get(name, MISSING))
                              for name in key_tags))
        group = groups.get(key)
        if group is None:
            group = groups[key] = LayoutGroup(key=key)
        group.paths.append(row.name)
        for name in report_tags:
            value = row.fields.get(name, MISSING)
            seen = group.variations.setdefault(name, [])
            if value not in seen:
                seen.append(value)

    ordered = sorted(groups.values(), key=lambda g: (-g.size, g.key.label))
    for group in ordered:
        group.paths.sort()
        group.variations = {
            name: sorted(values)
            for name, values in group.variations.items()
            if values != [MISSING]
        }
    logger.info("Grouped %d file(s) into %d layout(s)",
                sum(g.size for g in ordered), len(ordered))
    return ordered


# ───────────────────────────────────────────────────────────────────────────
# Reducer: header review
# ───────────────────────────────────────────────────────────────────────────
def tags_from_recipe(recipe) -> List[str]:
    """Which header tags a review should report, from the recipe itself.

    Takes a parsed ``Recipe`` **or the path to one**, which it parses.

    "The headers we care about" is a question the recipe has already answered:
    every BLANK and REPLACE names one. ``PatientID`` and ``PatientName`` are
    added because the production recipe omits them *deliberately* -- the
    lookup table rewrites them -- and a review that skipped the two tags most
    worth reviewing would be worse than none.

    Asking the recipe rather than keeping a second list is the same choice
    ``_record_header_values`` makes, for the same reason: two lists drift.

    ⚠️ **A path used to be accepted silently and answer wrongly.** The body
    was ``getattr(recipe, "header_actions", [])``, so a string has no header
    actions, the default fires, and the function returns exactly
    ``["PatientID", "PatientName"]`` -- a two-tag review, no error, no
    warning, and a plausible-looking result. ``cfg.recipe_path`` is the
    obvious thing to reach for; accepting it is better than tolerating it,
    and anything that is neither now raises rather than under-reporting.
    """
    if isinstance(recipe, (str, os.PathLike)):
        from deid_lab.recipe.parser import RecipeParser

        recipe = RecipeParser().parse(str(recipe))
    if not hasattr(recipe, "header_actions"):
        raise TypeError(
            f"tags_from_recipe wants a Recipe or a path to one, not "
            f"{type(recipe).__name__}. Without header actions it can only "
            f"report PatientID and PatientName, which would look like an "
            f"answer."
        )
    names = ["PatientID", "PatientName"]
    names += [action.tag_name for action in recipe.header_actions]
    return list(dict.fromkeys(names))


def values_by_tag(
    rows: Sequence[SurveyRow],
    tags: Sequence[str],
) -> Dict[str, Counter]:
    """Distinct values per tag, with counts. The header-review reducer.

    ⚠️ **This is PHI.** These are the original values, which is the point of a
    review. Keep the output inside the secure environment and out of any
    repository -- :func:`deid_lab.utils.output_guard.refuse_if_in_git_repo`
    is what enforces the second part.

    ``MISSING`` is counted like any other value, so "absent on 300 of 400
    files" is visible rather than implied by a short list.
    """
    return {
        tag: Counter(row.fields.get(tag, MISSING) for row in rows)
        for tag in tags
    }


def format_values(values: Dict[str, Counter], *, max_shown: int = 20) -> str:
    """Render :func:`values_by_tag` for a terminal or a notebook cell.

    Truncates per tag rather than overall: a tag with four thousand distinct
    values is exactly the finding worth seeing, and a global cap would hide it
    behind whichever tag happened to come first.
    """
    lines: List[str] = []
    for tag, counter in values.items():
        total = sum(counter.values())
        lines.append(f"{tag}  ({len(counter)} distinct over {total} file(s))")
        for value, count in counter.most_common(max_shown):
            shown = value if value != MISSING else f"{MISSING}  [absent]"
            lines.append(f"    {count:>6}  {shown}")
        if len(counter) > max_shown:
            lines.append(f"    ... {len(counter) - max_shown} more value(s)")
        lines.append("")
    return "\n".join(lines)
