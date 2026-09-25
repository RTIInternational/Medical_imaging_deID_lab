"""Turn a pile of DICOM paths into a handful of layouts.

Four thousand files are not four thousand decisions; they are usually five or
six layouts, each needing one decision about how to redact it. Grouping is
what makes "open a sample and look" into coverage rather than guesswork.

The grouping is a **heuristic**, so this module reports its own seams: every
group carries the distinct values of the fields that were *not* part of its
key, so an operator can see when two things that should have been separate got
merged.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Callable, Dict, Iterable, List, Optional, Sequence, Tuple

import pydicom
from pydicom.dataset import Dataset

logger = logging.getLogger(__name__)

#: Fields that decide which layout a file belongs to.
#:
#: Geometry is in here because **a bounding box is only valid for the geometry
#: it was drawn on**. The production recipe's own ``EPIQ 7G`` rule ends
#: ``equals Rows 825`` for exactly that reason, and consequently misses the
#: 820-row files from the same study and the same scanner. Splitting on
#: ``Rows``/``Columns`` makes that visible as two groups rather than one group
#: whose rule silently covers half of it.
DEFAULT_KEY_TAGS: Tuple[str, ...] = (
    "PixelKind",
    "StorageClass",
    "Manufacturer",
    "ManufacturerModelName",
    "Modality",
    "Rows",
    "Columns",
    "PhotometricInterpretation",
    "ImageTypeHead",
    "BurnedInAnnotation",
    "FrameKind",
)

#: Fields reported per group but not used to split it. These are where the
#: seams show.
DEFAULT_REPORT_TAGS: Tuple[str, ...] = (
    "ImageType",
    "NumberOfFrames",
    "SeriesDescription",
    "StudyDescription",
    "SoftwareVersions",
    "BitsAllocated",
    "BitsStored",
    "TransferSyntax",
)

#: Printed when a field is absent. ASCII on purpose: a Windows console at
#: cp1252 renders an em dash as a replacement character, and a survey whose
#: output is unreadable in the terminal it runs in is a survey nobody reads.
MISSING = "(none)"
_MISSING = MISSING


def _image_type_head(ds: Dataset) -> str:
    """The first two ``ImageType`` elements, which are the standard ones.

    ``ImageType`` is ``ORIGINAL|DERIVED`` then ``PRIMARY|SECONDARY``, and
    everything after that is vendor-defined. Keying on the whole value splits a
    single GE layout into two because one series says ``0001`` and another
    ``0011`` in position four. The full value is reported per group instead, so
    a split that does matter is still visible.
    """
    value = ds.get("ImageType", None)
    if value is None:
        return _MISSING
    parts = [str(p) for p in value] if not isinstance(value, str) else [value]
    head = [p for p in parts[:2] if p]
    return "/".join(head) if head else _MISSING


def _frame_kind(ds: Dataset) -> str:
    """``multi`` or ``single``.

    Deliberately not the frame count: a cine layout runs 61, 62, 91 and 92
    frames in one study, and keying on the number would make four groups out of
    one. The counts are reported instead.
    """
    try:
        return "multi" if int(ds.get("NumberOfFrames", 1) or 1) > 1 else "single"
    except (TypeError, ValueError):
        return "single"


def _transfer_syntax(ds: Dataset) -> str:
    meta = getattr(ds, "file_meta", None)
    uid = getattr(meta, "TransferSyntaxUID", None) if meta else None
    return getattr(uid, "name", None) or (str(uid) if uid else _MISSING)


def _storage_class(ds: Dataset) -> str:
    meta = getattr(ds, "file_meta", None)
    uid = getattr(meta, "MediaStorageSOPClassUID", None) if meta else None
    uid = uid or ds.get("SOPClassUID", None)
    return getattr(uid, "name", None) or (str(uid) if uid else _MISSING)


def _pixel_kind(ds: Dataset) -> str:
    """``image`` or ``non-image``, decided from the header alone.

    ``PixelData`` cannot be used: a ``stop_before_pixels`` read never sees it,
    and reading pixels to find out would defeat the point of a cheap survey.
    ``Rows`` and ``Columns`` are the header-only proxy.

    This is in the **key** because a batch exported from a scanner routinely
    carries a ``DICOMDIR``, a structured report or a presentation state
    alongside the images. They are DICOM -- the magic-byte probe is right to
    accept them -- but they have no pixels to inspect, and one of them crashed
    the first run of this tool. They belong in their own group, visibly.
    """
    return "image" if ("Rows" in ds and "Columns" in ds) else "non-image"


#: Derived fields, for keys that are not a plain attribute lookup.
_DERIVED: Dict[str, Callable[[Dataset], str]] = {
    "ImageTypeHead": _image_type_head,
    "FrameKind": _frame_kind,
    "TransferSyntax": _transfer_syntax,
    "StorageClass": _storage_class,
    "PixelKind": _pixel_kind,
}


#: Fields computed *from* the dataset rather than read out of it.
#:
#: ⚠️ They have answers for an **empty** dataset -- ``PixelKind`` is
#: ``non-image`` and ``FrameKind`` is ``single`` when there is nothing there at
#: all. So "did this parse yield anything?" cannot be asked of them: a header
#: that read zero elements still reports two fields. Anything testing whether a
#: read succeeded must look at the non-derived fields, which come from real
#: header elements and are ``MISSING`` when absent.
DERIVED_FIELDS = frozenset(_DERIVED)


def has_header_evidence(fields: Dict[str, str]) -> bool:
    """Did this read actually find a header, or only compute defaults?

    True when at least one *non-derived* field is present. Used to decide
    whether a truncated range read needs widening, and whether a file counts
    as readable at all.
    """
    return any(value != _MISSING
               for name, value in fields.items()
               if name not in DERIVED_FIELDS)


def _read_field(ds: Dataset, name: str) -> str:
    reader = _DERIVED.get(name)
    if reader is not None:
        try:
            return reader(ds)
        except Exception:                                   # noqa: BLE001
            return _MISSING
    try:
        value = ds.get(name, None)
    except Exception:                                       # noqa: BLE001
        # pydicom's Dataset lookup can raise on malformed elements, and a
        # malformed element must not abort a listing over thousands of files.
        return _MISSING
    if value is None or value == "":
        return _MISSING
    if isinstance(value, (list, tuple)) or type(value).__name__ == "MultiValue":
        return "/".join(str(v) for v in value)
    return str(value)


def read_layout_fields(
    source,
    *,
    tags: Sequence[str] = DEFAULT_KEY_TAGS,
) -> Dict[str, str]:
    """Read *tags* from a path or an already-open ``Dataset``.

    Reads the header only -- ``stop_before_pixels`` -- so grouping a large
    batch costs a header parse per file and no pixel decode. A file that cannot
    be read at all yields every field as ``—`` rather than raising, because one
    bad file must not stop the survey.
    """
    if isinstance(source, Dataset):
        ds: Optional[Dataset] = source
    else:
        try:
            ds = pydicom.dcmread(str(source), force=True, stop_before_pixels=True)
        except Exception as exc:                            # noqa: BLE001
            logger.debug("Unreadable header for %s: %s", source, exc)
            ds = None
    if ds is None:
        return {name: _MISSING for name in tags}
    return {name: _read_field(ds, name) for name in tags}


@dataclass(frozen=True)
class LayoutKey:
    """The field values that define one layout. Hashable, so it keys a dict."""

    fields: Tuple[Tuple[str, str], ...]

    def as_dict(self) -> Dict[str, str]:
        return dict(self.fields)

    @property
    def has_pixels(self) -> bool:
        """False for a DICOMDIR, a structured report, a presentation state."""
        return self.as_dict().get("PixelKind", "image") != "non-image"

    @property
    def label(self) -> str:
        """A short human label: the parts an operator recognises a scanner by.

        A key whose fields are nearly all absent must still say something
        useful. Rendering it as a row of dashes is how the first run described
        two ``DICOMDIR`` files, which read as corruption rather than as the
        ordinary thing they are.
        """
        d = self.as_dict()
        if not self.has_pixels:
            return f"NON-IMAGE  {d.get('StorageClass') or 'unknown storage class'}"
        bits = [
            d.get("Manufacturer", _MISSING),
            d.get("ManufacturerModelName", _MISSING),
            d.get("Modality", _MISSING),
            f"{d.get('Rows', '?')}x{d.get('Columns', '?')}",
            d.get("PhotometricInterpretation", _MISSING),
        ]
        extra = [d.get("ImageTypeHead"), d.get("FrameKind")]
        extra = [e for e in extra if e and e != _MISSING]
        burned = d.get("BurnedInAnnotation", _MISSING)
        if burned not in (_MISSING, ""):
            extra.append(f"BurnedIn={burned}")
        return "  ".join(b for b in bits if b) + ("  [" + ", ".join(extra) + "]" if extra else "")

    def __str__(self) -> str:                               # pragma: no cover - trivial
        return self.label


@dataclass
class LayoutGroup:
    """One layout, the files in it, and what varies inside it."""

    key: LayoutKey
    paths: List[str] = field(default_factory=list)
    #: Distinct values seen for each reported (non-key) field. This is the
    #: heuristic's seam made visible: a group whose ``SeriesDescription`` holds
    #: eight unrelated values may be two layouts wearing one geometry.
    variations: Dict[str, List[str]] = field(default_factory=dict)

    @property
    def size(self) -> int:
        return len(self.paths)

    def sample(self, n: int = 3) -> List[str]:
        """Up to *n* files, spread across the group and **deterministic**.

        First, last and evenly spaced in between, over the sorted paths. Not
        random: a triage pass gets repeated -- after a config change, or by a
        second person -- and a sample that moves between runs cannot be
        compared with the one before it. The same reasoning made
        ``_list_s3_objects`` return sorted results.
        """
        if n <= 0 or not self.paths:
            return []
        ordered = sorted(self.paths)
        if n >= len(ordered):
            return ordered
        if n == 1:
            return [ordered[0]]
        step = (len(ordered) - 1) / (n - 1)
        picked = [ordered[round(i * step)] for i in range(n)]
        # round() can collide on short lists; keep order, drop duplicates.
        seen, out = set(), []
        for p in picked:
            if p not in seen:
                seen.add(p)
                out.append(p)
        return out


def group_by_layout(
    paths: Iterable[str],
    *,
    key_tags: Sequence[str] = DEFAULT_KEY_TAGS,
    report_tags: Sequence[str] = DEFAULT_REPORT_TAGS,
    reader=None,
) -> List[LayoutGroup]:
    """Group *paths* by layout, largest group first.

    Ties break on the key label so the ordering is stable across runs -- the
    same reason :meth:`LayoutGroup.sample` is deterministic.

    ⚠️ **Pass a *reader* for anything that is not a local path.** Without one
    each name is handed to ``pydicom.dcmread`` directly, which is right for a
    filesystem and silently wrong for S3 keys: every read fails, every field
    falls back to ``MISSING``, and the whole batch collapses into one group
    labelled with nothing. That is **defect #22** -- no error, no warning, and
    a report saying ``12,483 file(s) -> 1 layout(s)``.

    *reader* is ``name -> Dataset | None``. See
    :func:`deid_lab.triage.survey.s3_header_reader`, which fetches the header
    by range request rather than downloading the object.
    """
    all_tags = list(dict.fromkeys(list(key_tags) + list(report_tags)))
    groups: Dict[LayoutKey, LayoutGroup] = {}

    degenerate = 0
    for path in paths:
        source = reader(path) if reader is not None else path
        fields = read_layout_fields(source, tags=all_tags)
        if all(value == _MISSING for value in fields.values()):
            degenerate += 1
        key = LayoutKey(tuple((name, fields[name]) for name in key_tags))
        group = groups.get(key)
        if group is None:
            group = groups[key] = LayoutGroup(key=key)
        group.paths.append(str(path))
        for name in report_tags:
            value = fields[name]
            seen = group.variations.setdefault(name, [])
            if value not in seen:
                seen.append(value)

    ordered = sorted(groups.values(), key=lambda g: (-g.size, g.key.label))
    for group in ordered:
        group.paths.sort()
        # Drop reported fields that are constant and empty: they are noise.
        group.variations = {
            name: sorted(values)
            for name, values in group.variations.items()
            if values != [_MISSING]
        }
    total = sum(g.size for g in ordered)
    logger.info("Grouped %d file(s) into %d layout(s)", total, len(ordered))
    if degenerate:
        # Saying it is the whole point. A survey that cannot read its files
        # and reports one tidy group is worse than one that fails.
        logger.warning(
            "%d of %d file(s) yielded no header fields at all and are grouped "
            "together as one unreadable layout. If these are S3 keys or any "
            "other non-path name, pass reader= -- see defect #22.",
            degenerate, total,
        )
    return ordered
