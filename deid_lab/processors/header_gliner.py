"""GLiNER over the free text a DICOM header still holds -- ``header_gliner``.

The recipe blanks, replaces and removes the tags it names. What it cannot do is
read: a ``StudyDescription`` of ``"Smith knee follow-up"`` keeps its surname,
because the recipe keeps the tag. With ``header_gliner`` on, the values of an
explicit list of free-text tags are given to GLiNER -- with the run's own
``gliner_labels`` and ``gliner_threshold`` -- and every entity it finds is
replaced by its label in square brackets::

    "John Smith came to the office on 12/11/2026"
        -> "[name] came to the office on [date]"

Design (operator, 2026-12-01; the pre-AI ``gliner_NLP_header_redaction`` with
five adjustments):

* **Which tags: a list, not a VR filter.** :data:`HEADER_SCAN_TAGS_FILE` ships
  294 tags -- PS3.15 2026e Table E.1-1's Clean Descriptors, the Basic
  Profile's free-text identifying attributes, and 37 added on review -- and
  ``header_gliner_add_tags`` / ``header_gliner_skip_tags`` adjust it per run.
  The original read every top-level LO/LT/SH/ST/UC/UN/UT element, which on the
  test set was 30 false positives (software versions read as zip codes,
  ``US`` as a country) against 3 true ones.
* **PatientID and PatientName are never scanned** (:data:`NEVER_SCANNED`). The
  ID lookup writes the masked ID into exactly those two, and adding either is
  refused, by preflight and when the tag set is built.
* **After the recipe**, top-level elements only: no sequence items, no private
  tags. A tag the recipe blanked or removed is not read.
* **Written back only on a finding.** A value with no entity is left exactly
  as it was read.
* **Each value of a multi-valued element on its own**, and rewritten on its
  own.
* **UN only if it decodes as text** (UTF-8, printable) and is at most
  :data:`UN_TEXT_CAP` bytes.
* **Long values in chunks**, through ``ocr_pii``'s own chunker, with offsets
  mapped back -- GLiNER silently drops words past its window.
* **One batched GLiNER call per file**
  (:meth:`~deid_lab.redaction.ocr_pii.PIIDetector.gliner_entities`).

The audit (``FileAuditLog.header_gliner``) records tags, keywords, labels and
counts -- **never** a value or the text of a span. A masked value longer than
its VR allows is cut to the limit, and that is recorded too.
"""
from __future__ import annotations

import copy
import csv
import functools
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

from pydicom import datadict
from pydicom.dataset import Dataset
from pydicom.multival import MultiValue

#: The shipped tag list. Comment lines start with ``#``; the columns are
#: ``tag, keyword, name, vr, group``.
HEADER_SCAN_TAGS_FILE = Path(__file__).resolve().parents[1] / "data" / "header_scan_tags.csv"

#: Never scanned, whatever the list or the options say: the ID lookup
#: (``DICOMProcessor._apply_id_resolution``) writes the masked ID into exactly
#: these two, and that write must stay the whole of what happens to them.
NEVER_SCANNED: Dict[int, str] = {0x00100010: "PatientName", 0x00100020: "PatientID"}

#: The VRs whose values are read as text. UN is read only through
#: :func:`decode_un`.
TEXT_VRS = frozenset({"LO", "LT", "SH", "ST", "UC", "UT"})

#: Maximum characters per value (PS3.5 Table 6.2-1). UC, UT and UN have no
#: practical limit.
MAX_LENGTH: Dict[str, int] = {"SH": 16, "LO": 64, "ST": 1024, "LT": 10240}

#: An UN value longer than this many bytes is not read (Step 0's cap: the
#: corpus's UN values over it were forcibly-read non-DICOM junk, one 91 MB).
UN_TEXT_CAP = 10_000

_HEX = r"[0-9A-Fa-f]{2}(?:[0-9A-Fa-f]{2}|[xX]{2})"
#: The two numeric forms. ``gggg,eeee`` without parentheses is deliberately
#: not one: a comma separates tags on the command line, so it would be read
#: as two tags.
_TAG_FORMS = (
    re.compile(rf"^\(\s*({_HEX})\s*,\s*({_HEX})\s*\)$"),       # (gggg,eeee)
    re.compile(rf"^({_HEX})({_HEX})$"),                        # ggggeeee
)
_KEYWORD = re.compile(r"^[A-Za-z][A-Za-z0-9]*$")


@dataclass(frozen=True)
class TagSpec:
    """One tag, or one repeating-group family: ``tag & mask == value``.

    A plain tag has ``mask == 0xFFFFFFFF``. ``(60XX,0022)`` is
    ``mask=0xFF00FFFF, value=0x60000022``: every group ``60xx``. Private
    (odd) groups never match anything here -- :meth:`HeaderTagSet.scans`
    refuses them before asking.
    """

    value: int
    mask: int = 0xFFFFFFFF

    @property
    def repeating(self) -> bool:
        return self.mask != 0xFFFFFFFF

    def matches(self, tag: int) -> bool:
        return (int(tag) & self.mask) == self.value

    def __str__(self) -> str:
        digits = f"{self.value:08X}"
        if not self.mask & 0x00FF0000:
            digits = digits[:2] + "XX" + digits[4:]
        if not self.mask & 0x000000FF:
            digits = digits[:6] + "XX"
        return f"({digits[:4]},{digits[4:]})"

    def dictionary_vr(self) -> str:
        """The VR pydicom's dictionary gives it, or ``""`` when it has none.

        A family is looked up by its first member (``60XX`` as ``6000``),
        which pydicom's repeaters dictionary answers for the whole family.
        """
        try:
            return datadict.dictionary_VR(self.value)
        except KeyError:
            return ""


def _spec_from_hex(group: str, element: str) -> TagSpec:
    digits = (group + element).upper()
    mask = 0xFFFFFFFF
    if digits[2:4] == "XX":
        mask &= 0xFF00FFFF
    if digits[6:8] == "XX":
        mask &= 0xFFFFFF00
    return TagSpec(int(digits.replace("X", "0"), 16), mask)


def parse_tag(item) -> TagSpec:
    """A tag given as a keyword, ``(gggg,eeee)`` or ``ggggeeee``.

    The three forms, and only these: ``StudyDescription``, ``(0008,1030)``
    (spaces inside allowed) and ``00081030``. Hex is case-blind and a
    repeating group is written ``ggXX`` (as the shipped list writes
    ``(60XX,0022)``). A keyword is case-sensitive and must be one pydicom's
    dictionary knows; a repeating keyword (``OverlayDescription``) means its
    whole family. ``ValueError`` names what is wrong.
    """
    if not isinstance(item, str) or not item.strip():
        raise ValueError(f"{item!r} is not a tag: each must be non-blank text")
    text = item.strip()
    for form in _TAG_FORMS:
        m = form.match(text)
        if m:
            return _spec_from_hex(m.group(1), m.group(2))
    if _KEYWORD.match(text):
        tag = datadict.tag_for_keyword(text)
        if tag is not None:
            return TagSpec(int(tag))
        for mask_text, entry in datadict.RepeatersDictionary.items():
            if entry[4] == text:
                group, element = mask_text[:4], mask_text[4:]
                return _spec_from_hex(group, element)
        raise ValueError(
            f"{text!r} is not a DICOM keyword pydicom knows; give the tag "
            f"number instead, as (gggg,eeee)")
    raise ValueError(
        f"{text!r} is not a tag: give a keyword such as StudyDescription, or "
        f"the number as (gggg,eeee) or ggggeeee")


def check_header_tags(tags, *, adding: bool) -> Tuple[TagSpec, ...]:
    """*tags* parsed, or ``ValueError`` saying what is wrong with them.

    One rule for preflight (checks 27 and 28) and for :class:`HeaderTagSet`,
    which refuses the same values when the processor is built -- without
    ``--strict`` a run starts despite a preflight error. A tag list is a list
    (or tuple) of tags in :func:`parse_tag`'s forms; a bare string is refused,
    as a label list's is. *adding* (``header_gliner_add_tags``) also refuses:

    * **PatientID and PatientName**, in any form -- never scanned
      (:data:`NEVER_SCANNED`);
    * a private (odd-group) tag -- the scan reads standard tags only;
    * a tag the dictionary gives a VR that is not free text (a date, a code,
      a sequence): its value is not a sentence to look for names in.
    """
    if isinstance(tags, (str, bytes)) or not isinstance(tags, (list, tuple)):
        raise ValueError(f"a list of tags is needed, not {type(tags).__name__}")
    specs = []
    for item in tags:
        spec = parse_tag(item)
        if adding:
            for tag, keyword in NEVER_SCANNED.items():
                if spec.matches(tag):
                    raise ValueError(
                        f"{item!r} is {keyword} {TagSpec(tag)}, which is never "
                        f"scanned: the ID lookup writes the masked ID there")
            if (spec.value >> 16) % 2:
                raise ValueError(f"{item!r} is a private tag; only standard tags are scanned")
            vr = spec.dictionary_vr()
            if vr and vr not in TEXT_VRS | {"UN"}:
                raise ValueError(
                    f"{item!r} has VR {vr}, which is not free text (LO, LT, SH, "
                    f"ST, UC, UT or UN)")
        specs.append(spec)
    return tuple(specs)


@dataclass(frozen=True)
class ListedTag:
    """One row of the shipped list."""

    spec: TagSpec
    keyword: str
    name: str
    vr: str
    group: str


@functools.lru_cache(maxsize=None)
def load_header_scan_tags(path: Optional[str] = None) -> Tuple[ListedTag, ...]:
    """The shipped list (:data:`HEADER_SCAN_TAGS_FILE`), in file order.

    ``ValueError`` when a row names PatientID or PatientName -- the list is
    data, and the exclusion is not left to whoever edits it.
    """
    source = Path(path) if path else HEADER_SCAN_TAGS_FILE
    with open(source, newline="", encoding="utf-8") as handle:
        lines = [line for line in handle if not line.startswith("#")]
    rows = []
    for row in csv.DictReader(lines):
        spec = parse_tag(row["tag"])
        if any(spec.matches(tag) for tag in NEVER_SCANNED):
            raise ValueError(f"{source} lists {row['tag']}, which is never scanned")
        rows.append(ListedTag(spec, row["keyword"], row["name"], row["vr"], row["group"]))
    return tuple(rows)


class HeaderTagSet:
    """Which top-level tags the scan reads: the list, plus *add*, minus *skip*.

    *skip* wins over the list and over *add*; :data:`NEVER_SCANNED` and every
    private tag are out whatever either says. Both are validated by
    :func:`check_header_tags` (``ValueError``).
    """

    def __init__(self, add: Sequence[str] = (), skip: Sequence[str] = (),
                 listed: Optional[Iterable[ListedTag]] = None):
        self.listed = tuple(load_header_scan_tags() if listed is None else listed)
        self.add = check_header_tags(add, adding=True)
        self.skip = check_header_tags(skip, adding=False)
        wanted = [row.spec for row in self.listed] + list(self.add)
        self._exact = frozenset(s.value for s in wanted if not s.repeating)
        self._repeating = tuple(s for s in wanted if s.repeating)

    def scans(self, tag: int) -> bool:
        """Is *tag* read? Never for PatientID, PatientName or a private tag."""
        tag = int(tag)
        if tag in NEVER_SCANNED or (tag >> 16) % 2:
            return False
        if any(s.matches(tag) for s in self.skip):
            return False
        return tag in self._exact or any(s.matches(tag) for s in self._repeating)


# ───────────────────────────────────────────────────────── reading a value ──
def decode_un(raw: bytes) -> Optional[str]:
    """An UN value as text, or None when it is not text.

    Trailing NUL padding is dropped; the rest must decode as UTF-8 (ASCII
    included) and be printable, line breaks and tabs allowed.
    """
    try:
        text = bytes(raw).rstrip(b"\x00").decode("utf-8")
    except UnicodeDecodeError:
        return None
    if not all(c.isprintable() or c in "\r\n\t" for c in text):
        return None
    return text


def element_texts(elem) -> Tuple[List[Tuple[Optional[int], str]], Optional[str]]:
    """``([(value index or None, text), ...], skip reason or None)``.

    The index is None for a single value, else the position in the
    multi-value. Blank values are not returned; they hold nothing to find.
    """
    value = elem.value
    if value is None or value == "" or value == b"":
        return [], None
    vr = str(elem.VR)
    if vr == "UN":
        if not isinstance(value, (bytes, bytearray)):
            return [], "not_free_text_vr"
        if len(value) > UN_TEXT_CAP:
            return [], "un_too_large"
        text = decode_un(value)
        if text is None:
            return [], "un_not_text"
        return ([(None, text)] if text.strip() else []), None
    if vr not in TEXT_VRS:
        return [], "not_free_text_vr"
    if isinstance(value, MultiValue):
        return [(i, str(v)) for i, v in enumerate(value) if str(v).strip()], None
    text = str(value)
    return ([(None, text)] if text.strip() else []), None


# ───────────────────────────────────────────────────────────── the masking ──
def _occurrences(text: str, entity: str) -> Iterable[Tuple[int, int]]:
    """Where else *entity* stands in *text* as a whole word or phrase.

    Case-sensitive, as the original's ``str.replace`` was, but not inside a
    longer word: ``Al`` (a name) does not take the ``Al`` of ``Alpha``.
    """
    before = r"(?<!\w)" if re.match(r"\w", entity[0]) else ""
    after = r"(?!\w)" if re.match(r"\w", entity[-1]) else ""
    for m in re.finditer(before + re.escape(entity) + after, text):
        yield m.start(), m.end()


def mask_text(text: str, spans) -> Tuple[str, List[Tuple[int, int, str]]]:
    """*text* with every entity replaced by ``[label]``; and what was replaced.

    *spans* are GLiNER's (anything with ``start``, ``end``, ``label``). Each
    entity's text is also replaced wherever else it stands in *text*. Where
    two candidates overlap the longer wins; at equal length the earlier, then
    GLiNER's own span before a repeat it implied. Returns the masked text and
    the chosen ``(start, end, label)`` in text order.
    """
    candidates = {}
    for span in spans:
        key = (span.start, span.end)
        candidates.setdefault(key, (0, span.label))
    for span in spans:
        entity = text[span.start:span.end]
        if not entity.strip():
            continue
        for start, end in _occurrences(text, entity):
            candidates.setdefault((start, end), (1, span.label))
    order = sorted(candidates.items(),
                   key=lambda kv: (-(kv[0][1] - kv[0][0]), kv[0][0], kv[1][0], kv[1][1]))
    chosen: List[Tuple[int, int, str]] = []
    for (start, end), (_derived, label) in order:
        if all(end <= s or e <= start for s, e, _ in chosen):
            chosen.append((start, end, label))
    chosen.sort()
    out, at = [], 0
    for start, end, label in chosen:
        out.append(text[at:start])
        out.append(f"[{label}]")
        at = end
    out.append(text[at:])
    return "".join(out), chosen


def _tag_text(tag: int) -> str:
    return f"({tag >> 16:04X},{tag & 0xFFFF:04X})"


class HeaderScanError(RuntimeError):
    """GLiNER failed on a file's header values. The message names the
    exception's type only: its own message could quote the text."""


# ──────────────────────────────────────────────────────────────── the scan ──
def scan_dataset(ds: Dataset, detector, tags: HeaderTagSet, *, rewrite: bool,
                 mode: str) -> Dict[str, Any]:
    """Scan *ds*'s listed top-level free text; rewrite findings if *rewrite*.

    *detector* is a :class:`~deid_lab.redaction.ocr_pii.PIIDetector` with
    GLiNER loaded; its ``gliner_labels`` and ``gliner_threshold`` are the
    run's. Returns the audit record (``FileAuditLog.header_gliner``), which
    carries no text. :class:`HeaderScanError` when GLiNER fails -- the
    caller fails the file rather than writing it unscanned.
    """
    targets = []
    skipped: Counter = Counter()
    for elem in _scanned_elements(ds, tags):
        texts, reason = element_texts(elem)
        if reason:
            skipped[reason] += 1
        for index, text in texts:
            targets.append((elem, index, text))

    try:
        found = detector.gliner_entities([t for _e, _i, t in targets]) if targets else []
    except Exception as exc:  # noqa: BLE001 -- re-raised without its message
        raise HeaderScanError(
            f"header GLiNER scan failed ({type(exc).__name__}); the file was "
            f"not written") from None

    findings: Counter = Counter()
    truncated: Counter = Counter()
    changes: Dict[int, Tuple[Any, Dict[Optional[int], str]]] = {}
    with_findings = 0
    for (elem, index, text), spans in zip(targets, found):
        if not spans:
            continue
        masked, chosen = mask_text(text, spans)
        with_findings += 1
        tag, keyword, vr = int(elem.tag), elem.keyword or "", str(elem.VR)
        for _start, _end, label in chosen:
            findings[(tag, keyword, label)] += 1
        limit = MAX_LENGTH.get(vr)
        if limit is not None and len(masked) > limit:
            masked = masked[:limit]
            truncated[(tag, keyword, vr, limit)] += 1
        changes.setdefault(tag, (elem, {}))[1][index] = masked

    rewritten = 0
    if rewrite:
        for elem, by_index in changes.values():
            _write_back(elem, by_index)
            rewritten += len(by_index)

    return {
        "mode": mode,
        "values_scanned": len(targets),
        "values_with_findings": with_findings,
        "values_rewritten": rewritten,
        "findings": [{"tag": _tag_text(t), "keyword": k, "label": label, "count": n}
                     for (t, k, label), n in sorted(findings.items())],
        "truncated": [{"tag": _tag_text(t), "keyword": k, "vr": vr, "max_length": limit,
                       "count": n}
                      for (t, k, vr, limit), n in sorted(truncated.items())],
        "skipped": dict(sorted(skipped.items())),
    }


def _write_back(elem, by_index: Dict[Optional[int], str]) -> None:
    """Put the masked values into *elem*; untouched values stay as read."""
    if None in by_index:
        masked = by_index[None]
        elem.value = masked.encode("utf-8") if str(elem.VR) == "UN" else masked
        return
    values = [str(v) for v in elem.value]
    for index, masked in by_index.items():
        values[index] = masked
    elem.value = values


def _scanned_elements(ds: Dataset, tags: HeaderTagSet):
    """*ds*'s own scanned elements, in tag order: never a sequence item.

    Asked of the tags first, so an element that is not scanned -- the pixel
    data, above all -- is never converted from its raw form.
    """
    for tag in list(ds.keys()):
        if not tag.is_private and tags.scans(int(tag)):
            yield ds[tag]


def preview_dataset(ds: Dataset, tags: HeaderTagSet) -> Dataset:
    """A new dataset holding copies of *ds*'s scanned top-level elements.

    ``header_mode=review`` applies the recipe to this, not to the file, so the
    review reports what a redact run would find -- after the recipe -- and
    the file is left exactly as read.
    """
    preview = Dataset()
    for elem in _scanned_elements(ds, tags):
        preview.add(copy.deepcopy(elem))
    return preview
