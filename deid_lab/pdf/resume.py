"""Resuming a PDF review run by its run ID -- the same run, finished.

PDF pipeline, Phase 5-8. A run that stopped -- a crash, a power cut, a
stopped notebook -- is resumed with ``PdfReviewConfig(resume=<run_id>)`` in
the same ``review_dir``. The resumed run writes into the same files under
the same run ID, and its ledgers are **byte-identical** to those of a run
that never stopped (every timing is in the audit, never a ledger).

What is done
------------
A document is **done** when its documents.csv row verifies
(:func:`~deid_lab.pdf.ledgers.verify_row`: every cell there, the row check
right) -- and so are the rows of everything nested under it. A document's
own row is written after its attachments', so a parent whose row is missing
makes its children not done either: they are read again with it. A
document the page limit cut short is done (done is not complete).

Everything written for a document that is not done -- its rows in the other
five CSVs (by ``doc_index``), a documents.csv row that does not verify, and
its page images -- is thrown away by :meth:`ResumeState.discard_unfinished`:
each ledger is rewritten to a temporary file and swapped in. The resumed run
then replays the listing: a done document's whole subtree is skipped (its
indexes kept, the byte budget its attachments spent charged again, from the
audit), the rest is read as in any run. The crashed run's work folder is
removed by :func:`~deid_lab.pdf.workdir.clear_stale` when the run starts.

What is refused (:class:`ResumeRefused`)
----------------------------------------
Any change that affects what the run finds, named: a setting, the pattern
file's content, a library version (``versions.<package>``) or the file list
(``plan``, the digest of the sorted unit keys). They are compared through
:func:`fingerprint_digests`, a short digest per item of
:meth:`PdfReviewConfig.fingerprint_items
<deid_lab.pdf.config.PdfReviewConfig.fingerprint_items>`, which the run's
``run_start`` audit record carries -- digests, never values, since the audit
holds no path. A changed page limit gets its own message: reading more
pages is a new run. Not compared, by decision (2026-10-14/16): ``io_workers``,
the credentials, ``review_dir``, ``aws_region``, ``strict`` and the observer.

Messages name settings and counts only, never a value or a path.
"""
from __future__ import annotations

import csv
import hashlib
import io
import json
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, FrozenSet, Iterable, List, Mapping, Optional, Tuple

from deid_lab.audit.logger import AUDIT_NAME
from deid_lab.pdf.ledgers import (DOCUMENT_COLUMNS, ENCODING, LEDGER_COLUMNS, verify_row)
from deid_lab.pdf.page_images import PAGE_IMAGES_DIR
from deid_lab.utils.run_stamp import RUN_ID_RE, stamped

__all__ = ["PAGE_LIMIT_ITEM", "PLAN_ITEM", "ResumeRefused", "ResumeState",
           "fingerprint_digests", "load_resume"]

#: The fingerprint item of the page limit, which has its own message.
PAGE_LIMIT_ITEM = "max_pages_per_document"
#: The digest of the sorted unit keys -- the file list.
PLAN_ITEM = "plan"


class ResumeRefused(Exception):
    """The run cannot be resumed as asked. The message names what changed."""


# ───────────────────────────────────────────────────────── the fingerprint ──
def _digest(value) -> str:
    text = json.dumps(value, sort_keys=True, default=str)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]


def fingerprint_digests(cfg, unit_keys: Iterable[str]) -> Dict[str, str]:
    """``{item: digest}`` over everything that changes what a run finds:
    each of ``cfg.fingerprint_items()`` (the library versions one per
    package, as ``versions.<package>``) and ``plan``, the sorted *unit_keys*.
    Digests only -- this goes in the audit, which holds no path."""
    out: Dict[str, str] = {}
    for name, value in cfg.fingerprint_items().items():
        if name == "versions" and isinstance(value, Mapping):
            for package, version in value.items():
                out[f"versions.{package}"] = _digest(version)
        else:
            out[name] = _digest(value)
    out[PLAN_ITEM] = _digest(sorted(unit_keys))
    return out


def _refuse_changes(before: Mapping[str, str], now: Mapping[str, str]) -> None:
    changed = sorted(name for name in set(before) | set(now)
                     if before.get(name) != now.get(name))
    if not changed:
        return
    if PAGE_LIMIT_ITEM in changed:
        others = [name for name in changed if name != PAGE_LIMIT_ITEM]
        raise ResumeRefused(
            "the page limit (max_pages_per_document) changed: reading more pages is a "
            "new run -- start one without resume"
            + (f"; also changed: {', '.join(others)}" if others else ""))
    raise ResumeRefused(
        f"{len(changed)} thing(s) that affect what the run finds changed since it "
        f"started: {', '.join(changed)}. Resume with the run's own settings, or start a "
        f"new run")


# ─────────────────────────────────────────────────────────────── reading ──
def _records(text: str) -> List[List[str]]:
    """Every CSV record of a ledger's text, the header first."""
    return list(csv.reader(io.StringIO(text, newline="")))


def _row_text(cells: List[str]) -> str:
    """A record as the ledger writer wrote it -- the same writer, the same cells."""
    buffer = io.StringIO(newline="")
    csv.writer(buffer, lineterminator="\n").writerow(cells)
    return buffer.getvalue()


def _read_ledger(path: Path, name: str) -> List[List[str]]:
    if not path.is_file():
        raise ResumeRefused(f"the run's {name} ledger is missing: nothing to resume into")
    records = _records(path.read_text(encoding=ENCODING))
    if not records or tuple(records[0]) != LEDGER_COLUMNS[name]:
        raise ResumeRefused(f"the run's {name} ledger does not start with its header: "
                            f"it was not written by this version")
    return records


@dataclass(frozen=True)
class ResumeState:
    """What a stopped run left: the documents done, and what to throw away.

    *done* holds the ``doc_index`` of every document done; *subtree_end* maps
    each done document to the last index of its subtree (its attachments'
    rows, which come before its own); *rows* the done rows as read;
    *attachment_bytes* the byte budget each done document's attachments
    spent (from the audit). *redone* counts the documents that had something
    written and are not done.
    """

    review_dir: Path
    run_id: str
    done: FrozenSet[int]
    subtree_end: Mapping[int, int]
    rows: Mapping[int, Mapping[str, str]] = field(repr=False)
    attachment_bytes: Mapping[int, int] = field(default_factory=dict)
    budget_exhausted: Mapping[int, bool] = field(default_factory=dict)
    redone: int = 0

    def path(self, name: str) -> Path:
        return self.review_dir / stamped(self.run_id, f"{name}.csv")

    def discard_unfinished(self) -> None:
        """Throw away everything written for a document that is not done:
        each ledger rewritten without those rows (to a temporary file,
        swapped in), and their page images removed."""
        for name in LEDGER_COLUMNS:
            path = self.path(name)
            records = _read_ledger(path, name)
            width = len(LEDGER_COLUMNS[name])
            kept = [records[0]]
            for record in records[1:]:
                if len(record) != width:
                    continue                      # a record a crash cut short
                if name == "documents":
                    whole = verify_row(dict(zip(DOCUMENT_COLUMNS, record)))
                    if not whole or not record[0].isdigit() or int(record[0]) not in self.done:
                        continue
                elif not record[0].isdigit() or int(record[0]) not in self.done:
                    continue
                kept.append(record)
            partial = path.with_name(path.name + ".resume")
            with open(partial, "w", encoding=ENCODING, newline="") as fh:
                fh.write("".join(_row_text(record) for record in kept))
                fh.flush()
                os.fsync(fh.fileno())
            os.replace(partial, path)
        folder = self.review_dir / stamped(self.run_id, PAGE_IMAGES_DIR)
        if folder.is_dir():
            for image in folder.iterdir():
                index = image.name.lstrip(".").split("_", 1)[0]
                if image.name.startswith(".") or not index.isdigit() \
                        or int(index) not in self.done:
                    image.unlink()


def _audit(review: Path, run_id: str) -> List[dict]:
    path = review / stamped(run_id, AUDIT_NAME)
    if not path.is_file():
        raise ResumeRefused("there is no run with this ID in review_dir: no audit to resume "
                            "from")
    records = []
    for line in path.read_text(encoding="utf-8").splitlines():
        try:
            records.append(json.loads(line))
        except json.JSONDecodeError:
            continue                              # a line a crash cut short
    return records


def load_resume(review_dir, run_id: str, fingerprint: Mapping[str, str]) -> ResumeState:
    """What the run *run_id* in *review_dir* left, checked against
    *fingerprint* (:func:`fingerprint_digests` of the run about to resume).

    Raises :class:`ResumeRefused` when there is no such run, its ledgers are
    missing or not this version's, or anything that affects results changed.
    Reads only; :meth:`ResumeState.discard_unfinished` throws away.
    """
    match = RUN_ID_RE.match(run_id) if isinstance(run_id, str) else None
    if match is None or match.group(1) != run_id:
        raise ResumeRefused("resume must name a run ID minted by new_run_id()")
    review = Path(review_dir)
    records = _audit(review, run_id)
    starts = [r for r in records if r.get("record") == "run_start"]
    if not starts or not isinstance(starts[0].get("fingerprint_items"), dict):
        raise ResumeRefused("the run's audit has no run_start record with its fingerprint: "
                            "it cannot be resumed")
    _refuse_changes(starts[0]["fingerprint_items"], fingerprint)

    written = _read_ledger(review / stamped(run_id, "documents.csv"), "documents")
    rows: Dict[int, Mapping[str, str]] = {}
    seen: set = set()
    for record in written[1:]:
        if record and record[0].isdigit():
            seen.add(int(record[0]))
        row = dict(zip(DOCUMENT_COLUMNS, record)) if len(record) == len(DOCUMENT_COLUMNS) \
            else {}
        if row and verify_row(row):
            rows[int(row["doc_index"])] = row
    for name in LEDGER_COLUMNS:
        if name != "documents":
            seen.update(int(r[0]) for r in _read_ledger(
                review / stamped(run_id, f"{name}.csv"), name)[1:] if r and r[0].isdigit())

    # A document is done when its row verifies and its parent (written after
    # it) is done too -- or it has no parent.
    done: set = set()
    for index in sorted(rows):
        current, ok = rows[index], True
        while current.get("parent_index"):
            parent = int(current["parent_index"])
            if parent not in rows:
                ok = False
                break
            current = rows[parent]
        if ok:
            done.add(index)
    children: Dict[int, List[int]] = {}
    for index in done:
        parent = rows[index].get("parent_index")
        if parent:
            children.setdefault(int(parent), []).append(index)

    def end(index: int) -> int:
        return max([index] + [end(child) for child in children.get(index, [])])

    spent: Dict[int, int] = {}
    exhausted: Dict[int, bool] = {}
    for record in records:
        if record.get("record") == "document" and isinstance(record.get("doc_index"), int):
            spent[record["doc_index"]] = int(record.get("attachment_bytes") or 0)
            exhausted[record["doc_index"]] = bool(record.get("budget_exhausted"))
    return ResumeState(review_dir=review, run_id=run_id, done=frozenset(done),
                       subtree_end={index: end(index) for index in done},
                       rows={index: rows[index] for index in done},
                       attachment_bytes={index: spent.get(index, 0) for index in done},
                       budget_exhausted={index: exhausted.get(index, False) for index in done},
                       redone=len(seen - done))


def done_subtree(state: Optional[ResumeState], index: int) -> Tuple[int, ...]:
    """The indexes of *index*'s done subtree, itself first; () when not done."""
    if state is None or index not in state.done:
        return ()
    return tuple(i for i in range(index, state.subtree_end[index] + 1) if i in state.done)
