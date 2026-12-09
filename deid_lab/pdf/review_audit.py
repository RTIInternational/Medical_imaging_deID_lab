"""The run audit: settings, versions, counts, kinds and timings, one JSON object a line.

PDF pipeline, Phase 5-7. ``<review_dir>/<run_id>_audit.jsonl`` -- the name
:meth:`PdfReviewConfig.validate <deid_lab.pdf.config.PdfReviewConfig.validate>`
(check 13) looks for when a run is resumed. **Every timing lives here and
only here**, so two runs of the same input write byte-identical ledgers.

=================  ============================================================
record             what it holds
=================  ============================================================
``run_start``      the settings (secrets removed, paths redacted), the
                   fingerprint and a short digest per item of it
                   (``fingerprint_items``, what resume compares, 5-8), a
                   digest of the plan (the sorted unit keys,
                   hashed), library versions, thread settings, the memory
                   policy with its estimate and the memory free, the page
                   limit, DPI, the GLiNER model, the census's counts
``document``       each scan's status, error kinds and details (paths and
                   names removed), the torch thread count actually seen, seconds,
                   the bytes its attachments charged to the byte budget
``page``           the page's stage timings
``run_resumed``    which run, how many documents were kept and redone
``run_end``        counts, elapsed seconds, and ``completed``,
                   ``interrupted`` or ``failed`` (with the exception's type)
=================  ============================================================

Each line also carries ``record``, ``run_id`` and ``time``; keys are sorted,
so a record's text depends only on its values. The file is opened for
appending and flushed after every record: a crash keeps what came before it,
and a resumed run adds to the same file.

Nothing identifying
-------------------
The audit is the file that gets pasted into a ticket. It holds **no secret,
path, file name or identity**: a config field is written only if it is on
:data:`_AUDITED_FIELDS`; the paths and path filters are reduced to whether
they are set (the pattern file to its content's hash); the credentials are
left out, as is every field kept out of ``repr``. A document is its index in
the run, never its name. Error details are free text, so they are cleaned:
every element of the document's chain (and its base name) is removed, then
anything shaped like a path -- a drive, a UNC share, an ``s3://`` URI, a
rooted POSIX path, a token ending in a document or archive extension.

Library versions come from package metadata (:mod:`importlib.metadata`):
reading them imports neither torch, paddle, PaddleOCR nor GLiNER. The torch
thread count is read only from a torch already imported.

The runner (:mod:`deid_lab.pdf.runner`) writes them through
:class:`ReviewAudit`; a resumed run (5-8) appends ``run_resumed`` to the
stopped run's own audit.
"""
from __future__ import annotations

import dataclasses
import hashlib
import json
import os
import platform
import re
import sys
from datetime import datetime, timezone
from enum import Enum
from typing import Any, Dict, Iterable, Mapping, Optional, Sequence

from deid_lab.audit.logger import AUDIT_NAME
from deid_lab.code_version import code_version
from deid_lab.pdf import memory
from deid_lab.pdf.config import _GLINER_MODEL, PdfReviewConfig
from deid_lab.pdf.facts import library_versions
from deid_lab.pdf.resume import fingerprint_digests
from deid_lab.utils.output_guard import refuse_if_in_git_repo
from deid_lab.utils.run_stamp import RUN_ID_RE, stamped

__all__ = ["ReviewAudit", "document_record", "environment", "page_record", "run_end_record",
           "run_resumed_record", "run_start_record"]

#: The record kinds, and the keys each must carry (beyond ``run_id`` and
#: ``time``, which the writer adds).
_REQUIRED: Dict[str, tuple] = {
    "run_start": ("config", "fingerprint", "fingerprint_items", "plan_digest", "plan_units",
                  "versions",
                  "threads", "memory_policy", "memory_estimate_bytes",
                  "memory_available_bytes", "page_limit", "dpi", "gliner_model", "census"),
    "document": ("doc_index", "source_status", "statuses", "error_kinds", "details",
                 "torch_threads_seen", "seconds"),
    "page": ("doc_index", "page_number", "timings"),
    "run_resumed": ("resumed_from", "documents_done", "documents_redone"),
    "run_end": ("state", "counts", "elapsed_seconds", "error_type"),
}

#: How a run ended.
RUN_STATES = ("completed", "interrupted", "failed")

# ── the config: written, redacted, or left out ──
#: Settings written as they are.
_AUDITED_FIELDS = (
    "probe_magic", "io_workers", "require_all_filters", "start_index", "max_files",
    "file_indices", "aws_region", "census_s3", "resume", "image_scan", "text_layer_scan",
    "metadata_scan", "annotation_scan", "dpi", "detect_all_text", "lean", "use_gliner",
    "use_builtin_patterns", "torch_threads", "batch_size", "text_batch_size",
    "max_pages_per_document",
    "max_file_bytes", "write_page_images", "strict",
)
#: Settings that are, or may contain, a path or a name: only whether set.
_REDACTED_FIELDS = ("review_dir", "input_path", "exclude_dir", "path_filter",
                    "custom_pii_patterns")
#: Left out entirely.
_SECRET_FIELDS = ("aws_access_key_id", "aws_secret_access_key")

#: Python packages read from metadata: ``{key: distribution names}``.
_PACKAGES = (
    ("paddleocr", ("paddleocr",)),
    ("paddle", ("paddlepaddle", "paddlepaddle-gpu")),
    ("torch", ("torch",)),
    ("gliner", ("gliner",)),
    ("transformers", ("transformers",)),
    ("numpy", ("numpy",)),
)
_OPENCV = ("opencv-python", "opencv-python-headless", "opencv-contrib-python",
           "opencv-contrib-python-headless")

#: A detail is cut to this many characters.
_DETAIL_CHARS = 300
_PATHS = re.compile(
    r"[A-Za-z]:[\\/][^\s'\"]*"                 # a drive
    r"|\\\\[^\s'\"]+"                          # a UNC share
    r"|[A-Za-z][A-Za-z0-9+.-]*://[^\s'\"]*"    # s3://, file://, https://
    r"|(?<![\w.!])/[^\s'\"/]+/[^\s'\"]*"       # a rooted POSIX path
    r"|[^\s'\"]*\.(?:pdf|zip|tar|tgz|tbz2?|txz|gz|bz2|xz|7z|rar|bin|txt|csv|json|xml"
    r"|docx?|xlsx?|jpe?g|png|tiff?)\b",
    re.IGNORECASE)


# ───────────────────────────────────────────────────────── environment ──
def _distribution(names: Sequence[str]) -> Optional[str]:
    from importlib import metadata

    for name in names:
        try:
            return metadata.version(name)
        except metadata.PackageNotFoundError:
            continue
    return None


def _versions() -> Dict[str, Any]:
    import deid_lab

    versions: Dict[str, Any] = {"python": platform.python_version(),
                                "deid_lab": deid_lab.__version__,
                                # Recorded, deliberately NOT in the resume
                                # fingerprint (config._result_versions): a
                                # code update would otherwise refuse to
                                # resume every unfinished review.
                                "deid_lab_commit": code_version()["commit"]}
    versions.update(library_versions())
    for key, names in _PACKAGES:
        versions[key] = _distribution(names)
    cv2 = sys.modules.get("cv2")              # the build actually loaded, if any
    versions["opencv"] = getattr(cv2, "__version__", None)
    versions["opencv_distributions"] = {
        name: version for name in _OPENCV
        if (version := _distribution((name,))) is not None}
    return versions


def _torch_threads_now() -> Optional[int]:
    """torch's thread count, read only from a torch already imported."""
    torch = sys.modules.get("torch")
    try:
        return int(torch.get_num_threads()) if torch is not None else None
    except Exception:  # noqa: BLE001 -- a half-imported torch: unknown
        return None


def environment() -> Dict[str, Any]:
    """The machine and libraries a run sees: versions, thread settings and
    the memory free now. Imports no model library."""
    return {
        "versions": _versions(),
        "threads": {"cpu_count": os.cpu_count(),
                    "omp_num_threads": os.environ.get("OMP_NUM_THREADS"),
                    "torch_threads": _torch_threads_now()},
        "memory_available_bytes": memory.available_memory(),
    }


# ─────────────────────────────────────────────────────────── run_start ──
def _content_sha256(path: Optional[str]) -> Optional[Dict[str, str]]:
    if not path:
        return None
    try:
        with open(path, "rb") as fh:
            return {"sha256": hashlib.sha256(fh.read()).hexdigest()}
    except OSError as exc:
        return {"unreadable": type(exc).__name__}


def _redacted(cfg: PdfReviewConfig, name: str):
    value = getattr(cfg, name)
    if name == "input_path":
        return {"given": bool(value), "s3": cfg.is_s3_input}
    if name == "path_filter":
        return {"terms": len(value)}
    if name == "custom_pii_patterns":
        return _content_sha256(value)
    return "redacted" if value else None


def _config(cfg: PdfReviewConfig) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    for f in dataclasses.fields(cfg):
        if not f.repr or f.name in _SECRET_FIELDS:
            continue
        if f.name in _AUDITED_FIELDS:
            value = getattr(cfg, f.name)
            out[f.name] = list(value) if isinstance(value, tuple) else value
        elif f.name in _REDACTED_FIELDS:
            out[f.name] = _redacted(cfg, f.name)
    return out


def run_start_record(cfg: PdfReviewConfig, *, unit_keys: Iterable[str],
                     census=None) -> Dict[str, Any]:
    """The ``run_start`` record for a run of *cfg* over the units *unit_keys*
    (the selected keys, hashed into ``plan_digest``, never written), with
    *census*'s counts when it counted pages."""
    keys = sorted(unit_keys)
    env = environment()
    limit = cfg.max_pages_per_document
    counted = census is not None and getattr(census, "counted", False)
    return {
        "record": "run_start",
        "config": _config(cfg),
        "fingerprint": cfg.fingerprint(),
        "fingerprint_items": fingerprint_digests(cfg, keys),
        "plan_digest": hashlib.sha256("\n".join(keys).encode("utf-8")).hexdigest(),
        "plan_units": len(keys),
        "versions": env["versions"],
        "threads": {"torch_threads_configured": cfg.torch_threads, **env["threads"]},
        "memory_policy": dataclasses.asdict(memory.MemoryPolicy()),
        "memory_estimate_bytes": cfg.memory_estimate_bytes(),
        "memory_available_bytes": env["memory_available_bytes"],
        "page_limit": limit,
        "dpi": cfg.dpi,
        "gliner_model": _GLINER_MODEL,
        "census": census.counts(limit) if counted else None,
    }


# ──────────────────────────────────────────────────── the other records ──
def _kind(error) -> str:
    kind = getattr(error, "kind", error)
    return str(kind.value if isinstance(kind, Enum) else kind)


def _names_in(chain: Sequence[str]) -> list:
    """Every spelling of the chain's names worth removing, longest first."""
    names = set()
    for element in chain:
        element = str(element)
        names.add(element)
        base = re.split(r"[\\/]", element)[-1]
        names.add(base)
        stem = base.rsplit(".", 1)[0]
        if len(stem) >= 4:
            names.add(stem)
    return sorted((n for n in names if n), key=len, reverse=True)


def _clean(text: str, names: Sequence[str]) -> str:
    """*text* without the chain's names or anything shaped like a path."""
    text = str(text)
    for name in names:
        text = text.replace(name, "<name>")
    text = _PATHS.sub("<path>", text)
    return text[:_DETAIL_CHARS]


def document_record(doc_index: int, *, statuses: Mapping[str, str],
                    error_kinds: Mapping[str, Sequence], details: Sequence[str] = (),
                    torch_threads_seen: Optional[int] = None, seconds: float,
                    source_status: str = "ok", names: Sequence[str] = (),
                    attachment_bytes: int = 0) -> Dict[str, Any]:
    """One document: *doc_index* is its place in the run, never its name.
    *names* (its chain) are used only to clean *details*, never written.
    *attachment_bytes* is what its attachments charged to the listed key's
    byte budget -- charged again when a resumed run skips it (5-8)."""
    scrub = _names_in(names)
    return {
        "record": "document",
        "doc_index": doc_index,
        "source_status": source_status,
        "statuses": dict(statuses),
        "error_kinds": {which: [_kind(e) for e in kinds]
                        for which, kinds in error_kinds.items()},
        "details": [_clean(d, scrub) for d in details],
        "torch_threads_seen": torch_threads_seen,
        "seconds": seconds,
        "attachment_bytes": int(attachment_bytes),
    }


def page_record(doc_index: int, page_number: int,
                timings: Mapping[str, float]) -> Dict[str, Any]:
    return {"record": "page", "doc_index": doc_index, "page_number": page_number,
            "timings": dict(timings)}


def run_resumed_record(resumed_from: str, *, documents_done: int,
                       documents_redone: int) -> Dict[str, Any]:
    return {"record": "run_resumed", "resumed_from": resumed_from,
            "documents_done": documents_done, "documents_redone": documents_redone}


def run_end_record(state: str, *, counts: Mapping[str, int], elapsed_seconds: float,
                   error_type: Optional[str] = None) -> Dict[str, Any]:
    if state not in RUN_STATES:
        raise ValueError(f"a run ends {', '.join(RUN_STATES)}, not {state!r}")
    return {"record": "run_end", "state": state, "counts": dict(counts),
            "elapsed_seconds": elapsed_seconds, "error_type": error_type}


# ──────────────────────────────────────────────────────────── the writer ──
class ReviewAudit:
    """``<review_dir>/<run_id>_audit.jsonl``, appended, flushed per record.

    Nothing is created until ``__enter__``, which refuses a review folder
    inside a git checkout first. *run_id* is a :func:`new_run_id
    <deid_lab.utils.run_stamp.new_run_id>` and nothing else.
    """

    def __init__(self, review_dir, run_id: str):
        self.review_dir = review_dir
        self.run_id = run_id
        self.path = None
        self._fh = None

    def __enter__(self) -> "ReviewAudit":
        match = RUN_ID_RE.match(self.run_id or "")
        if match is None or match.group(1) != self.run_id:
            raise ValueError("run_id must be one minted by new_run_id()")
        review = refuse_if_in_git_repo(self.review_dir, what="the PDF review audit")
        review.mkdir(parents=True, exist_ok=True)
        self.path = review / stamped(self.run_id, AUDIT_NAME)
        self._fh = open(self.path, "a", encoding="utf-8", newline="\n")
        return self

    def __exit__(self, *_exc) -> None:
        self.close()

    def write(self, record: Mapping[str, Any]) -> None:
        """Append one record -- checked for its keys -- and flush it."""
        if self._fh is None:
            raise RuntimeError("the audit is not open")
        kind = record.get("record")
        if kind not in _REQUIRED:
            raise ValueError(f"not an audit record: {kind!r}")
        missing = [key for key in _REQUIRED[kind] if key not in record]
        if missing:
            raise ValueError(f"a {kind} record needs {', '.join(missing)}")
        line = dict(record, run_id=self.run_id,
                    time=datetime.now(timezone.utc).isoformat(timespec="milliseconds"))
        self._fh.write(json.dumps(line, sort_keys=True, ensure_ascii=True, default=str) + "\n")
        self._fh.flush()

    def close(self) -> None:
        if self._fh is not None:
            fh, self._fh = self._fh, None
            fh.close()
