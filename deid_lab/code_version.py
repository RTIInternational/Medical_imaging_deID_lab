"""Which commit of deid_lab is running.

The version number has been ``0.1.0`` throughout, so it says nothing about
which code produced a run. The commit does. :func:`code_version` finds it, and
the audit, the job record, the run banner, the PDF review's run record and
``deid-lab report`` carry it.

Found in this order:

1. **``pip install git+https://...``** -- pip writes the commit it built from
   into the installed package's ``direct_url.json`` (PEP 610). No git needed.
   Used only when that installed package is the copy actually imported, so a
   checkout put first on ``sys.path`` is not described by an install it
   shadows.
2. **A git checkout**, run in place or installed with ``pip install -e`` --
   ``git rev-parse HEAD`` in the package's folder, but only when git tracks
   this package's own ``__init__.py`` there. A package installed into a
   virtual environment that sits inside some other repository would
   otherwise report that repository's commit. ``modified`` says whether a
   tracked file of the package differs from the commit.
3. Neither: ``commit`` is ``None`` and ``source`` is ``"unknown"``. A record,
   not a gate -- the run goes ahead.

⚠️ **The repository URL is never recorded.** A private repository is
installed with a URL that can carry a token; only the commit id and how it was
found leave this module.

⚠️ **pip keeps an installed copy whose version number is unchanged.** Measured
2026-12-09 with pip 24.0 and 26.3: running the same ``pip install git+...``
after a new commit, with or without ``--upgrade``, kept the old commit; only
``--force-reinstall`` installed the new one. An environment that is kept
between sessions therefore runs whatever it first installed, and the commit
recorded here is how that shows.
"""
from __future__ import annotations

import functools
import json
import os
import re
import subprocess
from pathlib import Path
from typing import Dict, Optional, Tuple

__all__ = ["DISTRIBUTION", "SOURCES", "code_version", "describe"]

#: The distribution name in ``pyproject.toml``.
DISTRIBUTION = "deid-lab"
#: How the commit was found.
SOURCES = ("pip-vcs", "git-checkout", "unknown")

_SHA = re.compile(r"[0-9a-f]{40}(?:[0-9a-f]{24})?")
_GIT_SECONDS = 10
_PACKAGE_DIR = Path(__file__).resolve().parent

Found = Tuple[Optional[str], str, Optional[bool]]


def _from_pip(package_dir: Path = _PACKAGE_DIR) -> Optional[Found]:
    """The commit pip recorded, when the imported copy is that install."""
    from importlib import metadata

    try:
        dist = metadata.distribution(DISTRIBUTION)
        text = dist.read_text("direct_url.json")
    except Exception:                                   # noqa: BLE001
        return None
    if not text:
        return None
    try:
        vcs = (json.loads(text) or {}).get("vcs_info") or {}
    except ValueError:
        return None
    commit = str(vcs.get("commit_id") or "").lower()
    if vcs.get("vcs") != "git" or not _SHA.fullmatch(commit):
        return None
    try:
        installed = Path(dist.locate_file("deid_lab/__init__.py")).resolve()
    except Exception:                                   # noqa: BLE001
        return None
    if installed != package_dir / "__init__.py":
        return None
    return commit, "pip-vcs", None


def _git(package_dir: Path, *args: str) -> Optional[str]:
    """``git -C package_dir args``' output, or ``None`` on any failure."""
    env = dict(os.environ, GIT_TERMINAL_PROMPT="0", GIT_OPTIONAL_LOCKS="0")
    try:
        done = subprocess.run(["git", "-C", str(package_dir), *args],
                              capture_output=True, timeout=_GIT_SECONDS, env=env)
    except (OSError, subprocess.SubprocessError):
        return None
    if done.returncode:
        return None
    return done.stdout.decode("utf-8", errors="replace")


def _from_git(package_dir: Path = _PACKAGE_DIR) -> Optional[Found]:
    """``HEAD`` of the checkout this package's files are tracked in."""
    if _git(package_dir, "ls-files", "--error-unmatch", "--", "__init__.py") is None:
        return None
    commit = (_git(package_dir, "rev-parse", "HEAD") or "").strip().lower()
    if not _SHA.fullmatch(commit):
        return None
    status = _git(package_dir, "status", "--porcelain", "--untracked-files=no", "--", ".")
    modified = None if status is None else bool(status.strip())
    return commit, "git-checkout", modified


@functools.lru_cache(maxsize=1)
def _resolved() -> Found:
    return _from_pip() or _from_git() or (None, "unknown", None)


def code_version() -> Dict[str, object]:
    """``{"commit", "source", "modified"}`` for the running code.

    Worked out once per process. ``commit`` is the full SHA or ``None``;
    ``source`` is one of :data:`SOURCES`; ``modified`` is ``True`` or
    ``False`` for a git checkout and ``None`` otherwise. A fresh dict each
    call.
    """
    commit, source, modified = _resolved()
    return {"commit": commit, "source": source, "modified": modified}


def describe(version: Optional[Dict[str, object]] = None) -> str:
    """``"commit 08d25b9"``, ``"commit 08d25b9, modified"`` or
    ``"commit unknown"`` -- what the run banner prints."""
    version = code_version() if version is None else version
    commit = version.get("commit")
    if not commit:
        return "commit unknown"
    return f"commit {str(commit)[:7]}" + (", modified" if version.get("modified") else "")
