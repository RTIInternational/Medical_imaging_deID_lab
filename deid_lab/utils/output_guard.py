"""Keeping run output out of the repository it was produced from.

Everything this project's review paths write is derived from patient pixels or
patient headers: a triage render is a picture of a burned-in banner, a header
survey is a table of original tag values, a detection CSV is the text OCR read
off an image. None of it is a deliverable, and none of it may reach a remote --
this repository publishes to a public one, and its history has already had to
be rewritten once for content that arrived by accident.

Two layers, because either alone has a gap:

``.gitignore``
    catches what the pipeline itself writes into a working tree, where an
    operator legitimately points ``--output`` at a local directory.

:func:`refuse_if_in_git_repo`
    refuses outright for the review artefacts, which have no reason to be
    inside a checkout at all. A pattern only helps if someone remembers to
    write it; this needs no remembering.

Why the path is resolved first
------------------------------
The two copies of this check that ``tools/`` carried before did::

    for parent in [path, *path.parents]:
        if (parent / ".git").exists():

which is correct for an absolute path and **silently wrong for every relative
one**. ``Path("out").parents`` is ``[Path(".")]``, so the walk stops at the
working directory and never reaches the repository root above it. Run from
``tools/``, an ``OUT_DIR`` of ``out``, ``./renders`` or ``../out`` all passed
the check and wrote inside the repository. The scripts' shipped defaults were
absolute, which is the only reason this was never hit.

So :func:`find_enclosing_repo` resolves before walking. That also collapses
``..`` segments and follows symlinks, both of which can point back into a
checkout from a path that does not look like it does.
"""
from __future__ import annotations

import os
from pathlib import Path
from typing import Optional, Union

__all__ = [
    "OutputInsideRepositoryError",
    "find_enclosing_repo",
    "refuse_if_in_git_repo",
]

StrPath = Union[str, "os.PathLike[str]"]


class OutputInsideRepositoryError(Exception):
    """Raised when an output location sits inside a git working tree.

    An exception rather than ``sys.exit``, which is what the two ``tools/``
    copies did: a library that exits the interpreter cannot be called from a
    notebook, and cannot be tested without a subprocess. The scripts catch
    this and exit themselves.
    """


def find_enclosing_repo(path: StrPath) -> Optional[Path]:
    """Return the git working tree containing *path*, or ``None``.

    *path* need not exist -- an output directory is usually named before it is
    created, and the answer must be the same either way.

    Detection is a ``.git`` entry, not a ``git`` invocation, so this works with
    no git on ``PATH``. ``.git`` is a *file* rather than a directory inside a
    linked worktree, so the test is existence and not ``is_dir()``.
    """
    try:
        resolved = Path(path).resolve()
    except (OSError, ValueError):
        # An unresolvable path cannot be shown to be outside a repository, and
        # "cannot tell" must not read as "safe".
        resolved = Path(os.path.abspath(str(path)))
    for candidate in (resolved, *resolved.parents):
        if (candidate / ".git").exists():
            return candidate
    return None


def refuse_if_in_git_repo(path: StrPath, *, what: str = "output") -> Path:
    """Raise unless *path* is outside every git working tree.

    Returns the resolved path, so a caller can use the checked value rather
    than the one it passed in -- the two differ exactly when the check
    mattered.

    *what* names the artefact in the message. The message carries both the
    requested path and the repository root, because "somewhere above here is a
    repository" is not actionable and the root usually is not obvious: in this
    project ``deid_lab/`` is a subdirectory of the checkout, not its root.
    """
    resolved = Path(path).resolve()
    repo = find_enclosing_repo(resolved)
    if repo is None:
        return resolved
    raise OutputInsideRepositoryError(
        f"Refusing to write {what} inside a git repository.\n"
        f"  requested  {path}\n"
        f"  resolves to {resolved}\n"
        f"  repository {repo}\n"
        f"These files carry burned-in text, detected PII or original header "
        f"values. Choose a location outside the checkout."
    )
