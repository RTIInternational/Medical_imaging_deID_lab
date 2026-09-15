"""One place that decides how much this library says, and to where.

A surface should ask for a level, not reach into handlers.  Both surfaces
were doing the latter: the CLI cleared and rebuilt handlers by hand, and the
notebook carried eighteen lines that removed our console handler, turned off
propagation, and separately silenced ``ppocr``, ``paddle``, ``paddleocr`` and
``pydicom``.  Twelve of those eighteen lines were about third-party
libraries -- noise that follows from *our* dependency choices, so quieting it
belongs here rather than in every caller.

What the levels mean
--------------------
The distinction that matters is not how interesting a message is, it is
whether the run protected less than you asked for.

``WARNING``
    The run did less than requested: coverage was lost, an action was
    skipped, a supplied pattern did not compile, a file could not be
    identified.  Someone reading only warnings should see every case where
    output is less de-identified than the configuration implies.
``INFO``
    Progress and settled configuration.  "Loaded 12 entries", "GLiNER
    initialised", "enhanced small-text mode ON".
``DEBUG``
    Internals and environment.  Interpreter paths, per-box OCR geometry,
    per-frame detail.

Before this, ``ocr_pii`` had 27 warnings against 2 infos and ``dicom`` 32
against 13 -- including nine "✓ ..." progress lines and seven named "OCR
debug ...".  Everything was a warning because the surfaces suppressed INFO,
and everything being a warning is what made suppression necessary.
"""
from __future__ import annotations

import logging
import warnings
from typing import Dict, List, Optional, TextIO

__all__ = [
    "LIBRARY_LOGGER",
    "NOISY_THIRD_PARTY",
    "configure_logging",
    "level_for_verbosity",
]

LIBRARY_LOGGER = "deid_lab"

# Libraries that are chatty at their own defaults.  PaddleOCR logs per-call
# detail through ``ppocr``; pydicom warns about file-format details on almost
# every write.
NOISY_THIRD_PARTY: Dict[str, int] = {
    "ppocr": logging.ERROR,
    "paddle": logging.ERROR,
    "paddleocr": logging.ERROR,
    "pydicom": logging.ERROR,
    "PIL": logging.WARNING,
}

_VERBOSITY_LEVELS = (logging.WARNING, logging.INFO, logging.DEBUG)


def level_for_verbosity(verbosity: int) -> int:
    """Map a ``-v`` count to a level: 0 WARNING, 1 INFO, 2+ DEBUG."""
    index = max(0, min(int(verbosity), len(_VERBOSITY_LEVELS) - 1))
    return _VERBOSITY_LEVELS[index]


def configure_logging(
    verbosity: int = 0,
    log_file: Optional[str] = None,
    *,
    console: bool = True,
    stream: Optional[TextIO] = None,
    quiet_third_party: bool = True,
    propagate: bool = False,
) -> logging.Logger:
    """Configure the ``deid_lab`` logger and return it.

    Safe to call repeatedly -- our handlers are replaced, not stacked, so a
    notebook cell can be re-run without duplicating every line of output.

    Args:
        verbosity: 0 shows warnings and errors, 1 adds progress, 2 adds
            internals.  See :func:`level_for_verbosity`.
        log_file: When given, everything down to DEBUG is also written here,
            whatever *verbosity* shows on the console.  The usual pairing is
            a quiet console and a complete file.
        console: Attach a stream handler.  ``False`` gives a file-only run,
            which is what a notebook wants while a long job is going.
        stream: Where console output goes; defaults to ``stderr``.  A notebook
            that has redirected ``sys.stdout`` to capture a run can pass the
            real one here so status still reaches the cell.
        quiet_third_party: Hold ``ppocr``, ``paddle``, ``paddleocr``,
            ``pydicom`` and ``PIL`` down to errors, and drop pydicom's
            file-format deprecation warnings.  This is why a caller no longer
            needs to know those names.
        propagate: Let records reach the root logger too.  Off by default so
            a host application's own handlers do not double-print our output.

    Returns:
        The configured ``deid_lab`` logger.
    """
    level = level_for_verbosity(verbosity)

    library = logging.getLogger(LIBRARY_LOGGER)
    # The logger itself must pass the most permissive level any handler
    # wants, or a DEBUG log file would never receive DEBUG records.
    library.setLevel(logging.DEBUG if log_file else level)
    library.propagate = propagate

    for handler in list(library.handlers):
        library.removeHandler(handler)
        try:
            handler.close()
        except Exception:
            pass

    if console:
        console_handler = logging.StreamHandler(stream)
        console_handler.setLevel(level)
        console_handler.setFormatter(logging.Formatter("%(levelname)s: %(message)s"))
        library.addHandler(console_handler)

    if log_file:
        file_handler = logging.FileHandler(log_file, mode="w", encoding="utf-8")
        file_handler.setLevel(logging.DEBUG)
        file_handler.setFormatter(
            logging.Formatter("%(asctime)s %(name)s %(levelname)s %(message)s")
        )
        library.addHandler(file_handler)

    if not library.handlers:
        # Nothing attached at all: keep logging silent rather than letting
        # Python fall back to its own last-resort stderr handler.
        library.addHandler(logging.NullHandler())

    if quiet_third_party:
        silence_third_party()

    return library


def silence_third_party(levels: Optional[Dict[str, int]] = None) -> List[str]:
    """Quiet the noisy dependencies and return the names touched.

    Exposed separately so a caller that manages its own handlers can still
    get the third-party half without this module taking over the root
    configuration.
    """
    touched = []
    for name, level in (levels or NOISY_THIRD_PARTY).items():
        third_party = logging.getLogger(name)
        third_party.setLevel(level)
        third_party.propagate = False
        touched.append(name)

    # pydicom raises this through the warnings module, not through logging,
    # so a logger level cannot reach it.  The library's own writes no longer
    # trigger it -- they pass enforce_file_format -- but a caller's might.
    warnings.filterwarnings(
        "ignore", message=".*write_like_original.*", category=DeprecationWarning
    )
    return touched
