"""The ``func:`` replacement registry for recipe REPLACE actions.

A recipe line reads::

    REPLACE StudyDate func:set_year

and the value after the tag names a replacement function.  This module is the
one place that mapping lives.  Before it existed the processor had a single
``if action.value == "func:set_year"`` with **no else branch**, so every other
REPLACE value parsed cleanly, was carried in the ``Recipe``, and then did
nothing -- the tag kept its original value and the run reported success.
That is the defect class the conformance check exists to catch, and a registry
is what lets the check ask "is this implemented?" instead of hard-coding the
answer in two places that can drift.

**Literal replacement values stay unimplemented by design.** ``REPLACE
PatientID ANON001`` would write the same identifier into every file in a
cohort, which is worse than leaving it alone -- it merges patients.  Assigning
per-patient values is the lookup table's job (see :mod:`deid_lab.ids`).  So a
value that is not ``func:<known>`` is reported by
:mod:`deid_lab.recipe.conformance` rather than quietly supported.

To add a replacement: write the function, register it in ``REPLACEMENTS``, and
the conformance check accepts it everywhere automatically.
"""
from __future__ import annotations

import logging
import re
from typing import Any, Callable, Dict, Optional, Set

logger = logging.getLogger(__name__)

FUNC_PREFIX = "func:"


def set_year(value: Any) -> str:
    """Scrub a date to the first of its year, in DICOM ``DA`` form.

    Keeps year-level information -- useful for cohort age at imaging -- while
    removing the day and month.  Returns ``YYYYMMDD``, so the result is a
    valid ``DA`` value that pydicom will accept without a warning.

    **Any** four-digit year is preserved, not only ``19xx`` and ``20xx``.
    DICOM ``DA`` legitimately carries dates outside that window: a birth date
    of ``18991231`` scrubs to ``18990101``.  Restricting the match to the
    modern window did not merely fail to scrub such a value, it replaced it
    with ``00000101`` -- discarding the real year while reporting the tag as
    successfully replaced (bug #3).

    The first run of four digits is taken, which also handles the separated
    forms OCR and sidecar exports produce (``1976-06-16``).

    Args:
        value: The tag's current value, of any type.

    Returns:
        ``YYYYMMDD`` for the first of the year, or ``00000101`` when the value
        contains no four-digit run at all.
    """
    match = re.search(r"\d{4}", str(value))
    if match:
        return f"{match.group(0)}0101"
    return "00000101"


#: Replacement functions by bare name, i.e. without the ``func:`` prefix.
#: Adding an entry here is all that is needed to support a new REPLACE value.
REPLACEMENTS: Dict[str, Callable[[Any], str]] = {
    "set_year": set_year,
}


def implemented_values() -> Set[str]:
    """Every REPLACE value this library implements, ``func:`` prefix included.

    What :mod:`deid_lab.recipe.conformance` checks a recipe against, so the
    check cannot fall out of step with the processor.
    """
    return {f"{FUNC_PREFIX}{name}" for name in REPLACEMENTS}


def resolve(value: Optional[str]) -> Optional[Callable[[Any], str]]:
    """Return the function *value* names, or ``None`` if there is none.

    ``None`` covers every unsupported form -- a missing value, a literal, a
    ``func:`` naming something unregistered -- because the caller's response
    is the same in all of them: leave the tag alone and say so. Distinguishing
    them is the conformance check's job, where the message can be specific.
    """
    if not value or not value.startswith(FUNC_PREFIX):
        return None
    return REPLACEMENTS.get(value[len(FUNC_PREFIX):])
