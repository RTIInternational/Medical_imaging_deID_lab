"""One identifier per run, and the filenames built from it.

A run writes several files -- ``audit.jsonl``, ``job.json``, a report CSV, a
debug log, an errors file -- and until now they agreed about nothing. Two of
them were stamped with a timestamp computed where they happened to be built,
two carried a ``job_id`` from a different ``uuid4()`` call, and the audit pair
carried no identity at all and **overwrote each other run to run**.

Six sites built half of this format each::

    cli.py            ts = datetime.now().strftime("%Y%m%d_%H%M%S")   (x2)
    pipeline/batch.py job_id = str(uuid.uuid4())[:8]                  (x3)
    runner/runner.py  job_id = str(uuid.uuid4())[:8]

So the same run had a *time* in the name of its log and a *different,
unrelated id* in the name of its report, and nothing tied either to the audit.
This module is the one place that decides, so every artifact of one run can be
found by one string::

    20260927_143005_a1b2c3d4_audit.jsonl
    20260927_143005_a1b2c3d4_job.json
    20260927_143005_a1b2c3d4_report.csv

**Time first, because filenames sort.** A directory listing is then in run
order, which is what an operator wants from a directory holding forty runs,
and what lets a reader merge them chronologically by sorting names rather than
by opening every file.

**The short id, because seconds collide.** Two runs launched in the same
second into one audit directory would otherwise interleave into a single
file. That is not hypothetical here: Phase 8a's parallelism is
**process-based**, so several workers starting together is the expected case
rather than an unlucky one.

⚠️ **A stamp is minted once per run, never per write.** ``log_file`` is called
per file; if it built its own stamp, every record would land in a different
file and the audit would be one line each. Whoever owns the run mints one
:func:`new_run_id` and passes it down.

⚠️ **Reader and writer live together on purpose.** :func:`stamped` and
:func:`run_id_of` are inverses, and a format with a writer and no reader is
one that drifts the first time someone needs to parse it back -- which step 3
of this work does, to attribute merged report rows to their run.
"""
from __future__ import annotations

import os
import re
import uuid
from datetime import datetime
from typing import Optional

__all__ = ["RUN_ID_RE", "TIME_FORMAT", "new_run_id", "run_id_of", "stamped"]

#: ``strftime`` format for the leading timestamp. Matches what ``cli.py`` has
#: used for its log files since Phase 4c -- extending the existing convention
#: rather than introducing a second one.
TIME_FORMAT = "%Y%m%d_%H%M%S"

#: A run id at the **start** of a name: ``20260927_143005_a1b2c3d4``.
#:
#: ⚠️ **Anchored twice, and deliberately.** ``re.match`` already anchors at
#: the start, so the ``^`` adds nothing on its own -- and with the ``^``
#: present, switching to ``.search`` would add nothing either. Measured: a
#: mutation removing the ``^`` survives, a mutation swapping ``.match`` for
#: ``.search`` survives, and removing **both** is caught.
#:
#: Belt and braces is the right answer here because the failure is silent:
#: unanchored, this pulls a run id out of
#: ``copy_of_20260927_143005_a1b2c3d4_audit.jsonl`` and attributes a file to a
#: run that did not write it. Keeping either half alone would work; keeping
#: both means no single edit can reintroduce it.
RUN_ID_RE = re.compile(r"^(\d{8}_\d{6}_[0-9a-f]{8})")


def new_run_id(when: Optional[datetime] = None) -> str:
    """Mint one identifier for one run.

    *when* is injectable so a test can pin the timestamp; the id half stays
    random, which is what makes two runs in the same second distinguishable.
    """
    moment = when or datetime.now()
    return f"{moment.strftime(TIME_FORMAT)}_{uuid.uuid4().hex[:8]}"


def stamped(run_id: str, name: str) -> str:
    """``("2026..._a1b2c3d4", "audit.jsonl")`` -> ``"2026..._a1b2c3d4_audit.jsonl"``.

    Trivial, and in one place anyway: the separator is a decision, and it has
    to be the same one :func:`run_id_of` expects.
    """
    return f"{run_id}_{name}"


def run_id_of(path) -> Optional[str]:
    """The run id a stamped filename starts with, or ``None``.

    ``None`` is the answer for a file written before this existed -- a bare
    ``audit.jsonl`` -- and that is a supported input, not an error. Audit
    directories on the secure machine predate the stamp, and a reader that
    treated them as malformed would drop history it can perfectly well read.
    """
    match = RUN_ID_RE.match(os.path.basename(str(path)))
    return match.group(1) if match else None
