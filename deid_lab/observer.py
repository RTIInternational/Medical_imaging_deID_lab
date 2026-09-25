"""Progress *events* for the library; *rendering* for the surface.

``BatchPipeline`` used to construct ``tqdm`` bars inside its own loops, at four
sites. That put a terminal renderer in the middle of the de-identification
code, and it meant the only progress a caller could have was the one the
library chose: the notebook wanted an in-place HTML element with a heartbeat
and an ETA, so it suppressed stdout and built its own on the outside, and the
two then disagreed about what "done" meant.

The loops now emit events. What they look like is the caller's business::

    pipeline.run_job(input_dir, output_dir, observer=MyObserver())

**Structural, not nominal.** ``RunObserver`` is a ``Protocol``, so a notebook
class satisfies it by having the methods -- no import from this library, no
base class, and a partial implementation is fine because
:class:`NullObserver` supplies the rest. That matters for the surface this
exists to serve: the notebook's renderer is defined in a cell, and requiring
it to subclass something would mean importing the library to display a
progress bar.

**Every event is keyword-only**, so an event gaining a field later cannot
break a caller that spelled its arguments out.

**An observer must not be able to fail a run.** A broken pipe, a closed
notebook socket, a renderer with a bug -- none of that should stop a
de-identification job that is otherwise working. Anything passed into the
pipeline is wrapped in :class:`SafeObserver`, which logs at DEBUG and
continues.
"""
from __future__ import annotations

import logging
import time
from typing import Optional, Protocol, runtime_checkable

logger = logging.getLogger(__name__)

#: Seconds between :meth:`RunObserver.on_heartbeat` calls. A single
#: multi-frame study can take minutes, during which ``on_file_done`` says
#: nothing at all -- which reads as a hung run.
HEARTBEAT_SECONDS = 30.0


@runtime_checkable
class RunObserver(Protocol):
    """What a surface may be told while a run proceeds.

    Implement any subset; inherit :class:`NullObserver` to get the rest as
    no-ops, or just define the methods and rely on the pipeline's wrapper.
    """

    def on_discovery_complete(self, *, dicom: int, archives: int,
                              skipped: int) -> None:
        """Discovery finished. *skipped* is files recognised as non-DICOM."""

    def on_run_start(self, *, total: int, label: str) -> None:
        """A run of *total* units is beginning.

        Separate from ``on_discovery_complete`` because a renderer needs the
        total before the first unit, and because the two differ: discovery
        counts candidates, a run counts what selection left.
        """

    def on_file_start(self, *, index: int, total: int, path: str) -> None:
        """Unit *index* of *total* is starting. ``index`` is 1-based."""

    def on_file_done(self, *, index: int, total: int, path: str,
                     success: bool) -> None:
        """Unit *index* finished."""

    def on_heartbeat(self, *, done: int, total: int, elapsed: float) -> None:
        """Nothing has completed for a while, but the run is alive."""

    def on_finish(self, *, succeeded: int, failed: int,
                  elapsed: float) -> None:
        """The run is over. Called even when it failed."""


class NullObserver:
    """Does nothing, and is the default for every method.

    Also the base class worth inheriting: subclass it, override the one event
    you care about, and the others are already no-ops.
    """

    def on_discovery_complete(self, *, dicom: int, archives: int,
                              skipped: int) -> None:
        pass

    def on_run_start(self, *, total: int, label: str) -> None:
        pass

    def on_file_start(self, *, index: int, total: int, path: str) -> None:
        pass

    def on_file_done(self, *, index: int, total: int, path: str,
                     success: bool) -> None:
        pass

    def on_heartbeat(self, *, done: int, total: int, elapsed: float) -> None:
        pass

    def on_finish(self, *, succeeded: int, failed: int,
                  elapsed: float) -> None:
        pass


class SafeObserver(NullObserver):
    """Forwards to *delegate*, swallowing and logging anything it raises.

    Rendering progress is never worth failing a run over. The failure this
    prevents is specific: a notebook whose browser socket has closed raises
    on every display update, and without this the job dies partway through
    with a traceback about a progress bar.

    A delegate that raises repeatedly is logged once per event type, not once
    per file -- a 4000-file run must not produce 4000 identical DEBUG lines.
    """

    def __init__(self, delegate):
        self._delegate = delegate
        self._complained: set = set()

    def _call(self, name: str, **kwargs) -> None:
        method = getattr(self._delegate, name, None)
        if method is None:
            return
        try:
            method(**kwargs)
        except Exception as exc:
            if name not in self._complained:
                self._complained.add(name)
                logger.debug(
                    "Observer %s.%s raised (%s); progress reporting for this "
                    "event is now being ignored for the rest of the run",
                    type(self._delegate).__name__, name, exc,
                )

    def on_discovery_complete(self, *, dicom, archives, skipped):
        self._call("on_discovery_complete", dicom=dicom, archives=archives,
                   skipped=skipped)

    def on_run_start(self, *, total, label):
        self._call("on_run_start", total=total, label=label)

    def on_file_start(self, *, index, total, path):
        self._call("on_file_start", index=index, total=total, path=path)

    def on_file_done(self, *, index, total, path, success):
        self._call("on_file_done", index=index, total=total, path=path,
                   success=success)

    def on_heartbeat(self, *, done, total, elapsed):
        self._call("on_heartbeat", done=done, total=total, elapsed=elapsed)

    def on_finish(self, *, succeeded, failed, elapsed):
        self._call("on_finish", succeeded=succeeded, failed=failed,
                   elapsed=elapsed)


class TqdmObserver(NullObserver):
    """A terminal progress bar -- what the library used to build inline.

    ``tqdm`` is imported inside ``__init__`` rather than at module scope, so
    importing this module costs nothing and a caller with no ``tqdm`` gets an
    error only if they ask for this renderer.
    """

    def __init__(self, label: str = "Processing", disable: bool = False):
        from tqdm import tqdm

        self._tqdm = tqdm
        self._label = label
        self._disable = disable
        self._bar = None

    def on_run_start(self, *, total: int, label: str) -> None:
        self._bar = self._tqdm(total=total, desc=label or self._label,
                               unit="file", disable=self._disable)

    def on_file_done(self, *, index: int, total: int, path: str,
                     success: bool) -> None:
        if self._bar is not None:
            self._bar.update(1)

    def on_finish(self, *, succeeded: int, failed: int,
                  elapsed: float) -> None:
        if self._bar is not None:
            self._bar.close()
            self._bar = None


def resolve(observer: Optional[object], *, label: str = "Processing",
            progress: bool = True) -> "NullObserver":
    """Turn a caller's *observer* argument into something safe to call.

    ``None`` means "the default", which is a terminal bar -- the behaviour
    every existing caller of ``run_job`` already has, including six call sites
    in ``examples/archive/cloud_parallel_example.ipynb``. Silence is asked for
    explicitly, with ``NullObserver()`` or ``progress=False``.

    Those call sites are retired as of 7j, and the guarantee outlives them:
    ``examples/configure_and_run.ipynb`` passes no observer either, and gets
    a bar for the same reason.

    Anything else is wrapped in :class:`SafeObserver`. Including our own
    renderers: ``tqdm`` writing to a closed stream raises like anything else.

    Idempotent, so a method that accepts an observer can normalise its
    argument without caring whether a caller further up already did.
    """
    if isinstance(observer, SafeObserver):
        return observer
    if observer is None:
        observer = TqdmObserver(label=label) if progress else NullObserver()
    return SafeObserver(observer)


class RunProgress:
    """Drives the per-unit events for one loop, and tallies the result.

    The pipeline has four loops that all reported progress the same way, so
    the emission lives here once rather than being written four times::

        progress = RunProgress(observer, files, label="Job 1a2b")
        for index, path in progress:
            ...
            progress.done(success=audit.success)
        progress.finish()

    ``finish()`` is safe to call after an exception and safe to call twice, so
    it works in a ``finally``: a run that dies partway through should still
    tell its observer the run is over, or a notebook is left showing a bar
    that never completes.

    The heartbeat is an elapsed-time check inside the loop, not a timer
    thread. Inference is already serialised (see ``dicom._ENCODE_LOCK``), and
    a thread that outlives a crashed run is a worse problem than a heartbeat
    that arrives one file late.
    """

    def __init__(self, observer, items, *, label: str = "Processing",
                 interval: float = HEARTBEAT_SECONDS):
        self._observer = observer
        self._items = list(items)
        self._label = label
        self._interval = interval
        self._total = len(self._items)
        self._succeeded = 0
        self._failed = 0
        self._seen = 0
        self._started = time.monotonic()
        self._last_beat = self._started
        self._finished = False

    def __iter__(self):
        self._observer.on_run_start(total=self._total, label=self._label)
        for index, item in enumerate(self._items, start=1):
            self._current = (index, str(item))
            self._beat()
            self._observer.on_file_start(index=index, total=self._total,
                                         path=str(item))
            yield index, item

    def _beat(self) -> None:
        now = time.monotonic()
        if now - self._last_beat < self._interval:
            return
        self._last_beat = now
        self._observer.on_heartbeat(done=self._seen, total=self._total,
                                    elapsed=now - self._started)

    def done(self, *, success: bool) -> None:
        """Record the current unit's outcome and emit ``on_file_done``."""
        index, path = getattr(self, "_current", (self._seen + 1, ""))
        self._seen += 1
        if success:
            self._succeeded += 1
        else:
            self._failed += 1
        self._observer.on_file_done(index=index, total=self._total,
                                    path=path, success=success)

    def finish(self) -> None:
        """Emit ``on_finish`` once. Idempotent, so a ``finally`` is safe."""
        if self._finished:
            return
        self._finished = True
        self._observer.on_finish(
            succeeded=self._succeeded, failed=self._failed,
            elapsed=time.monotonic() - self._started,
        )

    @property
    def elapsed(self) -> float:
        return time.monotonic() - self._started
