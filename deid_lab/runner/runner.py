"""``DeidRunner`` -- executing a :class:`~deid_lab.runner.RunConfig`.

The last of the three surfaces. ``RunConfig`` says what a run is,
``validate()`` says whether it will do what it looks like, and this executes
it::

    runner = DeidRunner(cfg, observer=obs)
    plan   = runner.discover()
    plan   = plan.filter(terms=("Visit_1",), max_files=100)
    result = runner.run(plan)
    result.write_csv("detected.csv")

**Three steps, not one, because they fail differently.** Discovery can find
nothing and that is often a wrong prefix rather than an empty bucket;
selection can narrow to nothing and that is a filter mistake; processing can
fail per file. A single ``run()`` reports one outcome for all three, which is
how "0 candidate DICOM objects" came to mean four different things. Splitting
them also makes the expensive step skippable: a caller can look at the plan
and decide not to.

Nothing here renders. The runner emits observer events and returns data; how
any of it looks is the surface's business (see :mod:`deid_lab.observer`).
"""
from __future__ import annotations

import dataclasses
import logging
import os
import time
from dataclasses import dataclass, field
from datetime import datetime
from typing import List, Optional, Sequence, Tuple

from deid_lab.audit.logger import AuditLogger
from deid_lab.observer import RunProgress, resolve as resolve_observer
from deid_lab.pipeline.batch import BatchPipeline
from deid_lab.runner.config import RunConfig
from deid_lab.runner.discovery import (
    NameFilter,
    apply_filters_and_selection,
    discover_local_files,
    list_s3_objects,
    make_s3_client,
    parse_s3_uri,
    require_all_hint,
)
from deid_lab.runner.export import export_csv
from deid_lab.runner.processing import (
    process_local_archive,
    process_local_dicom,
    process_s3_archive,
    process_s3_loose,
)
from deid_lab.types import FileAuditLog, JobMetadata
from deid_lab.utils.run_stamp import new_run_id

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class RunPlan:
    """What a run *would* process. Inspectable before anything expensive.

    Frozen, and :meth:`filter` returns a new one, so a caller can narrow a
    plan several ways without wondering which narrowing is still in effect.
    """

    dicom: Tuple[str, ...] = ()
    archives: Tuple[str, ...] = ()
    #: Files discovery saw and could not classify as DICOM. Carried rather
    #: than dropped: a prefix full of unrecognised names would otherwise be
    #: indistinguishable from an empty one.
    skipped: int = 0
    #: Where paths are relative to -- a local directory, or an S3 prefix.
    root: str = ""
    bucket: str = ""
    #: Names listed under the input, and how many ``path_filter`` kept, when
    #: :meth:`DeidRunner.discover` applied it at listing (defect #35).
    #: ``matched`` is ``None`` when there was no filter to apply.
    listed: Optional[int] = None
    matched: Optional[int] = None

    @property
    def total(self) -> int:
        """Work units, which is files plus archives -- an archive is one unit
        here however many files it holds, because that is what the caller
        queued and what progress counts."""
        return len(self.dicom) + len(self.archives)

    @property
    def is_empty(self) -> bool:
        return self.total == 0

    def filter(
        self,
        *,
        terms: Sequence[str] = (),
        require_all: bool = True,
        start_index: int = 0,
        max_files: Optional[int] = None,
        indices: Optional[str] = None,
    ) -> "RunPlan":
        """Narrow this plan, returning a new one.

        Path filters first, then index selection -- so ``--start-index 10``
        counts from the tenth *matching* file, not the tenth discovered. That
        ordering is what the CLI has always done and what a resumable run
        depends on.

        The two pools are filtered independently and with the same indices,
        which is the existing behaviour: ``max_files=5`` yields up to five
        loose files *and* up to five archives.

        ⚠️ **A selection that keeps nothing of a non-empty batch logs a
        WARNING.** Found writing #30: the default ``require_all=True`` turns a
        list of eight IDs into "a path containing all eight", which is none of
        them, and the run reported zero units with nothing saying why. Warned
        here rather than at a call site so the notebook's review -- cell 8,
        before the models load -- and the run both say it. An empty batch is
        not warned about: "0 of 0" is an input problem, not a selection one.
        Since #35 a ``path_filter`` that matches nothing is caught at listing
        instead, where :class:`~deid_lab.runner.discovery.NameFilter` warns.
        """
        narrowed = dataclasses.replace(
            self,
            dicom=tuple(apply_filters_and_selection(
                list(self.dicom), tuple(terms), require_all,
                start_index, max_files, indices)),
            archives=tuple(apply_filters_and_selection(
                list(self.archives), tuple(terms), require_all,
                start_index, max_files, indices)),
        )
        if (self.dicom or self.archives) and narrowed.is_empty:
            logger.warning(
                "Selection kept 0 of %d file(s) and 0 of %d archive(s)%s",
                len(self.dicom), len(self.archives),
                require_all_hint(terms, require_all))
        return narrowed

    def units(self) -> List[Tuple[str, str]]:
        """``(kind, path)`` pairs in processing order: loose files, then
        archives. One list, so progress counts once and the processing loop
        has one error handler rather than four."""
        return ([("dicom", p) for p in self.dicom]
                + [("archive", p) for p in self.archives])


@dataclass
class RunResult:
    """What a run did."""

    audits: List[FileAuditLog] = field(default_factory=list)
    elapsed: float = 0.0
    plan: RunPlan = field(default_factory=RunPlan)

    @property
    def succeeded(self) -> int:
        return sum(1 for a in self.audits if a.success)

    @property
    def failed(self) -> int:
        return sum(1 for a in self.audits if not a.success)

    @property
    def ok(self) -> bool:
        return self.failed == 0

    def write_csv(self, path: str, *, detect_all_text: bool = False) -> int:
        """Write the detected text / PII export. Returns the row count."""
        return export_csv(self.audits, path, detect_all_text)


class DeidRunner:
    """Runs one :class:`RunConfig`.

    The pipeline is built once, in :meth:`__init__`, because that is where the
    OCR and NLP models load -- so constructing a runner is the expensive step
    and ``discover()`` is not. Callers who only want to see what *would* run
    should call ``validate()`` on the config instead, which loads nothing.
    """

    def __init__(self, config: RunConfig, *, observer=None, pipeline=None,
                 s3_client=None, audit_logger=None, run_id=None):
        self.config = config
        self.observer = resolve_observer(
            observer, label=config.mode.title(),
        )
        # Injectable for tests and for a caller that already has one; built
        # from the config otherwise, which is the whole point of the config.
        self.pipeline = pipeline or BatchPipeline(
            **config.to_pipeline_kwargs())
        self._s3_client = s3_client
        # An injected logger is the caller's and is used as given. An
        # injected run_id makes every run() share one identity, which is
        # how the CLI ties its log, its audit and its CSV together.
        self._injected_audit_logger = audit_logger
        self._audit_log = audit_logger
        self._run_id = run_id

    # ── S3 plumbing ──────────────────────────────────────────────────────
    @property
    def s3_client(self):
        """Created on first use, so a local run never touches boto3.

        ⚠️ The pool is sized to ``io_workers`` because :meth:`discover`
        shares this one client across that many probe threads; at botocore's
        default of 10 the rest would queue. An injected client is used as
        given -- its pool is the caller's business.
        """
        if self._s3_client is None:
            self._s3_client = make_s3_client(
                region=self.config.aws_region,
                access_key=self.config.aws_access_key_id,
                secret_key=self.config.aws_secret_access_key,
                max_pool_connections=self.config.io_workers,
            )
        return self._s3_client

    def _split_uri(self) -> Tuple[str, str]:
        return parse_s3_uri(self.config.input_path)

    # ── the audit log ────────────────────────────────────────────────────
    @property
    def audit_log(self) -> Optional[AuditLogger]:
        """The audit log the last :meth:`run` used, or ``None``.

        Read-only and **not lazy**: asking does not create a directory. A
        surface wanting to tell the operator where the records went needs the
        real path, because the filenames carry the run id -- printing a
        guessed ``audit.jsonl`` names a file that does not exist.
        """
        return self._audit_log

    def _open_audit(self, run_id: str) -> Optional[AuditLogger]:
        """The audit log for this run, or ``None`` when none was asked for.

        **Defect #27.** ``cfg.audit`` was read by no code at all: Phase 4f
        moved execution from ``BatchPipeline.run_job`` -- which takes an
        ``audit_dir`` and writes ``audit.jsonl`` -- to this class, and the
        plumbing did not come with it. ``deid-lab redact --audit /some/dir``
        exited 0 and created nothing, not even the directory. The records
        still existed on ``RunResult.audits``, so nothing was lost to a caller
        holding the result; an operator who asked for the trail got silence.

        ⚠️ **No default location, deliberately.** ``run_job`` falls back to
        ``audit_dir or output_dir``, and that is why a mutation once put
        ``audit.jsonl`` inside an output ZIP -- the file carries
        ``detected_pii``, the burned-in text the run exists to remove, and the
        archive's output directory is what travels to the recipient. Writing
        an audit nobody asked for, into the deliverable, is a worse defect
        than the one being fixed. ``validate()`` warns when ``audit`` is
        inside ``output`` for the same reason.

        Built on first use rather than in ``__init__`` so that constructing a
        runner to inspect a plan does not create a directory.

        ⚠️ **Rebuilt per run, not cached.** Two ``run()`` calls on one runner
        are two runs and get two audit files -- unless the caller injected a
        ``run_id``, which says they are one. Caching the first logger would
        make the second call append to the first's file and overwrite its job
        record, which is the defect this whole change exists to remove.
        """
        if self._injected_audit_logger is not None:
            self._audit_log = self._injected_audit_logger
        elif self.config.audit:
            self._audit_log = AuditLogger(self.config.audit, run_id=run_id)
        else:
            self._audit_log = None
        return self._audit_log

    # ── the three steps ──────────────────────────────────────────────────
    def discover(self) -> RunPlan:
        """Find every candidate under the configured input that the config's
        ``path_filter`` admits.

        Does not apply the positional settings or process. A caller that
        wants to see the damage before committing can stop here.

        ⚠️ **Defect #35.** ``path_filter`` is applied here, at listing, and
        not only in :meth:`select`: it is a test on the name, so applying it
        before the magic-byte probe selects the same files while probing only
        those that can be kept. Before, a run narrowed to a few patients
        probed every unrecognised key under the prefix -- 480,844 of them,
        reported from the field. ``listed`` and ``matched`` on the plan say
        what the filter did.
        """
        cfg = self.config
        sel = cfg.selection()
        names = NameFilter(sel["terms"], sel["require_all"])
        if cfg.is_s3_input:
            bucket, prefix = self._split_uri()
            dicom, archives, skipped = list_s3_objects(
                bucket, prefix, cfg.exclude_dir, self.s3_client,
                probe_magic=cfg.probe_magic, name_filter=names,
                probe_workers=cfg.io_workers,
            )
            plan = RunPlan(tuple(dicom), tuple(archives), skipped,
                           root=prefix, bucket=bucket)
        else:
            if not os.path.isdir(cfg.input_path):
                raise NotADirectoryError(
                    f"Local input is not a directory: {cfg.input_path}")
            dicom, archives = discover_local_files(
                cfg.input_path, exclude_dir=cfg.exclude_dir,
                name_filter=names)
            plan = RunPlan(tuple(dicom), tuple(archives), 0,
                           root=cfg.input_path)
        plan = dataclasses.replace(
            plan, listed=names.listed,
            matched=names.matched if names.terms else None)

        self.observer.on_discovery_complete(
            dicom=len(plan.dicom), archives=len(plan.archives),
            skipped=plan.skipped,
        )
        return plan

    def select(self, plan: RunPlan) -> RunPlan:
        """Apply the config's own filters to *plan*.

        A convenience over :meth:`RunPlan.filter`, so the common case -- use
        what the config says -- does not restate five arguments. Goes through
        :meth:`RunConfig.selection`, which the notebook's review uses too
        (defect #30): reading the fields here is how the two came to differ.
        """
        return plan.filter(**self.config.selection())

    def run(self, plan: Optional[RunPlan] = None) -> RunResult:
        """Process *plan*, or discover-and-select one if none is given.

        Per-unit failures are absorbed into the result rather than raised: a
        batch of four thousand must not stop because one object was restored
        from Glacier. What could not be processed is in ``result.failed`` and
        in the audits.
        """
        if plan is None:
            plan = self.select(self.discover())

        cfg = self.config
        # perf_counter -- see defect #28.
        started = time.perf_counter()
        audits: List[FileAuditLog] = []
        # No mode check here: ``process_s3_loose`` and ``process_s3_archive``
        # both already refuse to upload outside redact mode, and duplicating
        # the condition gives two places for it to drift.
        s3_out = cfg.output if cfg.is_s3_output else None

        # One identity for this run: the audit filenames, the job record's
        # job_id and -- when the CLI supplied it -- that run's log and CSV
        # names are all this string.
        run_id = self._run_id or new_run_id()
        audit_log = self._open_audit(run_id)
        job = JobMetadata(
            job_id=run_id,
            created_at=datetime.now(),
            recipe_path=cfg.recipe_path,
            input_dir=cfg.input_path,
            output_dir=cfg.output or "",
            status="running",
            total_files=plan.total,
        )

        progress = RunProgress(self.observer, plan.units(),
                               label=cfg.mode.title())
        try:
            for _index, (kind, item) in progress:
                ok = True
                try:
                    produced = self._process(kind, item, plan, s3_out)
                    audits.extend(produced)
                    # ⚠️ Written per unit, not once at the end. A run of four
                    # thousand that dies at three thousand must leave three
                    # thousand records; an audit assembled after the loop
                    # would leave none, which is the state the run is least
                    # able to explain.
                    if audit_log is not None:
                        for record in produced:
                            audit_log.log_file(record)
                    # An archive counts as one successful unit unless it
                    # raised: its member files report themselves, and marking
                    # the whole archive failed because one frame was odd would
                    # make the unit tally disagree with the audit tally. This
                    # is the CLI's existing behaviour, preserved deliberately.
                    if kind != "archive":
                        ok = all(a.success for a in produced)
                except Exception as exc:
                    ok = False
                    logger.exception("Failed on %s", item)
                    job.errors.append(f"{item}: {exc}")
                    self._on_error(kind, item, exc)
                progress.done(success=ok)
            job.status = "completed"
        except BaseException as exc:                        # noqa: BLE001
            # The per-unit handler above absorbs ordinary failures, so
            # reaching here means the loop itself came apart -- or the
            # operator interrupted. Either way the job record should say so
            # rather than claiming completion.
            job.status = "failed"
            job.errors.append(str(exc))
            raise
        finally:
            progress.finish()
            job.processed_files = sum(1 for a in audits if a.success)
            job.failed_files = sum(1 for a in audits if not a.success)
            if audit_log is not None:
                audit_log.log_job(job)

        return RunResult(audits=audits,
                         elapsed=time.perf_counter() - started,
                         plan=plan)

    # ── one unit ─────────────────────────────────────────────────────────
    def _process(self, kind: str, item: str, plan: RunPlan,
                 s3_out: Optional[str]) -> List[FileAuditLog]:
        cfg = self.config
        if kind == "archive":
            if cfg.is_s3_input:
                return list(process_s3_archive(
                    plan.bucket, item, self.pipeline, self.s3_client, s3_out,
                    cfg.mode))
            return list(process_local_archive(
                item, self.pipeline, cfg.output, cfg.mode))
        if cfg.is_s3_input:
            return [process_s3_loose(
                plan.bucket, item, self.pipeline, self.s3_client, s3_out,
                cfg.mode, input_prefix=plan.root)]
        return [process_local_dicom(
            item, self.pipeline, cfg.output, cfg.input_path, cfg.mode)]

    def _on_error(self, kind: str, item: str, exc: Exception) -> None:
        """Hook for a surface that tracks errors out of band.

        The CLI writes a JSONL error file; the library only logs. Overriding
        this is cheaper than threading a tracker through every call.
        """
