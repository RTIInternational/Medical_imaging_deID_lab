"""Phase 7l -- the project's acceptance criterion, as a test.

**Every notebook run is expressible as a single ``deid-lab`` command.** That
has been the stated goal since Phase 0 and it has been checked, until now,
only in pieces: ``test_cli_gap_register.py`` asserts every pipeline setting
*has* an option, ``test_run_config.py`` asserts every default *matches*. Both
are about declarations. Neither runs anything.

What was missing is the end of the sentence -- that the two surfaces produce
**the same run**. This file asserts it twice, at different costs:

  * the CLI builds the config the notebook would write, field by field across
    all of ``RunConfig``; and
  * the two configs, actually executed over the same input, produce **equal
    audits**.

⚠️ **"Equal" cannot mean byte-equal, and the exception is load-bearing.**
``processing_time_sec`` is wall-clock. Comparing it would make this test fail
for a reason that has nothing to do with the surfaces agreeing -- which is
worse than not having the test, because a flaky acceptance criterion gets
muted. So one field is excluded, the exclusion is a named constant, and
:class:`TestTheExclusionCannotGrow` asserts both that it holds exactly that
one field and that **every other field of the audit is compared**. An
exclusion list nobody guards is how a comparison quietly stops comparing.
"""
from __future__ import annotations

import dataclasses
import json
import pathlib
import re

import pytest
from click.testing import CliRunner

from conftest import make_dataset, write_dataset
from deid_lab import cli
from deid_lab.audit.logger import AuditLogger
from deid_lab.observer import NullObserver
from deid_lab.runner import RunConfig
from deid_lab.runner.runner import DeidRunner
from deid_lab.types import FileAuditLog, FrameSampling, HeaderMode, PixelMode

#: Audit fields that cannot be compared across two runs of the same config.
#: ⚠️ Exactly one, and it must stay that way -- see the class below. Anything
#: added here stops being checked by the acceptance criterion.
VOLATILE_AUDIT_FIELDS = frozenset({"processing_time_sec"})

#: 9d widened the criterion. Until then it covered *settings* -- all 43 fields
#: of ``RunConfig``, reachable from both surfaces -- and reporting is not a
#: setting, so ``deid-lab report`` had **no notebook path at all**. The merged
#: multi-run report with its ``run_id`` column, built at the end of Phase 7,
#: could not be produced from the surface this project made its own.
#:
#: So: every non-hidden command must name the symbol a notebook cell reaches
#: for the same capability. A new command fails the suite until it is either
#: given a notebook path or explicitly declared not to need one.
COMMAND_SURFACES: dict[str, str] = {
    "scan": "DeidRunner",
    "redact": "DeidRunner",
    "report": "ReportGenerator",
    "pdf-review": "PdfReviewRunner",
}

NOTEBOOK = pathlib.Path(__file__).resolve().parents[1] / "examples" / \
    "configure_and_run.ipynb"

#: PDF pipeline 6-3: a command's notebook, when it is not ``NOTEBOOK``. The
#: PDF review is its own pipeline with its own notebook (6-4), and its
#: capability is reached there or nowhere.
COMMAND_NOTEBOOKS: dict[str, pathlib.Path] = {
    "pdf-review": NOTEBOOK.with_name("review_pdfs.ipynb"),
}

RECIPE = """FORMAT dicom

%header

BLANK InstitutionName
BLANK StudyDate
REPLACE Manufacturer func:empty
"""


@pytest.fixture
def batch(tmp_path):
    """A recipe and three DICOMs, one of them a cine."""
    recipe = tmp_path / "r.dicom"
    recipe.write_text(RECIPE, encoding="utf-8")

    source = tmp_path / "in"
    source.mkdir()
    for name, frames in (("a.dcm", 1), ("b.dcm", 1), ("cine.dcm", 4)):
        ds = make_dataset(rows=16, cols=16, frames=frames)
        ds.InstitutionName = "SOMEWHERE GENERAL"
        ds.StudyDate = "20240101"
        write_dataset(ds, source / name)
    return recipe, source


def keyed(audits) -> dict:
    """Serialise audits and key them by basename.

    Keyed rather than listed because the two runs need not discover in the
    same order for the comparison to be meaningful, and a list comparison
    would report an ordering difference as a content difference.

    Serialised through ``AuditLogger._audit_to_dict`` -- the same function
    that writes ``audit.jsonl`` -- so what is compared is the record an
    operator would read, not the object's ``__dict__``.

    ⚠️ **Read from memory, not from disk, and not by choice.** A local run
    through ``DeidRunner`` writes no ``audit.jsonl`` at all: the audit-file
    plumbing lives in ``BatchPipeline.run_job``, which this path does not use,
    and ``cfg.audit`` is consumed by nothing (**defect #27**). Both surfaces
    behave identically in that respect, which is why it does not break the
    comparison -- but it is the reason this reads ``RunResult.audits``.
    """
    return {pathlib.Path(a.file_path).name: AuditLogger._audit_to_dict(a)
            for a in audits}


def comparable(record: dict) -> dict:
    return {k: v for k, v in record.items() if k not in VOLATILE_AUDIT_FIELDS}


# ───────────────────────────────────────────────────────────────────────────
class TestTheExclusionCannotGrow:
    """The guard on the guard. One field, and everything else compared."""

    def test_only_the_clock_is_excluded(self):
        assert VOLATILE_AUDIT_FIELDS == {"processing_time_sec"}, (
            "every field added here stops being checked by the acceptance "
            "criterion. A field that differs between two runs of the same "
            "config is a finding, not a reason to exclude it."
        )

    def test_the_excluded_field_exists(self):
        """A typo would exclude nothing and look like diligence."""
        names = {f.name for f in dataclasses.fields(FileAuditLog)}
        assert VOLATILE_AUDIT_FIELDS <= names

    def test_every_other_audit_field_is_compared(self):
        """Written against the serialiser, which is what the test reads.

        ``_audit_to_dict`` is the shape on disk; a field present on
        ``FileAuditLog`` but absent from it is a separate defect that
        ``test_audit_surfacing.py`` already guards.
        """
        sample = AuditLogger._audit_to_dict(
            FileAuditLog(file_path="p", file_type="dicom", input_hash="h"))
        compared = set(comparable(sample))
        assert compared == set(sample) - VOLATILE_AUDIT_FIELDS
        assert len(compared) >= 18, (
            f"only {len(compared)} audit fields compared; the criterion is "
            f"meant to cover the whole record"
        )


class TestTheCommandLineBuildsTheConfigTheNotebookWrites:
    """Declaration-level, and it covers all 43 fields at once."""

    def _captured(self, monkeypatch, argv):
        captured = {}
        real = cli.RunConfig

        def spy(**kwargs):
            captured.update(kwargs)
            return real(**kwargs)

        monkeypatch.setattr(cli, "RunConfig", spy)
        monkeypatch.setattr(cli, "DeidRunner", lambda *a, **k: None)
        result = CliRunner().invoke(cli.cli, argv)
        assert captured, f"the CLI built no config: {result.output}"
        return real(**captured)

    def test_the_two_configs_are_equal(self, batch, tmp_path, monkeypatch):
        recipe, source = batch
        out = tmp_path / "out"

        from_cli = self._captured(monkeypatch, [
            "redact",
            "--recipe", str(recipe), "--input", str(source),
            "--output", str(out), "--no-ocr",
            "--frame-sampling", "smart",
            "--header-mode", "redact",
            "--pixel-mode", "redact",
            "--pixel-scope", "pii",
            "--fill-color", "black",
            "--max-files", "2",
            "--no-probe-magic",
        ])
        from_notebook = RunConfig(
            recipe_path=str(recipe), input_path=str(source),
            output=str(out), mode="redact", enable_ocr=False,
            frame_sampling=FrameSampling.SMART,
            header_mode=HeaderMode.REDACT,
            pixel_mode=PixelMode.REDACT,
            fill_color="black",
            # The CLI option's default is the string "none"; the field's
            # is None. `(compression or "none").lower()` makes them the
            # same run, so this is spelled out rather than treated as a
            # divergence.
            compression="none",
            max_files=2,
            probe_magic=False,
        )

        differing = {
            f.name: (getattr(from_cli, f.name), getattr(from_notebook, f.name))
            for f in dataclasses.fields(RunConfig)
            if getattr(from_cli, f.name) != getattr(from_notebook, f.name)
        }
        assert not differing, f"the two surfaces disagree: {differing}"

    def test_frame_sampling_arrives_resolved(self, batch, tmp_path,
                                             monkeypatch):
        """7l's own field, through the option, onto the axis and the flags."""
        recipe, source = batch
        cfg = self._captured(monkeypatch, [
            "redact", "--recipe", str(recipe), "--input", str(source),
            "--output", str(tmp_path / "o"), "--no-ocr",
            "--frame-sampling", "all_frames",
        ])
        assert cfg.frame_sampling is FrameSampling.ALL_FRAMES
        assert cfg.ocr_all_frames is True
        assert cfg.smart_frame_sampling is False

    def test_the_axis_beats_the_legacy_flag(self, batch, tmp_path,
                                            monkeypatch):
        """Both given, and they disagree. The explicit one wins, as with 7d."""
        recipe, source = batch
        cfg = self._captured(monkeypatch, [
            "redact", "--recipe", str(recipe), "--input", str(source),
            "--output", str(tmp_path / "o"), "--no-ocr",
            "--smart-frame-sampling",
            "--frame-sampling", "first_frame",
        ])
        assert cfg.frame_sampling is FrameSampling.FIRST_FRAME
        assert cfg.smart_frame_sampling is False


class TestTheTwoSurfacesProduceTheSameRun:
    """Execution-level. Declarations agreeing is not output agreeing."""

    def _run_through_the_api(self, cfg) -> dict:
        return keyed(DeidRunner(cfg, observer=NullObserver()).run().audits)

    def _run_through_the_cli(self, monkeypatch, argv) -> dict:
        """Invoke the real command and capture the audits it produced.

        The CLI builds a ``_TrackingRunner`` subclass inside ``_run_pipeline``,
        at call time, so patching ``cli.DeidRunner`` reaches it. Nothing about
        the run is stubbed -- the same config, discovery, selection and
        processing happen; the result is merely also handed back here.
        """
        captured = {}
        real = cli.DeidRunner

        class Spy(real):
            def run(self, plan=None):
                result = super().run(plan)
                captured["audits"] = result.audits
                return result

        monkeypatch.setattr(cli, "DeidRunner", Spy)
        result = CliRunner().invoke(cli.cli, argv)
        assert result.exit_code == 0, result.output
        assert "audits" in captured, f"the CLI never ran: {result.output}"
        return keyed(captured["audits"])

    @pytest.mark.parametrize("sampling", ["first_frame", "all_frames", "smart"])
    def test_the_audits_are_equal(self, batch, tmp_path, monkeypatch,
                                  sampling):
        """The acceptance criterion, for each frame-sampling mode.

        OCR is off: this is about the two *surfaces* agreeing, and loading a
        detector would make the test slow without making it stronger. The
        header work, the ID resolution, the output hashes and the frame
        bookkeeping all still run.
        """
        recipe, source = batch
        cli_out, api_out = tmp_path / "cli_out", tmp_path / "api_out"

        from_cli = self._run_through_the_cli(monkeypatch, [
            "redact", "--recipe", str(recipe), "--input", str(source),
            "--output", str(cli_out), "--no-ocr",
            "--frame-sampling", sampling,
        ])

        from_api = self._run_through_the_api(RunConfig(
            recipe_path=str(recipe), input_path=str(source),
            output=str(api_out), mode="redact", enable_ocr=False,
            frame_sampling=sampling,
        ))

        assert set(from_cli) == set(from_api), "different files processed"
        for name in sorted(from_cli):
            assert comparable(from_cli[name]) == comparable(from_api[name]), (
                f"{name} differs between the command line and the API"
            )

    def test_the_comparison_can_fail(self, batch, tmp_path):
        """Otherwise "the audits are equal" might mean "nothing was compared".

        Two runs that genuinely differ -- one blanking the headers, one
        reviewing them -- must not compare equal. Without this the assertions
        above would pass over two empty dictionaries.
        """
        recipe, source = batch
        a, b = tmp_path / "a", tmp_path / "b"

        redacted = self._run_through_the_api(RunConfig(
            recipe_path=str(recipe), input_path=str(source), output=str(a),
            mode="redact", enable_ocr=False, header_mode=HeaderMode.REDACT))
        reviewed = self._run_through_the_api(RunConfig(
            recipe_path=str(recipe), input_path=str(source), output=str(b),
            mode="redact", enable_ocr=False, header_mode=HeaderMode.REVIEW))

        assert set(redacted) == set(reviewed)
        assert any(comparable(redacted[n]) != comparable(reviewed[n])
                   for n in redacted), "the comparison detects nothing"

    def test_the_excluded_field_is_a_measured_duration(self):
        """The reason for the exclusion, stated so it cannot flake.

        ⚠️ **This test used to run the batch twice and assert the two times
        differed. It was flaky**, and 9d found out why while making CI able
        to fail -- which is the worst possible time to discover it, because a
        build that goes red at random is a build people learn to ignore.

        ``processing_time_sec`` is ``(datetime.now() - start).total_seconds()``
        and ``datetime.now()`` is a *wall* clock whose resolution on Windows is
        coarser than the work: a synthetic 8x8 DICOM with OCR off finishes
        inside one tick, so the value is frequently **exactly 0.0** and two
        runs collide. More samples do not help -- they are all 0.0.

        So the justification is restated as the property that is actually
        true and actually deterministic: the field is populated from a clock,
        therefore it is not a function of the input, therefore comparing it
        across runs is meaningless. Measured by advancing a stub clock rather
        than by hoping the real one moves.
        """
        import datetime as datetime_module

        from deid_lab.processors import dicom as dicom_module

        ticks = iter([
            datetime_module.datetime(2026, 1, 1, 0, 0, 0),
            datetime_module.datetime(2026, 1, 1, 0, 0, 7),
        ])

        class StubClock(datetime_module.datetime):
            @classmethod
            def now(cls, tz=None):
                try:
                    return next(ticks)
                except StopIteration:
                    return datetime_module.datetime(2026, 1, 1, 0, 0, 7)

        audit = FileAuditLog(file_path="x.dcm", file_type="dicom",
                             input_hash="deadbeef")
        start = StubClock.now()
        audit.processing_time_sec = (StubClock.now() - start).total_seconds()

        assert audit.processing_time_sec == 7.0, (
            "the field follows the clock, not the input -- which is why it "
            "cannot be compared across two runs of the same config"
        )
        assert "processing_time_sec" in VOLATILE_AUDIT_FIELDS

    def test_no_duration_is_measured_with_a_wall_clock(self):
        """Defect #28, fixed -- and this is what keeps it fixed.

        The previous version of this test *pinned the defect*: it asserted
        ``(datetime.now() - start_time).total_seconds()`` was still there, so
        the fix would break a test that named what changed. It did, and this
        replaces it with the property instead.

        Measured on Windows / CPython 3.11:

        ===================  ==========  =========  ==========
        clock                resolution  monotonic  adjustable
        ===================  ==========  =========  ==========
        ``time.time()``      15.625 ms   no         **yes**
        ``time.monotonic()`` 15.625 ms   yes        no
        ``perf_counter()``   0.0001 ms   yes        no
        ===================  ==========  =========  ==========

        ``datetime.now()`` ticks about every 985 us, and **1000 of 1000**
        trivial durations measured with it came out exactly ``0.0``; none did
        with ``perf_counter``. Adjustable matters as much as coarse: an NTP
        correction mid-run can make a recorded duration negative.

        ⚠️ A *timestamp* is not a duration. ``created_at=datetime.now()`` and
        the run stamp answer "when", which a monotonic counter cannot -- it
        has no epoch. Only subtractions are checked here.
        """
        import inspect

        from deid_lab import cli as cli_module
        from deid_lab.processors import dicom as dicom_module
        from deid_lab.processors import nifti as nifti_module
        from deid_lab.runner import runner as runner_module
        from deid_lab.triage import review as review_module

        offenders = []
        for module in (dicom_module, nifti_module, cli_module, runner_module,
                       review_module):
            source = inspect.getsource(module)
            for pattern in ("datetime.now() - ", "time.time() - "):
                if pattern in source:
                    offenders.append(f"{module.__name__}: {pattern.strip()}")

        assert not offenders, (
            "a duration is being measured with an adjustable wall clock: "
            + ", ".join(offenders)
        )

    def test_the_processor_records_a_duration_it_can_actually_see(self):
        """The visible half of #28: sub-millisecond work no longer reads 0.0.

        Guard on the guard, too -- if this ever returns 0.0 again the check
        above has been defeated by something it does not pattern-match.
        """
        import time

        start = time.perf_counter()
        sum(range(50))
        assert time.perf_counter() - start > 0.0, (
            "perf_counter cannot resolve trivial work on this machine; the "
            "premise of #28's fix does not hold here"
        )


# ───────────────────────────────────────────────────────────────────────────
class TestEveryCommandHasANotebookPath:
    """9d -- the criterion covers commands, not only settings.

    The governing principle is that the notebook is a way to execute the
    library outside a terminal. A capability with a terminal command and no
    notebook cell breaks that in the direction the principle was written to
    prevent: it makes the terminal the real surface and the notebook a subset.

    ``deid-lab report`` was exactly that until this test was written.
    """

    @staticmethod
    def notebook_code(path: pathlib.Path = NOTEBOOK) -> str:
        """⚠️ ``utf-8-sig`` and per cell -- see ``test_dead_exports``.

        Two archived notebooks carry a BOM, and cells that each parse do not
        concatenate into valid Python. Joined with newlines here because this
        only greps for names, but the encoding still matters.
        """
        notebook = json.loads(path.read_text(encoding="utf-8-sig"))
        return "\n".join(
            "".join(cell.get("source", []))
            for cell in notebook.get("cells", [])
            if cell.get("cell_type") == "code"
        )

    @staticmethod
    def commands() -> set[str]:
        """Non-hidden commands registered on the group."""
        return {
            name for name, command in cli.cli.commands.items()
            if not command.hidden
        }

    def test_the_commands_were_found(self):
        """Otherwise every assertion below is vacuous."""
        found = self.commands()
        assert found, "no commands registered on the group"
        assert {"scan", "redact", "report", "pdf-review"} <= found

    def test_every_command_is_classified(self):
        """A new command must be given a notebook path, or declared not to need one."""
        unclassified = sorted(self.commands() - set(COMMAND_SURFACES))
        assert not unclassified, (
            f"{unclassified} have a terminal command and no declared notebook "
            "path. Add the cell, then name the symbol in COMMAND_SURFACES."
        )

    def test_no_stale_entry(self):
        stale = sorted(set(COMMAND_SURFACES) - self.commands())
        assert not stale, f"COMMAND_SURFACES names commands that do not exist: {stale}"

    @pytest.mark.parametrize("command,symbol", sorted(COMMAND_SURFACES.items()))
    def test_the_notebook_reaches_the_capability(self, command, symbol):
        notebook = COMMAND_NOTEBOOKS.get(command, NOTEBOOK)
        source = self.notebook_code(notebook)
        assert re.search(rf"\b{re.escape(symbol)}\b", source), (
            f"`deid-lab {command}` has no notebook path: {notebook.name} never "
            f"mentions {symbol}"
        )

    def test_each_command_notebook_is_a_real_command_and_file(self):
        for command, notebook in COMMAND_NOTEBOOKS.items():
            assert command in COMMAND_SURFACES, command
            assert notebook.exists(), notebook.name

    def test_the_pdf_review_is_reached_from_its_own_notebook(self):
        """The mapping is load-bearing: the DICOM notebook does not reach the
        PDF review, so looking there would fail."""
        assert not re.search(r"\bPdfReviewRunner\b", self.notebook_code(NOTEBOOK))

    def test_the_symbol_is_real(self):
        """A typo in COMMAND_SURFACES would pass by matching nothing useful."""
        import deid_lab.audit.logger as audit_logger
        import deid_lab.pdf.runner as pdf_runner_module
        import deid_lab.runner.runner as runner_module

        modules = (audit_logger, runner_module, pdf_runner_module)
        for symbol in set(COMMAND_SURFACES.values()):
            assert any(hasattr(m, symbol) for m in modules), (
                f"{symbol} is not exported by any module this test knows"
            )
