"""One identifier per run -- ``deid_lab/utils/run_stamp.py``.

Step 1 of making a run's files distinguishable. Until now a run's artifacts
agreed about nothing: the debug log carried a timestamp, the report carried an
unrelated ``uuid4``, and ``audit.jsonl`` / ``job.json`` carried no identity at
all and overwrote each other run to run.

The properties that matter are not "it returns a string":

  * **it sorts** -- a directory listing must be in run order, because that is
    how a reader merges several runs without opening them;
  * **it does not collide within a second** -- Phase 8a's parallelism is
    process-based, so simultaneous starts are the expected case;
  * **it round-trips** -- whatever :func:`stamped` writes, :func:`run_id_of`
    must read back, or merged report rows cannot be attributed;
  * **an unstamped legacy name is ``None``, not an error** -- audit
    directories on the secure machine predate this.
"""
from __future__ import annotations

import re
from datetime import datetime

import pytest

from deid_lab.utils.run_stamp import (
    RUN_ID_RE,
    TIME_FORMAT,
    new_run_id,
    run_id_of,
    stamped,
)

FILES = ["audit.jsonl", "job.json", "report.csv", "errors.jsonl", "debug.log"]


# ───────────────────────────────────────────────────────────────────────────
class TestTheShape:
    def test_it_looks_like_a_run_id(self):
        assert RUN_ID_RE.match(new_run_id())

    def test_the_time_comes_from_the_argument(self):
        when = datetime(2026, 9, 27, 14, 30, 5)

        assert new_run_id(when).startswith("20260927_143005_")

    def test_the_timestamp_half_is_the_cli_convention(self):
        """Extending the format ``cli.py`` already uses, not adding a second."""
        when = datetime(2026, 9, 27, 14, 30, 5)

        assert TIME_FORMAT == "%Y%m%d_%H%M%S"
        assert new_run_id(when).startswith(when.strftime(TIME_FORMAT) + "_")

    def test_it_is_filesystem_safe(self):
        """No colons: ISO-8601's ``14:30:05`` is illegal in a Windows name."""
        assert re.fullmatch(r"[0-9a-z_]+", new_run_id())


class TestItSorts:
    def test_later_runs_sort_later(self):
        earlier = new_run_id(datetime(2026, 9, 27, 14, 30, 5))
        later = new_run_id(datetime(2026, 9, 27, 14, 30, 6))

        assert sorted([later, earlier]) == [earlier, later]

    def test_sorting_survives_a_year_and_a_day_boundary(self):
        ids = [
            new_run_id(datetime(2026, 12, 31, 23, 59, 59)),
            new_run_id(datetime(2027, 1, 1, 0, 0, 0)),
            new_run_id(datetime(2026, 1, 2, 0, 0, 0)),
        ]

        assert sorted(ids) == [ids[2], ids[0], ids[1]]

    def test_stamped_filenames_sort_in_run_order(self):
        """The property a merging reader depends on, at the filename level."""
        first = stamped(new_run_id(datetime(2026, 9, 27, 9, 0, 0)),
                        "audit.jsonl")
        second = stamped(new_run_id(datetime(2026, 9, 27, 10, 0, 0)),
                         "audit.jsonl")

        assert sorted([second, first]) == [first, second], (
            "zero-padded hours: 09 before 10, not '10' before '9'"
        )


class TestItDoesNotCollide:
    def test_two_runs_in_the_same_second_differ(self):
        """The reason the id half exists.

        Phase 8a's parallelism is process-based, so several workers starting
        together is the expected case. Without this they would interleave into
        one audit file.
        """
        when = datetime(2026, 9, 27, 14, 30, 5)

        assert new_run_id(when) != new_run_id(when)

    def test_many_in_the_same_second_are_all_distinct(self):
        when = datetime(2026, 9, 27, 14, 30, 5)

        assert len({new_run_id(when) for _ in range(200)}) == 200

    def test_the_timestamp_half_is_shared_by_a_same_second_pair(self):
        """They collide on time and differ on id -- both halves doing a job."""
        when = datetime(2026, 9, 27, 14, 30, 5)
        prefix = when.strftime(TIME_FORMAT) + "_"
        a, b = new_run_id(when), new_run_id(when)

        assert a.startswith(prefix) and b.startswith(prefix)
        assert a[len(prefix):] != b[len(prefix):]


class TestItRoundTrips:
    @pytest.mark.parametrize("name", FILES)
    def test_every_artifact_name_round_trips(self, name):
        run_id = new_run_id()

        assert run_id_of(stamped(run_id, name)) == run_id

    @pytest.mark.parametrize("name", FILES)
    def test_the_separator_is_an_underscore(self, name):
        """The exact spelling, because the round trip cannot see it.

        ``RUN_ID_RE`` matches a *prefix* and ignores what follows, so
        ``run_id_of(stamped(...))`` returns the id whatever separator
        ``stamped`` used -- a mutation changing ``_`` to ``-`` survived the
        round-trip test above. These are filenames an operator reads and
        greps; the spelling is the contract, so it is asserted directly.
        """
        run_id = new_run_id()

        assert stamped(run_id, name) == f"{run_id}_{name}"

    def test_it_round_trips_through_a_path(self, tmp_path):
        """Readers hand this whole paths, not basenames."""
        run_id = new_run_id()
        path = tmp_path / "audit" / stamped(run_id, "audit.jsonl")

        assert run_id_of(path) == run_id
        assert run_id_of(str(path)) == run_id

    def test_a_name_with_underscores_still_round_trips(self):
        run_id = new_run_id()

        assert run_id_of(stamped(run_id, "detected_text_all.csv")) == run_id


class TestLegacyAndJunk:
    @pytest.mark.parametrize("name", FILES)
    def test_an_unstamped_name_is_none_not_an_error(self, name):
        """Audit directories on the secure machine predate the stamp.

        A reader that treated them as malformed would drop history it can
        read perfectly well.
        """
        assert run_id_of(name) is None

    @pytest.mark.parametrize("name", [
        "",
        "audit.jsonl",
        "20260927_audit.jsonl",                 # date only
        "20260927_143005_audit.jsonl",          # no id half
        "20260927_143005_XYZNOTHEX_audit.jsonl",
        "20260927_1430_a1b2c3d4_audit.jsonl",   # short time
        "a1b2c3d4_audit.jsonl",                 # id only, the old report shape
    ])
    def test_a_near_miss_is_not_mistaken_for_a_run_id(self, name):
        assert run_id_of(name) is None

    def test_a_stamp_in_the_middle_does_not_count(self):
        """Anchored, because the stamp is a prefix.

        An unanchored search would pull a run id out of a name that merely
        contains one -- ``copy_of_20260927_143005_a1b2c3d4_audit.jsonl`` is
        not a file this run wrote.
        """
        run_id = new_run_id()

        assert run_id_of(f"copy_of_{stamped(run_id, 'audit.jsonl')}") is None

    def test_a_directory_named_like_a_run_does_not_leak_through(self, tmp_path):
        """``run_id_of`` reads the basename, so the parent cannot supply one."""
        run_id = new_run_id()
        path = tmp_path / run_id / "audit.jsonl"

        assert run_id_of(path) is None


class TestNothingElseBuildsThisFormat:
    """Six sites built half of it each; that is what this module replaced.

    Two ``strftime`` in ``cli.py``, three ``uuid4()[:8]`` in
    ``pipeline/batch.py``, one in ``runner/runner.py`` -- so a run had a
    *time* in the name of its log and an unrelated *id* in the name of its
    report, and nothing tied either to its audit.

    **All six are wired through :func:`new_run_id` as of step 4**, and the
    list below is empty. It stays as a retirement list, the same device
    ``test_notebook_thinness.py`` uses: it may not grow. A new site building
    this format by hand is a new run identity, which is the whole problem.
    """

    #: file -> how many hand-built halves it still has. Empty since step 4.
    STILL_BUILDING_IT: dict = {}

    def _counts(self):
        import pathlib

        root = pathlib.Path(__file__).resolve().parents[1] / "deid_lab"
        pattern = re.compile(
            r'uuid4\(\)\)?\[:8\]|strftime\("%Y%m%d_%H%M%S"\)')
        found = {}
        for path in sorted(root.rglob("*.py")):
            if path.name == "run_stamp.py":
                continue
            hits = len(pattern.findall(path.read_text(encoding="utf-8")))
            if hits:
                found[path.relative_to(root).as_posix()] = hits
        return found

    def test_the_retirement_list_is_accurate(self):
        assert self._counts() == self.STILL_BUILDING_IT

    def test_it_may_only_shrink(self):
        assert sum(self._counts().values()) <= sum(
            self.STILL_BUILDING_IT.values()), (
            "a new site building this format by hand; call new_run_id()"
        )
