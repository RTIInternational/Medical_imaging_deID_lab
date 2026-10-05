"""The survey at 400,000 files: concurrency, progress, persistence, grouping.

Measured on the configuration notebook's step 3 over 400K+ S3 objects, it took
**hours**, for two independent reasons:

1. ``survey_headers`` read one header at a time -- one range request each,
   strictly sequential. At ~40 ms a request that is 4-5 h of waiting on the
   network with the CPU idle.
2. ``group_rows`` kept each group's distinct report-tag values in a *list* and
   asked ``value not in seen`` per row -- quadratic in the distinct count.
   50K rows x 5K distinct ``StudyDescription`` took 8.7 s; 100K x 10K, 35.4 s.

And having paid for a survey once, nothing kept it: re-running the cell after
a kernel restart paid again.

Every timing-shaped claim here is tested *without* a wall-clock bound where
that was possible -- a peak-concurrency counter for the threads, an
``__eq__`` counter for the quadratic scan -- because a timing assertion is
the test that fails on a busy laptop and gets skipped forever after.
"""
from __future__ import annotations

import inspect
import logging
import random
import threading
import time
from collections import Counter
from typing import Dict, List

import pytest
from pydicom.dataset import Dataset

from conftest import dataset_bytes, make_dataset
from deid_lab.triage.grouping import LayoutGroup, LayoutKey, MISSING
from deid_lab.triage.survey import (
    SURVEY_WORKERS,
    SurveyRow,
    group_rows,
    load_survey,
    s3_header_reader,
    save_survey,
    survey_headers,
    survey_progress,
)
from deid_lab.utils.output_guard import OutputInsideRepositoryError

TAGS = ("Manufacturer", "Modality")
SURVEY_LOGGER = "deid_lab.triage.survey"


def ds_for(name: str) -> Dataset:
    """A dataset whose Manufacturer *is* its name, so order is checkable."""
    ds = Dataset()
    ds.Manufacturer = name
    ds.Modality = "US"
    return ds


class Peak:
    """Counts how many reader calls are in flight at once."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.now = 0
        self.peak = 0

    def __enter__(self):
        with self._lock:
            self.now += 1
            self.peak = max(self.peak, self.now)

    def __exit__(self, *exc):
        with self._lock:
            self.now -= 1


# ───────────────────────────────────────────────────────────────────────────
# 1. Concurrency, and the order it must not disturb
# ───────────────────────────────────────────────────────────────────────────
class TestTheReadsOverlap:

    def test_the_default_is_the_module_constant(self):
        assert SURVEY_WORKERS == 32
        default = inspect.signature(survey_headers).parameters["workers"].default
        assert default == SURVEY_WORKERS

    def test_many_reads_are_in_flight_at_once(self):
        """The fix itself. 40 x 50 ms reads with 20 workers.

        Sequential, the peak is 1 and this takes 2 s. Asserted on the peak, not
        the clock, so a slow machine cannot make it flaky.
        """
        peak = Peak()

        def slow(name):
            with peak:
                time.sleep(0.05)
            return ds_for(name)

        names = [f"k{i:02d}" for i in range(40)]
        rows = survey_headers(names, slow, tags=TAGS, workers=20,
                              progress=False)

        assert len(rows) == 40
        assert peak.peak >= 5, f"only {peak.peak} read(s) ever overlapped"
        assert peak.peak <= 20, "more in flight than workers were asked for"

    def test_one_worker_is_the_sequential_path(self):
        peak = Peak()

        def slow(name):
            with peak:
                time.sleep(0.002)
            return ds_for(name)

        names = [f"k{i}" for i in range(10)]
        rows = survey_headers(names, slow, tags=TAGS, workers=1,
                              progress=False)
        assert peak.peak == 1
        assert [r.name for r in rows] == names

    @pytest.mark.parametrize("workers", [0, -1])
    def test_fewer_than_one_worker_is_refused(self, workers):
        with pytest.raises(ValueError, match="workers"):
            survey_headers(["a"], ds_for, tags=TAGS, workers=workers,
                           progress=False)


class TestOrderSurvivesConcurrency:
    """rows[i] must be names[i]. Everything downstream pairs them by position.

    The fake reader makes *later* names finish *first*, so completion order is
    the reverse of input order -- a survey that appended rows as reads
    completed would come back backwards, not merely shuffled.
    """

    @pytest.mark.parametrize("workers", [1, 4, 16])
    def test_rows_come_back_in_input_order(self, workers):
        names = [f"key-{i:03d}" for i in range(48)]
        latency = {name: 0.001 * (len(names) - i) for i, name in enumerate(names)}

        def reader(name):
            time.sleep(latency[name] / 4)
            return ds_for(name)

        rows = survey_headers(names, reader, tags=TAGS, workers=workers,
                              progress=False)

        assert [r.name for r in rows] == names
        assert [r.fields["Manufacturer"] for r in rows] == names

    def test_completion_order_really_was_scrambled(self):
        """Guard on the guard: the fixture must actually reorder completions."""
        names = [f"key-{i:03d}" for i in range(24)]
        finished: List[str] = []
        lock = threading.Lock()

        def reader(name):
            time.sleep(0.002 * (len(names) - names.index(name)))
            with lock:
                finished.append(name)
            return ds_for(name)

        survey_headers(names, reader, tags=TAGS, workers=8, progress=False)
        assert finished != names, "completions arrived in order; the order " \
                                  "test above would prove nothing"

    def test_each_name_is_read_exactly_once(self):
        calls: Counter = Counter()
        lock = threading.Lock()

        def reader(name):
            with lock:
                calls[name] += 1
            return ds_for(name)

        names = [f"n{i}" for i in range(300)]
        survey_headers(names, reader, tags=TAGS, workers=16, progress=False)
        assert set(calls.values()) == {1}
        assert sorted(calls) == sorted(names)

    def test_a_generator_of_names_is_accepted(self):
        rows = survey_headers((f"g{i}" for i in range(5)), ds_for, tags=TAGS,
                              workers=3, progress=False)
        assert [r.name for r in rows] == [f"g{i}" for i in range(5)]


# ───────────────────────────────────────────────────────────────────────────
# A reader that raises
# ───────────────────────────────────────────────────────────────────────────
class _Boom(Exception):
    pass


def raising_on_bad(name):
    if "bad" in name:
        raise _Boom(f"cannot read {name}")
    return ds_for(name)


class TestARaisingReaderDoesNotEndTheSurvey:
    """Readers normally catch internally. One that does not must not cost the
    other 399,999 files -- it costs its own file, recorded as unreadable."""

    NAMES = ["a", "bad-1", "b", "bad-2", "c"]

    @pytest.mark.parametrize("workers", [1, 4])
    def test_the_file_is_recorded_unreadable(self, workers):
        rows = survey_headers(self.NAMES, raising_on_bad, tags=TAGS,
                              workers=workers, progress=False)

        assert [r.name for r in rows] == self.NAMES
        for row in rows:
            if "bad" in row.name:
                assert row.readable is False
                assert row.fields == {tag: MISSING for tag in TAGS}
            else:
                assert row.readable is True
                assert row.fields["Manufacturer"] == row.name

    @pytest.mark.parametrize("workers", [1, 4])
    def test_it_is_counted_in_the_unreadable_warning(self, workers, caplog):
        with caplog.at_level(logging.WARNING, logger=SURVEY_LOGGER):
            survey_headers(self.NAMES, raising_on_bad, tags=TAGS,
                           workers=workers, progress=False)
        assert "2 of 5 file(s) had no readable header" in caplog.text

    @pytest.mark.parametrize("workers", [1, 4])
    def test_an_interrupt_is_not_swallowed(self, workers):
        """``Exception``, not ``BaseException``: Ctrl-C must still stop it."""

        class Stop(BaseException):
            pass

        def reader(name):
            raise Stop()

        with pytest.raises(Stop):
            survey_headers(["a", "b"], reader, tags=TAGS, workers=workers,
                           progress=False)


# ───────────────────────────────────────────────────────────────────────────
# 2. The S3 reader's request tally, from many threads
# ───────────────────────────────────────────────────────────────────────────
class _Body:
    def __init__(self, data: bytes) -> None:
        self._data = data

    def read(self) -> bytes:
        return self._data


class FakeS3:
    """Just enough of a boto3 client for ``s3_header_reader``. Thread-safe."""

    def __init__(self, payload: bytes, missing=()) -> None:
        self._payload = payload
        self._missing = set(missing)

    def get_object(self, *, Bucket, Key, Range=None):        # noqa: N803
        if Key in self._missing:
            raise KeyError(Key)
        if Range is None:
            return {"Body": _Body(self._payload)}
        end = int(Range.split("-")[1])
        return {"Body": _Body(self._payload[:end + 1])}


def _small_file() -> bytes:
    ds = make_dataset(rows=16, cols=16)
    ds.Manufacturer = "GE"
    return dataset_bytes(ds)


class TestTheTallyIsThreadSafe:

    def test_totals_are_exact_under_a_concurrent_survey(self):
        client = FakeS3(_small_file(), missing={f"k{i}" for i in range(0, 800, 10)})
        reader = s3_header_reader(client, "b")
        names = [f"k{i}" for i in range(800)]

        rows = survey_headers(names, reader, tags=TAGS, workers=32,
                              progress=False)

        assert reader.requests[4096] == 720
        assert reader.requests["failed"] == 80
        assert sum(1 for r in rows if not r.readable) == 80

    def test_it_is_still_a_counter(self):
        """Callers do ``dict(reader.requests)`` and ``requests[4096]``."""
        reader = s3_header_reader(FakeS3(_small_file()), "b")
        reader("k")
        assert isinstance(reader.requests, Counter)
        assert dict(reader.requests) == {4096: 1}

    def test_an_update_waits_for_the_lock(self):
        """Proves the lock is *used*, which the totals above cannot.

        Under CPython 3.11's GIL ``counter[k] += 1`` on an existing key happens
        not to interleave, so an unlocked tally still sums correctly there --
        and would not on a free-threaded build. Holding the lock from here and
        watching a read stall is the only deterministic way to see it.
        """
        reader = s3_header_reader(FakeS3(_small_file()), "b")
        lock = reader.requests._lock
        done = threading.Event()

        def call():
            reader("k")
            done.set()

        with lock:
            worker = threading.Thread(target=call)
            worker.start()
            assert not done.wait(0.3), "the tally was updated without the lock"
        assert done.wait(5)
        worker.join()
        assert reader.requests[4096] == 1


# ───────────────────────────────────────────────────────────────────────────
# 3. Progress
# ───────────────────────────────────────────────────────────────────────────
class TestProgressCallback:

    @pytest.mark.parametrize("workers", [1, 4])
    def test_it_is_throttled_and_always_finishes(self, workers):
        """1003, not 1000: the step is 5, so the end is *not* a multiple of
        it and only the explicit final call reports it. With 1000 a mutation
        dropping that call survived."""
        calls = []
        names = [f"n{i}" for i in range(1003)]
        survey_headers(names, ds_for, tags=TAGS, workers=workers,
                       progress=lambda done, total: calls.append((done, total)))

        assert calls[0] == (0, 1003), "the total is announced before any read"
        assert calls[-1] == (1003, 1003), "the last call is the end"
        assert {total for _done, total in calls} == {1003}
        dones = [done for done, _total in calls]
        assert dones == sorted(dones), "progress never goes backwards"
        assert len(calls) <= 203, f"{len(calls)} calls; throttling is off"
        assert len(calls) >= 100, f"{len(calls)} calls; too coarse to watch"

    def test_a_small_batch_reports_every_file(self):
        calls = []
        survey_headers(["a", "b", "c"], ds_for, tags=TAGS, workers=1,
                       progress=lambda done, total: calls.append((done, total)))
        assert calls == [(0, 3), (1, 3), (2, 3), (3, 3)]

    def test_an_empty_batch_reports_once(self):
        calls = []
        rows = survey_headers([], ds_for, tags=TAGS,
                              progress=lambda d, t: calls.append((d, t)))
        assert rows == []
        assert calls == [(0, 0)]

    @pytest.mark.parametrize("workers", [1, 4])
    def test_a_progress_callback_cannot_end_the_survey(self, workers, caplog):
        """Same rule as ``SafeObserver``: display is never worth the data."""
        calls = []

        def broken(done, total):
            calls.append(done)
            raise OSError("the notebook socket closed")

        with caplog.at_level(logging.DEBUG, logger=SURVEY_LOGGER):
            rows = survey_headers([f"n{i}" for i in range(50)], ds_for,
                                  tags=TAGS, workers=workers, progress=broken)

        assert len(rows) == 50 and all(r.readable for r in rows)
        assert len(calls) == 1, "a broken callback is dropped, not retried 400K times"
        assert caplog.text.count("socket closed") == 1

    def test_false_is_silent(self, caplog):
        with caplog.at_level(logging.INFO, logger=SURVEY_LOGGER):
            survey_headers(["a", "b"], ds_for, tags=TAGS, progress=False)
        assert "headers:" not in caplog.text

    def test_the_default_reports_at_info(self, caplog):
        """``None`` means the default reporter, as ``observer=None`` means the
        default bar. Silence is ``progress=False``."""
        with caplog.at_level(logging.INFO, logger=SURVEY_LOGGER):
            survey_headers(["a", "b", "c"], ds_for, tags=TAGS)
        assert "headers: 3 / 3 (100.0%)" in caplog.text

    def test_the_library_prints_nothing(self, capsys):
        survey_headers(["a", "b", "c"], ds_for, tags=TAGS)
        assert capsys.readouterr().out == ""


class FakeClock:
    def __init__(self) -> None:
        self.now = 1000.0

    def __call__(self) -> float:
        return self.now


class TestSurveyProgressReporter:
    """What the notebook passes, so it need not define a function in a cell."""

    def _messages(self, caplog):
        return [r.getMessage() for r in caplog.records
                if r.levelno == logging.INFO]

    def test_the_line_an_operator_reads(self, caplog):
        clock = FakeClock()
        report = survey_progress("headers", clock=clock)
        with caplog.at_level(logging.INFO, logger=SURVEY_LOGGER):
            report(0, 400_000)
            clock.now += 50
            report(120_000, 400_000)

        assert self._messages(caplog) == [
            "headers: 0 / 400,000 (0.0%)",
            "headers: 120,000 / 400,000 (30.0%), 2,400/s, about 2 min left",
        ]

    def test_it_logs_under_the_library_logger(self, caplog):
        """``configure_logging(verbosity=1)`` shows ``deid_lab.*`` at INFO."""
        with caplog.at_level(logging.INFO, logger=SURVEY_LOGGER):
            survey_progress()(1, 1)
        assert caplog.records
        assert all(r.name.startswith("deid_lab.") for r in caplog.records)

    def test_it_is_throttled_by_time_but_always_logs_the_end(self, caplog):
        """200 calls over a 400K survey is still 200 lines; time caps it."""
        clock = FakeClock()
        report = survey_progress("headers", every_seconds=10, clock=clock)
        with caplog.at_level(logging.INFO, logger=SURVEY_LOGGER):
            report(0, 1000)
            for done in range(100, 1000, 100):
                clock.now += 1
                report(done, 1000)
            clock.now += 1
            report(1000, 1000)

        messages = self._messages(caplog)
        assert len(messages) == 2, messages
        assert messages[0] == "headers: 0 / 1,000 (0.0%)"
        assert messages[1] == "headers: 1,000 / 1,000 (100.0%), 100/s, done in 10 s"

    def test_a_line_appears_once_the_interval_has_passed(self, caplog):
        clock = FakeClock()
        report = survey_progress("x", every_seconds=10, clock=clock)
        with caplog.at_level(logging.INFO, logger=SURVEY_LOGGER):
            report(0, 100)
            clock.now += 9
            report(10, 100)
            clock.now += 2
            report(20, 100)
        assert [m.split(":")[1].split("(")[0].strip()
                for m in self._messages(caplog)] == ["0 / 100", "20 / 100"]

    @pytest.mark.parametrize("seconds,expected", [
        (30, "about 30 s left"),
        (140, "about 2 min left"),
        (2 * 3600 + 5 * 60, "about 2 h 05 min left"),
    ])
    def test_the_time_left_is_humane(self, caplog, seconds, expected):
        clock = FakeClock()
        report = survey_progress("h", every_seconds=0, clock=clock)
        with caplog.at_level(logging.INFO, logger=SURVEY_LOGGER):
            report(0, 2000)
            clock.now += 10
            # 1000 done in 10 s -> 100/s; 1000 * seconds/10 left -> seconds.
            report(1000, 1000 + int(100 * seconds))
        assert self._messages(caplog)[-1].endswith(expected)

    def test_a_long_survey_reports_its_duration_in_minutes(self, caplog):
        clock = FakeClock()
        report = survey_progress("headers", clock=clock)
        with caplog.at_level(logging.INFO, logger=SURVEY_LOGGER):
            report(0, 400_000)
            clock.now += 167
            report(400_000, 400_000)
        assert self._messages(caplog)[-1].endswith("done in 2 min 47 s")

    def test_an_empty_total_does_not_divide_by_zero(self, caplog):
        with caplog.at_level(logging.INFO, logger=SURVEY_LOGGER):
            survey_progress("headers")(0, 0)
        assert self._messages(caplog) == ["headers: 0 / 0"]

    def test_no_progress_yet_gives_no_rate(self, caplog):
        clock = FakeClock()
        report = survey_progress("headers", every_seconds=0, clock=clock)
        with caplog.at_level(logging.INFO, logger=SURVEY_LOGGER):
            report(0, 10)
            clock.now += 5
            report(0, 10)
        assert self._messages(caplog)[-1] == "headers: 0 / 10 (0.0%)"


# ───────────────────────────────────────────────────────────────────────────
# 4. group_rows: same answer, without the quadratic scan
# ───────────────────────────────────────────────────────────────────────────
def group_rows_reference(rows, *, key_tags, report_tags):
    """``group_rows`` as it was before the fix, verbatim apart from logging.

    Kept so the new one can be held to *byte-identical* output -- groups,
    group order, path order, variation keys, their order and their values.
    """
    groups: Dict[LayoutKey, LayoutGroup] = {}
    for row in rows:
        key = LayoutKey(tuple((name, row.fields.get(name, MISSING))
                              for name in key_tags))
        group = groups.get(key)
        if group is None:
            group = groups[key] = LayoutGroup(key=key)
        group.paths.append(row.name)
        for name in report_tags:
            value = row.fields.get(name, MISSING)
            seen = group.variations.setdefault(name, [])
            if value not in seen:
                seen.append(value)

    ordered = sorted(groups.values(), key=lambda g: (-g.size, g.key.label))
    for group in ordered:
        group.paths.sort()
        group.variations = {
            name: sorted(values)
            for name, values in group.variations.items()
            if values != [MISSING]
        }
    return ordered


def random_rows(seed: int, n: int) -> List[SurveyRow]:
    rng = random.Random(seed)
    vendors = ["GE", "Philips", "Siemens", MISSING]
    sizes = ["512", "640", MISSING]
    rows = []
    for i in range(n):
        fields = {}
        if rng.random() > 0.05:
            fields["Manufacturer"] = rng.choice(vendors)
        if rng.random() > 0.05:
            fields["Rows"] = rng.choice(sizes)
        # Wide, narrow, mostly-missing and never-present report tags.
        fields["StudyDescription"] = rng.choice(
            [f"study {rng.randrange(400)}", MISSING])
        fields["SeriesDescription"] = rng.choice(["CINE", "B-MODE", "Ä,\"x\""])
        if rng.random() < 0.1:
            fields["OperatorsName"] = f"OP{rng.randrange(3)}"
        rows.append(SurveyRow(name=f"p/{rng.randrange(10**6):06d}-{i}.dcm",
                              fields=fields, readable=rng.random() > 0.1))
    return rows


def snapshot(groups):
    return repr([(g.key, g.paths, list(g.variations.items())) for g in groups])


class TestGroupRowsIsUnchanged:

    KEY = ("Manufacturer", "Rows")
    REPORT = ("StudyDescription", "SeriesDescription", "OperatorsName",
              "NeverPresent", "StudyDescription")

    @pytest.mark.parametrize("seed", [0, 1, 2, 3, 7, 42])
    def test_byte_identical_to_the_old_algorithm(self, seed):
        rows = random_rows(seed, 3000)
        new = group_rows(rows, key_tags=self.KEY, report_tags=self.REPORT)
        old = group_rows_reference(rows, key_tags=self.KEY,
                                   report_tags=self.REPORT)
        assert snapshot(new) == snapshot(old)

    def test_with_the_default_tags(self):
        rows = random_rows(5, 500)
        from deid_lab.triage.grouping import DEFAULT_KEY_TAGS, DEFAULT_REPORT_TAGS
        new = group_rows(rows)
        old = group_rows_reference(rows, key_tags=DEFAULT_KEY_TAGS,
                                   report_tags=DEFAULT_REPORT_TAGS)
        assert snapshot(new) == snapshot(old)

    def test_a_constant_missing_tag_is_still_dropped(self):
        rows = [SurveyRow(name="a", fields={"M": "GE"}),
                SurveyRow(name="b", fields={"M": "GE"})]
        groups = group_rows(rows, key_tags=("M",), report_tags=("Absent", "M"))
        assert list(groups[0].variations) == ["M"]

    def test_missing_beside_a_real_value_is_kept(self):
        rows = [SurveyRow(name="a", fields={"M": "GE", "S": "x"}),
                SurveyRow(name="b", fields={"M": "GE"})]
        groups = group_rows(rows, key_tags=("M",), report_tags=("S",))
        assert groups[0].variations == {"S": sorted(["x", MISSING])}


class _Counted(str):
    """A str that counts equality checks. Hashes as the plain string does."""

    eq_calls = 0

    def __eq__(self, other):
        type(self).eq_calls += 1
        return str.__eq__(self, other)

    def __ne__(self, other):
        type(self).eq_calls += 1
        return str.__ne__(self, other)

    __hash__ = str.__hash__


class TestGroupRowsIsNotQuadratic:
    """Measured: 100K rows x 10K distinct took 35.4 s through a list scan.

    Counted rather than timed. The list scan compares each new value with
    every distinct value seen so far in its group; a set compares it with
    the ones sharing its hash -- normally zero or one.
    """

    def test_equality_checks_grow_linearly(self):
        _Counted.eq_calls = 0
        rows = [SurveyRow(name=str(i),
                          fields={"M": "GE",
                                  "S": _Counted(f"study {i % 1500}")})
                for i in range(3000)]

        group_rows(rows, key_tags=("M",), report_tags=("S",))

        # The list scan makes ~2.2 million here; a set about one per row.
        assert _Counted.eq_calls < 5 * len(rows), _Counted.eq_calls


# ───────────────────────────────────────────────────────────────────────────
# 5. Saving a survey, and refusing to reuse a stale one
# ───────────────────────────────────────────────────────────────────────────
TRICKY = ["plain", "a,b", 'say "hi"', "two\nlines", "Ünïcødé ✓", " pad ",
          MISSING, "", "back\\slash"]


def tricky_rows(tags=TAGS) -> List[SurveyRow]:
    rows = []
    for i, value in enumerate(TRICKY):
        rows.append(SurveyRow(name=f"s3/p/{i},x.dcm",
                              fields={tag: f"{value}" for tag in tags},
                              readable=i % 3 != 0))
    return rows


class TestSaveAndLoad:

    def test_a_round_trip_is_exact(self, tmp_path):
        rows = tricky_rows()
        path = tmp_path / "review" / "survey.csv"
        save_survey(rows, path, tags=TAGS)

        loaded = load_survey(path, [r.name for r in rows], tags=TAGS)
        assert loaded == rows

    def test_field_order_follows_the_tags(self, tmp_path):
        rows = tricky_rows()
        save_survey(rows, tmp_path / "s.csv", tags=TAGS)
        loaded = load_survey(tmp_path / "s.csv", [r.name for r in rows], tags=TAGS)
        assert all(list(r.fields) == list(TAGS) for r in loaded)

    def test_the_file_says_what_it_is(self, tmp_path):
        import csv
        import json

        rows = tricky_rows()
        path = tmp_path / "s.csv"
        save_survey(rows, path, tags=TAGS)
        first, rest = path.read_text(encoding="utf-8").split("\n", 1)

        assert first.startswith("# ")
        meta = json.loads(first[2:])
        assert meta["version"] == 1
        assert meta["tags"] == list(TAGS)
        assert meta["files"] == len(rows)
        assert len(meta["names_sha256"]) == 64
        header = next(csv.reader(rest.splitlines()))
        assert header == ["name", "readable", *TAGS]

    def test_absent_file_is_none(self, tmp_path, caplog):
        with caplog.at_level(logging.INFO, logger=SURVEY_LOGGER):
            assert load_survey(tmp_path / "nope.csv", ["a"], tags=TAGS) is None
        assert "No saved survey" in caplog.text

    @pytest.mark.parametrize("change", [
        "a name added", "a name removed", "a name changed", "order swapped",
    ])
    def test_different_files_are_not_reused(self, tmp_path, caplog, change):
        """A stale survey reviews different files from the run -- #30's shape."""
        rows = tricky_rows()
        names = [r.name for r in rows]
        save_survey(rows, tmp_path / "s.csv", tags=TAGS)

        if change == "a name added":
            names = names + ["extra.dcm"]
        elif change == "a name removed":
            names = names[:-1]
        elif change == "a name changed":
            names = names[:3] + ["other.dcm"] + names[4:]
        else:
            names[0], names[1] = names[1], names[0]

        with caplog.at_level(logging.WARNING, logger=SURVEY_LOGGER):
            assert load_survey(tmp_path / "s.csv", names, tags=TAGS) is None
        # ⚠️ Not ``"different" in caplog.text``: the message carries the path,
        # tmp_path carries this test's name, and that contains "different" --
        # a mutation making the digest order-blind survived that assertion.
        assert "a different file list" in caplog.text

    @pytest.mark.parametrize("tags", [
        ("Manufacturer",), ("Modality", "Manufacturer"),
        ("Manufacturer", "Modality", "Rows"),
    ])
    def test_different_tags_are_not_reused(self, tmp_path, caplog, tags):
        rows = tricky_rows()
        save_survey(rows, tmp_path / "s.csv", tags=TAGS)
        with caplog.at_level(logging.WARNING, logger=SURVEY_LOGGER):
            assert load_survey(tmp_path / "s.csv", [r.name for r in rows],
                               tags=tags) is None
        assert "it holds different tags" in caplog.text

    def test_a_truncated_file_is_not_reused(self, tmp_path, caplog):
        rows = tricky_rows()
        path = tmp_path / "s.csv"
        save_survey(rows, path, tags=TAGS)
        text = path.read_text(encoding="utf-8")
        path.write_text(text[: len(text) * 2 // 3], encoding="utf-8")

        with caplog.at_level(logging.WARNING, logger=SURVEY_LOGGER):
            assert load_survey(path, [r.name for r in rows], tags=TAGS) is None

    def test_a_hand_edited_name_is_not_reused(self, tmp_path):
        """The hash matches the header; the rows must match it too."""
        rows = tricky_rows()
        path = tmp_path / "s.csv"
        save_survey(rows, path, tags=TAGS)
        text = path.read_text(encoding="utf-8")
        path.write_text(text.replace("s3/p/1,x.dcm", "s3/p/X,x.dcm"),
                        encoding="utf-8")
        assert load_survey(path, [r.name for r in rows], tags=TAGS) is None

    def test_a_hand_edited_readable_flag_is_not_trusted(self, tmp_path):
        rows = tricky_rows()
        path = tmp_path / "s.csv"
        save_survey(rows, path, tags=TAGS)
        lines = path.read_text(encoding="utf-8").split("\n")
        lines[2] = lines[2].replace(",false,", ",maybe,", 1)
        path.write_text("\n".join(lines), encoding="utf-8")
        assert load_survey(path, [r.name for r in rows], tags=TAGS) is None

    def test_something_that_is_not_a_survey_is_not_reused(self, tmp_path):
        path = tmp_path / "s.csv"
        path.write_text("name,readable\nx,true\n", encoding="utf-8")
        assert load_survey(path, ["x"], tags=()) is None

    def test_a_later_format_version_is_not_reused(self, tmp_path):
        rows = tricky_rows()
        path = tmp_path / "s.csv"
        save_survey(rows, path, tags=TAGS)
        text = path.read_text(encoding="utf-8")
        path.write_text(text.replace('"version": 1', '"version": 2', 1),
                        encoding="utf-8")
        assert load_survey(path, [r.name for r in rows], tags=TAGS) is None


class TestASurveyNeverLandsInARepository:
    """Survey rows are original header values -- PHI."""

    def _repo(self, tmp_path):
        repo = tmp_path / "checkout"
        (repo / ".git").mkdir(parents=True)
        return repo

    def test_saving_inside_a_repository_is_refused(self, tmp_path):
        target = self._repo(tmp_path) / "review" / "survey.csv"
        with pytest.raises(OutputInsideRepositoryError):
            save_survey(tricky_rows(), target, tags=TAGS)
        assert not target.exists()

    def test_loading_from_one_is_refused_too(self, tmp_path):
        """Load runs first in a load-or-survey cell. Refusing there saves the
        four hours a survey would spend before the save refused."""
        with pytest.raises(OutputInsideRepositoryError):
            load_survey(self._repo(tmp_path) / "survey.csv", ["a"], tags=TAGS)

    def test_survey_headers_refuses_before_reading_anything(self, tmp_path):
        calls = []

        def reader(name):
            calls.append(name)
            return ds_for(name)

        with pytest.raises(OutputInsideRepositoryError):
            survey_headers(["a", "b"], reader, tags=TAGS, progress=False,
                           saved=self._repo(tmp_path) / "survey.csv")
        assert calls == []


class TestSurveyHeadersReusesASavedSurvey:
    """Reuse is opt-in: ``reuse_saved=True``. A saved survey records header
    values, and the same names in the same order can still hold different
    contents -- an in-place redaction run rewrites every header without
    renaming anything. Reusing by default would show the pre-redaction values
    as if they were current. So ``saved=`` alone always reads and rewrites."""

    def _counting(self):
        calls = []

        def reader(name):
            calls.append(name)
            return raising_on_bad(name)

        return calls, reader

    def test_the_second_call_reads_nothing(self, tmp_path):
        names = ["a", "bad-1", "b"]
        path = tmp_path / "survey.csv"
        calls, reader = self._counting()

        first = survey_headers(names, reader, tags=TAGS, workers=2,
                               progress=False, saved=path)
        assert path.exists() and len(calls) == 3

        again = survey_headers(names, reader, tags=TAGS, workers=2,
                               progress=False, saved=path, reuse_saved=True)
        assert len(calls) == 3, "a matching saved survey was read again"
        assert again == first

    def test_a_reused_survey_still_warns_about_unreadable_files(self, tmp_path,
                                                                caplog):
        names = ["a", "bad-1", "b"]
        path = tmp_path / "survey.csv"
        survey_headers(names, raising_on_bad, tags=TAGS, progress=False,
                       saved=path)
        # The first survey warned too; only the reuse's warning counts.
        caplog.clear()
        with caplog.at_level(logging.WARNING, logger=SURVEY_LOGGER):
            survey_headers(names, raising_on_bad, tags=TAGS, progress=False,
                           saved=path, reuse_saved=True)
        assert "1 of 3 file(s) had no readable header" in caplog.text

    def test_a_different_selection_is_surveyed_and_saved_afresh(self, tmp_path):
        path = tmp_path / "survey.csv"
        calls, reader = self._counting()
        survey_headers(["a", "b"], reader, tags=TAGS, progress=False,
                       saved=path)
        rows = survey_headers(["a", "c"], reader, tags=TAGS, progress=False,
                              saved=path, reuse_saved=True)

        assert calls == ["a", "b", "a", "c"]
        assert [r.name for r in rows] == ["a", "c"]
        assert load_survey(path, ["a", "c"], tags=TAGS) == rows

    def test_by_default_a_matching_survey_is_read_again_and_rewritten(
            self, tmp_path):
        """The header values may have changed under the same names -- e.g. an
        in-place run. Without ``reuse_saved`` the saved file is refreshed,
        never trusted."""
        names = ["a", "b"]
        path = tmp_path / "survey.csv"
        calls, reader = self._counting()
        survey_headers(names, reader, tags=TAGS, progress=False, saved=path)
        stamp = path.stat().st_mtime_ns
        path.write_text(path.read_text(encoding="utf-8"), encoding="utf-8")
        survey_headers(names, reader, tags=TAGS, progress=False, saved=path)
        assert calls == ["a", "b", "a", "b"], "reused without being asked"
        assert path.stat().st_mtime_ns >= stamp

    def test_reuse_needs_a_saved_path(self):
        with pytest.raises(ValueError):
            survey_headers(["a"], ds_for, tags=TAGS, progress=False,
                           reuse_saved=True)

    def test_no_saved_path_writes_nothing(self, tmp_path, monkeypatch):
        monkeypatch.chdir(tmp_path)
        survey_headers(["a"], ds_for, tags=TAGS, progress=False)
        assert list(tmp_path.iterdir()) == []
