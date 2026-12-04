"""Phase 7h -- the triage pass, moved out of a tools/ script.

The assembly was 158 lines inside ``tools/inspect_batch.py:main()``: the only
place the pieces 6a put in the package were actually joined up. A notebook
wanting the same answer had to import from an uninstalled script or write the
158 lines again in a cell, which is what this project calls a backend defect.

Computing and writing are separate here, and the tests follow that split:
:func:`review_batch` must touch no disk and print nothing, and
:func:`write_review` must refuse a directory inside a repository.
"""
from __future__ import annotations

import pathlib

import numpy as np
import pytest

from conftest import StubOCR, StubPII, make_dataset
from deid_lab.triage.grouping import LayoutGroup, LayoutKey
from deid_lab.utils.run_stamp import new_run_id, run_id_of
from deid_lab.triage.review import (
    CSV_COLUMNS,
    LEFT_ON_IMAGE,
    WOULD_REDACT,
    format_review,
    iter_frames,
    review_batch,
    write_review,
)
from deid_lab.utils.output_guard import OutputInsideRepositoryError


def a_group(*names, pixels=True, label_bits=(("Manufacturer", "ACME"),)):
    fields = tuple(label_bits) + (
        ("PixelKind", "image" if pixels else "non-image"),)
    group = LayoutGroup(key=LayoutKey(fields))
    group.paths.extend(names)
    return group


def a_loader(frames=1, rows=32, cols=64, fail_on=()):
    def load(name):
        if name in fail_on:
            raise OSError(f"cannot read {name}")
        return make_dataset(rows=rows, cols=cols, frames=frames)
    return load


def run(groups, **kw):
    kw.setdefault("samples_per_group", 3)
    return review_batch(groups, a_loader(), StubOCR(), StubPII(), **kw)


# ───────────────────────────────────────────────────────────────────────────
class TestTheLibraryIsQuiet:
    """A library that prints cannot be driven by a notebook that formats."""

    def test_review_batch_writes_nothing_to_stdout(self, capsys):
        run([a_group("a.dcm")])
        assert capsys.readouterr().out == ""

    def test_review_batch_creates_no_files(self, tmp_path, monkeypatch):
        monkeypatch.chdir(tmp_path)
        run([a_group("a.dcm")])
        assert list(tmp_path.iterdir()) == []


class TestReviewBatch:
    def test_each_group_is_reviewed(self):
        review = run([a_group("a.dcm"), a_group("b.dcm")])
        assert [g.label for g in review.groups] == ["group01", "group02"]

    def test_the_sample_size_is_honoured(self):
        group = a_group(*[f"{i}.dcm" for i in range(10)])
        review = run([group], samples_per_group=2)
        assert len(review.groups[0].frames) == 2

    def test_max_groups_truncates(self):
        review = run([a_group("a.dcm"), a_group("b.dcm"), a_group("c.dcm")],
                     max_groups=2)
        assert len(review.groups) == 2

    def test_boxes_are_classified(self):
        """The stub calls a month token PII and nothing else."""
        review = run([a_group("a.dcm")], samples_per_group=1)
        frame = review.groups[0].frames[0]
        assert [a.text for a in frame.would_redact] == ["05 NOV 03"]
        assert [a.text for a in frame.left_on_image] == ["HR 72"]

    def test_the_two_categories_partition_the_boxes(self):
        """Exactly one of the two, for every box.

        Asserted as a partition rather than as "both are non-empty": a
        mutation making ``would_redact`` return everything left the weaker
        version green, and over-reporting what a run would redact is the
        direction that reads as false assurance.
        """
        review = run([a_group("a.dcm")], samples_per_group=1)
        frame = review.groups[0].frames[0]
        redact, left = frame.would_redact, frame.left_on_image

        assert len(redact) + len(left) == len(frame.annotations)
        assert not ({id(a) for a in redact} & {id(a) for a in left})

    def test_the_display_frame_is_kept_for_rendering(self):
        review = run([a_group("a.dcm")], samples_per_group=1)
        assert review.groups[0].frames[0].display is not None

    def test_a_group_with_no_pixels_is_skipped_with_a_reason(self):
        """A DICOMDIR or a structured report. Ordinary, not an error."""
        review = run([a_group("dicomdir", pixels=False)])
        entry = review.groups[0]
        assert entry.frames == []
        assert "no pixel data" in entry.skipped

    def test_an_unreadable_file_is_recorded_and_the_pass_continues(self):
        """One undecodable file must not end a survey of thousands."""
        group = a_group("good.dcm", "bad.dcm")
        review = review_batch([group], a_loader(fail_on=("bad.dcm",)),
                              StubOCR(), StubPII(), samples_per_group=2)
        entry = review.groups[0]
        assert len(entry.errors) == 1 and "bad.dcm" in entry.errors[0]
        assert len(entry.frames) == 1, "the good one was still reviewed"

    def test_a_file_that_loads_but_will_not_decode_is_recorded(self):
        """The other half of "one bad file must not end a survey".

        A file can open fine and still fail at ``pixel_array`` -- the
        docstring names ``YBR_FULL_422`` with full-size pixel data, and any
        transfer syntax with no plugin installed does it too. That is a
        *different* except block from the unreadable case, and only a mutation
        showed it had no test.
        """
        from pydicom.uid import JPEG2000Lossless

        def load(name):
            ds = make_dataset(rows=16, cols=16)
            # Claims a codec, carries bytes that are not it.
            ds.file_meta.TransferSyntaxUID = JPEG2000Lossless
            ds.PixelData = b"\x00\x01\x02\x03"
            return ds

        review = review_batch([a_group("broken.dcm")], load,
                              StubOCR(), StubPII(), samples_per_group=1)
        entry = review.groups[0]

        assert entry.frames == []
        assert len(entry.errors) == 1
        assert "decode" in entry.errors[0]

    def test_frames_per_file(self):
        review = review_batch([a_group("a.dcm")], a_loader(frames=5),
                              StubOCR(), StubPII(),
                              samples_per_group=1, frames_per_file=(0, 2, 4))
        assert [f.frame_index for f in review.groups[0].frames] == [0, 2, 4]


class TestMatchPatientTags:
    def test_off_by_default(self):
        review = run([a_group("a.dcm")], samples_per_group=1)
        assert review.groups[0].frames[0].annotations

    def test_on_it_runs_the_processor_s_own_two_calls(self, monkeypatch):
        """The same calls in the same order the redaction path makes.

        Asserted rather than described: a triage that classifies differently
        from the run it is previewing is worse than no triage.
        """
        from deid_lab.processors.dicom import DICOMProcessor

        order = []
        monkeypatch.setattr(
            DICOMProcessor, "_extract_patient_tokens",
            staticmethod(lambda dcm: order.append("extract") or {"jane": "x"}))
        monkeypatch.setattr(
            DICOMProcessor, "_apply_patient_tag_matching",
            staticmethod(lambda b, t: order.append("match")))

        run([a_group("a.dcm")], samples_per_group=1, match_patient_tags=True)
        assert order == ["extract", "match"]

    def test_a_surname_read_as_two_words_would_be_redacted(self):
        """The review inherits the processor's any-word rule unchanged.

        'MOCK TEST' scores under 0.75 against each name token as a whole
        box; its words match. A review that left it amber while the run
        redacted it would misreport the run.
        """
        from deid_lab.redaction.ocr_pii import TextBox

        def load(name):
            return make_dataset(rows=32, cols=64,
                                patient_name="MOCK TEST^JOHN",
                                patient_id="PT001234")

        ocr = StubOCR(boxes=[
            TextBox(x=4, y=4, width=40, height=10, text="MOCK TEST"),
            TextBox(x=4, y=18, width=30, height=10, text="HR 72"),
        ])
        review = review_batch([a_group("a.dcm")], load, ocr, StubPII(),
                              samples_per_group=1, match_patient_tags=True)
        frame = review.groups[0].frames[0]

        assert [(a.text, a.pii_type) for a in frame.would_redact] == [
            ("MOCK TEST", "PATIENT_NAME")]
        assert [a.text for a in frame.left_on_image] == ["HR 72"]


class TestCandidateBoxes:
    def test_unclassified_regions_become_candidates(self):
        review = run([a_group("a.dcm")], samples_per_group=1)
        assert review.groups[0].candidates

    def test_they_can_be_turned_off(self):
        review = run([a_group("a.dcm")], samples_per_group=1,
                     propose_boxes=False)
        assert review.groups[0].candidates == []

    def test_classified_regions_are_not_proposed(self):
        """A box the classifier already catches needs no rule.

        Rules exist for what OCR read and nothing claimed.
        """
        review = run([a_group("a.dcm")], samples_per_group=1)
        rules = review.rules
        assert rules and all("coordinates" in r or "boxes" in r for r in rules)

    def test_a_box_with_no_text_is_not_proposed(self):
        """OCR returns empty regions; a rule drawn on one covers nothing.

        Caught by a mutation -- every stub box had text, so the guard was
        never exercised.
        """
        from conftest import TextBox

        blank = StubOCR(boxes=[
            TextBox(x=0, y=0, width=10, height=8, text="   "),
            TextBox(x=20, y=0, width=10, height=8, text=""),
        ])
        review = review_batch([a_group("a.dcm")], a_loader(),
                              blank, StubPII(), samples_per_group=1)

        assert review.groups[0].frames[0].annotations, "OCR did return boxes"
        assert review.groups[0].candidates == [], "but none is proposable"

    def test_a_group_with_nothing_unclassified_proposes_none(self):
        class AllPII(StubPII):
            def detect_pii(self, text):
                return "name"

        review = review_batch([a_group("a.dcm")], a_loader(),
                              StubOCR(), AllPII(), samples_per_group=1)
        assert review.groups[0].candidates == []


class TestRecords:
    def test_one_row_per_box(self):
        review = run([a_group("a.dcm")], samples_per_group=1)
        rows = list(review.records())
        assert len(rows) == len(review.groups[0].frames[0].annotations)

    def test_every_column_is_present(self):
        review = run([a_group("a.dcm")], samples_per_group=1)
        row = next(iter(review.records()))
        assert set(row) == set(CSV_COLUMNS)

    def test_the_verdict_separates_read_from_classified(self):
        """The distinction the whole report exists for."""
        review = run([a_group("a.dcm")], samples_per_group=1)
        verdicts = {r["verdict"] for r in review.records()}
        assert verdicts == {WOULD_REDACT, LEFT_ON_IMAGE}

    def test_the_box_count_matches(self):
        review = run([a_group("a.dcm"), a_group("b.dcm")], samples_per_group=1)
        assert review.boxes == len(list(review.records()))


class TestIterFrames:
    def _ds(self, frames):
        return make_dataset(rows=16, cols=16, frames=frames)

    def test_a_single_frame_file(self):
        out = list(iter_frames(self._ds(1), (0,)))
        assert len(out) == 1 and out[0][2] == 1

    def test_a_cine(self):
        out = list(iter_frames(self._ds(6), (0, 3)))
        assert [i for i, _f, _n in out] == [0, 3]
        assert all(n == 6 for _i, _f, n in out)

    def test_an_index_past_the_end_is_skipped_not_raised(self):
        """A sample across a layout meets single-frame files among cines."""
        assert [i for i, _f, _n in iter_frames(self._ds(2), (0, 9))] == [0]

    def test_every_index_past_the_end_yields_nothing(self):
        assert list(iter_frames(self._ds(2), (5, 9))) == []

    def test_rgb_is_not_mistaken_for_a_cine(self):
        ds = make_dataset(rows=16, cols=16, samples=3)
        out = list(iter_frames(ds, (0,)))
        assert out[0][2] == 1


# ───────────────────────────────────────────────────────────────────────────
class TestWriteReview:
    def _review(self):
        return run([a_group("a.dcm")], samples_per_group=1)

    def test_it_refuses_a_directory_inside_a_repository(self, tmp_path):
        """A render is a picture of a burned-in banner."""
        repo = tmp_path / "repo"
        (repo / ".git").mkdir(parents=True)

        with pytest.raises(OutputInsideRepositoryError):
            write_review(self._review(), repo / "out")

    def test_it_creates_nothing_when_it_refuses(self, tmp_path):
        repo = tmp_path / "repo"
        (repo / ".git").mkdir(parents=True)
        with pytest.raises(OutputInsideRepositoryError):
            write_review(self._review(), repo / "out")
        assert not (repo / "out").exists()

    def test_two_renders_per_frame(self, tmp_path):
        """Labelled and plain. Eighty-five boxes of labels cover the image."""
        written = write_review(self._review(), tmp_path / "out")
        pngs = sorted(p.name for p in (tmp_path / "out").rglob("*.png"))
        assert len(pngs) == 2
        assert any(n.endswith("_plain.png") for n in pngs)
        assert any(not n.endswith("_plain.png") for n in pngs)
        assert written["renders"]

    def test_the_csv_has_a_header_and_a_row_per_box(self, tmp_path):
        review = self._review()
        # The returned path, not a guessed one: a pass writes into its own
        # directory under the one the caller named.
        written = write_review(review, tmp_path / "out")
        lines = pathlib.Path(written["csv"]).read_text(
            encoding="utf-8").splitlines()
        assert lines[0] == ",".join(CSV_COLUMNS)
        assert len(lines) - 1 == review.boxes

    def test_candidate_rules_are_written(self, tmp_path):
        written = write_review(self._review(), tmp_path / "out")
        assert "rules" in written
        assert pathlib.Path(written["rules"]).exists()

    def test_no_rules_file_when_there_are_none(self, tmp_path):
        review = run([a_group("a.dcm")], samples_per_group=1,
                     propose_boxes=False)
        written = write_review(review, tmp_path / "out")
        assert "rules" not in written
        assert not list((tmp_path / "out").rglob("candidate_boxes.json"))

    def test_a_skipped_group_writes_no_renders(self, tmp_path):
        review = run([a_group("dicomdir", pixels=False)])
        write_review(review, tmp_path / "out")
        assert list((tmp_path / "out").rglob("*.png")) == []


class TestEachPassGetsItsOwnDirectory:
    """A second look must not overwrite the first.

    Triage gets a directory per pass rather than a filename prefix: nothing
    merges passes -- each is looked at on its own -- and a pass writes two
    renders per sampled frame under a directory per layout, so prefixing
    several hundred PNGs would be noise where the pass is the unit.
    """

    def _review(self):
        return run([a_group("a.dcm")], samples_per_group=1)

    def test_the_pass_directory_is_named_after_the_run(self, tmp_path):
        run_id = new_run_id()

        written = write_review(self._review(), tmp_path / "out",
                               run_id=run_id)

        assert pathlib.Path(written["renders"]).name == run_id
        assert pathlib.Path(written["csv"]).parent.name == run_id

    def test_a_run_id_is_generated_when_none_is_given(self, tmp_path):
        written = write_review(self._review(), tmp_path / "out")

        assert run_id_of(pathlib.Path(written["renders"]).name)

    def test_two_passes_do_not_overwrite_each_other(self, tmp_path):
        first = write_review(self._review(), tmp_path / "out",
                             run_id=new_run_id())
        second = write_review(self._review(), tmp_path / "out",
                              run_id=new_run_id())

        assert first["csv"] != second["csv"]
        assert len(list((tmp_path / "out").rglob("triage.csv"))) == 2
        assert len(list((tmp_path / "out").rglob("*.png"))) == 4

    def test_nothing_lands_directly_in_the_directory_the_caller_named(
            self, tmp_path):
        """Everything is one level down, or two passes collide again."""
        write_review(self._review(), tmp_path / "out")

        loose = [p.name for p in (tmp_path / "out").iterdir() if p.is_file()]
        assert loose == []

    def test_the_guard_still_runs_on_the_directory_the_caller_named(
            self, tmp_path):
        """⚠️ Checked before the pass directory is made inside it.

        Guarding the pass directory instead would be guarding a path that
        does not exist yet -- and ``refuse_if_in_git_repo`` walks upwards for
        ``.git``, so it would still be the parent that decides. Asserting it
        here keeps the ordering from being "simplified".
        """
        repo = tmp_path / "repo"
        (repo / ".git").mkdir(parents=True)

        with pytest.raises(OutputInsideRepositoryError):
            write_review(self._review(), repo / "out")

        assert not (repo / "out").exists(), (
            "nothing may be created before the guard has passed"
        )


class TestFormatReview:
    def test_it_reports_each_frame(self):
        text = format_review(run([a_group("a.dcm")], samples_per_group=1))
        assert "would redact" in text and "left on image" in text

    def test_it_says_which_category_to_read_first(self):
        """The report's value is the distinction, so it says so."""
        text = format_review(run([a_group("a.dcm")], samples_per_group=1))
        assert "AMBER" in text
        assert "OCR never read" in text

    def test_a_skipped_group_says_why(self):
        text = format_review(run([a_group("d", pixels=False)]))
        assert "skipped" in text and "no pixel data" in text

    def test_errors_are_shown(self):
        review = review_batch([a_group("bad.dcm")],
                              a_loader(fail_on=("bad.dcm",)),
                              StubOCR(), StubPII(), samples_per_group=1)
        assert "ERROR" in format_review(review)


class TestOnEvent:
    def test_a_driver_sees_the_pass_proceed(self):
        seen = []
        review_batch([a_group("a.dcm")], a_loader(), StubOCR(), StubPII(),
                     samples_per_group=1,
                     on_event=lambda kind, **kw: seen.append(kind))
        assert "group_start" in seen
        assert "frame_done" in seen
        assert seen[-1] == "done"

    def test_it_is_optional(self):
        review_batch([a_group("a.dcm")], a_loader(), StubOCR(), StubPII(),
                     samples_per_group=1)


class TestTheToolIsAThinDriver:
    """The point of 7h: the script keeps its config and loses its logic."""

    def _source(self):
        import pathlib
        return (pathlib.Path(__file__).resolve().parents[1]
                / "tools" / "inspect_batch.py").read_text(encoding="utf-8")

    def test_it_calls_the_facade(self):
        source = self._source()
        assert "review_batch(" in source
        assert "write_review(" in source

    def test_the_orchestration_is_gone_from_it(self):
        """The specific things that used to be inline, named individually."""
        source = self._source()
        for gone in ("csv.DictWriter", "extract_text_boxes",
                     "classify_boxes", "annotate_frame", "save_png",
                     "cluster_boxes", "rule_for_group"):
            assert gone not in source, f"{gone} is still in the script"
