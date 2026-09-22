"""The detection CSV: one schema, one row builder, three writers (Phase 5f).

``batch._append_audit_to_csv``, ``batch._export_detected_pii`` and
``runner.export.export_csv`` each held byte-identical copies of the ten-column
``fieldnames`` list and of the row-building loop. 5f merged both.

**It did not merge the writers**, and that is the point worth testing. They
differ in where records come from -- one audit, a JSONL file, a list of audits
-- and, critically, in header behaviour: the appending writer writes a header
only when the file does not yet exist, while the other two truncate and always
write one. Measured pairwise the three are 10%, 5% and 41% alike as functions.
Collapsing them behind a mode flag would mean a run either interleaves headers
into its own data or truncates every file processed before it.
"""
from __future__ import annotations

import ast
import csv
import json
import pathlib

import pytest

from deid_lab.pipeline.batch import BatchPipeline
from deid_lab.processors.detections import (
    DETECTION_FIELDNAMES,
    detection_rows,
)
from deid_lab.runner.export import export_csv
from deid_lab.types import FileAuditLog

PII = [
    {"text": "05 NOV 03", "pii_type": "DATE_TEXT", "frame": 0,
     "x": 1, "y": 2, "width": 3, "height": 4},
]
TEXT = [
    {"text": "05 NOV 03", "pii_type": "DATE_TEXT", "is_pii": True, "frame": 0,
     "x": 1, "y": 2, "width": 3, "height": 4},
    {"text": "HR 72", "pii_type": None, "is_pii": False, "frame": 1,
     "x": 9, "y": 8, "width": 7, "height": 6},
]


def audit(path="/data/p/f.dcm", pii=None, text=None):
    a = FileAuditLog(file_path=path, file_type="dicom", input_hash="0")
    a.detected_pii = list(pii or [])
    a.detected_text = list(text or [])
    return a


def read(path):
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.reader(f))


# ───────────────────────────────────────────────────────────────────────────
# The schema
# ───────────────────────────────────────────────────────────────────────────
class TestTheSchema:
    def test_the_ten_columns_in_this_exact_order(self):
        """Frozen API. ``process_dicom_bytes`` appends to this file as a side
        effect, so a column moving changes a file mid-run."""
        assert DETECTION_FIELDNAMES == [
            "filename", "filepath", "frame", "is_pii",
            "pii_type", "detected_text", "x", "y", "width", "height",
        ]

    def test_every_row_has_exactly_those_keys(self):
        rows = detection_rows(
            filename="f.dcm", filepath="/data/f.dcm",
            detected_text=TEXT, detected_pii=PII, include_all_text=True,
        )

        assert rows
        for row in rows:
            assert list(row) == DETECTION_FIELDNAMES

    def test_no_writer_declares_its_own_fieldnames(self):
        """A fourth copy would drift silently; this is what stops one.

        Counted in the source across both modules, because the failure is a
        *reintroduced literal*, which behaves identically until it does not.
        """
        from deid_lab.pipeline import batch
        from deid_lab.runner import export

        offenders = []
        for module in (batch, export):
            tree = ast.parse(
                pathlib.Path(module.__file__).read_text(encoding="utf-8"))
            for node in ast.walk(tree):
                if isinstance(node, ast.List):
                    values = [e.value for e in node.elts
                              if isinstance(e, ast.Constant)]
                    if "filename" in values and "detected_text" in values:
                        offenders.append(
                            f"{pathlib.Path(module.__file__).name}:{node.lineno}")

        assert offenders == [], f"a copy of the schema came back: {offenders}"


# ───────────────────────────────────────────────────────────────────────────
# The row builder
# ───────────────────────────────────────────────────────────────────────────
class TestDetectionRows:
    def test_all_text_exports_every_box_with_is_pii_distinguishing_them(self):
        rows = detection_rows(
            filename="f.dcm", filepath="/data/f.dcm",
            detected_text=TEXT, detected_pii=PII, include_all_text=True,
        )

        assert [r["detected_text"] for r in rows] == ["05 NOV 03", "HR 72"]
        assert [r["is_pii"] for r in rows] == [True, False]

    def test_a_text_row_in_full(self):
        """Every column, not just the distinguishing ones.

        The first version of this file asserted ``detected_text`` and
        ``is_pii`` for the text branch and left its shared columns alone.
        Three mutations survived on exactly that gap: pinning ``frame`` to 0,
        swapping ``filename`` with ``filepath``, and flipping the ``is_pii``
        default. The writers-agree test could not catch them either -- it
        compares three writers that were all mutated the same way.
        """
        rows = detection_rows(
            filename="f.dcm", filepath="/data/p/f.dcm",
            detected_text=TEXT, detected_pii=None, include_all_text=True,
        )

        assert rows[1] == {
            "filename": "f.dcm",
            "filepath": "/data/p/f.dcm",
            "frame": 1,
            "is_pii": False,
            "pii_type": "",
            "detected_text": "HR 72",
            "x": 9, "y": 8, "width": 7, "height": 6,
        }

    def test_a_pii_row_in_full(self):
        rows = detection_rows(
            filename="f.dcm", filepath="/data/p/f.dcm",
            detected_text=None, detected_pii=PII, include_all_text=False,
        )

        assert rows[0] == {
            "filename": "f.dcm",
            "filepath": "/data/p/f.dcm",
            "frame": 0,
            "is_pii": True,
            "pii_type": "DATE_TEXT",
            "detected_text": "05 NOV 03",
            "x": 1, "y": 2, "width": 3, "height": 4,
        }

    def test_a_text_entry_missing_is_pii_is_not_assumed_to_be_pii(self):
        """The default is ``False``. Reaching it means a malformed or legacy
        entry, and guessing "PII" there overstates what was detected."""
        rows = detection_rows(
            filename="f.dcm", filepath="/data/f.dcm",
            detected_text=[{"text": "x", "frame": 3}],
            detected_pii=None, include_all_text=True,
        )

        assert rows[0]["is_pii"] is False
        assert rows[0]["frame"] == 3

    def test_pii_only_exports_the_pii_and_marks_it_all_pii(self):
        rows = detection_rows(
            filename="f.dcm", filepath="/data/f.dcm",
            detected_text=TEXT, detected_pii=PII, include_all_text=False,
        )

        assert len(rows) == 1
        assert rows[0]["is_pii"] is True

    def test_all_text_falls_through_to_pii_when_no_text_was_recorded(self):
        """The ``elif``, not an ``else``.

        ``detect_all_text`` on but nothing in ``detected_text`` must still
        export the PII -- otherwise turning the flag on silently empties the
        report for every file that recorded PII the old way.
        """
        rows = detection_rows(
            filename="f.dcm", filepath="/data/f.dcm",
            detected_text=[], detected_pii=PII, include_all_text=True,
        )

        assert len(rows) == 1
        assert rows[0]["pii_type"] == "DATE_TEXT"

    def test_a_non_pii_box_gets_an_empty_pii_type_not_none(self):
        """``or ""`` rather than a ``get`` default: the key *is* present and
        None for a non-PII box, so a default would never fire."""
        rows = detection_rows(
            filename="f.dcm", filepath="/data/f.dcm",
            detected_text=TEXT, detected_pii=None, include_all_text=True,
        )

        assert rows[1]["pii_type"] == ""

    def test_an_unlabelled_pii_box_is_recorded_as_unknown(self):
        """It was classified as PII; the detector just did not name a type.
        Blank would read as "not PII", which is the opposite."""
        rows = detection_rows(
            filename="f.dcm", filepath="/data/f.dcm", detected_text=None,
            detected_pii=[{"text": "x", "frame": 0}], include_all_text=False,
        )

        assert rows[0]["pii_type"] == "unknown"
        assert rows[0]["is_pii"] is True

    def test_nothing_detected_means_no_rows(self):
        assert detection_rows(
            filename="f.dcm", filepath="/data/f.dcm",
            detected_text=None, detected_pii=None, include_all_text=True,
        ) == []


# ───────────────────────────────────────────────────────────────────────────
# Header behaviour, which is why the writers stayed separate
# ───────────────────────────────────────────────────────────────────────────
class TestHeaders:
    def test_the_appending_writer_writes_one_header_for_a_whole_run(
        self, tmp_path
    ):
        """Three files, one header. This is the behaviour a merged writer
        would have destroyed."""
        out = tmp_path / "detections.csv"
        pipeline = BatchPipeline.__new__(BatchPipeline)
        pipeline.detect_all_text = False
        pipeline.pii_output_file = str(out)

        for index in range(3):
            pipeline._append_audit_to_csv(audit(f"/data/f{index}.dcm", PII))

        rows = read(out)
        assert rows[0] == DETECTION_FIELDNAMES
        assert len(rows) == 4, "expected one header and three data rows"
        assert [r[0] for r in rows[1:]] == ["f0.dcm", "f1.dcm", "f2.dcm"]

    def test_the_appending_writer_creates_nothing_when_there_is_nothing(
        self, tmp_path
    ):
        out = tmp_path / "detections.csv"
        pipeline = BatchPipeline.__new__(BatchPipeline)
        pipeline.detect_all_text = False
        pipeline.pii_output_file = str(out)

        pipeline._append_audit_to_csv(audit())

        assert not out.exists()

    def test_export_csv_truncates_and_always_writes_a_header(self, tmp_path):
        out = tmp_path / "out.csv"

        export_csv([audit("/data/a.dcm", PII)], str(out), False)
        first = read(out)
        export_csv([audit("/data/b.dcm", PII)], str(out), False)
        second = read(out)

        assert first[0] == second[0] == DETECTION_FIELDNAMES
        assert len(second) == 2, "the previous run's rows should be gone"
        assert second[1][0] == "b.dcm"


# ───────────────────────────────────────────────────────────────────────────
# All three agree on the columns
# ───────────────────────────────────────────────────────────────────────────
class TestTheThreeWritersAgree:
    def test_same_header_from_every_writer(self, tmp_path):
        appended = tmp_path / "a.csv"
        pipeline = BatchPipeline.__new__(BatchPipeline)
        pipeline.detect_all_text = False
        pipeline.pii_output_file = str(appended)
        pipeline._append_audit_to_csv(audit("/data/f.dcm", PII))

        exported = tmp_path / "b.csv"
        export_csv([audit("/data/f.dcm", PII)], str(exported), False)

        audit_dir = tmp_path / "audits"
        audit_dir.mkdir()
        (audit_dir / "audit.jsonl").write_text(
            json.dumps({"file_path": "/data/f.dcm", "detected_pii": PII}) + "\n",
            encoding="utf-8")
        from_jsonl = tmp_path / "c.csv"
        BatchPipeline.__new__(BatchPipeline)._export_detected_pii(
            str(audit_dir), str(from_jsonl), include_all_text=False)

        headers = [read(p)[0] for p in (appended, exported, from_jsonl)]
        assert headers == [DETECTION_FIELDNAMES] * 3

    @pytest.mark.parametrize("all_text", [False, True])
    def test_same_rows_from_every_writer_for_the_same_detections(
        self, tmp_path, all_text
    ):
        """The one property that would break if a builder copy came back."""
        source = audit("/data/f.dcm", PII, TEXT)

        appended = tmp_path / "a.csv"
        pipeline = BatchPipeline.__new__(BatchPipeline)
        pipeline.detect_all_text = all_text
        pipeline.pii_output_file = str(appended)
        pipeline._append_audit_to_csv(source)

        exported = tmp_path / "b.csv"
        export_csv([source], str(exported), all_text)

        audit_dir = tmp_path / "audits"
        audit_dir.mkdir()
        (audit_dir / "audit.jsonl").write_text(
            json.dumps({"file_path": "/data/f.dcm",
                        "detected_pii": PII, "detected_text": TEXT}) + "\n",
            encoding="utf-8")
        from_jsonl = tmp_path / "c.csv"
        BatchPipeline.__new__(BatchPipeline)._export_detected_pii(
            str(audit_dir), str(from_jsonl), include_all_text=all_text)

        bodies = [read(p) for p in (appended, exported, from_jsonl)]
        assert bodies[0] == bodies[1] == bodies[2]
