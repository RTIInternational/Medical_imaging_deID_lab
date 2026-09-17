"""Specification: where a file's output lands (Phase 3c).

``BatchPipeline._process_single_file`` chooses the output location, and that
choice depends on the patient ID -- which is only knowable by opening the
file.  So the pipeline peeks the header, calls the same pure resolver the
processor uses, and places the output from the answer.

These tests are the end of the chain the pure module starts: they assert the
path a file is actually written to on disk, which is the thing the five
superseded implementations disagreed about.  Before 3c:

  * ``_replace_ids_in_path`` rewrote path components but had no access to the
    header, so it could not resolve a disagreement in the header's favour.
  * ``_upload_individual_files`` then ran a whole-string ``str.replace`` over
    the already-rewritten path, rewriting matches inside unrelated components
    and chaining through a table whose values are also keys.
"""
from __future__ import annotations

import os

import pydicom
import pytest
from conftest import dataset_bytes, make_dataset

from deid_lab.pipeline.batch import BatchPipeline

RECIPE = "FORMAT dicom\n\nBLANK InstitutionName\n"
TABLE = "patient_id,blinded_id\nPT001234,BLIND_0001\nPT009999,BLIND_0002\n"


@pytest.fixture
def workspace(tmp_path):
    """A recipe, a lookup table, an input root and an output root."""
    (tmp_path / "recipe.dicom").write_text(RECIPE, encoding="utf-8")
    (tmp_path / "table.csv").write_text(TABLE, encoding="utf-8")
    (tmp_path / "in").mkdir()
    (tmp_path / "out").mkdir()
    return tmp_path


def build_pipeline(workspace, *, table=True, **kwargs):
    return BatchPipeline(
        recipe_path=str(workspace / "recipe.dicom"),
        enable_ocr=False,
        lookup_table=str(workspace / "table.csv") if table else None,
        **kwargs,
    )


def put(workspace, relative, **dataset_kwargs):
    """Write a DICOM at *relative* under the input root."""
    path = workspace / "in" / relative
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(dataset_bytes(make_dataset(**dataset_kwargs)))
    return str(path)


def run(pipeline, workspace, path):
    return pipeline._process_single_file(
        path, str(workspace / "in"), str(workspace / "out")
    )


def written(workspace):
    """Every output file, as forward-slash paths relative to the output root."""
    root = workspace / "out"
    return sorted(
        os.path.relpath(os.path.join(base, name), root).replace(os.sep, "/")
        for base, _dirs, files in os.walk(root)
        for name in files
    )


class TestPathRewriting:
    def test_a_matching_folder_is_rewritten(self, workspace):
        pipeline = build_pipeline(workspace, replace_path_ids=True)
        path = put(workspace, "PT001234/Visit_1/img.dcm", patient_id="PT001234")

        audit = run(pipeline, workspace, path)

        assert audit.success is True
        assert written(workspace) == ["BLIND_0001/Visit_1/img.dcm"]

    def test_the_header_inside_matches_the_folder_it_landed_in(self, workspace):
        """The peek and the processor have to agree, or these diverge."""
        pipeline = build_pipeline(workspace, replace_path_ids=True)
        path = put(workspace, "PT001234/img.dcm", patient_id="PT001234")

        run(pipeline, workspace, path)

        out = workspace / "out" / "BLIND_0001" / "img.dcm"
        assert out.exists()
        assert pydicom.dcmread(str(out), force=True).PatientID == "BLIND_0001"

    def test_component_boundaries_are_respected(self, workspace):
        """The naive str.replace produced Visit_BLIND_0001 and IMBLIND_0001."""
        (workspace / "table.csv").write_text(
            "patient_id,blinded_id\n21,BLIND_0001\n", encoding="utf-8")
        pipeline = build_pipeline(workspace, replace_path_ids=True)
        path = put(workspace, "21/Visit_21/IM21.dcm", patient_id="21")

        run(pipeline, workspace, path)

        assert written(workspace) == ["BLIND_0001/Visit_21/IM21.dcm"]

    def test_a_table_whose_values_are_keys_takes_one_hop(self, workspace):
        """Applied twice, 21 -> BLIND_0001 -> CHAINED. It must be applied once."""
        (workspace / "table.csv").write_text(
            "patient_id,blinded_id\n21,BLIND_0001\nBLIND_0001,CHAINED\n",
            encoding="utf-8")
        pipeline = build_pipeline(workspace, replace_path_ids=True)
        path = put(workspace, "21/img.dcm", patient_id="21")

        run(pipeline, workspace, path)

        assert written(workspace) == ["BLIND_0001/img.dcm"]

    def test_an_unmatched_folder_is_left_alone(self, workspace):
        pipeline = build_pipeline(workspace, replace_path_ids=True)
        path = put(workspace, "PT777777/img.dcm", patient_id="PT777777")

        run(pipeline, workspace, path)

        assert written(workspace) == ["PT777777/img.dcm"]


class TestTheFlagsGovernTheOutputPath:
    """Decision A at the surface that writes files."""

    def test_the_path_is_untouched_when_only_the_header_flag_is_set(
        self, workspace
    ):
        """A matching folder, a matching header, and no path rewriting asked for."""
        pipeline = build_pipeline(
            workspace, replace_header_ids=True, replace_path_ids=False)
        path = put(workspace, "PT001234/Visit_1/img.dcm", patient_id="PT001234")

        run(pipeline, workspace, path)

        assert written(workspace) == ["PT001234/Visit_1/img.dcm"], (
            "the folder keeps the original ID"
        )
        out = workspace / "out" / "PT001234" / "Visit_1" / "img.dcm"
        assert pydicom.dcmread(str(out), force=True).PatientID == "BLIND_0001", (
            "while the header inside is blinded"
        )

    def test_the_header_is_untouched_when_only_the_path_flag_is_set(
        self, workspace
    ):
        pipeline = build_pipeline(
            workspace, replace_header_ids=False, replace_path_ids=True)
        path = put(workspace, "PT001234/img.dcm", patient_id="PT001234")

        run(pipeline, workspace, path)

        assert written(workspace) == ["BLIND_0001/img.dcm"]
        out = workspace / "out" / "BLIND_0001" / "img.dcm"
        assert pydicom.dcmread(str(out), force=True).PatientID == "PT001234"

    def test_cohort_filter_only_touches_neither(self, workspace):
        pipeline = build_pipeline(
            workspace, replace_header_ids=False, replace_path_ids=False)
        path = put(workspace, "PT001234/img.dcm", patient_id="PT001234")

        run(pipeline, workspace, path)

        assert written(workspace) == ["PT001234/img.dcm"]
        out = workspace / "out" / "PT001234" / "img.dcm"
        assert pydicom.dcmread(str(out), force=True).PatientID == "PT001234"


class TestHeaderWinsOverPath:
    """What the two modules could not do while they never spoke."""

    def test_a_conflict_lands_under_the_headers_blinded_id(self, workspace):
        """Rule 3. The folder said PT009999; the header says PT001234.

        The old path rewriter would have mapped the folder through its *own*
        key, filing the file under BLIND_0002 while its header read
        BLIND_0001 -- one patient's folder holding another's data.
        """
        pipeline = build_pipeline(workspace, replace_path_ids=True)
        path = put(workspace, "PT009999/Visit_1/img.dcm", patient_id="PT001234")

        audit = run(pipeline, workspace, path)

        assert audit.success is True, "recorded, not skipped"
        assert written(workspace) == ["BLIND_0001/Visit_1/img.dcm"]
        assert "BLIND_0002" not in str(written(workspace))

    def test_an_unmatched_header_over_a_matched_folder_writes_nothing(
        self, workspace
    ):
        """Rule 5, at the surface that would have created the folder."""
        pipeline = build_pipeline(
            workspace, replace_path_ids=True, skip_unmatched=False)
        path = put(workspace, "PT001234/Visit_1/img.dcm", patient_id="PT777777")

        audit = run(pipeline, workspace, path)

        assert audit.success is False
        assert written(workspace) == []

    def test_the_folder_supplies_the_id_when_the_header_has_none(self, workspace):
        """Rule 6. The path is rewritten; the header stays empty."""
        pipeline = build_pipeline(workspace, replace_path_ids=True)
        path = put(workspace, "PT001234/img.dcm", patient_id=None,
                   patient_name=None)

        audit = run(pipeline, workspace, path)

        assert audit.success is True
        assert written(workspace) == ["BLIND_0001/img.dcm"]


class TestSkippedFilesLeaveNothingBehind:
    """Including no directory, now that whole-run skips are possible."""

    def test_no_output_tree_is_created_for_a_skipped_file(self, workspace):
        pipeline = build_pipeline(workspace, skip_unmatched=True)
        path = put(workspace, "PT777777/Visit_1/img.dcm",
                   patient_id="PT777777")

        audit = run(pipeline, workspace, path)

        assert audit.success is False
        assert written(workspace) == []
        assert not (workspace / "out" / "PT777777").exists(), (
            "an empty folder tree makes a no-op run look like a successful one"
        )

    def test_a_processed_file_still_gets_its_directory(self, workspace):
        """The complement: the makedirs gate must not break the normal path."""
        pipeline = build_pipeline(workspace, skip_unmatched=True)
        path = put(workspace, "PT001234/Visit_1/img.dcm",
                   patient_id="PT001234")

        audit = run(pipeline, workspace, path)

        assert audit.success is True
        assert written(workspace) == ["PT001234/Visit_1/img.dcm"]


class TestPeek:
    def test_reads_the_patient_id_without_decoding_pixels(self, workspace):
        path = put(workspace, "a/img.dcm", patient_id="PT001234", frames=8)
        assert BatchPipeline._peek_patient_id(path) == "PT001234"

    def test_returns_none_for_an_absent_id(self, workspace):
        path = put(workspace, "a/img.dcm", patient_id=None, patient_name=None)
        assert BatchPipeline._peek_patient_id(path) is None

    def test_returns_none_for_an_unreadable_file(self, workspace):
        path = workspace / "in" / "broken.dcm"
        path.write_bytes(b"\x00" * 64)
        assert BatchPipeline._peek_patient_id(str(path)) is None

    def test_an_unreadable_file_is_still_reported_by_the_processor(
        self, workspace
    ):
        """The peek failing must not swallow the real error."""
        pipeline = build_pipeline(workspace, table=False)
        path = workspace / "in" / "broken.dcm"
        path.write_bytes(b"\x00" * 64)

        audit = run(pipeline, workspace, str(path))

        assert audit.success is False
        assert audit.errors, "the processor reports what the peek declined to"


class TestWithoutALookupTable:
    def test_paths_are_untouched(self, workspace):
        pipeline = build_pipeline(workspace, table=False, replace_path_ids=True)
        path = put(workspace, "PT001234/img.dcm", patient_id="PT001234")

        audit = run(pipeline, workspace, path)

        assert audit.success is True
        assert written(workspace) == ["PT001234/img.dcm"]

    def test_nothing_is_written_when_skip_unmatched_is_set(self, workspace):
        """Rule 0 at the pipeline: the whole run is a no-op, loudly."""
        pipeline = build_pipeline(workspace, table=False, skip_unmatched=True)
        path = put(workspace, "PT001234/img.dcm", patient_id="PT001234")

        audit = run(pipeline, workspace, path)

        assert audit.success is False
        assert written(workspace) == []


class TestTheProcessorResolvesTheSamePathThePipelineDid:
    """Why ``source_path`` is handed down rather than left to default.

    The processor's fallback is its own ``input_path``, which is absolute.
    Components *above* the input root are then in scope for ID detection, and
    a root that happens to be named after a lookup-table key makes the
    processor resolve a different patient than the pipeline did.
    """

    def test_a_root_named_after_a_table_key_does_not_create_a_conflict(
        self, workspace
    ):
        root = workspace / "in" / "PT001234"          # a table key, as a folder
        path = root / "PT009999" / "img.dcm"
        path.parent.mkdir(parents=True)
        path.write_bytes(dataset_bytes(make_dataset(patient_id="PT009999")))

        pipeline = build_pipeline(workspace, replace_path_ids=True)
        audit = pipeline._process_single_file(
            str(path), str(root), str(workspace / "out")
        )

        assert audit.success is True
        assert audit.errors == [], (
            "the header and the path agree on PT009999; a conflict here means "
            "the processor resolved against the absolute path and found "
            "PT001234 above the input root"
        )
        assert written(workspace) == ["BLIND_0002/img.dcm"]


class TestTheArchiveUploaderDoesNotRewriteAgain:
    """The double application: 3c's other half.

    ``_process_single_file`` writes the rewritten tree, and the uploader then
    walked that tree and ran a whole-string ``str.replace`` over each path a
    second time.  Composed, ``21/Visit_21/IM21.dcm`` came out as
    ``BLIND_0001/Visit_BLIND_0001/IMBLIND_0001.dcm``, and a table whose values
    are also keys chained through both hops.

    Driven with stubs rather than moto: the question is which keys the
    uploader builds, not whether boto3 works.
    """

    class FakeS3:
        def __init__(self):
            self.keys = []
            self.s3_client = self

        @staticmethod
        def parse_s3_uri(uri):
            bucket, _, prefix = uri.removeprefix("s3://").partition("/")
            return bucket, prefix

        def upload_file(self, local, bucket, key):
            self.keys.append(key)

    def upload(self, workspace, pipeline, tree):
        """Lay out an already-processed output tree and upload it."""
        from deid_lab.pipeline.batch import ParallelS3Pipeline

        for relative in tree:
            path = workspace / "processed" / relative
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(b"processed")

        job = ParallelS3Pipeline.__new__(ParallelS3Pipeline)
        job.pipeline = pipeline
        job._s3 = self.FakeS3()
        job._upload_individual_files(
            str(workspace / "processed"), "s3://bucket/out/", "archive.zip", "",
        )
        return sorted(job._s3.keys)

    def test_an_already_rewritten_tree_is_uploaded_verbatim(self, workspace):
        (workspace / "table.csv").write_text(
            "patient_id,blinded_id\n21,BLIND_0001\n", encoding="utf-8")
        pipeline = build_pipeline(workspace, replace_path_ids=True)

        keys = self.upload(workspace, pipeline, ["BLIND_0001/Visit_21/IM21.dcm"])

        assert keys == ["out/archive/BLIND_0001/Visit_21/IM21.dcm"], (
            "Visit_21 and IM21 must survive -- they are not patient folders"
        )

    def test_a_chaining_table_does_not_take_a_second_hop(self, workspace):
        (workspace / "table.csv").write_text(
            "patient_id,blinded_id\n21,BLIND_0001\nBLIND_0001,CHAINED\n",
            encoding="utf-8")
        pipeline = build_pipeline(workspace, replace_path_ids=True)

        keys = self.upload(workspace, pipeline, ["BLIND_0001/img.dcm"])

        assert keys == ["out/archive/BLIND_0001/img.dcm"]

    def test_an_unrewritten_tree_is_also_left_alone(self, workspace):
        """With replace_path_ids off, the uploader must not rewrite for it."""
        pipeline = build_pipeline(workspace, replace_path_ids=False)

        keys = self.upload(workspace, pipeline, ["PT001234/img.dcm"])

        assert keys == ["out/archive/PT001234/img.dcm"]


class TestTheArchiveFlowRewritesOnce:
    """``ArchiveHandler.process_archive`` no longer renames the output tree.

    Its Step 3 walked ``temp_process_dir`` -- the tree ``run_job`` had just
    written -- and renamed directories matching a table key.  Since
    ``_process_single_file`` already wrote the rewritten path, that was a
    second application, and the weaker one: exact directory-name matches only,
    no fuzzy matching, and no access to the header, so it could not file a
    conflicting patient under the header's blinded ID.
    """

    def archive_of(self, workspace, tree):
        import zipfile

        path = workspace / "input.zip"
        with zipfile.ZipFile(path, "w") as zf:
            for relative, kwargs in tree.items():
                zf.writestr(relative, dataset_bytes(make_dataset(**kwargs)))
        return str(path)

    def run_archive(self, workspace, pipeline, archive):
        """Run the job and return the output archive's member names.

        ``preserve_archive_format`` is on by default, so an archive input
        produces an archive output -- at ``output_dir`` itself, as a file.
        """
        import zipfile

        out = workspace / "out" / "result"
        job = pipeline.run_job(input_dir=archive, output_dir=str(out),
                               audit_dir=str(workspace / "audit"))
        assert job.status == "completed", job.errors
        assert zipfile.is_zipfile(out), f"{out} is not the output archive"
        return sorted(zipfile.ZipFile(out).namelist())

    def test_a_matching_folder_is_rewritten_exactly_once(self, workspace):
        """A chaining table is the probe: two hops would give CHAINED."""
        (workspace / "table.csv").write_text(
            "patient_id,blinded_id\n21,BLIND_0001\nBLIND_0001,CHAINED\n",
            encoding="utf-8")
        pipeline = build_pipeline(workspace, replace_path_ids=True)
        archive = self.archive_of(
            workspace, {"21/Visit_21/IM21.dcm": dict(patient_id="21")})

        assert self.run_archive(workspace, pipeline, archive) == [
            "BLIND_0001/Visit_21/IM21.dcm"
        ], "one hop, and only the patient folder"

    def test_the_folder_is_left_alone_when_path_rewriting_is_off(self, workspace):
        pipeline = build_pipeline(workspace, replace_path_ids=False)
        archive = self.archive_of(
            workspace, {"PT001234/Visit_1/img.dcm": dict(patient_id="PT001234")})

        assert self.run_archive(workspace, pipeline, archive) == [
            "PT001234/Visit_1/img.dcm"
        ]

    def test_process_archive_no_longer_accepts_the_retired_arguments(self):
        """Removed rather than ignored: a caller passing them should hear about it."""
        import inspect

        from deid_lab.pipeline.archive_handler import ArchiveHandler

        params = inspect.signature(ArchiveHandler.process_archive).parameters
        assert "replace_path_ids" not in params
        assert "lookup_table_dict" not in params
        assert not hasattr(ArchiveHandler, "_replace_ids_in_directory")


class TestResolutionIsRecordedAndChecked:
    """Phase 3e: the decision reaches the audit, and the two agree."""

    def test_the_rule_is_recorded_for_a_processed_file(self, workspace):
        pipeline = build_pipeline(workspace, replace_path_ids=True)
        path = put(workspace, "PT009999/img.dcm", patient_id="PT001234")

        audit = run(pipeline, workspace, path)

        assert audit.id_resolution["rule"] == "CONFLICT_HEADER_WINS"
        assert audit.id_resolution["header_id"] == "PT001234"
        assert audit.id_resolution["path_id"] == "PT009999"
        assert audit.id_resolution["replacement"] == "BLIND_0001"
        assert audit.id_resolution["conflict"] is True

    def test_the_rule_is_recorded_for_a_skipped_file(self, workspace):
        pipeline = build_pipeline(workspace, skip_unmatched=True)
        path = put(workspace, "Visit_1/img.dcm", patient_id=None,
                   patient_name=None)

        audit = run(pipeline, workspace, path)

        assert audit.success is False
        assert audit.id_resolution["rule"] == "UNIDENTIFIABLE"
        assert audit.id_resolution["skipped"] is True

    def test_the_peek_and_the_processor_normally_agree(self, workspace, caplog):
        pipeline = build_pipeline(workspace, replace_path_ids=True)
        path = put(workspace, "PT001234/img.dcm", patient_id="PT001234")

        with caplog.at_level("WARNING", logger="deid_lab"):
            run(pipeline, workspace, path)

        assert "ID resolution disagreed" not in caplog.text

    def test_a_disagreement_is_reported(self, workspace, caplog, monkeypatch):
        """Only reachable when the peek fails on a header the processor reads.

        Forced here, because a file that defeats the peek and not the full read
        is hard to construct -- but the branch is the one thing standing
        between a silent mismatch and a log line, so it is worth exercising.
        """
        pipeline = build_pipeline(workspace, replace_path_ids=True)
        path = put(workspace, "PT001234/img.dcm", patient_id="PT001234")
        monkeypatch.setattr(BatchPipeline, "_peek_patient_id",
                            staticmethod(lambda _p: None))

        with caplog.at_level("WARNING", logger="deid_lab"):
            audit = run(pipeline, workspace, path)

        assert "ID resolution disagreed" in caplog.text
        assert "PATH_ONLY" in caplog.text, "what placed the output"
        assert "HEADER_AND_PATH" in caplog.text, "what blinded the header"
        assert audit.success is True, "reported, not failed"
