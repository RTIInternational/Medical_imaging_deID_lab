"""Phase 0b -- the discovery and output-key contract.

Two kinds of test live here, and the distinction matters:

**Characterisation** (green) pins what the library does today, so Phase 4's
runner can be shown to preserve it.

**Specification** (``xfail(strict=True)``) states behaviour the *notebook* has
and the backend does not. These are the contract Phase 4 must satisfy. Marking
them strict is deliberate: when the functionality lands they stop failing, the
strict marker turns that into a suite failure, and the marker has to be removed.
A self-enforcing TODO rather than a comment nobody reads.

The notebook-only functionality being preserved here:

  * S3 magic-byte probing of extension-less keys via range requests.  The
    backend has no S3-aware detection at all -- ``is_dicom_file`` needs a
    local path.
  * Prefix-relative output keys.  The notebook computes
    ``key[len(input_prefix):]`` and rebuilds the tree under the output prefix;
    the CLI uses ``basename`` and flattens everything into one folder.
  * Lookup-table ID substitution in the output path.
  * ``unknown_keys`` accounting, so files skipped as non-DICOM are reported
    rather than silently dropped.
"""
from __future__ import annotations

import os

import boto3
import pytest
from moto import mock_aws

from conftest import dataset_bytes, make_dataset
from deid_lab import cli
from deid_lab.pipeline.batch import BatchPipeline
from deid_lab.types import FileAuditLog
from deid_lab.utils.dicom_detection import DICOM_EXTENSIONS, has_dicom_magic, is_dicom_file

BUCKET = "test-bucket"
REGION = "us-east-1"


# ───────────────────────────────────────────────────────────────────────────
# Fixtures
# ───────────────────────────────────────────────────────────────────────────
def dicom_bytes() -> bytes:
    """A small but genuine Part 10 DICOM: preamble + DICM at offset 128."""
    return dataset_bytes(make_dataset(rows=8, cols=8))


class StubPipeline:
    """Stands in for BatchPipeline: records calls, returns canned output."""

    def __init__(self, lookup_table_dict=None, replace_path_ids=False):
        self.calls: list[tuple[str, int]] = []
        self.source_paths: list[str | None] = []
        self.lookup_table_dict = lookup_table_dict or {}
        self.replace_path_ids = replace_path_ids

    def process_dicom_bytes(self, data, file_label, output_path=None, *,
                            source_path=None):
        self.calls.append((file_label, len(data)))
        self.source_paths.append(source_path)
        audit = FileAuditLog(
            file_path=file_label, file_type="dicom", input_hash="stub",
        )
        return audit, b"REDACTED-" + file_label.encode()


def test_stub_pipeline_matches_the_real_signature():
    """The stub is only useful while it accepts what the real one accepts.

    Extending ``process_dicom_bytes`` with ``source_path`` in Phase 3d broke
    three tests here in a way that looked like a discovery bug: the CLI passed
    an argument the stub refused, the TypeError was absorbed into a failed
    audit, and the assertion that failed was "nothing was written".
    """
    import inspect

    from deid_lab.pipeline.batch import BatchPipeline

    real = inspect.signature(BatchPipeline.process_dicom_bytes).parameters
    stub = inspect.signature(StubPipeline.process_dicom_bytes).parameters
    assert set(real) - {"self"} == set(stub) - {"self"}


@pytest.fixture(scope="module")
def _mocked_aws():
    """Start moto once for the module.

    Entering ``mock_aws()`` costs 1-4 s because botocore loads its service
    models, and paying that per test dominated the suite runtime. Isolation is
    preserved by the ``s3`` fixture below, which recreates the bucket for each
    test.
    """
    with mock_aws():
        yield


@pytest.fixture
def s3(_mocked_aws):
    """A mocked S3 client with an empty bucket, fresh for every test."""
    client = boto3.client("s3", region_name=REGION)

    # Drop anything a previous test left behind. delete_objects takes at most
    # 1000 keys per call, so the pagination test needs more than one round.
    paginator = client.get_paginator("list_objects_v2")
    try:
        for page in paginator.paginate(Bucket=BUCKET):
            keys = [{"Key": o["Key"]} for o in page.get("Contents", [])]
            if keys:
                client.delete_objects(Bucket=BUCKET, Delete={"Objects": keys})
        client.delete_bucket(Bucket=BUCKET)
    except client.exceptions.NoSuchBucket:
        pass

    client.create_bucket(Bucket=BUCKET)
    yield client


def put(client, key, body=b"x"):
    client.put_object(Bucket=BUCKET, Key=key, Body=body)


# ───────────────────────────────────────────────────────────────────────────
class TestDicomDetectionContract:
    """The shared detector. Correct in itself -- the bug is at its call sites."""

    def test_recognised_extensions(self):
        assert DICOM_EXTENSIONS == {".dcm", ".dicom", ".ima"}
        for name in ("a.dcm", "a.DCM", "study.dicom", "img.ima"):
            assert is_dicom_file(name, probe_content=False) is True

    def test_uid_style_filename(self):
        assert is_dicom_file("1.2.840.113619.2.55.3.604", probe_content=False) is True
        assert is_dicom_file("1.2.840", probe_content=False) is True

    def test_plain_name_without_probe_is_rejected(self):
        """IMG00412123 -- the dominant form in this data -- needs the probe."""
        assert is_dicom_file("IMG00412123", probe_content=False) is False
        assert is_dicom_file("readme.txt", probe_content=False) is False

    def test_magic_probe_needs_a_real_path(self, tmp_path):
        path = tmp_path / "IMG00412123"
        path.write_bytes(dicom_bytes())

        assert is_dicom_file(str(path), probe_content=True) is True
        # The same file, addressed by basename, cannot be probed
        assert is_dicom_file(path.name, probe_content=True) is False

    def test_has_dicom_magic_boundaries(self):
        payload = dicom_bytes()
        assert has_dicom_magic(payload) is True
        assert has_dicom_magic(payload[:131]) is False, "132 bytes required"
        assert has_dicom_magic(b"DICM" + payload) is False, "must be at offset 128"
        assert has_dicom_magic(b"") is False


# ───────────────────────────────────────────────────────────────────────────
class TestLocalDiscovery:
    """Both surfaces find extension-less DICOMs.

    Before Phase 4a only ``BatchPipeline`` did: the CLI handed a basename to a
    path-based probe at three sites -- directory discovery and both archive
    extraction loops -- and each one built the correct path on the line above.
    """

    @staticmethod
    def _tree(root):
        (root / "patient_a").mkdir()
        (root / "patient_b" / "series").mkdir(parents=True)
        (root / "patient_a" / "scan.dcm").write_bytes(dicom_bytes())
        (root / "patient_b" / "series" / "IMG00412123").write_bytes(dicom_bytes())
        (root / "patient_b" / "1.2.840.113619.2.55").write_bytes(dicom_bytes())
        (root / "patient_a" / "notes.txt").write_text("not dicom")
        (root / "archive.zip").write_bytes(b"PK\x03\x04")
        return root

    def test_batch_pipeline_finds_all_three_forms(self, tmp_path):
        self._tree(tmp_path)
        found = {os.path.basename(p) for p in BatchPipeline._discover_files(
            None, str(tmp_path))}

        assert found == {"scan.dcm", "IMG00412123", "1.2.840.113619.2.55"}
        assert "notes.txt" not in found
        assert "archive.zip" not in found, "archives are not DICOM"

    def test_cli_discovery_separates_archives(self, tmp_path):
        self._tree(tmp_path)
        dicoms, archives = cli._discover_local_files(str(tmp_path))

        assert [os.path.basename(a) for a in archives] == ["archive.zip"]
        assert "scan.dcm" in {os.path.basename(d) for d in dicoms}

    def test_cli_discovery_finds_extensionless_dicoms(self, tmp_path):
        """Regression for bug #1 -- extension-less DICOMs are discovered.

        ``_discover_local_files`` passed ``fname`` where ``_is_dicom_file``
        expects a path, so the magic probe tried to open the bare filename
        relative to the working directory, and the resulting ``OSError`` read
        as "not DICOM".  Every extension-less file was dropped, silently, on
        the one surface that had no other way to find them.
        ``BatchPipeline`` always passed the full path and got this right.
        """
        self._tree(tmp_path)
        dicoms, _ = cli._discover_local_files(str(tmp_path))

        assert "IMG00412123" in {os.path.basename(d) for d in dicoms}

    def test_discovery_does_not_depend_on_the_working_directory(self, tmp_path,
                                                                monkeypatch):
        """The probe must open the file, not a same-named one next to us.

        The bug was invisible in any test that happened to run from the tree
        being scanned.  Scanning from an unrelated directory is what makes the
        path the only thing that can resolve the file -- and a decoy of the
        same name sitting in the working directory is what makes a basename
        probe look like it works.
        """
        self._tree(tmp_path)
        elsewhere = tmp_path.parent / "cwd"
        elsewhere.mkdir()
        (elsewhere / "IMG00412123").write_bytes(b"not dicom at all")
        monkeypatch.chdir(elsewhere)

        dicoms, _ = cli._discover_local_files(str(tmp_path))

        found = {os.path.basename(d) for d in dicoms}
        assert "IMG00412123" in found
        assert all(str(tmp_path) in d for d in dicoms), (
            "every hit is under the scanned tree, not the decoy"
        )

    @staticmethod
    def _zip(path):
        """An archive holding one named and one extension-less DICOM."""
        import zipfile

        with zipfile.ZipFile(path, "w") as zf:
            zf.writestr("study/scan.dcm", dicom_bytes())
            zf.writestr("study/IMG00412123", dicom_bytes())
            zf.writestr("study/notes.txt", "not dicom")
        return path

    def test_local_archive_processes_extensionless_members(self, tmp_path):
        """Bug #1's second instance -- inside a local archive.

        Extraction puts every member on disk under a temp directory, so the
        probe can work here; it was handed the basename instead, and every
        extension-less member of every archive was skipped.  Silently, and
        without appearing in the audit at all -- the loop ``continue``s, so
        there is no failed record to count.
        """
        archive = self._zip(tmp_path / "study.zip")
        pipeline = StubPipeline()

        audits = cli._process_local_archive(
            str(archive), pipeline, str(tmp_path / "out"), "scan")

        processed = {os.path.basename(a.file_path) for a in audits}
        assert processed == {"scan.dcm", "IMG00412123"}
        assert "notes.txt" not in processed


# ───────────────────────────────────────────────────────────────────────────
class TestS3Listing:
    PREFIX = "deID/output_20260723/VISIT01/"

    def _populate(self, s3):
        put(s3, self.PREFIX + "21/Visit_1/0575_138_106.dcm", dicom_bytes())
        put(s3, self.PREFIX + "21/Visit_1/0575_138_28.dcm", dicom_bytes())
        # Deliberately in a sibling of Visit_1, so exclude_dir can be shown
        # to remove one subtree without touching the other.
        put(s3, self.PREFIX + "22/Visit_2/1.2.840.113619.2.55", dicom_bytes())
        put(s3, self.PREFIX + "22/study.zip", b"PK\x03\x04")
        put(s3, self.PREFIX + "22/notes.txt", b"text")
        put(s3, self.PREFIX + "23/", b"")  # folder marker
        put(s3, "other/elsewhere.dcm", dicom_bytes())

    def test_splits_loose_dicom_from_archives(self, s3):
        self._populate(s3)
        loose, archives = cli._list_s3_objects(BUCKET, self.PREFIX, None, s3)

        assert sorted(os.path.basename(k) for k in loose) == [
            "0575_138_106.dcm", "0575_138_28.dcm", "1.2.840.113619.2.55",
        ]
        assert [os.path.basename(k) for k in archives] == ["study.zip"]

    def test_non_dicom_and_folder_markers_are_skipped(self, s3):
        self._populate(s3)
        loose, archives = cli._list_s3_objects(BUCKET, self.PREFIX, None, s3)
        every = loose + archives

        assert not any(k.endswith("/") for k in every)
        assert not any(k.endswith(".txt") for k in every)

    def test_prefix_scopes_the_listing(self, s3):
        self._populate(s3)
        loose, _ = cli._list_s3_objects(BUCKET, self.PREFIX, None, s3)

        assert all(k.startswith(self.PREFIX) for k in loose)
        assert not any("other/" in k for k in loose)

    def test_exclude_dir_removes_a_subtree(self, s3):
        self._populate(s3)
        loose, _ = cli._list_s3_objects(BUCKET, self.PREFIX, "Visit_1", s3)

        assert not any("Visit_1" in k for k in loose)
        assert any("1.2.840" in k for k in loose), "sibling subtree survives"

    def test_exclude_dir_matching_the_prefix_excludes_everything(self, s3):
        """The trap that produced '0 candidate DICOM objects'.

        ``exclude_dir`` is a plain substring test against the whole key, so a
        value that also appears in the prefix rejects every object.  Shared
        with the notebook -- not a CLI defect, a configuration hazard that
        RunConfig.validate() must catch in Phase 4.
        """
        self._populate(s3)
        loose, archives = cli._list_s3_objects(BUCKET, self.PREFIX, "deID", s3)

        assert loose == [] and archives == []

    def test_s3_classification_never_reads_the_local_disk(self, s3, tmp_path,
                                                          monkeypatch):
        """Phase 4a. An S3 key must not be classified by a local file.

        Bug #1's mirror image.  ``_is_dicom_file`` probes content by opening
        the path it is given, and an S3 key is not a path -- so a local file
        that happens to share a basename with an unrecognised key decides that
        key's classification.  The object here is plain text while the decoy
        on disk is valid DICOM, so a disk probe calls it DICOM on the strength
        of a file that has nothing to do with it.

        Deliberately framed as "the object's own bytes decide", not "no
        probing happens", so that Phase 4b's range probe satisfies this test
        rather than having to delete it.
        """
        put(s3, self.PREFIX + "21/NOTES00412123", b"just some text, not DICOM")
        (tmp_path / "NOTES00412123").write_bytes(dicom_bytes())
        monkeypatch.chdir(tmp_path)

        loose, _ = cli._list_s3_objects(BUCKET, self.PREFIX, None, s3)

        assert not any(k.endswith("NOTES00412123") for k in loose), (
            "classified from the decoy on disk, not from the object"
        )

    @pytest.mark.slow
    def test_pagination_past_the_1000_key_boundary(self, s3):
        """ListObjectsV2 caps a page at 1000 keys.

        Marked slow: ``_list_s3_objects`` sets no ``PageSize``, so the only way
        to exercise the continuation token is to cross the real boundary, and
        that means 1001 sequential puts. Run with ``-m "not slow"`` to skip it
        during quick iteration; CI runs everything.
        """
        for i in range(1001):
            put(s3, f"{self.PREFIX}bulk/img{i:05d}.dcm", b"x")
        loose, _ = cli._list_s3_objects(BUCKET, self.PREFIX + "bulk/", None, s3)

        assert len(loose) == 1001, "paginator must follow continuation tokens"

    @pytest.mark.xfail(strict=True, reason="no S3-aware detection in the backend; "
                                           "the notebook range-probes for DICM")
    def test_extensionless_s3_keys_should_be_discovered(self, s3):
        """SPEC: notebook-only functionality -- magic-byte probing over S3.

        ``IMG00412123`` has no extension and is not UID-style, so name-based
        detection cannot classify it.  The notebook collects these as
        ``unknown_keys`` and issues a concurrent ``Range: bytes=0-131`` request
        per key, keeping those with DICM at offset 128.  The CLI hands a
        basename to a path-based probe and drops them all.
        """
        put(s3, self.PREFIX + "21/IMG00412123", dicom_bytes())
        loose, _ = cli._list_s3_objects(BUCKET, self.PREFIX, None, s3)

        assert any(k.endswith("IMG00412123") for k in loose)

    @pytest.mark.xfail(strict=True, reason="unknown_keys accounting is "
                                           "notebook-only")
    def test_skipped_key_count_should_be_reported(self, s3):
        """SPEC: files dropped as non-DICOM must be counted, not discarded.

        The notebook reports 'Skipped N non-DICOM files'.  The CLI returns two
        lists and no accounting, so a prefix full of unrecognised names is
        indistinguishable from an empty one.
        """
        self._populate(s3)
        result = cli._list_s3_objects(BUCKET, self.PREFIX, None, s3)

        assert len(result) == 3, "expected (loose, archives, skipped_count)"


# ───────────────────────────────────────────────────────────────────────────
class TestOutputKeyMapping:
    """Where redacted output lands. The single riskiest contract in Phase 4."""

    IN_PREFIX = "deID/output_20260723/VISIT01/"
    OUT_PREFIX = f"s3://{BUCKET}/deID/redacted/"

    def test_the_prefix_relative_path_is_what_resolves_the_id(self, s3):
        """Phase 3d. The label is the whole URI; the resolver gets the path.

        Handing the resolver the full ``s3://bucket/key`` puts the bucket and
        every prefix component in scope for path-ID detection. With fuzzy
        matching on, a bucket or prefix that merely *contains* a cohort ID
        resolves as that patient, disagrees with the header and skips the file
        as an ID conflict -- so it is never de-identified.
        """
        key = self.IN_PREFIX + "21/Visit_1/img.dcm"
        put(s3, key, dicom_bytes())
        pipeline = StubPipeline()

        cli._process_s3_loose(
            BUCKET, key, pipeline, s3, self.OUT_PREFIX, "scan",
            input_prefix=self.IN_PREFIX,
        )

        assert pipeline.source_paths == ["21/Visit_1/img.dcm"]
        assert pipeline.calls[0][0] == f"s3://{BUCKET}/{key}", (
            "the label keeps the full URI, which is what the audit reports"
        )

    def test_a_key_outside_the_prefix_falls_back_to_the_whole_key(self, s3):
        key = "somewhere/else/img.dcm"
        put(s3, key, dicom_bytes())
        pipeline = StubPipeline()

        cli._process_s3_loose(
            BUCKET, key, pipeline, s3, self.OUT_PREFIX, "scan",
            input_prefix=self.IN_PREFIX,
        )

        assert pipeline.source_paths == [key]

    def test_no_prefix_given_passes_the_key_unchanged(self, s3):
        key = self.IN_PREFIX + "21/img.dcm"
        put(s3, key, dicom_bytes())
        pipeline = StubPipeline()

        cli._process_s3_loose(BUCKET, key, pipeline, s3, self.OUT_PREFIX, "scan")

        assert pipeline.source_paths == [key], "still a key, never the URI"

    def test_scan_mode_writes_nothing(self, s3):
        key = self.IN_PREFIX + "21/Visit_1/img.dcm"
        put(s3, key, dicom_bytes())
        pipeline = StubPipeline()

        audit = cli._process_s3_loose(
            BUCKET, key, pipeline, s3, self.OUT_PREFIX, "scan")

        assert audit.file_path == f"s3://{BUCKET}/{key}"
        assert pipeline.calls, "the file was still processed"
        written = s3.list_objects_v2(Bucket=BUCKET, Prefix="deID/redacted/")
        assert written.get("KeyCount", 0) == 0

    def test_redact_mode_flattens_the_tree(self, s3):
        """Characterisation of bug #4 -- retained until Phase 2 fixes it.

        The output key is built from ``os.path.basename(key)`` alone, so every
        patient's files land in one folder.
        """
        key = self.IN_PREFIX + "21/Visit_1/img.dcm"
        put(s3, key, dicom_bytes())

        cli._process_s3_loose(
            BUCKET, key, StubPipeline(), s3, self.OUT_PREFIX, "redact")

        written = [o["Key"] for o in s3.list_objects_v2(
            Bucket=BUCKET, Prefix="deID/redacted/")["Contents"]]
        assert written == ["deID/redacted/img.dcm"], "tree structure lost"

    def test_flattening_causes_cross_patient_overwrite(self, s3):
        """Two patients, one filename, one surviving object.

        This is why bug #4 is the most severe of the fourteen: it is silent
        data loss, and the run reports success for both files.
        """
        for patient in ("21", "22"):
            key = f"{self.IN_PREFIX}{patient}/Visit_1/IMG001.dcm"
            put(s3, key, dicom_bytes())
            cli._process_s3_loose(
                BUCKET, key, StubPipeline(), s3, self.OUT_PREFIX, "redact")

        written = [o["Key"] for o in s3.list_objects_v2(
            Bucket=BUCKET, Prefix="deID/redacted/")["Contents"]]
        assert written == ["deID/redacted/IMG001.dcm"], "one object, not two"

        body = s3.get_object(
            Bucket=BUCKET, Key="deID/redacted/IMG001.dcm")["Body"].read()
        assert b"/22/" in body, "patient 21's output was overwritten by 22's"

    @pytest.mark.xfail(strict=True, reason="bug #4 -- CLI takes no input_prefix "
                                           "and cannot preserve the tree")
    def test_output_key_should_be_prefix_relative(self, s3):
        """SPEC: notebook-only functionality -- tree-preserving output keys.

            relative_path = key[len(input_prefix):]
            out_key       = f"{out_base.rstrip('/')}/{relative_path}"

        This is the mechanism the in-place overwrite runs depend on: with
        output prefix equal to input prefix, every file is rewritten to the
        key it was read from.  ``_process_s3_loose`` has no ``input_prefix``
        parameter, so it cannot express this at all.
        """
        key = self.IN_PREFIX + "21/Visit_1/img.dcm"
        put(s3, key, dicom_bytes())

        cli._process_s3_loose(
            BUCKET, key, StubPipeline(), s3, self.OUT_PREFIX, "redact",
            input_prefix=self.IN_PREFIX,
        )

        written = [o["Key"] for o in s3.list_objects_v2(
            Bucket=BUCKET, Prefix="deID/redacted/")["Contents"]]
        assert written == ["deID/redacted/21/Visit_1/img.dcm"]

    @pytest.mark.xfail(strict=True, reason="path ID substitution is notebook-only")
    def test_output_path_should_substitute_lookup_ids(self, s3):
        """SPEC: notebook-only functionality -- ID replacement in the key.

        When a lookup table is loaded and path replacement is enabled, the
        notebook rewrites matching components of the relative path before
        building the output key, so the blinded ID appears in the folder
        structure as well as the header.  Phase 3 binds this to
        ``replace_ids``.
        """
        key = self.IN_PREFIX + "0575/Visit_1/img.dcm"
        put(s3, key, dicom_bytes())
        pipeline = StubPipeline(
            lookup_table_dict={"0575": "BLIND_0001"}, replace_path_ids=True)

        cli._process_s3_loose(
            BUCKET, key, pipeline, s3, self.OUT_PREFIX, "redact",
            input_prefix=self.IN_PREFIX,
        )

        written = [o["Key"] for o in s3.list_objects_v2(
            Bucket=BUCKET, Prefix="deID/redacted/")["Contents"]]
        assert written == ["deID/redacted/BLIND_0001/Visit_1/img.dcm"]

    def test_a_read_failure_returns_a_failed_audit_not_an_exception(self, s3):
        """A missing key is absorbed into the audit so a batch run continues."""
        audit = cli._process_s3_loose(
            BUCKET, self.IN_PREFIX + "missing.dcm", StubPipeline(), s3,
            self.OUT_PREFIX, "redact")

        assert audit.success is False
        assert audit.errors and "NoSuchKey" in audit.errors[0]
        assert audit.file_path.endswith("missing.dcm")


# ───────────────────────────────────────────────────────────────────────────
class TestFilterAndSelection:
    """Becomes DiscoveryPlan.filter() in Phase 4."""

    POOL = [
        "VISIT01/21/SER00168/IMG00021.dcm",
        "VISIT01/21/SER00168/IMG00022.dcm",
        "VISIT01/22/SER00169/IMG00021.dcm",
        "VISIT02/23/SER00170/IMG00030.dcm",
    ]

    def test_no_filters_returns_everything(self):
        out = cli._apply_filters_and_selection(
            list(self.POOL), (), True, 0, None, None)
        assert out == self.POOL

    def test_require_all_terms(self):
        out = cli._apply_filters_and_selection(
            list(self.POOL), ("SER00168", "IMG00021"), True, 0, None, None)
        assert out == ["VISIT01/21/SER00168/IMG00021.dcm"]

    def test_require_any_term(self):
        out = cli._apply_filters_and_selection(
            list(self.POOL), ("SER00170", "IMG00022"), False, 0, None, None)
        assert out == [
            "VISIT01/21/SER00168/IMG00022.dcm",
            "VISIT02/23/SER00170/IMG00030.dcm",
        ]

    def test_filters_are_case_insensitive(self):
        out = cli._apply_filters_and_selection(
            list(self.POOL), ("ser00168",), True, 0, None, None)
        assert len(out) == 2

    def test_start_index_and_max_files_window(self):
        out = cli._apply_filters_and_selection(
            list(self.POOL), (), True, 1, 2, None)
        assert out == self.POOL[1:3]

    def test_file_indices_override_the_window(self):
        out = cli._apply_filters_and_selection(
            list(self.POOL), (), True, 99, 1, "0,3")
        assert out == [self.POOL[0], self.POOL[3]]

    def test_out_of_range_indices_are_dropped_silently(self):
        out = cli._apply_filters_and_selection(
            list(self.POOL), (), True, 0, None, "0,99")
        assert out == [self.POOL[0]]

    def test_filters_apply_before_selection(self):
        """Indices address the filtered pool, not the original."""
        out = cli._apply_filters_and_selection(
            list(self.POOL), ("VISIT01",), True, 0, None, "2")
        assert out == ["VISIT01/22/SER00169/IMG00021.dcm"]
