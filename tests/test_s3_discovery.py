"""Phase 0b -- the discovery and output-key contract.

Two kinds of test live here, and the distinction matters:

**Characterisation** (green) pins what the library does today, so Phase 4's
runner can be shown to preserve it.

**Specification** (``xfail(strict=True)``) states behaviour the *notebook* has
and the backend does not. These are the contract Phase 4 must satisfy. Marking
them strict is deliberate: when the functionality lands they stop failing, the
strict marker turns that into a suite failure, and the marker has to be removed.
A self-enforcing TODO rather than a comment nobody reads.

Five were written. **Two remain**, both Phase 4b's:

  * S3 magic-byte probing of extension-less keys via range requests.  The
    backend has no S3-aware detection at all -- ``is_dicom_file`` needs a
    local path.
  * ``unknown_keys`` accounting, so files skipped as non-DICOM are reported
    rather than silently dropped.

Phase 4a cleared the other three, and two lessons came out of doing so.

``_discover_local_files`` passing a basename (bug #1) turned out to be three
instances of one defect, not the one the spec named.

And a strict xfail is an *untested* assertion, so it can be wrong and stay
wrong for as long as it keeps failing. Two of these five had been failing on a
``TypeError`` rather than on the assertion in their body, and one --
``test_output_path_should_substitute_lookup_ids`` -- specified behaviour
Phase 3's rule 5 forbids, because it was written against the notebook's blind
``str.replace`` using a file whose header named one patient and whose folder
named another. Check *what* an xfail fails on before trusting it as a contract.
"""
from __future__ import annotations

import io
import os

import boto3
import pytest
from moto import mock_aws

from conftest import dataset_bytes, make_dataset
from deid_lab.pipeline.batch import BatchPipeline
from deid_lab.runner import discovery, processing
from deid_lab.types import FileAuditLog
from deid_lab.utils.dicom_detection import (
    DICOM_EXTENSIONS,
    has_dicom_magic,
    is_dicom_content,
    is_dicom_file,
    probe_s3_keys,
)

BUCKET = "test-bucket"
REGION = "us-east-1"


# ───────────────────────────────────────────────────────────────────────────
# Fixtures
# ───────────────────────────────────────────────────────────────────────────
def dicom_bytes() -> bytes:
    """A small but genuine Part 10 DICOM: preamble + DICM at offset 128."""
    return dataset_bytes(make_dataset(rows=8, cols=8))


# The resolution flags ``processing.output_relative_key`` reads off the pipeline,
# with the same defaults ``BatchPipeline`` gives them.  Kept as a dict so the
# guard below can check both the names and the defaults in one place.
RESOLUTION_FLAGS = {
    "lookup_table_dict": None,
    "fuzzy_lookup": False,
    "replace_header_ids": True,
    "replace_path_ids": False,
    "skip_unmatched": False,
}


class StubPipeline:
    """Stands in for BatchPipeline: records calls, returns canned output."""

    def __init__(self, *, skips=False, **flags):
        unknown = set(flags) - set(RESOLUTION_FLAGS)
        assert not unknown, f"not a pipeline resolution flag: {sorted(unknown)}"
        self.calls: list[tuple[str, int]] = []
        self.source_paths: list[str | None] = []
        # A skipped file comes back as ``(audit, None)`` -- see
        # ``DICOMProcessor.process_bytes``, which returns early with
        # ``output_bytes`` still None when header actions say stop.
        self.skips = skips
        for name, default in RESOLUTION_FLAGS.items():
            setattr(self, name, flags.get(name, default))
        self.lookup_table_dict = self.lookup_table_dict or {}

    def process_dicom_bytes(self, data, file_label, output_path=None, *,
                            source_path=None):
        self.calls.append((file_label, len(data)))
        self.source_paths.append(source_path)
        audit = FileAuditLog(
            file_path=file_label, file_type="dicom", input_hash="stub",
            success=not self.skips,
        )
        if self.skips:
            return audit, None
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


def test_stub_resolution_flags_match_the_real_defaults():
    """Phase 4a. The stub decides where output lands, so its defaults matter.

    ``_output_relative_key`` reads five flags off the pipeline.  A stub
    defaulting any of them differently from ``BatchPipeline`` would make these
    tests agree with each other and disagree with production -- and the flag
    that matters most, ``replace_path_ids``, defaults to ``False``, so the
    failure mode is a test suite that never exercises substitution at all.
    """
    import inspect

    from deid_lab.pipeline.batch import BatchPipeline

    real = inspect.signature(BatchPipeline.__init__).parameters
    for name, default in RESOLUTION_FLAGS.items():
        if name == "lookup_table_dict":
            continue  # BatchPipeline takes a path, and loads the dict from it
        assert name in real, f"{name} is no longer a BatchPipeline parameter"
        assert real[name].default == default, (
            f"{name} defaults to {real[name].default} on BatchPipeline but "
            f"{default} on the stub"
        )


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

    # ── merged from the uncollected deid_lab/tests/ in 9b ────────────────
    # Twelve of that directory's seventeen tests restated what the five above
    # already assert, usually more weakly -- ``".dcm" in DICOM_EXTENSIONS``
    # against the exact-set equality here. Five behaviours it covered and this
    # class did not are below.
    #
    # ⚠️ Measured, not assumed: a mutation campaign scored each of these
    # against the suite with them deselected. **Only ``is_dicom_content`` was
    # a real coverage hole.** The other three are kept as characterisation --
    # they document behaviour that surprises -- and their docstrings say so
    # rather than claiming a hole they do not close.

    def test_a_long_enough_buffer_without_the_prefix_is_not_dicom(self):
        """Characterisation. Length sufficient, prefix absent.

        Reads like the complement of the truncation case, and it is -- but
        it closes nothing: ``has_dicom_magic(b"DICM" + payload)`` above
        already kills every mutation that stops comparing the prefix. Kept
        because the pairing is what makes the boundary legible.
        """
        assert has_dicom_magic(b"\x00" * 200) is False

    def test_is_dicom_content_is_the_same_decision(self):
        """The alias ``process_bytes`` calls. **The one real hole 9b closed.**

        Nothing in the collected suite named it, so ``return True`` and
        ``return False`` both survived the whole 1792-test suite -- an
        exported function that could answer anything. Asserted on both answers
        rather than on the delegation, so it survives the alias being inlined
        and fails if the two ever disagree.
        """
        assert is_dicom_content(dicom_bytes()) is True
        assert is_dicom_content(b"not dicom data") is False
        assert is_dicom_content(b"") is False

    def test_a_dotfile_has_no_extension_to_match(self):
        """Characterisation. ``splitext(".gitignore")`` is ``(".gitignore", "")``.

        The extension is empty, not ``.gitignore``. Pinned because the obvious
        misreading gives the right answer here and the wrong one for a file
        literally named ``.dcm`` -- which this asserts is *not* treated as a
        DICOM extension.
        """
        assert is_dicom_file(".gitignore", probe_content=False) is False
        assert is_dicom_file(".dcm", probe_content=False) is False
        assert os.path.splitext(".gitignore")[1] == ""

    def test_the_probe_rejects_a_real_file_without_the_prefix(self, tmp_path):
        """Characterisation. The probe's negative path on a file that exists.

        ⚠️ My first version of this docstring claimed the collected suite
        never reached ``return has_dicom_magic(header)`` with a successful
        read and a false answer. The campaign disproved it -- ``return True``
        there is killed by the discovery tests, which walk directories holding
        non-DICOM files. Kept as the direct statement of a property those
        tests only imply.
        """
        path = tmp_path / "notes"
        path.write_bytes(b"plain text, no preamble\n" * 20)
        assert is_dicom_file(str(path), probe_content=True) is False


# ───────────────────────────────────────────────────────────────────────────
class FakeS3:
    """The smallest thing ``probe_s3_keys`` will accept: ``get_object``.

    The client is a parameter, not something the function builds, so these
    tests need neither moto nor credentials -- the same reason
    ``utils/date_text.py`` was lifted out of the 0c harness. ``moto``'s module
    setup alone is 2.3 s of this suite; none of it is paid here.
    """

    def __init__(self, bodies, fail=()):
        self.bodies = bodies          # key -> bytes
        self.fail = set(fail)         # keys that raise
        self.requests: list[tuple] = []

    def get_object(self, *, Bucket, Key, Range=None):
        self.requests.append((Bucket, Key, Range))
        if Key in self.fail:
            raise RuntimeError(f"boom: {Key}")
        if Key not in self.bodies:
            raise KeyError(Key)
        body = self.bodies[Key]
        if Range == "bytes=0-131":
            body = body[:132]
        return {"Body": io.BytesIO(body)}


class TestProbeS3Keys:
    """The range-request probe, in isolation."""

    def test_keeps_only_keys_carrying_the_magic_bytes(self):
        fake = FakeS3({
            "a": dicom_bytes(),
            "b": b"plain text",
            "c": dicom_bytes(),
        })

        found = probe_s3_keys(fake, "bucket", ["a", "b", "c"])

        assert found == {"a", "c"}

    def test_returns_a_set_so_the_caller_owns_the_ordering(self):
        """Not a list: completion order is network timing, and order matters.

        ``_apply_filters_and_selection`` slices the pool by index, so leaking
        ``as_completed`` order into the result would make ``--start-index``
        select different files run to run.  Returning a set makes that
        mistake impossible to make by accident downstream.
        """
        fake = FakeS3({str(i): dicom_bytes() for i in range(5)})

        found = probe_s3_keys(fake, "bucket", [str(i) for i in range(5)])

        assert isinstance(found, set)

    def test_every_request_is_ranged_to_132_bytes(self):
        fake = FakeS3({"a": dicom_bytes() + b"x" * 10_000})

        probe_s3_keys(fake, "bucket", ["a"])

        assert fake.requests == [("bucket", "a", "bytes=0-131")]

    def test_no_keys_means_no_requests(self):
        fake = FakeS3({})

        assert probe_s3_keys(fake, "bucket", []) == set()
        assert fake.requests == []

    def test_a_failing_key_is_not_dicom_and_does_not_propagate(self):
        fake = FakeS3({"a": dicom_bytes(), "b": dicom_bytes()}, fail=["b"])

        found = probe_s3_keys(fake, "bucket", ["a", "b"])

        assert found == {"a"}

    def test_a_truncated_object_is_not_dicom(self):
        """An object shorter than 132 bytes cannot carry the signature."""
        fake = FakeS3({"a": dicom_bytes()[:100]})

        assert probe_s3_keys(fake, "bucket", ["a"]) == set()

    def test_probes_only_the_keys_it_was_given(self):
        """Callers pass the unclassified keys; probing a .dcm is a wasted GET."""
        fake = FakeS3({"a": dicom_bytes(), "skip.dcm": dicom_bytes()})

        probe_s3_keys(fake, "bucket", ["a"])

        assert [r[1] for r in fake.requests] == ["a"]

    def test_worker_count_never_exceeds_the_key_count(self):
        """``ThreadPoolExecutor(max_workers=0)`` raises, so one key is the floor."""
        fake = FakeS3({"a": dicom_bytes()})

        assert probe_s3_keys(fake, "bucket", ["a"], max_workers=64) == {"a"}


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
        dicoms, archives = discovery.discover_local_files(str(tmp_path))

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
        dicoms, _ = discovery.discover_local_files(str(tmp_path))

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

        dicoms, _ = discovery.discover_local_files(str(tmp_path))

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

        audits = processing.process_local_archive(
            str(archive), pipeline, str(tmp_path / "out"), "scan")

        processed = {os.path.basename(a.file_path) for a in audits}
        assert processed == {"scan.dcm", "IMG00412123"}
        assert "notes.txt" not in processed

    def test_s3_archive_processes_extensionless_members(self, s3, tmp_path):
        """Bug #1's third instance -- inside an archive pulled from S3."""
        archive = self._zip(tmp_path / "study.zip")
        key = "deID/in/study.zip"
        put(s3, key, archive.read_bytes())
        pipeline = StubPipeline()

        audits = processing.process_s3_archive(
            BUCKET, key, pipeline, s3, f"s3://{BUCKET}/deID/out/", "scan")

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
        loose, archives, _ = discovery.list_s3_objects(BUCKET, self.PREFIX, None, s3)

        assert sorted(os.path.basename(k) for k in loose) == [
            "0575_138_106.dcm", "0575_138_28.dcm", "1.2.840.113619.2.55",
        ]
        assert [os.path.basename(k) for k in archives] == ["study.zip"]

    def test_non_dicom_and_folder_markers_are_skipped(self, s3):
        self._populate(s3)
        loose, archives, _ = discovery.list_s3_objects(BUCKET, self.PREFIX, None, s3)
        every = loose + archives

        assert not any(k.endswith("/") for k in every)
        assert not any(k.endswith(".txt") for k in every)

    def test_prefix_scopes_the_listing(self, s3):
        self._populate(s3)
        loose, _, _ = discovery.list_s3_objects(BUCKET, self.PREFIX, None, s3)

        assert all(k.startswith(self.PREFIX) for k in loose)
        assert not any("other/" in k for k in loose)

    def test_exclude_dir_removes_a_subtree(self, s3):
        self._populate(s3)
        loose, _, _ = discovery.list_s3_objects(BUCKET, self.PREFIX, "Visit_1", s3)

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
        loose, archives, _ = discovery.list_s3_objects(BUCKET, self.PREFIX, "deID", s3)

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

        loose, _, _ = discovery.list_s3_objects(BUCKET, self.PREFIX, None, s3)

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
        loose, _, _ = discovery.list_s3_objects(BUCKET, self.PREFIX + "bulk/", None, s3)

        assert len(loose) == 1001, "paginator must follow continuation tokens"

    def test_extensionless_s3_keys_are_discovered(self, s3):
        """Magic-byte probing over S3, the last notebook-only discovery gap.

        ``IMG00412123`` has no extension and is not UID-style, so nothing
        about the name can classify it -- and it is the dominant filename form
        in this data.  The probe issues one ``Range: bytes=0-131`` request per
        unrecognised key and keeps those carrying DICM at offset 128.
        """
        put(s3, self.PREFIX + "21/IMG00412123", dicom_bytes())
        loose, _, _ = discovery.list_s3_objects(BUCKET, self.PREFIX, None, s3)

        assert any(k.endswith("IMG00412123") for k in loose)

    def test_the_probe_reads_only_132_bytes(self, s3):
        """One range request per key, not a download.

        This is what makes probing a whole prefix affordable, so it is pinned
        rather than left as a comment: a ``get_object`` without ``Range`` would
        pull every unrecognised object in full and still pass every other test
        in this class.
        """
        put(s3, self.PREFIX + "21/IMG00412123", dicom_bytes() + b"x" * 500_000)
        ranges = []

        real_get = s3.get_object

        def recording_get(**kwargs):
            if "Range" in kwargs:
                ranges.append(kwargs["Range"])
            return real_get(**kwargs)

        s3.get_object = recording_get
        try:
            loose, _, _ = discovery.list_s3_objects(BUCKET, self.PREFIX, None, s3)
        finally:
            s3.get_object = real_get

        assert any(k.endswith("IMG00412123") for k in loose)
        assert ranges == ["bytes=0-131"], "one ranged request, 132 bytes"

    def test_a_non_dicom_key_survives_the_probe_as_skipped(self, s3):
        put(s3, self.PREFIX + "21/README", b"plain text, no preamble")
        loose, _, skipped = discovery.list_s3_objects(BUCKET, self.PREFIX, None, s3)

        assert not any(k.endswith("README") for k in loose)
        assert skipped == 1

    def test_an_unreadable_key_is_not_dicom_rather_than_fatal(self, s3):
        """One bad object must not abort a listing over thousands of keys.

        A restored-from-Glacier object, a permissions edge, a deletion racing
        the listing -- all reach the probe as an exception, and all mean the
        same thing for classification.
        """
        put(s3, self.PREFIX + "21/IMG00412123", dicom_bytes())
        put(s3, self.PREFIX + "21/IMG00999999", dicom_bytes())
        real_get = s3.get_object

        def failing_get(**kwargs):
            if kwargs["Key"].endswith("IMG00999999"):
                raise RuntimeError("InvalidObjectState: object is in Glacier")
            return real_get(**kwargs)

        s3.get_object = failing_get
        try:
            loose, _, skipped = discovery.list_s3_objects(BUCKET, self.PREFIX, None, s3)
        finally:
            s3.get_object = real_get

        assert any(k.endswith("IMG00412123") for k in loose), "the good one survives"
        assert not any(k.endswith("IMG00999999") for k in loose)
        assert skipped == 1

    def test_probe_magic_off_skips_the_requests_entirely(self, s3):
        """Each probe is a request, so a prefix full of text files can opt out."""
        put(s3, self.PREFIX + "21/IMG00412123", dicom_bytes())
        calls = []
        real_get = s3.get_object
        s3.get_object = lambda **kw: (calls.append(kw), real_get(**kw))[1]
        try:
            loose, _, skipped = discovery.list_s3_objects(
                BUCKET, self.PREFIX, None, s3, probe_magic=False)
        finally:
            s3.get_object = real_get

        assert calls == [], "no object was fetched"
        assert not any(k.endswith("IMG00412123") for k in loose)
        assert skipped == 1, "still counted, just not probed"

    def test_skipped_key_count_is_reported(self, s3):
        """Files dropped as non-DICOM are counted, not discarded.

        Without this, a prefix holding four thousand unrecognised names is
        indistinguishable from an empty one, and "0 candidate DICOM objects"
        could equally mean a wrong prefix, a wrong filter or a disabled probe.
        """
        self._populate(s3)
        loose, archives, skipped = discovery.list_s3_objects(
            BUCKET, self.PREFIX, None, s3)

        # _populate's only unrecognised key under the prefix is notes.txt;
        # the folder marker is dropped before classification, and
        # other/elsewhere.dcm is outside the prefix.
        assert skipped == 1
        assert len(loose) == 3 and len(archives) == 1

    def test_probe_hits_do_not_disturb_the_listing_order(self, s3):
        """Order is load-bearing: ``_apply_filters_and_selection`` slices by index.

        The notebook appends probe hits in ``as_completed`` order, so its key
        list depends on which range request returns first. ``--start-index``,
        ``--max-files`` and ``--file-indices`` then select different files on
        every run over the same prefix -- and a resumable "process 200-400
        today" workflow silently processes a different 200 files.

        Ten interleaved probe hits make a completion-ordered result almost
        certainly wrong, and the result must equal the sorted list exactly.
        """
        expected = []
        for i in range(10):
            named = f"{self.PREFIX}p{i:02d}/a.dcm"
            probed = f"{self.PREFIX}p{i:02d}/IMG{i:05d}"
            put(s3, named, dicom_bytes())
            put(s3, probed, dicom_bytes())
            expected += [named, probed]

        loose, _, _ = discovery.list_s3_objects(BUCKET, self.PREFIX, None, s3)

        assert loose == sorted(expected)
        assert loose == sorted(loose), "sorted, so selection by index is stable"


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

        processing.process_s3_loose(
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

        processing.process_s3_loose(
            BUCKET, key, pipeline, s3, self.OUT_PREFIX, "scan",
            input_prefix=self.IN_PREFIX,
        )

        assert pipeline.source_paths == [key]

    def test_no_prefix_given_passes_the_key_unchanged(self, s3):
        key = self.IN_PREFIX + "21/img.dcm"
        put(s3, key, dicom_bytes())
        pipeline = StubPipeline()

        processing.process_s3_loose(BUCKET, key, pipeline, s3, self.OUT_PREFIX, "scan")

        assert pipeline.source_paths == [key], "still a key, never the URI"

    def test_scan_writes_nothing_when_no_output_was_given(self, s3):
        """The default, and what a scan-only run gets."""
        key = self.IN_PREFIX + "21/Visit_1/img.dcm"
        put(s3, key, dicom_bytes())
        pipeline = StubPipeline()

        audit = processing.process_s3_loose(BUCKET, key, pipeline, s3, None, "scan")

        assert audit.file_path == f"s3://{BUCKET}/{key}"
        assert pipeline.calls, "the file was still processed"
        written = s3.list_objects_v2(Bucket=BUCKET, Prefix="deID/redacted/")
        assert written.get("KeyCount", 0) == 0

    def test_scan_honours_an_output_prefix(self, s3):
        """Changed in 7c -- defect #24. This test used to assert the reverse.

        It was characterisation, recorded without a rationale, and it pinned
        behaviour that contradicted the option's own help text: ``--output``
        on ``scan`` offers "marked-up DICOM files (with PII boxes)".
        ``mark_pii_mode`` drew those boxes into ``PixelData`` on every scanned
        file and this layer discarded the result, so the feature had no
        reachable output at all.

        Scan still writes nothing by default, because ``--output`` is optional
        on ``scan`` and required on ``redact``. That difference is the whole
        of it; the mode is not consulted.
        """
        key = self.IN_PREFIX + "21/Visit_1/img.dcm"
        put(s3, key, dicom_bytes())
        pipeline = StubPipeline()

        processing.process_s3_loose(
            BUCKET, key, pipeline, s3, self.OUT_PREFIX, "scan",
            input_prefix=self.IN_PREFIX,
        )

        written = [o["Key"] for o in s3.list_objects_v2(
            Bucket=BUCKET, Prefix="deID/redacted/")["Contents"]]
        assert written == ["deID/redacted/21/Visit_1/img.dcm"], (
            "the tree below the input prefix is reproduced, as for redact"
        )

    def test_no_input_prefix_nests_rather_than_flattening(self, s3):
        """With no prefix to strip, the whole key is the relative path.

        This is the degenerate case, not the intended one -- the real caller
        always passes ``input_prefix=prefix``.  It is pinned because the
        alternative reading of "no prefix" is ``basename(key)``, which is what
        bug #4 did: nesting is ugly but lossless, flattening silently drops a
        patient.
        """
        key = self.IN_PREFIX + "21/Visit_1/img.dcm"
        put(s3, key, dicom_bytes())

        processing.process_s3_loose(
            BUCKET, key, StubPipeline(), s3, self.OUT_PREFIX, "redact")

        written = [o["Key"] for o in s3.list_objects_v2(
            Bucket=BUCKET, Prefix="deID/redacted/")["Contents"]]
        assert written == [f"deID/redacted/{key}"], "the whole key is relative"

    def test_two_patients_sharing_a_filename_both_survive(self, s3):
        """Regression for bug #4 -- the most severe of the fourteen.

        Before Phase 4a the output key was ``basename(key)`` alone, so these
        two objects collided: one survived, the other was overwritten, and the
        run reported success for both.  Silent data loss.
        """
        for patient in ("21", "22"):
            key = f"{self.IN_PREFIX}{patient}/Visit_1/IMG001.dcm"
            put(s3, key, dicom_bytes())
            processing.process_s3_loose(
                BUCKET, key, StubPipeline(), s3, self.OUT_PREFIX, "redact",
                input_prefix=self.IN_PREFIX,
            )

        written = sorted(o["Key"] for o in s3.list_objects_v2(
            Bucket=BUCKET, Prefix="deID/redacted/")["Contents"])
        assert written == [
            "deID/redacted/21/Visit_1/IMG001.dcm",
            "deID/redacted/22/Visit_1/IMG001.dcm",
        ], "two inputs, two outputs"

    def test_output_key_is_prefix_relative(self, s3):
        """Bug #4's fix -- tree-preserving output keys.

            relative_key = key[len(input_prefix):]
            out_key      = f"{out_base.rstrip('/')}/{relative_key}"

        This is the mechanism the in-place overwrite runs depend on: with
        output prefix equal to input prefix, every file is rewritten to the
        key it was read from.
        """
        key = self.IN_PREFIX + "21/Visit_1/img.dcm"
        put(s3, key, dicom_bytes())

        processing.process_s3_loose(
            BUCKET, key, StubPipeline(), s3, self.OUT_PREFIX, "redact",
            input_prefix=self.IN_PREFIX,
        )

        written = [o["Key"] for o in s3.list_objects_v2(
            Bucket=BUCKET, Prefix="deID/redacted/")["Contents"]]
        assert written == ["deID/redacted/21/Visit_1/img.dcm"]

    def test_in_place_overwrite_rewrites_the_key_it_read(self, s3):
        """Output prefix equal to input prefix must be a true round trip.

        The production runs this protects overwrite in place, so a key that
        shifts by even one component leaves the original PHI-bearing object
        sitting next to the redacted one.
        """
        key = self.IN_PREFIX + "21/Visit_1/img.dcm"
        put(s3, key, dicom_bytes())

        processing.process_s3_loose(
            BUCKET, key, StubPipeline(), s3, f"s3://{BUCKET}/{self.IN_PREFIX}",
            "redact", input_prefix=self.IN_PREFIX,
        )

        written = [o["Key"] for o in s3.list_objects_v2(
            Bucket=BUCKET, Prefix=self.IN_PREFIX)["Contents"]]
        assert written == [key], "one object, at the key it came from"
        body = s3.get_object(Bucket=BUCKET, Key=key)["Body"].read()
        assert body.startswith(b"REDACTED-"), "and it is the redacted bytes"

    def _substitution_key(self, s3, *, patient_id, **flags):
        """Redact one key under ``0575/`` and return where the output landed."""
        key = self.IN_PREFIX + "0575/Visit_1/img.dcm"
        put(s3, key, dataset_bytes(make_dataset(
            rows=8, cols=8, patient_id=patient_id)))

        processing.process_s3_loose(
            BUCKET, key, StubPipeline(**flags), s3, self.OUT_PREFIX, "redact",
            input_prefix=self.IN_PREFIX,
        )

        return [o["Key"] for o in s3.list_objects_v2(
            Bucket=BUCKET, Prefix="deID/redacted/").get("Contents", [])]

    def test_output_path_substitutes_lookup_ids(self, s3):
        """The blinded ID reaches the folder structure, not just the header.

        Rewritten from an ``xfail`` spec in Phase 4a.  The spec asserted this
        for a file whose header said ``PT001234`` while its folder said
        ``0575`` -- it was written against the notebook, which rewrote the
        path with a blind ``str.replace`` and never consulted the header.
        Phase 3's rule 5 skips that file instead, so the spec as written
        demanded behaviour the decision table forbids.  The case it *meant* to
        describe is a header that agrees with its folder, which is what a real
        cohort run looks like; the disagreement is covered below.
        """
        written = self._substitution_key(
            s3, patient_id="0575",
            lookup_table_dict={"0575": "BLIND_0001"}, replace_path_ids=True)

        assert written == ["deID/redacted/BLIND_0001/Visit_1/img.dcm"]

    def test_a_headerless_file_is_placed_by_its_path_id(self, s3):
        """Rule 6 -- no header to disagree, so the folder decides."""
        written = self._substitution_key(
            s3, patient_id=None,
            lookup_table_dict={"0575": "BLIND_0001"}, replace_path_ids=True)

        assert written == ["deID/redacted/BLIND_0001/Visit_1/img.dcm"]

    def test_a_header_disagreeing_with_the_folder_is_never_filed_under_it(self, s3):
        """Rule 5 at the S3 surface: no blinded folder is invented.

        Filing this file under ``BLIND_0001`` would put patient PT001234's
        images in patient 0575's folder -- the worst outcome available, since
        it is de-identified *and* misattributed, so nothing downstream can
        tell.  Whether the file is processed at all is the processor's
        decision and is tested in Phase 3; what this surface owes is that it
        never names the output after an ID the resolver rejected.
        """
        written = self._substitution_key(
            s3, patient_id="PT001234",
            lookup_table_dict={"0575": "BLIND_0001"}, replace_path_ids=True)

        assert written == ["deID/redacted/0575/Visit_1/img.dcm"]

    def test_a_skipped_file_writes_no_object(self, s3):
        """No bytes back means no ``put_object``.

        ``process_bytes`` returns ``(audit, None)`` when header actions stop
        the file, so the skip rules reach S3 by this route rather than by
        ``_process_s3_loose`` re-deciding anything.
        """
        key = self.IN_PREFIX + "0575/Visit_1/img.dcm"
        put(s3, key, dicom_bytes())

        audit = processing.process_s3_loose(
            BUCKET, key, StubPipeline(skips=True), s3, self.OUT_PREFIX,
            "redact", input_prefix=self.IN_PREFIX,
        )

        assert audit.success is False
        assert s3.list_objects_v2(
            Bucket=BUCKET, Prefix="deID/redacted/").get("KeyCount", 0) == 0

    def test_replace_path_ids_false_leaves_a_matching_key_alone(self, s3):
        """The flag is honoured even when the ID matches and is in the table.

        This is the default, and it is what every production run to date has
        used.  ``replace_path_ids=False`` must mean *no* path is rewritten --
        not "no path is rewritten unless we happen to know the answer".
        """
        written = self._substitution_key(
            s3, patient_id="0575",
            lookup_table_dict={"0575": "BLIND_0001"}, replace_path_ids=False)

        assert written == ["deID/redacted/0575/Visit_1/img.dcm"]

    def test_substitution_rewrites_components_not_substrings(self, s3):
        """``Visit_0575`` and ``IM0575.dcm`` are not patient 0575.

        The three surfaces Phase 3 deleted used a whole-string
        ``str.replace``, which turned this key into
        ``BLIND_0001/Visit_BLIND_0001/IMBLIND_0001.dcm``.
        """
        key = self.IN_PREFIX + "0575/Visit_0575/IM0575.dcm"
        put(s3, key, dataset_bytes(make_dataset(
            rows=8, cols=8, patient_id="0575")))

        processing.process_s3_loose(
            BUCKET, key, StubPipeline(
                lookup_table_dict={"0575": "BLIND_0001"},
                replace_path_ids=True,
            ), s3, self.OUT_PREFIX, "redact", input_prefix=self.IN_PREFIX,
        )

        written = [o["Key"] for o in s3.list_objects_v2(
            Bucket=BUCKET, Prefix="deID/redacted/")["Contents"]]
        assert written == ["deID/redacted/BLIND_0001/Visit_0575/IM0575.dcm"]

    def test_a_read_failure_returns_a_failed_audit_not_an_exception(self, s3):
        """A missing key is absorbed into the audit so a batch run continues."""
        audit = processing.process_s3_loose(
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
        out = discovery.apply_filters_and_selection(
            list(self.POOL), (), True, 0, None, None)
        assert out == self.POOL

    def test_require_all_terms(self):
        out = discovery.apply_filters_and_selection(
            list(self.POOL), ("SER00168", "IMG00021"), True, 0, None, None)
        assert out == ["VISIT01/21/SER00168/IMG00021.dcm"]

    def test_require_any_term(self):
        out = discovery.apply_filters_and_selection(
            list(self.POOL), ("SER00170", "IMG00022"), False, 0, None, None)
        assert out == [
            "VISIT01/21/SER00168/IMG00022.dcm",
            "VISIT02/23/SER00170/IMG00030.dcm",
        ]

    def test_filters_are_case_insensitive(self):
        out = discovery.apply_filters_and_selection(
            list(self.POOL), ("ser00168",), True, 0, None, None)
        assert len(out) == 2

    def test_start_index_and_max_files_window(self):
        out = discovery.apply_filters_and_selection(
            list(self.POOL), (), True, 1, 2, None)
        assert out == self.POOL[1:3]

    def test_file_indices_override_the_window(self):
        out = discovery.apply_filters_and_selection(
            list(self.POOL), (), True, 99, 1, "0,3")
        assert out == [self.POOL[0], self.POOL[3]]

    def test_out_of_range_indices_are_dropped_silently(self):
        out = discovery.apply_filters_and_selection(
            list(self.POOL), (), True, 0, None, "0,99")
        assert out == [self.POOL[0]]

    def test_filters_apply_before_selection(self):
        """Indices address the filtered pool, not the original."""
        out = discovery.apply_filters_and_selection(
            list(self.POOL), ("VISIT01",), True, 0, None, "2")
        assert out == ["VISIT01/22/SER00169/IMG00021.dcm"]
