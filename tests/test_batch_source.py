"""Phase 7i-a -- opening a batch, which is the piece a notebook cannot inline.

7h moved the triage *pass* into the package and left the *sourcing* in
``tools/inspect_batch.py``: forty lines turning an input location into names, a
cheap header reader and a full loader. A notebook needing the same thing had
two options, and both are the shape this project keeps finding:

  * ``import boto3`` in a cell -- which ``test_notebook_thinness.py`` fails as
    ``imports:boto3``, because it is how every notebook here acquired its own
    listing, its own probe order and its own key rewriting;
  * ``glob("*.dcm")`` -- which finds none of the extension-less files that
    dominate this data.

So the tests that matter here are not "does it list files". They are:

  * the **reader/loader split** survives (cheap headers, whole objects only
    when sampled) -- that is defect #22's fix and it is easy to collapse;
  * a **missing local path raises** rather than reading as an empty batch;
  * ``from_config`` forwards **every** field, asserted by effect rather than
    by inspection, because a forwarding bug is silent;
  * the library still **prints nothing** and a local open never touches boto3.
"""
from __future__ import annotations

import os

import boto3
import pydicom
import pytest
from moto import mock_aws

from conftest import dataset_bytes, make_dataset, write_dataset
from deid_lab.runner.config import RunConfig
from deid_lab.runner.discovery import make_s3_client, parse_s3_uri
from deid_lab.triage import BatchSource, open_batch
from deid_lab.triage.grouping import group_by_layout

BUCKET = "batch-source-test"


def a_file(manufacturer="ACME", rows=64, cols=128):
    ds = make_dataset(rows=rows, cols=cols)
    ds.Manufacturer = manufacturer
    return dataset_bytes(ds)


@pytest.fixture
def s3():
    with mock_aws():
        client = boto3.client("s3", region_name="us-east-1")
        client.create_bucket(Bucket=BUCKET)
        yield client


def put(client, key, payload=None):
    client.put_object(Bucket=BUCKET, Key=key,
                      Body=a_file() if payload is None else payload)


@pytest.fixture
def local_batch(tmp_path):
    """A directory holding two DICOMs, one of them extension-less."""
    d = tmp_path / "batch"
    d.mkdir()
    write_dataset(make_dataset(rows=8, cols=8), d / "a.dcm")
    # No extension, no UID-style name: the dominant form in this data, and the
    # one a glob never finds. Discovery reaches it through the magic bytes.
    (d / "IMG00412123").write_bytes(a_file())
    return d


# ───────────────────────────────────────────────────────────────────────────
class TestOpeningALocalDirectory:
    def test_it_finds_an_extension_less_dicom(self, local_batch):
        src = open_batch(str(local_batch))
        assert {os.path.basename(n) for n in src.names} == {
            "a.dcm", "IMG00412123"}

    def test_names_are_sorted(self, tmp_path):
        """A subdirectory, because a flat one cannot show this.

        ``os.walk`` yields the root's own files before descending, and NTFS
        hands back a flat directory in roughly alphabetical order anyway -- so
        a flat fixture is already sorted and cannot tell the sort from its
        absence. ``z.dcm`` in the root and ``aaa/a.dcm`` below it are in walk
        order the wrong way round.

        It matters because callers slice by index: ``review_batch`` samples
        first/last/evenly-spaced per layout, and a pass that cannot be
        compared with the one before it is not a triage pass.
        """
        d = tmp_path / "b"
        (d / "aaa").mkdir(parents=True)
        write_dataset(make_dataset(rows=8, cols=8), d / "z.dcm")
        write_dataset(make_dataset(rows=8, cols=8), d / "aaa" / "a.dcm")

        walked = [os.path.join(r, f) for r, _d, fs in os.walk(d) for f in fs]
        assert walked != sorted(walked), "fixture cannot show the difference"

        assert list(open_batch(str(d)).names) == sorted(walked)

    def test_archives_are_reported_and_not_listed_as_files(self, tmp_path):
        d = tmp_path / "b"
        d.mkdir()
        write_dataset(make_dataset(rows=8, cols=8), d / "a.dcm")
        (d / "more.zip").write_bytes(b"PK\x03\x04")
        src = open_batch(str(d))
        assert [os.path.basename(n) for n in src.names] == ["a.dcm"]
        assert [os.path.basename(n) for n in src.archives] == ["more.zip"]

    def test_a_local_source_has_nothing_skipped_and_is_not_s3(self,
                                                              local_batch):
        src = open_batch(str(local_batch))
        assert (src.skipped, src.is_s3, src.bucket, src.prefix) == (
            0, False, None, None)

    def test_the_label_is_the_input(self, local_batch):
        assert open_batch(str(local_batch)).label == str(local_batch)

    def test_len_is_the_file_count(self, local_batch):
        assert len(open_batch(str(local_batch))) == 2


class TestAMissingLocalPathRaises:
    """``os.walk`` yields nothing for a path that is not there.

    Without this a typo reads as a clean report over zero files -- which is
    the exact failure this package exists to make impossible.
    """

    def test_a_path_that_does_not_exist(self, tmp_path):
        with pytest.raises(NotADirectoryError):
            open_batch(str(tmp_path / "nope"))

    def test_a_file_rather_than_a_directory(self, tmp_path):
        f = tmp_path / "one.dcm"
        write_dataset(make_dataset(rows=8, cols=8), f)
        with pytest.raises(NotADirectoryError):
            open_batch(str(f))

    def test_the_message_names_both_accepted_forms(self, tmp_path):
        with pytest.raises(NotADirectoryError, match="s3://"):
            open_batch(str(tmp_path / "nope"))


class TestOpeningAnS3Prefix:
    def test_it_lists_keys_and_counts_what_it_discarded(self, s3):
        put(s3, "p/a.dcm")
        put(s3, "p/b.dcm")
        put(s3, "p/notes.txt", b"hello")
        src = open_batch(f"s3://{BUCKET}/p/", s3_client=s3)
        assert list(src.names) == ["p/a.dcm", "p/b.dcm"]
        assert src.skipped == 1, (
            "a prefix full of unrecognised names must not look like an empty "
            "one"
        )

    def test_it_records_where_it_came_from(self, s3):
        put(s3, "p/a.dcm")
        src = open_batch(f"s3://{BUCKET}/p/", s3_client=s3)
        assert (src.is_s3, src.bucket, src.prefix) == (True, BUCKET, "p/")
        assert src.label == f"s3://{BUCKET}/p/"

    def test_archives_are_separated(self, s3):
        put(s3, "p/a.dcm")
        put(s3, "p/bundle.zip", b"PK\x03\x04")
        src = open_batch(f"s3://{BUCKET}/p/", s3_client=s3)
        assert list(src.names) == ["p/a.dcm"]
        assert list(src.archives) == ["p/bundle.zip"]

    def test_names_are_sorted(self, s3):
        for key in ("p/m.dcm", "p/a.dcm", "p/z.dcm"):
            put(s3, key)
        src = open_batch(f"s3://{BUCKET}/p/", s3_client=s3)
        assert list(src.names) == ["p/a.dcm", "p/m.dcm", "p/z.dcm"]

    def test_probe_magic_off_drops_the_extension_less_keys(self, s3):
        """The option reaches ``list_s3_objects``, asserted by its effect."""
        put(s3, "p/a.dcm")
        put(s3, "p/IMG00412123")
        with_probe = open_batch(f"s3://{BUCKET}/p/", s3_client=s3)
        without = open_batch(f"s3://{BUCKET}/p/", s3_client=s3,
                             probe_magic=False)
        assert list(with_probe.names) == ["p/IMG00412123", "p/a.dcm"]
        assert list(without.names) == ["p/a.dcm"]

    def test_exclude_dir_reaches_the_listing(self, s3):
        put(s3, "p/keep/a.dcm")
        put(s3, "p/drop/b.dcm")
        src = open_batch(f"s3://{BUCKET}/p/", s3_client=s3,
                         exclude_dir="drop")
        assert list(src.names) == ["p/keep/a.dcm"]

    def test_an_injected_client_is_used_rather_than_a_new_one(
            self, monkeypatch, s3):
        """Injection is the documented contract and moto hides its absence.

        Under ``mock_aws`` a freshly built client works just as well, so a
        source that ignored ``s3_client=`` would pass every other test here --
        while a caller holding an assumed-role session, a custom endpoint or a
        retry config would find none of it applied.
        """
        put(s3, "p/a.dcm")

        def explode(**_kwargs):
            raise AssertionError("an injected client must be used as given")

        monkeypatch.setattr("deid_lab.triage.source.make_s3_client", explode)
        src = open_batch(f"s3://{BUCKET}/p/", s3_client=s3)
        assert list(src.names) == ["p/a.dcm"]
        # Both closures, not just the listing.
        assert src.header_reader("p/a.dcm") is not None
        assert "PixelData" in src.load("p/a.dcm")


class TestTheReaderAndTheLoaderAreNotInterchangeable:
    """The split is defect #22's fix, and collapsing it is silent.

    ``header_reader`` is cheap -- a range request on S3, ``stop_before_pixels``
    everywhere -- and ``load`` pulls the whole file. Grouping a batch of
    multi-frame ultrasound through ``load`` downloads hundreds of gigabytes to
    read a few tags, and nothing about the result would look wrong.
    """

    def test_the_header_reader_stops_before_pixels(self, local_batch):
        src = open_batch(str(local_batch))
        ds = src.header_reader(src.names[0])
        assert ds is not None and "PixelData" not in ds

    def test_the_loader_brings_the_pixels(self, local_batch):
        src = open_batch(str(local_batch))
        ds = src.load(src.names[0])
        assert "PixelData" in ds and ds.pixel_array.size

    def test_the_same_two_hold_for_s3(self, s3):
        put(s3, "p/a.dcm")
        src = open_batch(f"s3://{BUCKET}/p/", s3_client=s3)
        assert "PixelData" not in src.header_reader("p/a.dcm")
        assert "PixelData" in src.load("p/a.dcm")

    def test_the_s3_reader_asks_for_a_range_first(self, s3):
        """4 KB, not the object. The tally is on the reader itself."""
        put(s3, "p/a.dcm")
        src = open_batch(f"s3://{BUCKET}/p/", s3_client=s3)
        src.header_reader("p/a.dcm")
        assert src.header_reader.requests[4096] == 1
        assert src.header_reader.requests["whole"] == 0

    def test_grouping_s3_keys_through_this_source_does_not_collapse(self, s3):
        """Defect #22 end to end: the source supplies the right reader."""
        put(s3, "p/a.dcm", a_file("GE"))
        put(s3, "p/b.dcm", a_file("Philips"))
        src = open_batch(f"s3://{BUCKET}/p/", s3_client=s3)
        groups = group_by_layout(src.names, reader=src.header_reader)
        assert len(groups) == 2
        # The defect's signature was one group whose every keyed field was
        # MISSING. Assert on the field that actually distinguishes them, not
        # on the whole label -- the fixture leaves other tags genuinely unset,
        # so ``(none)`` appearing anywhere in it is correct.
        assert {dict(g.key.fields)["Manufacturer"] for g in groups} == {
            "GE", "Philips"}


class TestFromConfig:
    """Every field forwarded, asserted by effect. A forwarding bug is silent."""

    def _cfg(self, **kw):
        return RunConfig(recipe_path="r.dicom", **kw)

    def test_a_local_input_path(self, local_batch):
        src = BatchSource.from_config(self._cfg(input_path=str(local_batch)))
        assert len(src.names) == 2

    def test_an_s3_input_path(self, s3):
        put(s3, "p/a.dcm")
        src = BatchSource.from_config(
            self._cfg(input_path=f"s3://{BUCKET}/p/"), s3_client=s3)
        assert list(src.names) == ["p/a.dcm"] and src.bucket == BUCKET

    def test_the_injected_client_is_forwarded(self, monkeypatch, s3):
        """Dropping it here is invisible under moto, and it survived a mutation.

        ``open_batch`` has the same guard, but passing through ``from_config``
        is a second hop: the test above proves the *call* works, not that the
        caller's client was the one used -- a freshly built client works just
        as well against a mock.
        """
        put(s3, "p/a.dcm")

        def explode(**_kwargs):
            raise AssertionError("from_config must forward s3_client")

        monkeypatch.setattr("deid_lab.triage.source.make_s3_client", explode)
        src = BatchSource.from_config(
            self._cfg(input_path=f"s3://{BUCKET}/p/"), s3_client=s3)
        assert list(src.names) == ["p/a.dcm"]

    def test_probe_magic_is_forwarded(self, s3):
        put(s3, "p/IMG00412123")
        on = BatchSource.from_config(
            self._cfg(input_path=f"s3://{BUCKET}/p/"), s3_client=s3)
        off = BatchSource.from_config(
            self._cfg(input_path=f"s3://{BUCKET}/p/", probe_magic=False),
            s3_client=s3)
        assert len(on.names) == 1 and len(off.names) == 0

    def test_exclude_dir_is_forwarded(self, s3):
        put(s3, "p/keep/a.dcm")
        put(s3, "p/drop/b.dcm")
        src = BatchSource.from_config(
            self._cfg(input_path=f"s3://{BUCKET}/p/", exclude_dir="drop"),
            s3_client=s3)
        assert list(src.names) == ["p/keep/a.dcm"]

    def test_the_credentials_reach_the_client_builder(self, monkeypatch,
                                                      local_batch):
        """Region and keys are forwarded, not defaulted.

        Checked at the builder rather than through moto, which accepts
        anything -- the failure being guarded against is ``from_config``
        dropping a field, and that is visible here and nowhere else.
        """
        seen = {}

        def fake(**kwargs):
            seen.update(kwargs)
            raise RuntimeError("stop here")

        monkeypatch.setattr("deid_lab.triage.source.make_s3_client", fake)
        cfg = self._cfg(input_path="s3://b/p/", aws_region="eu-west-2",
                        aws_access_key_id="AK", aws_secret_access_key="SK")
        with pytest.raises(RuntimeError):
            BatchSource.from_config(cfg)
        assert seen == {"region": "eu-west-2", "access_key": "AK",
                        "secret_key": "SK"}


class TestItStaysOutOfTheWay:
    def test_opening_a_local_batch_never_builds_an_s3_client(
            self, monkeypatch, local_batch):
        def explode(**_kwargs):
            raise AssertionError("a local open must not touch boto3")

        monkeypatch.setattr("deid_lab.triage.source.make_s3_client", explode)
        assert len(open_batch(str(local_batch)).names) == 2

    def test_it_prints_nothing(self, capsys, local_batch):
        """Same rule as ``triage.review``: a driver owns the format."""
        src = open_batch(str(local_batch))
        src.header_reader(src.names[0])
        src.load(src.names[0])
        captured = capsys.readouterr()
        assert captured.out == "" and captured.err == ""

    def test_a_source_is_frozen(self, local_batch):
        src = open_batch(str(local_batch))
        with pytest.raises(Exception):
            src.names = ()


# ───────────────────────────────────────────────────────────────────────────
class TestParseS3Uri:
    @pytest.mark.parametrize("uri,expected", [
        ("s3://bucket/prefix/", ("bucket", "prefix/")),
        ("s3://bucket/a/b/c", ("bucket", "a/b/c")),
        ("s3://bucket/", ("bucket", "")),
        ("s3://bucket", ("bucket", "")),
    ])
    def test_it_splits(self, uri, expected):
        assert parse_s3_uri(uri) == expected

    def test_only_the_leading_scheme_is_stripped(self):
        """The replaced spelling used ``.replace``, which strips it anywhere.

        An S3 key may contain any UTF-8. Latent rather than observed, but the
        two spellings disagree and only one of them is right.
        """
        assert parse_s3_uri("s3://bucket/dir/s3://odd/name") == (
            "bucket", "dir/s3://odd/name")

    @pytest.mark.parametrize("bad", ["/local/path", "bucket/prefix", ""])
    def test_a_non_s3_uri_raises(self, bad):
        with pytest.raises(ValueError, match="Not an s3"):
            parse_s3_uri(bad)


class TestMakeS3Client:
    """One place builds a client. Two had drifted before they were merged."""

    def test_the_region_is_applied(self):
        with mock_aws():
            assert make_s3_client(region="eu-west-2").meta.region_name == \
                "eu-west-2"

    def test_an_empty_credential_is_not_sent_as_an_empty_key(self,
                                                             monkeypatch):
        """``or None`` lets boto3's own resolution run. Measured, not assumed.

        A literal empty string is a *supplied* credential as far as botocore
        is concerned: it resolves to an access key of ``""`` and the
        environment, the shared config and the instance role all stop being
        consulted. ``RunConfig``'s two credential fields default to ``None``
        but a notebook or a ``.env`` will readily produce ``""``, and the
        failure then surfaces as an auth error a long way from its cause.
        """
        monkeypatch.setenv("AWS_ACCESS_KEY_ID", "FROM-ENVIRONMENT")
        monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", "SECRET-FROM-ENVIRONMENT")

        client = make_s3_client(region="us-east-1", access_key="",
                                secret_key="")

        resolved = client._request_signer._credentials
        assert resolved is not None and resolved.access_key == \
            "FROM-ENVIRONMENT"

    def test_the_runner_inherits_the_uri_fix(self):
        """Not just "the helper exists" -- the runner has its behaviour.

        A mutation putting the old ``.replace("s3://", "")`` back inside
        ``DeidRunner._split_uri`` survived, because every other input in the
        suite makes the two spellings agree. This is the one that does not.
        """
        from deid_lab.runner.runner import DeidRunner

        runner = DeidRunner.__new__(DeidRunner)
        runner.config = RunConfig(recipe_path="r.dicom",
                                  input_path=f"s3://{BUCKET}/a/s3://odd/")
        assert runner._split_uri() == (BUCKET, "a/s3://odd/")

    def test_the_runner_builds_its_client_through_this(self, monkeypatch):
        """``DeidRunner.s3_client`` was the second copy; now it is a caller."""
        from deid_lab.runner.runner import DeidRunner

        seen = {}
        monkeypatch.setattr(
            "deid_lab.runner.runner.make_s3_client",
            lambda **kw: seen.update(kw) or "a-client")
        runner = DeidRunner.__new__(DeidRunner)
        runner.config = RunConfig(recipe_path="r.dicom",
                                  aws_region="ap-south-1",
                                  aws_access_key_id="AK",
                                  aws_secret_access_key="SK")
        runner._s3_client = None
        assert runner.s3_client == "a-client"
        assert seen == {"region": "ap-south-1", "access_key": "AK",
                        "secret_key": "SK"}


class TestTheNotebookCanReachIt:
    """The whole point: a thin notebook opens a batch with a public import."""

    def test_it_is_on_the_package_surface(self):
        import deid_lab.triage as triage

        assert "open_batch" in triage.__all__
        assert "BatchSource" in triage.__all__

    def test_neither_name_is_private(self):
        for name in ("open_batch", "BatchSource"):
            assert not name.startswith("_"), (
                "test_notebook_thinness fails a notebook that imports a "
                "private name from deid_lab"
            )


class TestTheToolNoLongerCarriesIt:
    """7h moved the pass; this moved the sourcing. Neither may come back."""

    def test_inspect_batch_defines_no_discover(self):
        import ast
        import pathlib

        src = (pathlib.Path(__file__).resolve().parents[1]
               / "tools" / "inspect_batch.py").read_text(encoding="utf-8")
        tree = ast.parse(src)
        names = {n.name for n in ast.walk(tree)
                 if isinstance(n, ast.FunctionDef)}
        assert names == {"main", "progress"}, (
            f"the driver grew logic back: {sorted(names)}"
        )

    def test_inspect_batch_imports_no_boto3(self):
        """By AST, not by substring: the docstring names it as a dependency.

        Saying "boto3 is needed for s3://" is true and should stay. Reaching
        for it is the thing that moved.
        """
        import ast
        import pathlib

        src = (pathlib.Path(__file__).resolve().parents[1]
               / "tools" / "inspect_batch.py").read_text(encoding="utf-8")
        modules = set()
        for node in ast.walk(ast.parse(src)):
            if isinstance(node, ast.Import):
                modules.update(a.name.split(".")[0] for a in node.names)
            elif isinstance(node, ast.ImportFrom) and node.module:
                modules.add(node.module.split(".")[0])
        assert "boto3" not in modules


def test_the_loader_returns_a_dataset_not_bytes(local_batch):
    """``review_batch`` calls ``.pixel_array`` on whatever this hands back."""
    src = open_batch(str(local_batch))
    assert isinstance(src.load(src.names[0]), pydicom.dataset.Dataset)
