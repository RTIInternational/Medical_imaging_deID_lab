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

import ast
import os
import pathlib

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
        # The pool is sized to io_workers (32 by default): the probe shares
        # this client across that many threads -- see test_io_workers.py.
        assert seen == {"region": "eu-west-2", "access_key": "AK",
                        "secret_key": "SK", "max_pool_connections": 32}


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
                        "secret_key": "SK", "max_pool_connections": 32}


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


# ───────────────────────────────────────────────────────────── defect #30 ──
#: The same relative tree on disk and under an S3 prefix. Files beside
#: subdirectories, so a local walk and a sorted list disagree (#31), and
#: archives, because selection slices those by index too.
SEL_TREE = ("z.dcm", "aaa/a.dcm", "aaa/b.dcm", "mmm/c.dcm", "mmm/draft_c.dcm")
SEL_ZIPS = ("z.zip", "aaa/a.zip")
SEL_PREFIX = "p/"

#: Every shape of selection the notebook's config cell can express, run on
#: both sides. The slash-anchored case was S3-only until #33: a "/" in a term
#: never matched a Windows path, so on local input it selected nothing.
SELECTIONS = [
    ("no selection", {}),
    ("one term", {"path_filter": ("aaa",)}),
    ("AND of two terms", {"path_filter": ("aaa", "b.dcm"),
                          "require_all_filters": True}),
    ("OR of two terms", {"path_filter": ("aaa", "mmm"),
                         "require_all_filters": False}),
    ("start_index", {"start_index": 1}),
    ("max_files", {"max_files": 2}),
    ("file_indices", {"file_indices": "0,2"}),
    ("filter, then index", {"path_filter": ("aaa", "mmm"),
                            "require_all_filters": False,
                            "start_index": 1, "max_files": 2}),
    ("selects nothing", {"path_filter": ("nope",)}),
    ("slash-anchored", {"path_filter": ("/aaa/",)}),
]


@pytest.fixture
def sel_recipe(tmp_path):
    path = tmp_path / "r.dicom"
    path.write_text("FORMAT dicom\n\n%header\n\nBLANK PatientName\n",
                    encoding="utf-8")
    return str(path)


@pytest.fixture
def sel_local(tmp_path):
    import zipfile

    d = tmp_path / "sel"
    for rel in SEL_TREE:
        (d / rel).parent.mkdir(parents=True, exist_ok=True)
        write_dataset(make_dataset(rows=8, cols=8), d / rel)
    for rel in SEL_ZIPS:
        (d / rel).parent.mkdir(parents=True, exist_ok=True)
        zipfile.ZipFile(d / rel, "w").close()
    return str(d)


@pytest.fixture
def sel_s3(s3, sel_local):
    for rel in SEL_TREE + SEL_ZIPS:
        s3.put_object(Bucket=BUCKET, Key=SEL_PREFIX + rel,
                      Body=(pathlib.Path(sel_local) / rel).read_bytes())
    return s3


def _sel_cfg(recipe, input_path, **selection):
    return RunConfig(recipe_path=recipe, input_path=input_path, output=None,
                     mode="scan", enable_ocr=False, use_gliner=False,
                     use_builtin_patterns=False, **selection)


def _run_plan(cfg, s3_client=None):
    from deid_lab.observer import NullObserver
    from deid_lab.runner import DeidRunner

    runner = DeidRunner(cfg, observer=NullObserver(), s3_client=s3_client)
    return runner.select(runner.discover())


class TestTheReviewFollowsTheRunsSelection:
    """Defect #30. The review steps ignored all five selection settings.

    Reported 2026-09-30: with ``path_filter`` narrowed to 8 of 5,000
    patients, the notebook's cell 8 read 5,000 headers, cell 10 printed 5,000
    patients' original IDs, and cell 13's pixel sample opened **none of the 8**
    -- while cell 20 ran exactly the 8. ``from_config`` forwarded
    ``input_path``, credentials, ``exclude_dir`` and ``probe_magic`` and
    nothing else. ``TestFromConfig`` above says "a forwarding bug is silent",
    and this was one it did not cover.

    The notebook promises "the settings you see are the settings that run"
    and "the review must describe the settings you are about to use". For
    *which files*, neither was true.

    The invariant: **the review looks at exactly the files the run will
    process, in the same order.** Order matters as much as membership --
    ``start_index`` and ``file_indices`` are positions -- which is why #31
    had to land first.
    """

    @pytest.mark.parametrize("label,selection", SELECTIONS,
                             ids=[s[0] for s in SELECTIONS])
    def test_local_review_and_run_select_the_same_files(
            self, sel_recipe, sel_local, label, selection):
        cfg = _sel_cfg(sel_recipe, sel_local, **selection)
        plan = _run_plan(cfg)
        src = BatchSource.from_config(cfg)
        assert src.names == plan.dicom, label
        assert src.archives == plan.archives, label

    @pytest.mark.parametrize("label,selection", SELECTIONS,
                             ids=[s[0] for s in SELECTIONS])
    def test_s3_review_and_run_select_the_same_files(
            self, sel_recipe, sel_s3, label, selection):
        cfg = _sel_cfg(sel_recipe, f"s3://{BUCKET}/{SEL_PREFIX}", **selection)
        plan = _run_plan(cfg, s3_client=sel_s3)
        src = BatchSource.from_config(cfg, s3_client=sel_s3)
        assert src.names == plan.dicom, label
        assert src.archives == plan.archives, label

    def test_the_matrix_actually_narrows(self, sel_recipe, sel_local):
        """Guard on the guard: two unfiltered lists are also equal.

        Every case but "no selection" must select fewer than everything, or
        the equality above could pass by never filtering either side -- which
        is precisely the state before this fix for the one surface it tested.
        """
        total = len(SEL_TREE)
        for label, selection in SELECTIONS[1:]:
            plan = _run_plan(_sel_cfg(sel_recipe, sel_local, **selection))
            assert len(plan.dicom) < total, label

    def test_the_selection_is_applied_once_not_twice(self, sel_recipe,
                                                     sel_local):
        """Index selection is not idempotent. ``start_index=1`` applied twice
        skips two files; a review that re-applied the run's selection to an
        already-selected list would be off by one -- or worse, silently."""
        cfg = _sel_cfg(sel_recipe, sel_local, start_index=1)
        src = BatchSource.from_config(cfg)
        assert len(src.names) == len(SEL_TREE) - 1

    def test_the_whole_batch_is_still_available_on_request(
            self, sel_recipe, sel_local):
        """``apply_selection=False`` is for looking at a batch before deciding
        how to narrow it -- the one legitimate reason to see beyond it."""
        cfg = _sel_cfg(sel_recipe, sel_local, path_filter=("aaa",))
        whole = BatchSource.from_config(cfg, apply_selection=False)
        assert whole.names == open_batch(sel_local).names
        assert whole.discovered is None

    def test_the_narrowing_is_reported(self, sel_recipe, sel_local):
        """"8 selected of 5,000 found", not "8 files" -- a wrong filter and a
        small prefix must not read the same.

        Since #35 ``path_filter`` narrows at listing, so its share of the
        narrowing is ``matched`` of ``listed``; ``discovered`` is what the
        positional settings then narrowed from."""
        cfg = _sel_cfg(sel_recipe, sel_local, path_filter=("aaa",))
        src = BatchSource.from_config(cfg)
        assert len(src.names) == 2 and len(src.archives) == 1
        assert (src.matched, src.listed) == (3, len(SEL_TREE) + len(SEL_ZIPS))
        cfg = _sel_cfg(sel_recipe, sel_local, start_index=1)
        src = BatchSource.from_config(cfg)
        assert src.discovered == len(SEL_TREE)
        assert src.discovered_archives == len(SEL_ZIPS)

    def test_open_batch_itself_selects_nothing(self, sel_local):
        """The low-level entry point stays raw; ``tools/inspect_batch.py``
        uses it with its own settings."""
        src = open_batch(sel_local)
        assert len(src.names) == len(SEL_TREE) and src.discovered is None


class TestASelectionThatKeepsNothingSaysSo:
    """Found while writing #30: the default ``require_all_filters=True``
    turns a list of eight IDs into "a path containing all eight", which is
    none of them. The run reported zero units and nothing said why. The
    warning fires from ``RunPlan.filter``, so the review (cell 8, before the
    models load) and the run both say it.
    """

    def _warnings(self, caplog):
        return [r.getMessage() for r in caplog.records
                if r.levelname == "WARNING"]

    #: Since #35 a filter matching nothing is caught at listing, where the
    #: count is names listed -- five files and two archives -- not DICOMs.
    LISTED = "0 of 7"

    def test_the_review_warns(self, sel_recipe, sel_local, caplog):
        cfg = _sel_cfg(sel_recipe, sel_local, path_filter=("nope",))
        with caplog.at_level("WARNING", logger="deid_lab"):
            BatchSource.from_config(cfg)
        msgs = self._warnings(caplog)
        assert msgs and self.LISTED in msgs[0], msgs

    def test_the_run_warns(self, sel_recipe, sel_local, caplog):
        cfg = _sel_cfg(sel_recipe, sel_local, path_filter=("nope",))
        with caplog.at_level("WARNING", logger="deid_lab"):
            _run_plan(cfg)
        assert any(self.LISTED in m for m in self._warnings(caplog))

    def test_it_names_the_and_trap(self, sel_recipe, sel_local, caplog):
        cfg = _sel_cfg(sel_recipe, sel_local, path_filter=("aaa", "mmm"),
                       require_all_filters=True)
        with caplog.at_level("WARNING", logger="deid_lab"):
            BatchSource.from_config(cfg)
        assert any("require_all_filters" in m for m in self._warnings(caplog))

    def test_silent_when_something_is_kept(self, sel_recipe, sel_local,
                                           caplog):
        cfg = _sel_cfg(sel_recipe, sel_local, path_filter=("aaa",))
        with caplog.at_level("WARNING", logger="deid_lab"):
            BatchSource.from_config(cfg)
        assert not [m for m in self._warnings(caplog) if "0 of" in m]

    def test_silent_for_an_empty_batch(self, sel_recipe, tmp_path, caplog):
        """0 of 0 is an empty input, not a selection problem."""
        empty = tmp_path / "empty"
        empty.mkdir()
        cfg = _sel_cfg(sel_recipe, str(empty), path_filter=("aaa",))
        with caplog.at_level("WARNING", logger="deid_lab"):
            BatchSource.from_config(cfg)
        assert not [m for m in self._warnings(caplog) if "0 of" in m]


class TestTheReviewOnlyTouchesSelectedFiles:
    """The two harms of #30 that are not about correctness: cost and PHI.

    30 objects, a selection of 3. Before the fix the review read all 30
    headers -- on S3, 5,000 range requests to process 8 -- and printed every
    patient's original identifiers to process 3.
    """

    N = 30
    WANT = ("p03", "p17", "p29")

    @pytest.fixture
    def batch(self, s3):
        for i in range(self.N):
            put(s3, f"{SEL_PREFIX}p{i:02d}/IM001.dcm")
        return s3

    def _cfg(self, recipe):
        return _sel_cfg(recipe, f"s3://{BUCKET}/{SEL_PREFIX}",
                        path_filter=tuple(f"/{w}/" for w in self.WANT),
                        require_all_filters=False)

    def test_only_selected_headers_are_read(self, sel_recipe, batch):
        from deid_lab.triage import survey_headers

        requested = []

        class Spy:
            def __init__(self, inner):
                self._inner = inner

            def get_object(self, **kw):
                requested.append(kw["Key"])
                return self._inner.get_object(**kw)

            def __getattr__(self, name):
                return getattr(self._inner, name)

        src = BatchSource.from_config(self._cfg(sel_recipe),
                                      s3_client=Spy(batch))
        requested.clear()                       # discovery's own calls aside
        survey_headers(src.names, src.header_reader, tags=["PatientID"])
        folders = {k.split("/")[1] for k in requested}
        assert folders == set(self.WANT), sorted(folders)

    def test_the_pixel_sample_is_drawn_from_the_selection(self, sel_recipe,
                                                          batch):
        from deid_lab.triage import group_rows, survey_headers

        cfg = self._cfg(sel_recipe)
        src = BatchSource.from_config(cfg, s3_client=batch)
        plan = _run_plan(cfg, s3_client=batch)
        rows = survey_headers(src.names, src.header_reader,
                              tags=["PatientID", "Manufacturer"])
        sampled = {n for g in group_rows(rows) for n in g.sample(3)}
        assert sampled and sampled <= set(plan.dicom)


class TestSeparatorsMeanTheSameEverywhere:
    """Defect #33. A ``path_filter`` term containing ``/`` never matched a
    local Windows path.

    The match was ``term.lower() in path.lower()`` on the raw strings, and a
    Windows path is written with ``\\``. So ``"/12/"`` -- the anchoring that
    keeps ``"12"`` from also matching ``112`` and ``1200`` -- selected 1 of 3
    S3 keys and **0 of 3 local paths**, and ``"\\12\\"`` did the reverse. On
    the real corpus every forward-slash term selected nothing, including a
    two-segment ``Imaging_Phantom_FallTest/123789``. Found writing #30.

    It is #32's defect in the other setting: #32 normalised separators for
    ``exclude_dir`` on local input only. The rule is now one sentence --
    **``/`` and ``\\`` mean the same in ``path_filter`` and ``exclude_dir``,
    on local and S3** -- so a term means the same thing wherever it runs.
    Case handling is unchanged and still differs by setting: ``path_filter``
    ignores case, ``exclude_dir`` does not.
    """

    TERMS = ["/aaa/", "\\aaa\\", "aaa/b.dcm", "aaa\\b.dcm", "AAA/", "/mmm/draft"]

    @staticmethod
    def _rel_local(paths, root):
        return sorted(os.path.relpath(p, root).replace(os.sep, "/")
                      for p in paths)

    @pytest.mark.parametrize("term", TERMS)
    def test_a_term_selects_the_same_files_locally_and_on_s3(
            self, sel_recipe, sel_local, sel_s3, term):
        local = _run_plan(_sel_cfg(sel_recipe, sel_local, path_filter=(term,)))
        remote = _run_plan(_sel_cfg(sel_recipe, f"s3://{BUCKET}/{SEL_PREFIX}",
                                    path_filter=(term,)), s3_client=sel_s3)
        got = self._rel_local(local.dicom, sel_local)
        assert got, f"{term!r} selected nothing locally"
        assert got == sorted(k[len(SEL_PREFIX):] for k in remote.dicom), term

    @pytest.mark.parametrize("term", TERMS)
    def test_the_review_agrees_locally(self, sel_recipe, sel_local, term):
        """Non-empty on purpose. Before #33 the review and the run both
        selected *nothing* for these terms -- and agreed. An agreement test
        is satisfied by two empty lists."""
        cfg = _sel_cfg(sel_recipe, sel_local, path_filter=(term,))
        names = BatchSource.from_config(cfg).names
        assert names, f"{term!r} selected nothing"
        assert names == _run_plan(cfg).dicom

    def test_anchoring_still_anchors(self, sel_recipe, sel_local):
        """The point of the slash: "/aaa/" is the folder, not any path with
        "aaa" in it. A normalisation that dropped separators instead of
        unifying them would pass the parity tests and break this."""
        (pathlib.Path(sel_local) / "xaaa").mkdir()
        write_dataset(make_dataset(rows=8, cols=8),
                      pathlib.Path(sel_local) / "xaaa" / "q.dcm")
        plan = _run_plan(_sel_cfg(sel_recipe, sel_local, path_filter=("/aaa/",)))
        assert self._rel_local(plan.dicom, sel_local) == ["aaa/a.dcm", "aaa/b.dcm"]

    def test_exclude_dir_on_s3_takes_either_separator(self, sel_recipe, sel_s3):
        """The S3 half of the one rule: #32 normalised local only."""
        cfg = _sel_cfg(sel_recipe, f"s3://{BUCKET}/{SEL_PREFIX}",
                       exclude_dir="aaa\\a")
        plan = _run_plan(cfg, s3_client=sel_s3)
        assert f"{SEL_PREFIX}aaa/a.dcm" not in plan.dicom
        assert f"{SEL_PREFIX}aaa/b.dcm" in plan.dicom

    def test_preflight_uses_the_same_rule_on_s3(self, sel_recipe):
        cfg = _sel_cfg(sel_recipe, "s3://b/data/batch/", exclude_dir="data\\batch")
        assert "self-excluding-prefix" in [f.check for f in cfg.validate().errors]


class TestSelectionIsReadInOnePlace:
    """Structural. The five settings are read by ``RunConfig.selection`` and
    nowhere else -- not in the runner, not in triage, not in the notebook.

    #30 existed because two surfaces each decided which files to look at, and
    only one of them had been told. ``to_pipeline_kwargs`` is the precedent:
    a mapping written out by hand in two places is the thing that drifts. A
    sixth selection setting added later has to go through ``selection()``,
    and so reaches both surfaces at once.

    The notebook is scanned too, for a specific reason: re-applying the
    selection in a cell -- the workaround offered before this fix -- is
    **not idempotent** (``start_index=10`` twice skips 20), so a notebook
    doing it after the library does would silently look at the wrong files.
    """

    FIELDS = {"path_filter", "require_all_filters", "start_index",
              "max_files", "file_indices"}
    #: (qualified function, why it may read them)
    ALLOWED = {
        "RunConfig.selection": "the one reader",
        "RunConfig.__post_init__": "normalises path_filter to a tuple; "
                                   "does not select",
        "PdfReviewConfig.selection": "the PDF pipeline's one reader (5-1)",
        "PdfReviewConfig.__post_init__": "normalises path_filter to a tuple; "
                                         "does not select",
        "_pdf_review_options": "deid-lab pdf-review's options read the five "
                               "fields' class defaults to declare them (6-3: "
                               "default=PdfReviewConfig.<field>, never a "
                               "literal); a default is not a selection",
    }

    def _readers(self, tree):
        found = set()

        def visit(node, scope):
            for child in ast.iter_child_nodes(node):
                if isinstance(child, ast.ClassDef):
                    visit(child, scope + [child.name])
                elif isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    visit(child, scope + [child.name])
                else:
                    if (isinstance(child, ast.Attribute)
                            and child.attr in self.FIELDS
                            and isinstance(child.ctx, ast.Load)):
                        found.add((".".join(scope[-2:]) or "<module>",
                                   child.attr))
                    visit(child, scope)

        visit(tree, [])
        return found

    def test_the_package_reads_them_in_one_place(self):
        root = pathlib.Path(__file__).resolve().parents[1] / "deid_lab"
        offenders = []
        for path in sorted(root.rglob("*.py")):
            tree = ast.parse(path.read_text(encoding="utf-8"))
            for where, attr in self._readers(tree):
                if where not in self.ALLOWED:
                    offenders.append(f"{path.relative_to(root)}: {where} "
                                     f"reads .{attr}")
        assert not offenders, (
            "selection settings read outside RunConfig.selection():\n  "
            + "\n  ".join(offenders)
            + "\nRoute them through cfg.selection() so the review and the run "
              "cannot select differently (#30).")

    def test_the_one_reader_reads_all_five(self):
        """Or a field dropped from selection() would reach neither surface
        and this class would still be satisfied."""
        from deid_lab.runner import config as config_mod

        tree = ast.parse(pathlib.Path(config_mod.__file__)
                         .read_text(encoding="utf-8"))
        read = {attr for where, attr in self._readers(tree)
                if where == "RunConfig.selection"}
        assert read == self.FIELDS, sorted(self.FIELDS - read)

    def test_the_notebook_does_not_reapply_them(self):
        import json

        nb = (pathlib.Path(__file__).resolve().parents[1]
              / "examples" / "configure_and_run.ipynb")
        cells = json.loads(nb.read_text(encoding="utf-8-sig"))["cells"]
        offenders = []
        for i, c in enumerate(cells):
            if c["cell_type"] != "code":
                continue
            for where, attr in self._readers(ast.parse("".join(c["source"]))):
                offenders.append(f"cell {i} reads .{attr}")
        assert not offenders, offenders


# ───────────────────────────────────────────────────────────── defect #35 ──
class TestOnlyMatchingNamesAreProbed:
    """Defect #35. ``path_filter`` ran after the magic-byte probe.

    Reported 2026-10-01: narrowed to a handful of patients, the run logged
    ``Probing 480844 unrecognised keys for DICOM magic bytes`` -- one range
    request per key under the prefix, in the review and again in the run,
    for files the selection discarded a moment later. Discovery listed,
    classified and probed everything; selection came afterwards.

    ``path_filter`` is a test on the name alone and the probe is per key, so
    filtering first selects **exactly the same files** and probes only the
    ones that can be kept. The positional settings -- ``start_index``,
    ``max_files``, ``file_indices`` -- count DICOMs, so they still need the
    probe's answer and stay where they were.

    Every key here is extension-less, the dominant form in the target data,
    so name-based detection classifies none of them and every listed key
    reaches the probe unless the filter stops it first.
    """

    N = 30
    WANT = ("p03", "p17", "p29")

    @pytest.fixture
    def batch(self, s3):
        for i in range(self.N):
            put(s3, f"{SEL_PREFIX}p{i:02d}/IMG00412123")
            put(s3, f"{SEL_PREFIX}p{i:02d}/NOTES", b"not a dicom")
        return s3

    @pytest.fixture
    def local(self, tmp_path):
        d = tmp_path / "flat"
        for i in range(self.N):
            (d / f"p{i:02d}").mkdir(parents=True)
            (d / f"p{i:02d}" / "IMG00412123").write_bytes(a_file())
            (d / f"p{i:02d}" / "NOTES").write_bytes(b"not a dicom")
        return str(d)

    def _sel(self):
        return {"path_filter": tuple(f"/{w}/" for w in self.WANT),
                "require_all_filters": False}

    def _s3_cfg(self, recipe, **selection):
        return _sel_cfg(recipe, f"s3://{BUCKET}/{SEL_PREFIX}",
                        **(self._sel() if not selection else selection))

    @staticmethod
    def _spy(inner, probed):
        class Spy:
            def get_object(self, **kw):
                if "Range" in kw:
                    probed.append(kw["Key"])
                return inner.get_object(**kw)

            def __getattr__(self, name):
                return getattr(inner, name)

        return Spy()

    @staticmethod
    def _folders(names):
        return {pathlib.PurePosixPath(n.replace("\\", "/")).parent.name
                for n in names}

    # ── the cost ─────────────────────────────────────────────────────────
    def test_the_review_probes_only_matching_keys(self, sel_recipe, batch):
        probed = []
        src = BatchSource.from_config(self._s3_cfg(sel_recipe),
                                      s3_client=self._spy(batch, probed))
        assert self._folders(probed) == set(self.WANT), sorted(probed)
        assert len(probed) == 2 * len(self.WANT)
        assert self._folders(src.names) == set(self.WANT)

    def test_the_run_probes_only_matching_keys(self, sel_recipe, batch):
        probed = []
        plan = _run_plan(self._s3_cfg(sel_recipe),
                         s3_client=self._spy(batch, probed))
        assert self._folders(probed) == set(self.WANT), sorted(probed)
        assert self._folders(plan.dicom) == set(self.WANT)

    def test_a_local_run_opens_only_matching_files(self, sel_recipe, local,
                                                   monkeypatch):
        """The local probe opens the file; on a mounted share that is the
        same cost in another form."""
        from deid_lab.runner import discovery

        opened = []
        real = discovery.is_dicom_file

        def spy(path):
            opened.append(path)
            return real(path)

        monkeypatch.setattr(discovery, "is_dicom_file", spy)
        cfg = _sel_cfg(sel_recipe, local, **self._sel())
        plan = _run_plan(cfg)
        assert self._folders(opened) == set(self.WANT), sorted(opened)
        opened.clear()
        src = BatchSource.from_config(cfg)
        assert self._folders(opened) == set(self.WANT), sorted(opened)
        assert src.names == plan.dicom and len(plan.dicom) == len(self.WANT)

    def test_surveying_the_whole_batch_still_probes_everything(
            self, sel_recipe, batch):
        """``apply_selection=False`` exists to see beyond the selection."""
        probed = []
        BatchSource.from_config(self._s3_cfg(sel_recipe),
                                s3_client=self._spy(batch, probed),
                                apply_selection=False)
        assert len(probed) == 2 * self.N

    # ── the answer does not change ───────────────────────────────────────
    @pytest.mark.parametrize("label,selection", SELECTIONS,
                             ids=[s[0] for s in SELECTIONS])
    def test_the_same_files_as_filtering_afterwards_s3(
            self, sel_recipe, sel_s3, label, selection):
        """The reference is the old order -- discover everything, then
        filter -- built from ``open_batch``, which applies no filter."""
        from deid_lab.runner.runner import RunPlan

        uri = f"s3://{BUCKET}/{SEL_PREFIX}"
        cfg = _sel_cfg(sel_recipe, uri, **selection)
        raw = open_batch(uri, s3_client=sel_s3)
        want = RunPlan(dicom=raw.names, archives=raw.archives).filter(
            **cfg.selection())
        plan = _run_plan(cfg, s3_client=sel_s3)
        src = BatchSource.from_config(cfg, s3_client=sel_s3)
        assert plan.dicom == want.dicom and plan.archives == want.archives, label
        assert src.names == want.dicom and src.archives == want.archives, label

    @pytest.mark.parametrize("label,selection", SELECTIONS,
                             ids=[s[0] for s in SELECTIONS])
    def test_the_same_files_as_filtering_afterwards_local(
            self, sel_recipe, sel_local, label, selection):
        from deid_lab.runner.runner import RunPlan

        cfg = _sel_cfg(sel_recipe, sel_local, **selection)
        raw = open_batch(sel_local)
        want = RunPlan(dicom=raw.names, archives=raw.archives).filter(
            **cfg.selection())
        plan = _run_plan(cfg)
        src = BatchSource.from_config(cfg)
        assert plan.dicom == want.dicom and plan.archives == want.archives, label
        assert src.names == want.dicom and src.archives == want.archives, label

    def test_and_on_the_extensionless_batch(self, sel_recipe, batch):
        """Non-empty, and through the probe: the matrix above uses ``.dcm``
        names, which name-based detection decides without one."""
        from deid_lab.runner.runner import RunPlan

        uri = f"s3://{BUCKET}/{SEL_PREFIX}"
        cfg = self._s3_cfg(sel_recipe)
        raw = open_batch(uri, s3_client=batch)
        want = RunPlan(dicom=raw.names, archives=raw.archives).filter(
            **cfg.selection())
        assert want.dicom
        assert _run_plan(cfg, s3_client=batch).dicom == want.dicom
        assert BatchSource.from_config(cfg, s3_client=batch).names == want.dicom

    # ── what it says ─────────────────────────────────────────────────────
    def test_the_review_reports_what_the_filter_matched(self, sel_recipe,
                                                        batch):
        """"6 of 60 listed" -- the narrowing still has to be visible, now
        that the unmatched names are never classified."""
        src = BatchSource.from_config(self._s3_cfg(sel_recipe),
                                      s3_client=batch)
        assert (src.listed, src.matched) == (2 * self.N, 2 * len(self.WANT))

    def test_the_run_reports_what_the_filter_matched(self, sel_recipe, batch):
        from deid_lab.observer import NullObserver
        from deid_lab.runner import DeidRunner

        plan = DeidRunner(self._s3_cfg(sel_recipe), observer=NullObserver(),
                          s3_client=batch).discover()
        assert (plan.listed, plan.matched) == (2 * self.N, 2 * len(self.WANT))
        assert (plan.listed, plan.matched) == (
            plan.filter(start_index=1).listed, plan.filter(start_index=1).matched)

    def test_no_filter_reports_no_match_count(self, sel_recipe, batch):
        src = BatchSource.from_config(_sel_cfg(
            sel_recipe, f"s3://{BUCKET}/{SEL_PREFIX}"), s3_client=batch)
        assert src.listed == 2 * self.N and src.matched is None

    def test_the_probe_log_counts_only_matching_keys(self, sel_recipe, batch,
                                                     caplog):
        """The line the operator reported, which is how they will check."""
        with caplog.at_level("INFO", logger="deid_lab"):
            BatchSource.from_config(self._s3_cfg(sel_recipe), s3_client=batch)
        probing = [r.getMessage() for r in caplog.records
                   if r.getMessage().startswith("Probing")]
        assert probing == [f"Probing {2 * len(self.WANT)} unrecognised keys "
                           "for DICOM magic bytes"], probing

    def test_a_filter_matching_nothing_warns_once_with_the_hint(
            self, sel_recipe, batch, caplog):
        """The AND trap again. The plan reaching ``RunPlan.filter`` is now
        empty, so its warning cannot fire -- discovery has to say it."""
        cfg = self._s3_cfg(sel_recipe, path_filter=self._sel()["path_filter"],
                           require_all_filters=True)
        with caplog.at_level("WARNING", logger="deid_lab"):
            src = BatchSource.from_config(cfg, s3_client=batch)
        warned = [r.getMessage() for r in caplog.records
                  if r.levelname == "WARNING"]
        assert not src.names
        assert len(warned) == 1, warned
        assert f"0 of {2 * self.N}" in warned[0]
        assert "require_all_filters" in warned[0]

    def test_positions_that_keep_nothing_still_warn(self, sel_recipe, batch,
                                                    caplog):
        cfg = self._s3_cfg(sel_recipe, start_index=1000)
        with caplog.at_level("WARNING", logger="deid_lab"):
            BatchSource.from_config(cfg, s3_client=batch)
        assert any("Selection kept 0 of" in r.getMessage()
                   for r in caplog.records if r.levelname == "WARNING")
