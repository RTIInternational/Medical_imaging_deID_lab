"""Discovery as two steps: one key lister, then a classifier per file type.

PDF pipeline, Phase 1c. ``discover_local_files`` and ``list_s3_objects`` each
walked or paginated, applied ``exclude_dir`` and ``path_filter``, and decided
"DICOM or archive" inline. A second file type would have meant a second copy
of the walk, the pagination, the folder-marker skip, the #32/#33 exclusion and
the #35 filter-before-probe ordering -- each of which took a defect to get
right once. So the listing is now :func:`~deid_lab.runner.discovery.list_keys`,
which knows **no file types at all, not even archives**, and the deciding is a
:class:`~deid_lab.runner.discovery.KeyClassifier` handed to
:func:`~deid_lab.runner.discovery.classify_keys`.

What these tests hold in place:

* **The listing's order of operations** -- folder markers skipped, then
  ``exclude_dir``, then the name filter, and nothing opened or requested.
  #35's whole point is that a key the selection discards costs nothing.
* **Classification sees only what survived**, each key once, and S3's probe
  is one batched call over the keys the name could not decide.
* **The interface is type-agnostic**: a fake "table" classifier and a
  test-only PDF stub both plug in, and the PDF stub needs ``%PDF-`` checked
  before any archive format (Phase 0's M6), which is why archive recognition
  moved out of the lister and into the DICOM classifier.
* **The DICOM wrappers are built on it** and keep today's behaviour: the
  corpus record before and after this change was byte-identical.

The fake S3 client here serves two pages and real byte ranges, so none of
this needs ``moto``.
"""
from __future__ import annotations

import ast
import io
import logging
import os
import pathlib
import re

import pytest

from deid_lab.runner import discovery
from deid_lab.runner.discovery import (
    ARCHIVE,
    DICOM,
    Classified,
    DicomClassifier,
    KeyListing,
    ListedKey,
    NameFilter,
    classify_keys,
    list_keys,
)

DISCOVERY_SOURCE = pathlib.Path(discovery.__file__)


def dicom_bytes() -> bytes:
    return b"\0" * 128 + b"DICM" + b"\0" * 64


# ───────────────────────────────────────────────────────────── the fakes ──
class FakeS3:
    """``get_paginator`` over two pages, ``get_object`` honouring ``Range``.

    Listing order is insertion order. Every ``get_object`` is recorded as
    ``(key, range)`` -- from the probe's threads too, which only append.
    """

    def __init__(self, objects: dict):
        self.objects = dict(objects)
        self.requests: list = []
        self.listings: list = []

    def get_paginator(self, name):
        assert name == "list_objects_v2"
        return self

    def paginate(self, *, Bucket, Prefix):
        self.listings.append((Bucket, Prefix))
        keys = [k for k in self.objects if k.startswith(Prefix)]
        half = (len(keys) + 1) // 2
        yield {"Contents": [{"Key": k} for k in keys[:half]]}
        rest = keys[half:]
        # An empty page has no "Contents" at all, as on real S3.
        yield {"Contents": [{"Key": k} for k in rest]} if rest else {}

    def get_object(self, *, Bucket, Key, Range=None):
        self.requests.append((Key, Range))
        data = self.objects[Key]
        if Range:
            start, end = map(int, re.fullmatch(r"bytes=(\d+)-(\d+)", Range).groups())
            data = data[start:end + 1]
        return {"Body": io.BytesIO(data)}


class RecordingFilter(NameFilter):
    """A real ``NameFilter`` that remembers what it was offered and reported."""

    def __init__(self, terms=(), require_all=True):
        super().__init__(terms, require_all)
        self.offered: list = []
        self.reports: list = []

    def __call__(self, path):
        self.offered.append(path)
        return super().__call__(path)

    def report(self, where):
        self.reports.append(where)
        super().report(where)


class Recording:
    """Wraps a classifier and records every call it receives."""

    def __init__(self, inner):
        self.inner = inner
        self.local: list = []
        self.name: list = []
        self.probes: list = []

    def classify_local(self, key):
        self.local.append(key.key)
        return self.inner.classify_local(key)

    def classify_name(self, key):
        self.name.append(key.key)
        return self.inner.classify_name(key)

    def probe_s3(self, s3_client, bucket, keys, *, max_workers):
        self.probes.append({"bucket": bucket, "keys": list(keys),
                            "max_workers": max_workers})
        return self.inner.probe_s3(s3_client, bucket, keys,
                                   max_workers=max_workers)


class TableClassifier:
    """Labels ``.csv`` as "table" by name; knows nothing else -- not archives,
    not DICOM. Proves the lister and ``classify_keys`` carry no file types."""

    def classify_local(self, key):
        return self.classify_name(key)

    def classify_name(self, key):
        return "table" if key.name.lower().endswith(".csv") else None

    def probe_s3(self, s3_client, bucket, keys, *, max_workers):
        return {}


PDF_MAGIC = b"%PDF-"
PDF_HEAD = 1024


class _PdfStub:
    """TEST-ONLY PDF classifier -- not production code.

    It exists to show the :class:`KeyClassifier` interface fits a second file
    type before Phase 2 writes the real one: name first (``.pdf``, any case,
    without opening), then ``%PDF-`` anywhere in the first 1024 bytes -- on
    disk, or on S3 as one batch of ``bytes=0-1023`` range requests. It checks
    no archive formats; the real classifier checks ``%PDF-`` **before** them
    (Phase 0, M6), which is the per-type ordering that put archive recognition
    inside the classifier rather than the lister.
    """

    KIND = "pdf"

    def classify_name(self, key):
        return self.KIND if key.name.lower().endswith(".pdf") else None

    def classify_local(self, key):
        kind = self.classify_name(key)
        if kind:
            return kind
        with open(key.key, "rb") as fh:
            return self.KIND if PDF_MAGIC in fh.read(PDF_HEAD) else None

    def probe_s3(self, s3_client, bucket, keys, *, max_workers):
        hits = {}
        for k in keys:
            body = s3_client.get_object(Bucket=bucket, Key=k,
                                        Range=f"bytes=0-{PDF_HEAD - 1}")["Body"]
            if PDF_MAGIC in body.read():
                hits[k] = self.KIND
        return hits


def write(path: pathlib.Path, data: bytes = b"x") -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    return str(path)


def walk_order(root) -> list:
    """What ``os.walk`` yields, joined the way discovery joins it."""
    return [os.path.join(r, f) for r, _d, fs in os.walk(str(root)) for f in fs]


@pytest.fixture
def no_disk(monkeypatch):
    """Fail loudly if anything in discovery opens a file."""
    def refuse(*_a, **_k):
        raise AssertionError("discovery opened a file")
    monkeypatch.setattr(discovery, "is_dicom_file", refuse)
    monkeypatch.setattr(discovery, "_is_dicom_file_util", refuse)


@pytest.fixture
def tree(tmp_path):
    """A small local input: DICOM by name, by magic, an archive, a decoy,
    and a subtree that exclusion and filtering can each remove."""
    root = tmp_path / "in"
    write(root / "keep" / "a.dcm")
    write(root / "keep" / "IMG0001", dicom_bytes())
    write(root / "keep" / "notes.txt", b"hello")
    write(root / "keep" / "bundle.zip")
    write(root / "out" / "b.dcm")
    write(root / "out" / "IMG0002", dicom_bytes())
    return root


def s3_objects(prefix="p/"):
    return {
        prefix + "keep/a.dcm": dicom_bytes(),
        prefix + "keep/": b"",                       # folder marker
        prefix + "keep/IMG0001": dicom_bytes(),
        prefix + "keep/notes.txt": b"hello" * 40,
        prefix + "keep/bundle.zip": b"PK\x03\x04",
        prefix + "out/": b"",                        # folder marker
        prefix + "out/b.dcm": dicom_bytes(),
        prefix + "out/IMG0002": dicom_bytes(),
        prefix + "keep/IMG0003": b"\0" * 300,        # extension-less, not DICOM
    }


def s3_listing(client, prefix="p/", **kw):
    return list_keys(prefix, bucket="b", s3_client=client, **kw)


# ─────────────────────────────────────────────────────────────── listing ──
class TestTheListingsOrderOfOperations:
    """Markers, then ``exclude_dir``, then the filter -- #32/#33/#35."""

    def test_exclude_dir_runs_before_the_filter_on_s3(self):
        client = FakeS3(s3_objects())
        names = RecordingFilter()
        listing = s3_listing(client, exclude_dir="out", name_filter=names)
        assert not any("out" in k for k in names.offered)
        assert listing.listed == len(names.offered) == 5

    def test_exclude_dir_runs_before_the_filter_locally(self, tree):
        names = RecordingFilter()
        listing = list_keys(str(tree), exclude_dir="/out/", name_filter=names)
        assert names.offered and not any(
            os.sep + "out" + os.sep in k for k in names.offered)
        assert listing.listed == len(names.offered) == 4

    def test_exclude_dir_unifies_separators(self, tree):
        """#33's rule, through the lister: either separator excludes."""
        for spelling in ("in/out", "in\\out"):
            keys = [k.key for k in list_keys(str(tree), exclude_dir=spelling).keys]
            assert keys and not any(k.endswith(("b.dcm", "IMG0002")) for k in keys)

    def test_folder_markers_are_never_offered_or_counted(self):
        client = FakeS3(s3_objects())
        names = RecordingFilter()
        listing = s3_listing(client, name_filter=names)
        assert not any(k.endswith("/") for k in names.offered)
        assert not any(k.key.endswith("/") for k in listing.keys)
        assert listing.listed == 7

    def test_folder_markers_are_not_counted_without_a_filter(self):
        listing = s3_listing(FakeS3(s3_objects()))
        assert listing.listed == listing.matched == 7

    def test_counts_with_terms(self):
        client = FakeS3(s3_objects())
        listing = s3_listing(client, name_filter=NameFilter(("keep",)))
        assert (listing.listed, listing.matched) == (7, 5)
        assert [k.key for k in listing.keys] == [
            "p/keep/a.dcm", "p/keep/IMG0001", "p/keep/notes.txt",
            "p/keep/bundle.zip", "p/keep/IMG0003"]

    def test_counts_match_the_filters_own(self, tree):
        """The caller reads ``NameFilter.listed``/``matched`` (#35) -- the
        lister's counts must be the same numbers, not a second opinion."""
        names = NameFilter(("keep",))
        listing = list_keys(str(tree), name_filter=names)
        assert (listing.listed, listing.matched) == (names.listed, names.matched) == (6, 4)

    def test_no_filter_means_matched_equals_listed(self, tree):
        listing = list_keys(str(tree), exclude_dir="/out/")
        assert listing.listed == listing.matched == len(listing.keys) == 4

    def test_the_filter_reports_once_under_the_s3_label(self):
        names = RecordingFilter(("keep",))
        listing = s3_listing(FakeS3(s3_objects()), name_filter=names)
        assert names.reports == ["s3://b/p/"]
        assert listing.label == "s3://b/p/" and listing.bucket == "b"

    def test_the_filter_reports_once_under_the_local_root(self, tree):
        names = RecordingFilter(("keep",))
        listing = list_keys(str(tree), name_filter=names)
        assert names.reports == [str(tree)]
        assert listing.label == str(tree) and listing.bucket is None

    def test_the_report_comes_after_the_whole_listing(self):
        """Reported mid-listing, the numbers would be partial."""
        names = RecordingFilter(("keep",))
        s3_listing(FakeS3(s3_objects()), name_filter=names)
        assert names.listed == 7

    def test_a_filter_matching_nothing_warns_at_listing(self, caplog):
        with caplog.at_level(logging.INFO, logger="deid_lab"):
            s3_listing(FakeS3(s3_objects()), name_filter=NameFilter(("nope",)))
        assert [r.getMessage() for r in caplog.records] == [
            "path_filter matched 0 of 7 name(s) listed under s3://b/p/"]


class TestTheListingDecidesNothing:

    def test_listing_s3_requests_no_object(self, no_disk):
        client = FakeS3(s3_objects())
        s3_listing(client, name_filter=NameFilter(("keep",)))
        assert client.requests == []
        assert client.listings == [("b", "p/")]

    def test_listing_locally_opens_nothing(self, tree, no_disk):
        listing = list_keys(str(tree))
        assert len(listing.keys) == 6

    def test_local_keys_come_back_exactly_as_walked(self, tree):
        listing = list_keys(str(tree))
        assert [k.key for k in listing.keys] == walk_order(tree)
        assert [k.name for k in listing.keys] == [
            os.path.basename(k) for k in walk_order(tree)]

    def test_s3_keys_come_back_exactly_as_listed(self):
        """Backslashes included: an S3 key may contain any character, and
        unifying separators is for *matching*, never for the key itself."""
        objects = {"p/a\\b\\IMG.dcm": dicom_bytes(), "p/z/c.dcm": dicom_bytes()}
        listing = s3_listing(FakeS3(objects))
        assert [k.key for k in listing.keys] == ["p/a\\b\\IMG.dcm", "p/z/c.dcm"]
        assert listing.keys[1] == ListedKey("p/z/c.dcm", "c.dcm")

    def test_the_listing_is_a_value(self):
        listing = s3_listing(FakeS3(s3_objects()))
        assert isinstance(listing, KeyListing)
        assert isinstance(listing.keys, tuple)
        with pytest.raises(Exception):
            listing.listed = 0  # frozen

    def test_a_bucket_without_a_client_is_refused(self):
        with pytest.raises(ValueError):
            list_keys("p/", bucket="b")


# ────────────────────────────────────────────────────────── classifying ──
class TestClassificationSeesOnlyWhatSurvived:

    def test_no_classifier_sees_an_excluded_or_unmatched_key_locally(self, tree):
        rec = Recording(DicomClassifier())
        listing = list_keys(str(tree), exclude_dir="/out/",
                            name_filter=NameFilter(("a.dcm", "IMG0001"),
                                                   require_all=False))
        classify_keys(listing, rec)
        assert rec.local == [k.key for k in listing.keys]
        assert sorted(os.path.basename(k) for k in rec.local) == ["IMG0001", "a.dcm"]

    def test_no_classifier_sees_an_excluded_or_unmatched_key_on_s3(self):
        client = FakeS3(s3_objects())
        rec = Recording(DicomClassifier())
        listing = s3_listing(client, exclude_dir="out",
                             name_filter=NameFilter(("IMG",)))
        classify_keys(listing, rec, s3_client=client)
        assert rec.name == ["p/keep/IMG0001", "p/keep/IMG0003"]
        assert {k for k, _r in client.requests} <= set(rec.name)

    def test_each_key_classified_once_locally(self, tree):
        rec = Recording(DicomClassifier())
        listing = list_keys(str(tree))
        classify_keys(listing, rec)
        assert rec.local == [k.key for k in listing.keys]
        assert rec.name == [] and rec.probes == []

    def test_each_key_classified_once_by_name_on_s3(self):
        client = FakeS3(s3_objects())
        rec = Recording(DicomClassifier())
        listing = s3_listing(client)
        classify_keys(listing, rec, s3_client=client)
        assert rec.name == [k.key for k in listing.keys]
        assert rec.local == []


class TestTheS3Probe:

    def test_only_undecided_keys_in_one_batch_in_listing_order(self):
        client = FakeS3(s3_objects())
        rec = Recording(DicomClassifier())
        classify_keys(s3_listing(client), rec, s3_client=client, probe_workers=5)
        assert rec.probes == [{"bucket": "b", "max_workers": 5, "keys": [
            "p/keep/IMG0001", "p/keep/notes.txt", "p/out/IMG0002",
            "p/keep/IMG0003"]}]

    def test_the_probe_requests_exactly_those_keys(self):
        client = FakeS3(s3_objects())
        classify_keys(s3_listing(client), DicomClassifier(), s3_client=client)
        assert sorted(client.requests) == sorted(
            (k, "bytes=0-131") for k in ("p/keep/IMG0001", "p/keep/notes.txt",
                                         "p/out/IMG0002", "p/keep/IMG0003"))

    def test_the_default_worker_count_is_the_librarys(self):
        client = FakeS3(s3_objects())
        rec = Recording(DicomClassifier())
        classify_keys(s3_listing(client), rec, s3_client=client)
        assert [p["max_workers"] for p in rec.probes] == [discovery.S3_PROBE_WORKERS]

    def test_dicom_classifier_forwards_the_worker_count(self, monkeypatch):
        seen = []

        def spy(client, bucket, keys, *, max_workers):
            seen.append(max_workers)
            return set()
        monkeypatch.setattr(discovery, "probe_s3_keys", spy)
        client = FakeS3(s3_objects())
        classify_keys(s3_listing(client), DicomClassifier(), s3_client=client,
                      probe_workers=9)
        assert seen == [9]

    def test_no_probe_when_nothing_is_undecided(self):
        objects = {"p/a.dcm": dicom_bytes(), "p/b.zip": b"PK"}
        client = FakeS3(objects)
        rec = Recording(DicomClassifier())
        out = classify_keys(s3_listing(client), rec, s3_client=client)
        assert rec.probes == [] and client.requests == []
        assert out.unrecognised == ()

    def test_no_probe_when_probing_is_off(self):
        client = FakeS3(s3_objects())
        rec = Recording(DicomClassifier())
        out = classify_keys(s3_listing(client), rec, s3_client=client, probe=False)
        assert rec.probes == [] and client.requests == []
        assert out.unrecognised == ("p/keep/IMG0001", "p/keep/notes.txt",
                                    "p/out/IMG0002", "p/keep/IMG0003")

    def test_probe_hits_are_classified_and_misses_unrecognised(self):
        client = FakeS3(s3_objects())
        out = classify_keys(s3_listing(client), DicomClassifier(), s3_client=client)
        assert out.of(DICOM) == ("p/keep/a.dcm", "p/keep/IMG0001",
                                 "p/out/b.dcm", "p/out/IMG0002")
        assert out.of(ARCHIVE) == ("p/keep/bundle.zip",)
        assert out.unrecognised == ("p/keep/notes.txt", "p/keep/IMG0003")

    def test_the_probe_log_line_is_word_for_word(self, caplog):
        client = FakeS3(s3_objects())
        with caplog.at_level(logging.INFO, logger="deid_lab"):
            classify_keys(s3_listing(client), DicomClassifier(), s3_client=client)
        assert "Probing 4 unrecognised keys for DICOM magic bytes" in [
            r.getMessage() for r in caplog.records
            if r.name == "deid_lab.runner.discovery"]

    def test_probing_without_a_client_is_refused(self):
        """``probe_s3_keys`` swallows per-key errors, so a ``None`` client
        would read as "nothing is DICOM" -- an empty batch, silently."""
        listing = s3_listing(FakeS3(s3_objects()))
        with pytest.raises(ValueError):
            classify_keys(listing, DicomClassifier())


class TestTheResultPartitionsTheListing:

    @pytest.mark.parametrize("surface", ["local", "s3"])
    def test_found_and_unrecognised_partition_the_listing(self, surface, tree):
        if surface == "local":
            listing = list_keys(str(tree))
            out = classify_keys(listing, DicomClassifier())
        else:
            client = FakeS3(s3_objects())
            listing = s3_listing(client)
            out = classify_keys(listing, DicomClassifier(), s3_client=client)
        found = [k for keys in out.found.values() for k in keys]
        everything = found + list(out.unrecognised)
        assert sorted(everything) == sorted(k.key for k in listing.keys)
        assert len(everything) == len(set(everything))

    def test_each_kind_keeps_listing_order(self, tree):
        listing = list_keys(str(tree))
        out = classify_keys(listing, DicomClassifier())
        order = [k.key for k in listing.keys]
        for kind in (DICOM, ARCHIVE):
            got = list(out.of(kind))
            assert got == sorted(got, key=order.index)

    def test_an_absent_kind_is_empty(self):
        out = Classified(found={}, unrecognised=())
        assert out.of("pdf") == ()


# ───────────────────────────────────────────────────── type-agnosticism ──
class TestTheListerKnowsNoFileTypes:

    def test_a_table_classifier_plugs_in_locally(self, tmp_path):
        root = tmp_path / "in"
        csv = write(root / "t" / "rows.CSV")
        zipf = write(root / "t" / "bundle.zip")
        dcm = write(root / "t" / "a.dcm", dicom_bytes())
        rec = Recording(TableClassifier())
        out = classify_keys(list_keys(str(root)), rec)
        assert out.of("table") == (csv,)
        assert zipf in rec.local, "the lister must not decide archives itself"
        assert sorted(out.unrecognised) == sorted([zipf, dcm])
        assert out.of(ARCHIVE) == () and out.of(DICOM) == ()

    def test_a_table_classifier_plugs_in_on_s3(self):
        objects = {"p/rows.csv": b"a,b", "p/bundle.zip": b"PK",
                   "p/a.dcm": dicom_bytes()}
        client = FakeS3(objects)
        rec = Recording(TableClassifier())
        out = classify_keys(s3_listing(client), rec, s3_client=client)
        assert out.of("table") == ("p/rows.csv",)
        assert "p/bundle.zip" in rec.name
        assert rec.probes == [{"bucket": "b", "max_workers": discovery.S3_PROBE_WORKERS,
                               "keys": ["p/bundle.zip", "p/a.dcm"]}]
        assert out.unrecognised == ("p/bundle.zip", "p/a.dcm")


class TestATestOnlyPdfClassifierPlugsIn:

    def test_by_name_in_any_case_without_opening(self, tmp_path, monkeypatch):
        root = tmp_path / "in"
        upper = write(root / "REPORT.PDF", b"not really")   # the name decides
        lower = write(root / "x.pdf", b"")
        opened = []
        real_open = open

        def spy(path, *a, **k):
            opened.append(str(path))
            return real_open(path, *a, **k)
        monkeypatch.setattr("builtins.open", spy)
        out = classify_keys(list_keys(str(root)), _PdfStub())
        assert sorted(out.of("pdf")) == sorted([upper, lower])
        assert upper not in opened and lower not in opened

    def test_by_magic_within_the_first_kilobyte(self, tmp_path):
        root = tmp_path / "in"
        misnamed = write(root / "misnamed.bin", b"\0" * 600 + b"%PDF-1.7\n")
        late = write(root / "late.bin", b"\0" * 1500 + b"%PDF-1.7\n")
        out = classify_keys(list_keys(str(root)), _PdfStub())
        assert out.of("pdf") == (misnamed,)
        assert out.unrecognised == (late,)

    def test_on_s3_one_batch_of_kilobyte_ranges(self):
        objects = {"p/a.pdf": b"", "p/misnamed.bin": b"\0" * 600 + b"%PDF-1.4",
                   "p/late.bin": b"\0" * 1500 + b"%PDF-1.4", "p/IMG01": dicom_bytes()}
        client = FakeS3(objects)
        rec = Recording(_PdfStub())
        out = classify_keys(s3_listing(client), rec, s3_client=client)
        assert len(rec.probes) == 1
        assert rec.probes[0]["keys"] == ["p/misnamed.bin", "p/late.bin", "p/IMG01"]
        assert {r for _k, r in client.requests} == {"bytes=0-1023"}
        assert out.of("pdf") == ("p/a.pdf", "p/misnamed.bin")
        assert out.unrecognised == ("p/late.bin", "p/IMG01")


# ──────────────────────────────────────────────────── the DICOM classifier ──
class TestTheDicomClassifierKeepsTodaysOrder:

    def test_archive_before_dicom_locally(self, tmp_path, monkeypatch):
        """A ``.zip`` carrying DICM at 128 is an archive, and is not opened."""
        root = tmp_path / "in"
        path = write(root / "scan.zip", dicom_bytes())
        opened = []
        real = discovery.is_dicom_file
        monkeypatch.setattr(discovery, "is_dicom_file",
                            lambda p: opened.append(p) or real(p))
        out = classify_keys(list_keys(str(root)), DicomClassifier())
        assert out.of(ARCHIVE) == (path,) and out.of(DICOM) == ()
        assert opened == []

    def test_archive_before_dicom_on_s3(self):
        client = FakeS3({"p/scan.zip": dicom_bytes()})
        out = classify_keys(s3_listing(client), DicomClassifier(), s3_client=client)
        assert out.of(ARCHIVE) == ("p/scan.zip",) and client.requests == []

    def test_is_dicom_file_is_looked_up_at_call_time(self, tmp_path, monkeypatch):
        """Tests and the corpus record spy on ``discovery.is_dicom_file``;
        a classifier that bound it at import or construction would bypass
        every one of them."""
        root = tmp_path / "in"
        path = write(root / "IMG0001", dicom_bytes())
        classifier = DicomClassifier()           # built before the patch
        seen = []
        monkeypatch.setattr(discovery, "is_dicom_file",
                            lambda p: seen.append(p) or False)
        out = classify_keys(list_keys(str(root)), classifier)
        assert seen == [path]
        assert out.unrecognised == (path,)

    def test_local_classification_opens_the_full_path(self, tmp_path, monkeypatch):
        """Bug #1: the probe opened a basename relative to the cwd."""
        root = tmp_path / "in"
        path = write(root / "deep" / "IMG0001", dicom_bytes())
        monkeypatch.chdir(tmp_path)
        out = classify_keys(list_keys(str(root)), DicomClassifier())
        assert out.of(DICOM) == (path,)

    def test_the_s3_name_step_never_touches_disk(self, tmp_path, monkeypatch):
        """A local file sharing the key's basename must not decide it."""
        monkeypatch.chdir(tmp_path)
        write(tmp_path / "IMG0001", dicom_bytes())
        client = FakeS3({"p/IMG0001": b"\0" * 300})
        out = classify_keys(s3_listing(client), DicomClassifier(),
                            s3_client=client, probe=False)
        assert out.unrecognised == ("p/IMG0001",)

    def test_classify_name_by_extension_and_uid(self):
        c = DicomClassifier()
        assert c.classify_name(ListedKey("p/x.DCM", "x.DCM")) == DICOM
        assert c.classify_name(ListedKey("p/1.2.840.1", "1.2.840.1")) == DICOM
        assert c.classify_name(ListedKey("p/a.tar.gz", "a.tar.gz")) == ARCHIVE
        assert c.classify_name(ListedKey("p/IMG0001", "IMG0001")) is None


# ──────────────────────────────────────────────── the wrappers, rebuilt ──
class TestTheWrappersAreBuiltOnTheLister:

    @pytest.fixture
    def lister_calls(self, monkeypatch):
        calls = []
        real = discovery.list_keys

        def spy(*a, **k):
            calls.append((a, k))
            return real(*a, **k)
        monkeypatch.setattr(discovery, "list_keys", spy)
        return calls

    def test_discover_local_files_calls_the_lister_once(self, tree, lister_calls):
        discovery.discover_local_files(str(tree))
        assert len(lister_calls) == 1

    def test_list_s3_objects_calls_the_lister_once(self, lister_calls):
        discovery.list_s3_objects("b", "p/", None, FakeS3(s3_objects()))
        assert len(lister_calls) == 1

    def test_local_wrapper_returns_sorted_dicoms_and_archives(self, tmp_path):
        """#31: ``os.walk`` puts a directory's own files before its
        subdirectories, so ``b.dcm`` is walked before ``a/y.dcm``."""
        root = tmp_path / "in"
        b = write(root / "b.dcm")
        y = write(root / "a" / "y.dcm")
        z2 = write(root / "z.zip")
        z1 = write(root / "a" / "c.zip")
        assert walk_order(root).index(b) < walk_order(root).index(y)
        dicoms, archives = discovery.discover_local_files(str(root))
        assert dicoms == sorted([b, y]) and archives == sorted([z1, z2])

    def test_s3_wrapper_sorts_dicoms_keeps_archives_in_listing_order(self):
        objects = {"p/z.dcm": dicom_bytes(), "p/z.zip": b"PK",
                   "p/IMG9": dicom_bytes(), "p/a.zip": b"PK", "p/IMG1": dicom_bytes(),
                   "p/junk": b"\0" * 200}
        loose, archives, skipped = discovery.list_s3_objects(
            "b", "p/", None, FakeS3(objects))
        assert loose == ["p/IMG1", "p/IMG9", "p/z.dcm"]
        assert archives == ["p/z.zip", "p/a.zip"]
        assert skipped == 1

    def test_s3_wrapper_skipped_counts_only_misses(self, caplog):
        with caplog.at_level(logging.INFO, logger="deid_lab"):
            _loose, _arch, skipped = discovery.list_s3_objects(
                "b", "p/", None, FakeS3(s3_objects()))
        assert skipped == 2
        assert "Skipped 2 non-DICOM keys under p/" in [
            r.getMessage() for r in caplog.records]

    def test_s3_wrapper_skipped_with_probing_off(self):
        _loose, _arch, skipped = discovery.list_s3_objects(
            "b", "p/", None, FakeS3(s3_objects()), probe_magic=False)
        assert skipped == 4

    def test_wrappers_report_the_filter_once(self, tree):
        names = RecordingFilter(("keep",))
        discovery.discover_local_files(str(tree), name_filter=names)
        assert names.reports == [str(tree)]
        names = RecordingFilter(("keep",))
        discovery.list_s3_objects("b", "p/", None, FakeS3(s3_objects()),
                                  name_filter=names)
        assert names.reports == ["s3://b/p/"]


class TestOneWalkerOnePaginator:
    """The point of the split: the walk and the pagination exist once, in
    ``list_keys``, so a second file type cannot grow a second copy."""

    @staticmethod
    def _owners(attr):
        tree = ast.parse(DISCOVERY_SOURCE.read_text(encoding="utf-8"))
        owners = []
        for fn in ast.walk(tree):
            if isinstance(fn, (ast.FunctionDef, ast.AsyncFunctionDef)):
                for node in ast.walk(fn):
                    if isinstance(node, ast.Attribute) and node.attr == attr:
                        owners.append(fn.name)
        return owners

    def test_os_walk_appears_once_in_list_keys(self):
        assert self._owners("walk") == ["list_keys"]

    def test_get_paginator_appears_once_in_list_keys(self):
        assert self._owners("get_paginator") == ["list_keys"]

    def test_the_lister_names_no_file_type(self):
        """Archive recognition is the classifier's (PDF must check ``%PDF-``
        before archive formats, so the order is per type)."""
        tree = ast.parse(DISCOVERY_SOURCE.read_text(encoding="utf-8"))
        lister = next(fn for fn in ast.walk(tree)
                      if isinstance(fn, ast.FunctionDef) and fn.name == "list_keys")
        names = {n.id for n in ast.walk(lister) if isinstance(n, ast.Name)}
        assert not names & {"is_archive_file", "ARCHIVE_EXTENSIONS", "is_dicom_file",
                            "_is_dicom_file_util", "DICOM", "ARCHIVE"}
