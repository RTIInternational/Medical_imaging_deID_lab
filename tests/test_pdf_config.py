"""PDF pipeline 5-1: ``PdfReviewConfig``, its fingerprint and checks 1-14.

The DICOM ``RunConfig`` is the model and stays untouched. What matters here:

* every setting that changes what a run finds is in the fingerprint, and
  nothing that only changes speed, access or place is -- each, one by one;
* each of the fourteen checks fires on its case and only on it;
* ``validate()`` builds no model, and no message carries a path.
"""
from __future__ import annotations

import dataclasses
import json
from pathlib import Path

import pytest

from deid_lab.findings import ERROR, INFO, WARN
from deid_lab.pdf import config as config_mod
from deid_lab.pdf import memory
from deid_lab.pdf.config import MAX_FILE_BYTES, SCANS, PdfReviewConfig
from deid_lab.runner.config import RunConfig
from deid_lab.utils.run_stamp import new_run_id, stamped

GiB = 1024 ** 3


@pytest.fixture(autouse=True)
def plenty_of_memory(monkeypatch):
    """Check 14 reads the machine; every test but its own sees 1 TB free."""
    monkeypatch.setattr(memory, "available_memory", lambda: 10 ** 12)


@pytest.fixture
def folders(tmp_path):
    source = tmp_path / "input"
    source.mkdir()
    return source, tmp_path / "review"


def make(folders, **overrides) -> PdfReviewConfig:
    source, review = folders
    kwargs = dict(review_dir=str(review), input_path=str(source))
    kwargs.update(overrides)
    return PdfReviewConfig(**kwargs)


def checks(report, level=None):
    return [f.check for f in report.findings if level is None or f.level == level]


# ────────────────────────────────────────────────────────────── the schema ──
class TestTheSchema:
    def test_review_dir_is_required(self):
        with pytest.raises(TypeError):
            PdfReviewConfig()  # type: ignore[call-arg]

    def test_the_defaults(self, folders):
        cfg = make(folders)
        assert (cfg.probe_magic, cfg.io_workers, cfg.path_filter, cfg.require_all_filters,
                cfg.start_index, cfg.max_files, cfg.file_indices) == (
            True, 32, (), True, 0, None, None)
        assert (cfg.census_s3, cfg.resume) == (False, None)
        assert cfg.scans() == {"image": True, "text_layer": True, "metadata": True,
                               "annotations": True}
        assert (cfg.dpi, cfg.detect_all_text, cfg.lean, cfg.use_gliner,
                cfg.use_builtin_patterns, cfg.custom_pii_patterns, cfg.torch_threads,
                cfg.batch_size, cfg.text_batch_size) == (200, False, True, True, True, None, 6,
                                         16, 4)
        assert cfg.max_pages_per_document is None
        assert cfg.max_file_bytes == MAX_FILE_BYTES == GiB
        assert (cfg.write_page_images, cfg.strict) == (False, False)

    def test_the_file_limit_matches_the_archive_member_limit(self):
        from deid_lab.pdf.containers import ArchiveLimits

        assert MAX_FILE_BYTES == ArchiveLimits().max_member_bytes

    def test_the_secret_is_not_in_the_repr(self, folders):
        cfg = make(folders, aws_access_key_id="AKIAEXAMPLE",
                   aws_secret_access_key="very-secret-value")
        assert "very-secret-value" not in repr(cfg)
        assert "AKIAEXAMPLE" in repr(cfg)

    @pytest.mark.parametrize("given, expected", [
        ("a", ("a",)), (["a", "b"], ("a", "b")), (("a",), ("a",)), ((), ())])
    def test_path_filter_is_a_tuple(self, folders, given, expected):
        assert make(folders, path_filter=given).path_filter == expected

    def test_selection_has_dicoms_keys(self, folders, tmp_path):
        ours = make(folders, path_filter=["x"], require_all_filters=False, start_index=2,
                    max_files=3, file_indices="0,4").selection()
        dicom = RunConfig(recipe_path=str(tmp_path / "r.recipe")).selection()
        assert set(ours) == set(dicom)
        assert ours == {"terms": ("x",), "require_all": False, "start_index": 2,
                        "max_files": 3, "indices": "0,4"}

    @pytest.mark.parametrize("path, s3", [("s3://bucket/prefix/", True),
                                          ("C:/data", False), ("", False)])
    def test_s3_input(self, folders, path, s3):
        assert make(folders, input_path=path).is_s3_input is s3

    def test_scans_follow_their_fields(self, folders):
        cfg = make(folders, image_scan=False, annotation_scan=False)
        assert tuple(cfg.scans()) == SCANS
        assert cfg.scans() == {"image": False, "text_layer": True, "metadata": True,
                               "annotations": False}


# ─────────────────────────────────────────────────────────── the fingerprint ──
#: A different value for every field, keyed by name.
CHANGED = {
    "input_path": "s3://other-bucket/x/",
    "exclude_dir": "/skip/",
    "probe_magic": False,
    "io_workers": 8,
    "path_filter": ("p7",),
    "require_all_filters": False,
    "start_index": 5,
    "max_files": 2,
    "file_indices": "1,3",
    "aws_access_key_id": "AKIAOTHER",
    "aws_secret_access_key": "other-secret",
    "aws_region": "eu-west-1",
    "census_s3": True,
    "resume": "20261014_120000_0123abcd",
    "image_scan": False,
    "text_layer_scan": False,
    "metadata_scan": False,
    "annotation_scan": False,
    "dpi": 300,
    "detect_all_text": True,
    "lean": False,
    "use_gliner": False,
    "use_builtin_patterns": False,
    "torch_threads": 2,
    "batch_size": 4,
    "text_batch_size": 2,
    "max_pages_per_document": 3,
    "max_file_bytes": 10 ** 6,
    "write_page_images": True,
    "strict": True,
    "review_dir": None,             # filled in by the test: another folder
    "custom_pii_patterns": None,    # its own tests below
}

#: Fields that change speed, access or place -- never what is found.
EXCLUDED = {"io_workers", "aws_access_key_id", "aws_secret_access_key", "aws_region",
            "resume", "census_s3", "review_dir", "strict"}


class TestTheFingerprint:
    def test_every_field_is_placed(self):
        """A new field has to be put in the fingerprint or named as out."""
        names = {f.name for f in dataclasses.fields(PdfReviewConfig)}
        assert names == set(CHANGED)
        assert "observer" not in names

    def test_it_is_stable(self, folders):
        a, b = make(folders), make(folders)
        assert a.fingerprint() == b.fingerprint()
        assert len(a.fingerprint()) == 64

    @pytest.mark.parametrize("name", sorted(set(CHANGED) - EXCLUDED - {"custom_pii_patterns"}))
    def test_a_setting_that_changes_findings_changes_it(self, folders, name):
        base = make(folders)
        assert make(folders, **{name: CHANGED[name]}).fingerprint() != base.fingerprint(), name

    @pytest.mark.parametrize("name", sorted(EXCLUDED))
    def test_a_setting_that_changes_no_finding_does_not(self, folders, tmp_path, name):
        base = make(folders)
        value = str(tmp_path / "elsewhere") if name == "review_dir" else CHANGED[name]
        assert make(folders, **{name: value}).fingerprint() == base.fingerprint(), name

    def test_the_pattern_files_content_counts(self, folders, tmp_path):
        patterns = tmp_path / "patterns.json"
        patterns.write_text(json.dumps({"CASE": r"CASE-\d{4}"}), encoding="utf-8")
        before = make(folders, custom_pii_patterns=str(patterns)).fingerprint()
        assert before != make(folders).fingerprint()
        patterns.write_text(json.dumps({"CASE": r"CASE-\d{5}"}), encoding="utf-8")
        assert make(folders, custom_pii_patterns=str(patterns)).fingerprint() != before

    def test_the_pattern_files_path_does_not(self, folders, tmp_path):
        content = json.dumps({"CASE": r"CASE-\d{4}"})
        one, two = tmp_path / "one.json", tmp_path / "two.json"
        one.write_text(content, encoding="utf-8")
        two.write_text(content, encoding="utf-8")
        assert (make(folders, custom_pii_patterns=str(one)).fingerprint()
                == make(folders, custom_pii_patterns=str(two)).fingerprint())

    def test_library_versions_count(self, folders, monkeypatch):
        base = make(folders).fingerprint()
        real = config_mod._package_version
        monkeypatch.setattr(config_mod, "_package_version",
                            lambda name: "99.0" if name == "paddleocr" else real(name))
        assert make(folders).fingerprint() != base

    def test_the_pdf_libraries_and_the_model_are_named(self, folders):
        versions = make(folders).fingerprint_items()["versions"]
        for name in ("deid_lab", "python", "pypdfium2", "pdfium", "pypdf", "paddleocr",
                     "gliner", "torch", "gliner_model"):
            assert name in versions, name
        assert versions["gliner_model"]

    def test_no_secret_reaches_the_items(self, folders):
        items = make(folders, aws_secret_access_key="other-secret").fingerprint_items()
        assert "other-secret" not in json.dumps(items, default=str)


# ──────────────────────────────────────────────────────────────── the checks ──
class TestTheChecks:
    def test_there_are_fourteen(self):
        assert len(config_mod._CHECKS) == 14

    def test_a_good_configuration_is_clean(self, folders):
        report = make(folders).validate()
        assert report.ok, report.summary()
        assert report.source == "pdf-review"

    # 1
    def test_a_review_dir_inside_a_repository_is_an_error(self, folders, tmp_path):
        repo = tmp_path / "repo"
        (repo / ".git").mkdir(parents=True)
        report = make(folders, review_dir=str(repo / "out" / "review")).validate()
        assert checks(report, ERROR) == ["review-dir-in-repository"]

    # 2
    @pytest.mark.parametrize("value, check", [("", "no-review-dir"), ("  ", "no-review-dir"),
                                              ("s3://bucket/review/", "review-dir-is-s3")])
    def test_a_review_dir_that_is_no_local_folder_is_an_error(self, folders, value, check):
        assert checks(make(folders, review_dir=value).validate(), ERROR) == [check]

    # 3
    @pytest.mark.parametrize("folder, service", [
        ("OneDrive - Contoso", "OneDrive"), ("Dropbox", "Dropbox"),
        ("Google Drive", "Google Drive"), ("My Drive", "Google Drive"),
        ("iCloudDrive", "iCloud")])
    def test_a_synced_review_dir_is_a_warning(self, folders, tmp_path, folder, service):
        report = make(folders, review_dir=str(tmp_path / folder / "review")).validate()
        assert checks(report) == ["review-dir-cloud-synced"]
        assert report.findings[0].level == WARN
        assert service in report.findings[0].message

    def test_a_folder_merely_containing_the_word_is_not_synced(self, folders, tmp_path):
        report = make(folders, review_dir=str(tmp_path / "notes_on_onedrive")).validate()
        assert report.ok, report.summary()

    # 4
    def test_a_local_input_that_is_not_a_folder_is_an_error(self, folders, tmp_path):
        missing = make(folders, input_path=str(tmp_path / "nowhere")).validate()
        assert checks(missing, ERROR) == ["input-not-a-folder"]
        a_file = tmp_path / "one.pdf"
        a_file.write_bytes(b"%PDF-1.4")
        assert checks(make(folders, input_path=str(a_file)).validate(), ERROR) == [
            "input-not-a-folder"]
        assert checks(make(folders, input_path="").validate(), ERROR) == [
            "input-not-a-folder"]

    def test_an_s3_input_is_not_checked_locally(self, folders):
        assert make(folders, input_path="s3://bucket/prefix/").validate().ok

    # 5
    @pytest.mark.parametrize("content, says", [
        (None, "does not exist"),
        ("{not json", "is not valid JSON"),
        ("[1, 2]", "is not a JSON object"),
        (json.dumps({"BAD": "(unclosed"}), "does not compile"),
        (json.dumps({"EMPTY": ""}), "is not a regular expression"),
        (json.dumps({"NUM": 5}), "is not a regular expression"),
    ])
    def test_an_unusable_pattern_file_is_an_error(self, folders, tmp_path, content, says):
        path = tmp_path / "patterns.json"
        if content is not None:
            path.write_text(content, encoding="utf-8")
        report = make(folders, custom_pii_patterns=str(path)).validate()
        assert checks(report, ERROR) == ["pattern-file-unusable"]
        assert says in report.findings[0].message

    def test_a_good_pattern_file_with_comments_is_clean(self, folders, tmp_path):
        path = tmp_path / "patterns.json"
        path.write_text(json.dumps({"_note": "rebuild per batch", "CASE": r"CASE-\d+"}),
                        encoding="utf-8")
        assert make(folders, custom_pii_patterns=str(path)).validate().ok

    # 6
    def test_no_detector_is_an_error(self, folders):
        report = make(folders, use_gliner=False, use_builtin_patterns=False).validate()
        assert checks(report, ERROR) == ["no-pii-detector"]

    @pytest.mark.parametrize("gliner, builtin", [(True, False), (False, True)])
    def test_either_detector_is_enough(self, folders, gliner, builtin):
        assert make(folders, use_gliner=gliner, use_builtin_patterns=builtin).validate().ok

    def test_a_pattern_file_is_enough_but_only_with_a_pattern(self, folders, tmp_path):
        path = tmp_path / "patterns.json"
        path.write_text(json.dumps({"CASE": r"CASE-\d+"}), encoding="utf-8")
        off = dict(use_gliner=False, use_builtin_patterns=False)
        assert make(folders, custom_pii_patterns=str(path), **off).validate().ok
        path.write_text(json.dumps({"_only": "a comment"}), encoding="utf-8")
        assert checks(make(folders, custom_pii_patterns=str(path), **off).validate(),
                      ERROR) == ["no-pii-detector"]

    # 7
    def test_an_input_that_excludes_itself_is_an_error(self, folders):
        source, _review = folders
        report = make(folders, exclude_dir=source.name).validate()
        assert checks(report, ERROR) == ["self-excluding-input"]

    def test_an_exclusion_below_the_input_is_clean(self, folders):
        assert make(folders, exclude_dir="/review/").validate().ok

    # 8
    @pytest.mark.parametrize("value", [0, -1, 2.5, True, "8", None])
    def test_a_bad_io_workers_is_an_error(self, folders, value):
        assert checks(make(folders, io_workers=value).validate(), ERROR) == [
            "invalid-io-workers"]

    def test_many_io_workers_is_a_warning(self, folders):
        assert checks(make(folders, io_workers=128).validate()) == []
        assert checks(make(folders, io_workers=129).validate(), WARN) == [
            "io-workers-may-be-throttled"]

    # 9
    @pytest.mark.parametrize("value", [0, -3, 1.5, 2.0, True, False, "5"])
    def test_a_bad_page_limit_is_an_error(self, folders, value):
        report = make(folders, max_pages_per_document=value).validate()
        assert checks(report, ERROR) == ["invalid-page-limit"]
        assert "0 would scan no page" in report.findings[0].message
        assert "None for no limit" in report.findings[0].remedy

    @pytest.mark.parametrize("value", [None, 1, 40])
    def test_a_good_page_limit_is_clean(self, folders, value):
        assert make(folders, max_pages_per_document=value).validate().ok

    # 10
    @pytest.mark.parametrize("value", [71, 0, 200.0, 150.5, True, "200", None])
    def test_a_bad_dpi_is_an_error(self, folders, value):
        assert checks(make(folders, dpi=value).validate(), ERROR) == ["invalid-dpi"]

    @pytest.mark.parametrize("value", [72, 200, 400])
    def test_a_good_dpi_is_clean(self, folders, value):
        assert make(folders, dpi=value).validate().ok

    # 11
    def test_every_scan_off_is_an_error(self, folders):
        report = make(folders, image_scan=False, text_layer_scan=False,
                      metadata_scan=False, annotation_scan=False).validate()
        assert checks(report) == ["every-scan-off"]
        assert report.findings[0].level == ERROR

    @pytest.mark.parametrize("field, scan", [("image_scan", "image"),
                                             ("text_layer_scan", "text_layer"),
                                             ("metadata_scan", "metadata"),
                                             ("annotation_scan", "annotations")])
    def test_any_scan_off_is_a_warning(self, folders, field, scan):
        report = make(folders, **{field: False}).validate()
        assert checks(report, WARN) == ["scan-off"]
        assert checks(report, ERROR) == []
        message = report.findings[0].message
        assert "no document can be complete" in message and scan in message

    # 12
    @pytest.mark.parametrize("name", ["max_file_bytes", "torch_threads", "batch_size",
                                      "text_batch_size"])
    @pytest.mark.parametrize("value", [0, -1, 1.5, True, "6", None])
    def test_a_bad_number_is_an_error(self, folders, name, value):
        report = make(folders, **{name: value}).validate()
        assert checks(report, ERROR) == ["invalid-setting"]
        assert name in report.findings[0].message

    # 13
    def test_resuming_a_run_that_is_not_there_is_an_error(self, folders):
        report = make(folders, resume=new_run_id()).validate()
        assert checks(report, ERROR) == ["resume-run-not-found"]

    def test_resuming_a_run_with_an_audit_is_clean(self, folders):
        _source, review = folders
        run_id = new_run_id()
        review.mkdir()
        (review / stamped(run_id, "audit.jsonl")).write_text("{}\n", encoding="utf-8")
        assert make(folders, resume=run_id).validate().ok

    @pytest.mark.parametrize("given", ["not-a-run", "{run}_x", "x{run}"])
    def test_a_malformed_run_id_is_not_found(self, folders, given):
        _source, review = folders
        run_id = new_run_id()
        review.mkdir()
        (review / stamped(run_id, "audit.jsonl")).write_text("{}\n", encoding="utf-8")
        (review / f"{given.format(run=run_id)}_audit.jsonl").write_text("{}\n",
                                                                       encoding="utf-8")
        report = make(folders, resume=given.format(run=run_id)).validate()
        assert checks(report, ERROR) == ["resume-run-not-found"]

    # 14
    def test_too_little_memory_is_a_warning(self, folders, monkeypatch):
        need = memory.MemoryPolicy().estimate_peak_bytes(gliner=True) + \
            memory.text_scan_bytes(4)
        assert make(folders).memory_estimate_bytes() == need
        monkeypatch.setattr(memory, "available_memory", lambda: need - 1)
        report = make(folders).validate()
        assert checks(report) == ["memory-may-run-out"]
        assert report.findings[0].level == WARN
        monkeypatch.setattr(memory, "available_memory", lambda: need)
        assert make(folders).validate().ok

    def test_the_estimate_follows_gliner_the_scans_and_the_batch(self, folders, monkeypatch):
        """5-11: the text scans' GLiNER term comes with GLiNER and any text
        scan, and grows with text_batch_size."""
        without = memory.MemoryPolicy().estimate_peak_bytes(gliner=False)
        monkeypatch.setattr(memory, "available_memory", lambda: without)
        assert make(folders, use_gliner=False).validate().ok
        assert checks(make(folders).validate()) == ["memory-may-run-out"]
        load = memory.IMPORT_BYTES + memory.GLINER_BYTES
        text_only = load + memory.text_scan_bytes(4)
        monkeypatch.setattr(memory, "available_memory", lambda: text_only)
        assert checks(make(folders, image_scan=False).validate()) == ["scan-off"]
        assert checks(make(folders, image_scan=False, text_batch_size=8).validate()) == [
            "scan-off", "memory-may-run-out"]
        no_text = make(folders, image_scan=False, text_layer_scan=False, metadata_scan=False)
        assert no_text.memory_estimate_bytes() == text_only, "annotations are a text scan"
        none = make(folders, text_layer_scan=False, metadata_scan=False, annotation_scan=False)
        assert none.memory_estimate_bytes() == memory.MemoryPolicy().estimate_peak_bytes()

    def test_unknown_memory_is_a_note(self, folders, monkeypatch):
        monkeypatch.setattr(memory, "available_memory", lambda: None)
        report = make(folders).validate()
        assert checks(report) == ["memory-unknown"]
        assert report.findings[0].level == INFO


class TestTheReport:
    def test_every_check_runs_at_once(self, folders, tmp_path):
        repo = tmp_path / "repo"
        (repo / ".git").mkdir(parents=True)
        report = make(folders, review_dir=str(repo / "OneDrive" / "review"),
                      input_path=str(tmp_path / "nowhere"), io_workers=0, dpi=10,
                      max_pages_per_document=0, use_gliner=False,
                      use_builtin_patterns=False, image_scan=False, batch_size=0,
                      resume="nope").validate()
        assert set(checks(report)) == {
            "review-dir-in-repository", "review-dir-cloud-synced", "input-not-a-folder",
            "no-pii-detector", "invalid-io-workers", "invalid-page-limit", "invalid-dpi",
            "scan-off", "invalid-setting", "resume-run-not-found"}

    def test_no_message_carries_a_path(self, tmp_path, monkeypatch):
        monkeypatch.setattr(memory, "available_memory", lambda: None)
        secret = tmp_path / "Jane_Doe_MRN123456"
        repo = secret / "repo"
        (repo / ".git").mkdir(parents=True)
        patterns = secret / "Jane_Doe_patterns.json"
        patterns.write_text("{bad", encoding="utf-8")
        report = PdfReviewConfig(
            review_dir=str(repo / "Dropbox" / "review"),
            input_path=str(secret / "Jane_Doe_scans"), exclude_dir="Jane_Doe",
            custom_pii_patterns=str(patterns), image_scan=False,
            resume="Jane_Doe").validate()
        assert len(report.findings) >= 7
        text = report.summary()
        assert "Jane_Doe" not in text and "MRN123456" not in text
        assert str(tmp_path) not in text

    def test_validate_builds_no_model(self, folders, monkeypatch):
        import deid_lab.redaction.ocr_pii as ocr_mod

        def explode(*_args, **_kwargs):
            raise AssertionError("a model was constructed during validate()")

        monkeypatch.setattr(ocr_mod.OCREngine, "__init__", explode)
        monkeypatch.setattr(ocr_mod.PIIDetector, "__init__", explode)
        cfg = make(folders)
        cfg.validate()
        cfg.fingerprint()

    def test_every_finding_is_numbered_in_order(self):
        """The checks are listed as the plan numbers them."""
        import inspect

        docs = [inspect.getdoc(check) for check in config_mod._CHECKS]
        assert [int(doc.split(".")[0]) for doc in docs] == list(range(1, 15))
