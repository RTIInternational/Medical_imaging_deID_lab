"""``RunConfig`` -- the carrier, and the fifteen preflight checks.

Two obligations, tested separately because they fail differently.

**Carrier fidelity.** ``RunConfig`` must express a ``BatchPipeline`` exactly:
same parameter names, same defaults. If it drifts, a run configured through it
does something other than the same run configured directly, and nothing says
so. ``TestCarrierFidelity`` compares against the real signature by
introspection rather than by a written-out list, so a new pipeline parameter
fails the suite instead of silently defaulting.

**The checks.** Each is a way a run completes, reports success, and protects
less than it appears to. Every one gets a config built to trip it *and* a
near-miss that must stay clean -- a check that fires on everything is worse
than no check, because it teaches the operator to skim the report.
"""
from __future__ import annotations

import inspect

import pytest

from deid_lab.findings import ERROR, INFO, WARN, Finding, Report
from deid_lab.pipeline.batch import BatchPipeline
from deid_lab.processors.dicom import DICOMProcessor
from deid_lab.runner import MODES, RunConfig
from deid_lab.runner.config import PIPELINE_FIELDS, SMART_SAMPLING_KEYS
from deid_lab.types import (FillColor, FrameSampling, PixelMode,
                            PixelScope)

#: Pipeline parameters that are *derived* rather than carried: their
#: default is ``None``, the sentinel meaning "read the older settings",
#: and ``DICOMProcessor`` is the single place that reads them. Giving any
#: of these a concrete default in ``BatchPipeline`` is defect #26 -- the
#: derivation never runs, and the caller's older setting is ignored.
#: ``header_mode`` is not here: it has no older setting to derive from.
DERIVED_AXES = frozenset({"pixel_mode", "pixel_scope", "frame_sampling"})

CLEAN_RECIPE = (
    "FORMAT dicom\n\n"
    "%header\n\n"
    "BLANK PatientID\n"
    "BLANK PatientName\n"
    "REPLACE StudyDate func:set_year\n"
)


@pytest.fixture
def recipe(tmp_path):
    path = tmp_path / "r.dicom"
    path.write_text(CLEAN_RECIPE, encoding="utf-8")
    return str(path)


@pytest.fixture
def table(tmp_path):
    path = tmp_path / "t.csv"
    path.write_text("patient_id,blinded_id\n0575,BLIND_0001\n", encoding="utf-8")
    return str(path)


def config(recipe, **kwargs):
    return RunConfig(recipe_path=recipe, **kwargs)


def checks_named(report, check):
    return [f for f in report.findings if f.check == check]


def only(report, check):
    """The findings of one check, with the recipe's own findings excluded."""
    return checks_named(report, check)


# ───────────────────────────────────────────────────────────────────────────
class TestCarrierFidelity:
    """RunConfig must be a faithful restatement of BatchPipeline's signature."""

    @staticmethod
    def _pipeline_params():
        return {
            name: param for name, param in
            inspect.signature(BatchPipeline.__init__).parameters.items()
            if name != "self"
        }

    def test_pipeline_fields_matches_the_real_signature(self):
        """A new pipeline parameter must fail here, not default silently."""
        assert set(PIPELINE_FIELDS) == set(self._pipeline_params())

    def test_pipeline_fields_has_no_duplicates(self):
        assert len(PIPELINE_FIELDS) == len(set(PIPELINE_FIELDS))

    def test_to_pipeline_kwargs_produces_exactly_those_arguments(self, recipe):
        kwargs = config(recipe).to_pipeline_kwargs()

        assert set(kwargs) == set(self._pipeline_params())

    def test_every_default_matches_the_pipelines_own(self, recipe):
        """The whole claim of Phase 4d: this changes no behaviour.

        A default that differs would make a run configured through RunConfig
        do something other than the same run configured directly -- and the
        one that matters most is ``replace_header_ids``, where False turns
        the lookup table into a cohort filter and rewrites nothing.

        ⚠️ :data:`DERIVED_AXES` are exempt from the *equality* here and get a
        stronger check of their own below. Their pipeline default is ``None``,
        the sentinel meaning "work it out from the older settings", while
        ``RunConfig`` hands over an already-resolved value. Requiring the two
        to be equal is what produced **defect #26**: giving them concrete
        defaults satisfied this assertion and killed the derivation.
        """
        kwargs = config(recipe).to_pipeline_kwargs()
        params = self._pipeline_params()

        differing = {
            name: (params[name].default, kwargs[name])
            for name in params
            if name != "recipe_path" and name not in DERIVED_AXES
            and params[name].default != kwargs[name]
        }
        assert not differing, f"defaults drifted: {differing}"

    @pytest.mark.parametrize("axis", sorted(DERIVED_AXES))
    def test_a_derived_axis_defaults_to_the_derive_sentinel(self, axis):
        """``None``, and nothing else. See defect #26.

        ``BatchPipeline`` forwards this parameter to ``DICOMProcessor``
        unconditionally, and the processor is where "no axis given, so read
        the older settings" lives. Any concrete default here arrives as an
        explicit answer and the derivation never runs -- so
        ``BatchPipeline(mark_pii_mode=True)`` redacted.
        """
        assert self._pipeline_params()[axis].default is None

    @pytest.mark.parametrize("axis,legacy,expected", [
        ("pixel_mode", {"mark_pii_mode": True}, PixelMode.MARK),
        ("pixel_mode", {}, PixelMode.REDACT),
        ("pixel_scope", {"detect_all_text": True, "mark_pii_mode": True},
         PixelScope.ALL_TEXT),
        ("pixel_scope", {}, PixelScope.PII),
        ("frame_sampling", {"ocr_all_frames": True}, FrameSampling.ALL_FRAMES),
        ("frame_sampling", {"smart_frame_sampling": True}, FrameSampling.SMART),
        ("frame_sampling", {}, FrameSampling.FIRST_FRAME),
    ])
    def test_the_pipeline_derives_what_the_processor_derives(
            self, recipe, axis, legacy, expected):
        """Defect #26, end to end and in both directions.

        The two constructors must agree for a caller who supplies only the
        older setting. They did not: two of 7d's three axes were dead at the
        ``BatchPipeline`` boundary, so a direct caller asking to **mark** PII
        had the pixels destroyed instead.
        """
        through_pipeline = getattr(
            BatchPipeline(recipe_path=recipe, enable_ocr=False,
                          **legacy).dicom_processor, axis)
        directly = getattr(
            DICOMProcessor(recipe, enable_ocr=False, **legacy), axis)

        assert through_pipeline is expected
        assert directly is expected

    def test_a_config_actually_constructs_a_pipeline(self, recipe):
        """Introspection agreeing is not the same as the call working."""
        pipeline = BatchPipeline(**config(recipe, enable_ocr=False)
                                 .to_pipeline_kwargs())

        assert pipeline.recipe_path == recipe
        assert pipeline.replace_header_ids is True

    def test_settings_survive_the_round_trip(self, recipe, table):
        cfg = config(
            recipe, lookup_table=table, replace_path_ids=True,
            replace_header_ids=False, skip_unmatched=True, fuzzy_lookup=True,
            fill_color=FillColor.BLACK, use_builtin_patterns=False,
        )
        kwargs = cfg.to_pipeline_kwargs()

        assert kwargs["lookup_table"] == table
        assert kwargs["replace_path_ids"] is True
        assert kwargs["replace_header_ids"] is False
        assert kwargs["skip_unmatched"] is True
        assert kwargs["fuzzy_lookup"] is True
        assert kwargs["fill_color"] is FillColor.BLACK
        assert kwargs["use_builtin_patterns"] is False

    def test_mark_pii_mode_is_derived_from_mode(self, recipe):
        """One source for one fact.

        It was a separate boolean the CLI derived from its subcommand and the
        notebook from ``PIPELINE_MODE``, which is two places to disagree.
        """
        assert config(recipe, mode="scan").mark_pii_mode is True
        assert config(recipe, mode="redact").mark_pii_mode is False
        assert config(recipe, mode="scan").to_pipeline_kwargs()["mark_pii_mode"]

    def test_an_unknown_mode_is_refused_at_construction(self, recipe):
        """Not a finding: nothing can sensibly run, so there is no report."""
        with pytest.raises(ValueError) as exc:
            config(recipe, mode="delete")

        assert "delete" in str(exc.value)
        assert str(MODES) in str(exc.value) or "scan" in str(exc.value)

    @pytest.mark.parametrize("given,expected", [
        ("Visit_1", ("Visit_1",)),
        (["a", "b"], ("a", "b")),
        (("a",), ("a",)),
        ([], ()),
    ])
    def test_path_filter_is_normalised_to_a_tuple(self, recipe, given, expected):
        """click gives a tuple, a notebook a list, a caller often a string.

        A bare string is the trap: without this it iterates as characters, so
        ``path_filter="Visit_1"`` would filter on 'V', 'i', 's'...
        """
        assert config(recipe, path_filter=given).path_filter == expected

    def test_the_aws_secret_is_not_in_the_repr(self, recipe):
        """A notebook prints its config, and the .ipynb is saved to disk."""
        cfg = config(recipe, aws_access_key_id="AKIAEXAMPLE",
                     aws_secret_access_key="s3cr3t-do-not-print")

        text = repr(cfg)

        assert "s3cr3t-do-not-print" not in text
        assert "AKIAEXAMPLE" in text, "the key id is not a secret"
        assert cfg.aws_secret_access_key == "s3cr3t-do-not-print"

    @pytest.mark.parametrize("path,s3", [
        ("s3://bucket/prefix/", True),
        ("/local/dir", False),
        ("", False),
    ])
    def test_s3_detection(self, recipe, path, s3):
        assert config(recipe, input_path=path).is_s3_input is s3


# ───────────────────────────────────────────────────────────────────────────
class TestValidateIsCheap:
    """Preflight must cost nothing, or nobody will run it."""

    def test_no_model_is_constructed(self, recipe, monkeypatch):
        """The point of preflight: find the mistake *before* the model load.

        ``OCREngine`` and ``PIIDetector`` are where PaddleOCR and GLiNER load.
        """
        import deid_lab.redaction.ocr_pii as ocr_mod

        def explode(*args, **kwargs):
            raise AssertionError("a model was constructed during validate()")

        monkeypatch.setattr(ocr_mod.OCREngine, "__init__", explode)
        monkeypatch.setattr(ocr_mod.PIIDetector, "__init__", explode)

        config(recipe, input_path="/tmp/in").validate()

    def test_no_pipeline_is_constructed(self, recipe, monkeypatch):
        import deid_lab.pipeline.batch as batch_mod

        def explode(*args, **kwargs):
            raise AssertionError("a BatchPipeline was constructed")

        monkeypatch.setattr(batch_mod.BatchPipeline, "__init__", explode)

        config(recipe, input_path="/tmp/in").validate()

    def test_a_missing_recipe_does_not_raise(self, tmp_path):
        """Preflight on a half-built config must still return a report.

        A notebook builds its config a cell at a time, so ``validate()`` gets
        called on one whose recipe path is not written yet.
        """
        report = RunConfig(recipe_path=str(tmp_path / "nope.dicom")).validate()

        assert isinstance(report, Report)


# ───────────────────────────────────────────────────────────────────────────
class TestTheFifteenChecks:
    """Each row of the plan's table: one config that trips it, one that does not."""

    # ── row 1: the lookup table ───────────────────────────────────────────
    def test_a_missing_lookup_table_is_an_error(self, recipe, tmp_path):
        report = config(recipe, lookup_table=str(tmp_path / "gone.csv")).validate()

        assert only(report, "missing-lookup-table")

    def test_an_empty_lookup_table_is_an_error(self, recipe, tmp_path):
        """Header-only CSV: used to be silently equivalent to no table."""
        empty = tmp_path / "empty.csv"
        empty.write_text("patient_id,blinded_id\n", encoding="utf-8")

        report = config(recipe, lookup_table=str(empty)).validate()

        found = only(report, "empty-lookup-table")
        assert len(found) == 1 and found[0].level == ERROR

    def test_a_usable_lookup_table_is_clean(self, recipe, table):
        report = config(recipe, lookup_table=table).validate()

        assert not only(report, "empty-lookup-table")
        assert not only(report, "missing-lookup-table")

    # ── row 2: path rewriting in place ────────────────────────────────────
    def test_path_rewriting_into_the_input_location_is_an_error(self, recipe):
        report = config(
            recipe, input_path="s3://b/in/", output="s3://b/in/",
            replace_path_ids=True, allow_overwrite=True,
        ).validate()

        found = only(report, "in-place-path-rewrite")
        assert len(found) == 1 and found[0].level == ERROR
        assert "un-redacted" in found[0].message

    def test_path_rewriting_elsewhere_is_clean(self, recipe):
        report = config(
            recipe, input_path="s3://b/in/", output="s3://b/out/",
            replace_path_ids=True,
        ).validate()

        assert not only(report, "in-place-path-rewrite")

    def test_in_place_without_path_rewriting_is_not_this_error(self, recipe):
        """The production workflow. Row 8 covers it; row 2 must not."""
        report = config(
            recipe, input_path="s3://b/in/", output="s3://b/in/",
            allow_overwrite=True,
        ).validate()

        assert not only(report, "in-place-path-rewrite")

    # ── row 4: nothing can detect PII ─────────────────────────────────────
    def test_every_detector_off_is_an_error(self, recipe):
        report = config(recipe, use_gliner=False,
                        use_builtin_patterns=False).validate()

        found = only(report, "no-pii-detectors")
        assert len(found) == 1 and found[0].level == ERROR
        assert "redacted nothing" in found[0].message

    def test_custom_patterns_rescue_it(self, recipe, tmp_path):
        patterns = tmp_path / "p.json"
        patterns.write_text('{"ID": "\\\\d{4}"}', encoding="utf-8")

        report = config(recipe, use_gliner=False, use_builtin_patterns=False,
                        custom_pii_patterns=str(patterns)).validate()

        assert not only(report, "no-pii-detectors")

    def test_ocr_off_makes_detectors_irrelevant(self, recipe):
        """A header-only run does not need a PII detector at all."""
        report = config(recipe, enable_ocr=False, use_gliner=False,
                        use_builtin_patterns=False).validate()

        assert not only(report, "no-pii-detectors")

    # ── row 5: patient identifiers ────────────────────────────────────────
    def test_no_patient_action_and_no_table_is_an_error(self, tmp_path):
        """The production recipe's real configuration hazard.

        It omits PatientID and PatientName deliberately so the lookup table
        rewrites them -- which is what keeps blinded IDs stable across a
        re-processing run. Without a table the same recipe passes both
        through untouched.
        """
        path = tmp_path / "no_patient.dicom"
        path.write_text("FORMAT dicom\n\n%header\n\nBLANK InstitutionName\n",
                        encoding="utf-8")

        report = RunConfig(recipe_path=str(path)).validate()

        found = only(report, "patient-identifiers-untouched")
        assert len(found) == 1 and found[0].level == ERROR

    def test_a_lookup_table_covers_it(self, tmp_path, table):
        path = tmp_path / "no_patient.dicom"
        path.write_text("FORMAT dicom\n\n%header\n\nBLANK InstitutionName\n",
                        encoding="utf-8")

        report = RunConfig(recipe_path=str(path),
                           lookup_table=table).validate()

        assert not only(report, "patient-identifiers-untouched")

    def test_a_recipe_that_blanks_them_covers_it(self, recipe):
        report = config(recipe).validate()

        assert not only(report, "patient-identifiers-untouched")

    def test_the_real_production_recipe_trips_this_without_a_table(self):
        """Measured against the committed recipe, not a synthetic one."""
        from pathlib import Path

        production = (Path(__file__).parent.parent / "recipes"
                      / "production_header_deid.dicom")
        if not production.exists():
            pytest.skip("production recipe not present")

        report = RunConfig(recipe_path=str(production)).validate()

        assert only(report, "patient-identifiers-untouched")

    # ── row 6: exclude_dir ────────────────────────────────────────────────
    def test_exclude_dir_matching_the_prefix_is_an_error(self, recipe):
        """The trap that produced '0 candidate DICOM objects'."""
        report = config(recipe, input_path="s3://b/deID/in/",
                        exclude_dir="deID").validate()

        found = only(report, "self-excluding-prefix")
        assert len(found) == 1 and found[0].level == ERROR

    def test_an_exclude_dir_outside_the_prefix_is_clean(self, recipe):
        report = config(recipe, input_path="s3://b/deID/in/",
                        exclude_dir="Visit_2").validate()

        assert not only(report, "self-excluding-prefix")

    # ── row 7: smart_sampling_config keys ─────────────────────────────────
    def test_an_unknown_sampling_key_is_an_error(self, recipe):
        """``block_grid`` and ``diff_threshold`` never existed."""
        report = config(recipe, smart_frame_sampling=True,
                        smart_sampling_config={"block_grid": (8, 8)}).validate()

        found = only(report, "unknown-sampling-key")
        assert len(found) == 1 and found[0].level == ERROR
        assert "block_grid" in found[0].message
        assert "TypeError" in found[0].message

    def test_known_sampling_keys_are_clean(self, recipe):
        report = config(
            recipe, smart_frame_sampling=True,
            smart_sampling_config={k: 1 for k in SMART_SAMPLING_KEYS},
        ).validate()

        assert not only(report, "unknown-sampling-key")

    def test_the_valid_keys_match_the_real_function(self):
        """The list is only useful while it matches what is splatted into."""
        from deid_lab.processors.dicom import DICOMProcessor

        params = inspect.signature(
            DICOMProcessor._detect_layout_transitions).parameters
        accepted = {
            n for n, p in params.items()
            if n not in ("self", "frames", "dropped_transitions")
            and p.kind is not inspect.Parameter.VAR_KEYWORD
        }

        assert SMART_SAMPLING_KEYS == accepted

    # ── row 8: in-place overwrite ─────────────────────────────────────────
    def test_unacknowledged_in_place_output_is_an_error(self, recipe):
        report = config(recipe, input_path="s3://b/in/",
                        output="s3://b/in/").validate()

        found = only(report, "unacknowledged-overwrite")
        assert len(found) == 1 and found[0].level == ERROR
        assert "allow_overwrite" in found[0].remedy

    def test_allow_overwrite_accepts_it(self, recipe):
        """In-place is a real workflow -- it just has to be asked for."""
        report = config(recipe, input_path="s3://b/in/", output="s3://b/in/",
                        allow_overwrite=True).validate()

        assert not only(report, "unacknowledged-overwrite")

    def test_a_trailing_slash_does_not_hide_an_overwrite(self, recipe):
        report = config(recipe, input_path="s3://b/in/",
                        output="s3://b/in").validate()

        assert only(report, "unacknowledged-overwrite")

    def test_a_different_output_prefix_is_clean(self, recipe):
        report = config(recipe, input_path="s3://b/in/",
                        output="s3://b/out/").validate()

        assert not only(report, "unacknowledged-overwrite")

    def test_local_paths_are_compared_case_insensitively(self, recipe, tmp_path):
        """On Windows ``C:\\Out`` and ``c:/out`` are the same directory."""
        report = config(recipe, input_path=str(tmp_path / "data"),
                        output=str(tmp_path / "data") + "/.").validate()

        assert only(report, "unacknowledged-overwrite")

    def test_s3_output_with_local_input_is_never_an_overwrite(self, recipe):
        report = config(recipe, input_path="/local/in",
                        output="s3://b/local/in").validate()

        assert not only(report, "unacknowledged-overwrite")

    # ── row 9: enhanced small text ────────────────────────────────────────
    def test_enhanced_without_a_config_is_a_warning(self, recipe):
        report = config(recipe, enhanced_small_text=True).validate()

        found = only(report, "enhanced-without-config")
        assert len(found) == 1 and found[0].level == WARN

    def test_a_config_without_the_flag_is_also_a_warning(self, recipe):
        """The other half: the config is silently ignored."""
        report = config(recipe, ocr_enhanced_config={"scale": 2}).validate()

        found = only(report, "config-without-enhanced")
        assert len(found) == 1 and found[0].level == WARN

    def test_both_together_are_clean(self, recipe):
        report = config(recipe, enhanced_small_text=True,
                        ocr_enhanced_config={"scale": 2}).validate()

        assert not only(report, "enhanced-without-config")
        assert not only(report, "config-without-enhanced")

    # ── rows 10 and 14: compression ───────────────────────────────────────
    def test_jpeg_compression_is_an_error(self, recipe):
        """pydicom 3.0.2 has no JPEGBaseline8Bit encoder at all -- measured."""
        report = config(recipe, compression="jpeg").validate()

        found = only(report, "impossible-compression")
        assert len(found) == 1 and found[0].level == ERROR
        assert "falls back to" in found[0].message
        assert "jpeg2000" in found[0].remedy

    @pytest.mark.parametrize("method", ["jpeg2000", "rle"])
    def test_encodable_compression_is_not_an_error(self, recipe, method):
        report = config(recipe, compression=method).validate()

        assert not only(report, "impossible-compression")
        assert not only(report, "unknown-compression")

    def test_an_unknown_compression_name_is_an_error(self, recipe):
        report = config(recipe, compression="zstd").validate()

        assert only(report, "unknown-compression")

    @pytest.mark.parametrize("method", [None, "none"])
    def test_no_compression_says_nothing(self, recipe, method):
        report = config(recipe, compression=method).validate()

        assert not only(report, "impossible-compression")
        assert not only(report, "compression-is-not-reproducible")

    # ── row 11: skip_unmatched without a table ────────────────────────────
    def test_skip_unmatched_without_a_table_is_an_error(self, recipe):
        """Skips *every* file -- not "no effect", which was the Rev. 11 read."""
        report = config(recipe, skip_unmatched=True).validate()

        found = only(report, "skip-unmatched-without-table")
        assert len(found) == 1 and found[0].level == ERROR
        assert "every file" in found[0].message

    def test_skip_unmatched_with_a_table_is_clean(self, recipe, table):
        report = config(recipe, skip_unmatched=True,
                        lookup_table=table).validate()

        assert not only(report, "skip-unmatched-without-table")

    # ── row 12: min_segment_length ────────────────────────────────────────
    def test_min_segment_length_above_one_is_a_warning(self, recipe):
        report = config(recipe, smart_frame_sampling=True,
                        smart_sampling_config={"min_segment_length": 5}).validate()

        found = only(report, "min-segment-length-drops-transitions")
        assert len(found) == 1 and found[0].level == WARN

    def test_the_default_of_one_is_clean(self, recipe):
        report = config(recipe, smart_frame_sampling=True,
                        smart_sampling_config={"min_segment_length": 1}).validate()

        assert not only(report, "min-segment-length-drops-transitions")

    def test_it_is_not_warned_about_when_sampling_is_off(self, recipe):
        report = config(recipe,
                        smart_sampling_config={"min_segment_length": 5}).validate()

        assert not only(report, "min-segment-length-drops-transitions")

    # ── row 13: built-in patterns ─────────────────────────────────────────
    def test_builtin_patterns_are_a_note_not_an_error(self, recipe):
        """Legitimate for most modalities. Never an error."""
        report = config(recipe).validate()

        found = only(report, "builtin-patterns-enabled")
        assert len(found) == 1 and found[0].level == INFO
        assert report.clean, "a note must not make a config unusable"

    def test_turning_them_off_removes_the_note(self, recipe, tmp_path):
        patterns = tmp_path / "p.json"
        patterns.write_text('{"ID": "\\\\d{4}"}', encoding="utf-8")

        report = config(recipe, use_builtin_patterns=False,
                        custom_pii_patterns=str(patterns)).validate()

        assert not only(report, "builtin-patterns-enabled")

    # ── row 15: compression reproducibility ───────────────────────────────
    def test_compression_reproducibility_is_a_note(self, recipe):
        report = config(recipe, compression="rle").validate()

        found = only(report, "compression-is-not-reproducible")
        assert len(found) == 1 and found[0].level == INFO
        assert "decoded pixels" in found[0].message
        assert "for every file." in found[0].message

    def test_a_sop_instance_uid_table_narrows_the_note(self, recipe, tmp_path):
        """A masked SOPInstanceUID is kept through compression, so only the
        files with no row (a generated UID) differ between runs."""
        uids = tmp_path / "i.csv"
        uids.write_text("original,masked\n1.2.3,2.25.1\n", encoding="utf-8")
        for key in ("SOPInstanceUID", "00080018"):
            report = config(recipe, compression="rle",
                            uid_lookup={key: str(uids)}).validate()
            (found,) = only(report, "compression-is-not-reproducible")
            assert found.level == INFO
            assert "has a row keeps the masked UID" in found.message
            assert "for every file." not in found.message
            assert "DEID_UID_SECRET" in found.message

    def test_a_uid_secret_narrows_the_note_further(self, recipe, tmp_path,
                                                   monkeypatch):
        """With the key a generated SOPInstanceUID repeats too, so only a
        file with no SOPInstanceUID at all -- compress() gives it one --
        still differs between runs (2026-12-07)."""
        monkeypatch.setenv("DEID_UID_SECRET", "k" * 40)
        uids = tmp_path / "i.csv"
        uids.write_text("original,masked\n1.2.3,2.25.1\n", encoding="utf-8")
        report = config(recipe, compression="rle",
                        uid_lookup={"SOPInstanceUID": str(uids)}).validate()
        (found,) = only(report, "compression-is-not-reproducible")
        assert "only for a file with no top-level SOPInstanceUID" in found.message
        assert "k" * 40 not in found.message

    # ── row 16: not from the plan's table ─────────────────────────────────
    def test_in_place_blinding_without_identity_rows_is_a_warning(
            self, recipe, table):
        """Found by running the in-place workflow twice, not by review.

        Pass 1 writes header ``BLIND_0001`` into a file still sitting under
        ``0575/``. Pass 2 therefore sees an unmatched header over a matched
        path -- rule 5 -- and skips it. Every file, silently as far as the
        configuration is concerned.
        """
        report = config(recipe, input_path="s3://b/in/", output="s3://b/in/",
                        allow_overwrite=True, lookup_table=table).validate()

        found = only(report, "in-place-blinding-not-repeatable")
        assert len(found) == 1 and found[0].level == WARN
        assert "BLIND_0001" in found[0].message
        assert "identity rows" in found[0].remedy

    def test_identity_rows_make_it_repeatable(self, recipe, tmp_path):
        """``BLIND_0001,BLIND_0001`` turns pass 2 into rule 3, which proceeds."""
        path = tmp_path / "identity.csv"
        path.write_text(
            "patient_id,blinded_id\n0575,BLIND_0001\nBLIND_0001,BLIND_0001\n",
            encoding="utf-8")

        report = config(recipe, input_path="s3://b/in/", output="s3://b/in/",
                        allow_overwrite=True,
                        lookup_table=str(path)).validate()

        assert not only(report, "in-place-blinding-not-repeatable")

    def test_writing_elsewhere_does_not_warn(self, recipe, table):
        """Only in-place runs re-read their own output."""
        report = config(recipe, input_path="s3://b/in/", output="s3://b/out/",
                        lookup_table=table).validate()

        assert not only(report, "in-place-blinding-not-repeatable")

    def test_the_second_pass_really_does_skip(self, table):
        """The finding's claim, checked against the resolver itself.

        A message asserting behaviour the resolver does not have would be
        worse than no message, so the claim is verified rather than reasoned
        about.
        """
        from deid_lab.ids import Rule, resolve_ids

        first = resolve_ids("0575", "0575/a.dcm", {"0575": "BLIND_0001"},
                            fuzzy=False, replace_header_ids=True,
                            replace_path_ids=False, skip_unmatched=False)
        second = resolve_ids("BLIND_0001", "0575/a.dcm",
                             {"0575": "BLIND_0001"}, fuzzy=False,
                             replace_header_ids=True, replace_path_ids=False,
                             skip_unmatched=False)

        assert first.rule == Rule.HEADER_AND_PATH and not first.skip
        assert second.rule == Rule.CONFLICT_UNMATCHED_HEADER and second.skip

        with_identity = resolve_ids(
            "BLIND_0001", "0575/a.dcm",
            {"0575": "BLIND_0001", "BLIND_0001": "BLIND_0001"}, fuzzy=False,
            replace_header_ids=True, replace_path_ids=False,
            skip_unmatched=False)
        assert not with_identity.skip


# ───────────────────────────────────────────────────────────────────────────
class TestTheReport:
    """How findings come back, and what a caller is meant to ask."""

    def test_a_clean_config_reports_only_the_builtin_note(self, recipe):
        report = config(recipe, input_path="/in", output="/out").validate()

        assert report.clean
        assert not report.ok, "the built-in patterns note is always present"
        assert {f.check for f in report.findings} == {"builtin-patterns-enabled"}

    def test_a_fully_clean_config_is_ok(self, recipe, tmp_path):
        patterns = tmp_path / "p.json"
        patterns.write_text('{"ID": "\\\\d{4}"}', encoding="utf-8")

        report = config(recipe, input_path="/in", output="/out",
                        use_builtin_patterns=False,
                        custom_pii_patterns=str(patterns)).validate()

        assert report.ok, report.summary()

    def test_warnings_leave_a_config_clean(self, recipe):
        """``clean`` is the gate; ``ok`` is "nothing to say". The gap matters.

        The production recipe has fourteen warnings and zero errors and must
        stay usable, so a gate testing ``ok`` would refuse the one recipe this
        library exists to run.
        """
        report = config(recipe, enhanced_small_text=True).validate()

        assert report.warnings and not report.errors
        assert report.clean, "warnings must not close the gate"
        assert not report.ok, "but there is still something to say"

    def test_errors_make_a_config_unclean(self, recipe):
        report = config(recipe, skip_unmatched=True).validate()

        assert report.errors
        assert not report.clean and not report.ok

    def test_the_production_recipe_is_clean_but_not_ok(self):
        """The case the distinction was drawn for, measured not assumed."""
        from pathlib import Path

        from deid_lab.recipe.conformance import check_recipe

        production = (Path(__file__).parent.parent / "recipes"
                      / "production_header_deid.dicom")
        if not production.exists():
            pytest.skip("production recipe not present")

        report = check_recipe(production)

        assert report.warnings and not report.errors
        assert report.clean and not report.ok

    def test_recipe_findings_are_folded_in(self, tmp_path):
        """One report for the whole configuration, recipe included."""
        path = tmp_path / "bad.dicom"
        path.write_text(
            "FORMAT dicom\n\n%header\n\nBLANK PatientID\nBLANK PatientName\n"
            "BLANK IssuerofPatientID\n", encoding="utf-8")

        report = RunConfig(recipe_path=str(path)).validate()

        assert only(report, "unresolvable-tag"), "from check_recipe"
        assert only(report, "builtin-patterns-enabled"), "from validate"

    def test_recipe_findings_can_be_left_out(self, tmp_path):
        """For a caller that already ran the conformance check itself."""
        path = tmp_path / "bad.dicom"
        path.write_text(
            "FORMAT dicom\n\n%header\n\nBLANK PatientID\nBLANK PatientName\n"
            "BLANK IssuerofPatientID\n", encoding="utf-8")

        report = RunConfig(recipe_path=str(path)).validate(
            check_recipe_conformance=False)

        assert not only(report, "unresolvable-tag")

    def test_validate_never_raises_however_broken(self, tmp_path):
        """Every check must survive a config that trips all of them at once."""
        report = RunConfig(
            recipe_path=str(tmp_path / "missing.dicom"),
            input_path="s3://b/deID/in/",
            output="s3://b/deID/in/",
            exclude_dir="deID",
            lookup_table=str(tmp_path / "missing.csv"),
            skip_unmatched=True,
            replace_path_ids=True,
            use_gliner=False,
            use_builtin_patterns=False,
            compression="jpeg",
            enhanced_small_text=True,
            smart_frame_sampling=True,
            smart_sampling_config={"block_grid": 1, "min_segment_length": 9},
        ).validate()

        assert len(report.errors) >= 7, report.summary()
        assert report.warnings

    def test_findings_are_ordered_severest_first(self, recipe):
        report = config(recipe, skip_unmatched=True,
                        enhanced_small_text=True).validate()
        levels = [f.level for f in report.ordered()]

        assert levels == sorted(levels, key=lambda l: {ERROR: 0, WARN: 1,
                                                       INFO: 2}[l])

    def test_the_summary_counts_all_three_levels(self, recipe):
        summary = config(recipe, skip_unmatched=True,
                         enhanced_small_text=True).validate().summary()

        assert "error(s)" in summary and "warning(s)" in summary
        assert "note(s)" in summary

    def test_every_check_is_registered(self):
        """A check function left out of _CHECKS never runs."""
        import deid_lab.runner.config as mod

        defined = {
            n for n in dir(mod)
            if n.startswith("_") and not n.startswith("__")
            and callable(getattr(mod, n))
            and getattr(mod, n).__module__ == mod.__name__
            and n not in ("_same_location",)
        }
        registered = {c.__name__ for c in mod._CHECKS}

        assert defined == registered, (
            f"not registered: {sorted(defined - registered)}"
        )

    def test_every_finding_names_a_remedy(self, tmp_path):
        """A finding the reader cannot act on is noise.

        Noise is what teaches an operator to skim the report, which is how the
        one that mattered gets missed. Every message must contain either a
        setting to change or an instruction.
        """
        report = RunConfig(
            recipe_path=str(tmp_path / "missing.dicom"),
            input_path="s3://b/deID/in/", output="s3://b/deID/in/",
            exclude_dir="deID", skip_unmatched=True, replace_path_ids=True,
            use_gliner=False, use_builtin_patterns=False, compression="jpeg",
            enhanced_small_text=True, ocr_enhanced_config=None,
            smart_frame_sampling=True,
            smart_sampling_config={"block_grid": 1, "min_segment_length": 9},
        ).validate()

        actionable = [f for f in report.findings if f.level != INFO]
        assert actionable, "the config was meant to trip several checks"

        assert all(f.remedy.endswith(".") for f in actionable), (
            "a remedy is a sentence, so it ends like one"
        )

    def test_an_error_without_a_remedy_cannot_be_constructed(self):
        """The guard is structural, not a convention to remember.

        An earlier version of this test sniffed messages for imperative
        phrases, and the first two findings it flagged were both fixed by
        rewording rather than by adding advice -- which is exactly the failure
        the check was meant to prevent. A required field cannot be worded
        around.
        """
        for level in (ERROR, WARN):
            with pytest.raises(ValueError) as exc:
                Finding("no-remedy", level, "something is wrong")
            assert "remedy" in str(exc.value)

    def test_a_note_needs_no_remedy(self):
        """There is nothing to fix about a note, so demanding one invents it."""
        note = Finding("fyi", INFO, "worth knowing")

        assert note.remedy == ""
        assert "->" not in str(note)
