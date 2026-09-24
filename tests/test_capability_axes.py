"""Phase 7d -- header and pixel are two questions, asked separately.

Four things an operator wants: header review, pixel review, header redaction,
pixel redaction. Before 7d only three were reachable and one of those by
accident -- ``mode`` conflated the two axes (*scan* meant mark-pixels *and*
de-identify-headers), and header de-identification ran unconditionally on
every path with no switch at all. "Redact the pixels, leave the headers alone"
could not be asked for except by handing the pipeline a recipe with no
``%header`` section.

The safety argument for this step is that **every legacy spelling maps onto
the axes exactly**, so no caller written before 7d behaves differently. That
is the first class below, and it is a full enumeration rather than a sample.
"""
from __future__ import annotations

import warnings

import pytest

from conftest import build_processor, dataset_bytes, make_dataset, recipe_with
from deid_lab.runner.config import PIPELINE_FIELDS, RunConfig
from deid_lab.types import HeaderMode, PixelMode


def config(tmp_path, **kw):
    recipe = tmp_path / "r.dicom"
    if not recipe.exists():
        recipe.write_text("FORMAT dicom\n\n%header\n\nBLANK InstitutionName\n",
                          encoding="utf-8")
    kw.setdefault("recipe_path", str(recipe))
    kw.setdefault("input_path", str(tmp_path))
    return RunConfig(**kw)


# ───────────────────────────────────────────────────────────────────────────
class TestTheLegacySpellingsMapExactly:
    """Every ``mode`` x ``enable_ocr`` combination, and what it now means.

    Enumerated, not sampled: this table *is* the compatibility guarantee, and
    a gap in it is a caller whose behaviour changed silently.
    """

    @pytest.mark.parametrize("mode,enable_ocr,expected", [
        ("redact", True,  PixelMode.REDACT),
        ("redact", False, PixelMode.OFF),
        ("scan",   True,  PixelMode.REVIEW),
        ("scan",   False, PixelMode.OFF),
    ])
    def test_the_pixel_axis_is_derived(self, tmp_path, mode, enable_ocr,
                                       expected):
        cfg = config(tmp_path, mode=mode, enable_ocr=enable_ocr)
        assert cfg.pixel_mode is expected

    @pytest.mark.parametrize("mode,enable_ocr", [
        ("redact", True), ("redact", False), ("scan", True), ("scan", False),
    ])
    def test_mark_pii_mode_is_unchanged_for_every_one(self, tmp_path, mode,
                                                      enable_ocr):
        """``mark_pii_mode`` used to read ``mode``; it now reads the axis.

        For a caller that passes no axis the two must agree, or a scan run
        starts obscuring what it used to outline.
        """
        cfg = config(tmp_path, mode=mode, enable_ocr=enable_ocr)
        assert cfg.mark_pii_mode == (mode == "scan" and enable_ocr)

    @pytest.mark.parametrize("mode", ["scan", "redact"])
    def test_the_header_axis_defaults_to_redact(self, tmp_path, mode):
        """Header work was unconditional, so the default has to be redact."""
        assert config(tmp_path, mode=mode).header_mode is HeaderMode.REDACT

    @pytest.mark.parametrize("mode,enable_ocr", [
        ("redact", True), ("redact", False), ("scan", True), ("scan", False),
    ])
    def test_enable_ocr_survives_the_round_trip(self, tmp_path, mode,
                                                enable_ocr):
        """The pipeline still takes the boolean, so it must come back out."""
        cfg = config(tmp_path, mode=mode, enable_ocr=enable_ocr)
        assert cfg.to_pipeline_kwargs()["enable_ocr"] == enable_ocr


class TestTheAxesWinWhenGiven:
    @pytest.mark.parametrize("axis", list(PixelMode))
    def test_a_given_pixel_mode_overrides_the_subcommand(self, tmp_path, axis):
        cfg = config(tmp_path, mode="scan", pixel_mode=axis)
        assert cfg.pixel_mode is axis

    def test_enable_ocr_is_rewritten_to_agree(self, tmp_path):
        """One answer reaches the pipeline, never two that disagree."""
        assert config(tmp_path, pixel_mode="off").enable_ocr is False
        assert config(tmp_path, pixel_mode="review").enable_ocr is True
        assert config(tmp_path, pixel_mode="redact").enable_ocr is True

    def test_a_string_is_accepted(self, tmp_path):
        """A notebook writes ``pixel_mode="review"``, not an enum import."""
        cfg = config(tmp_path, header_mode="off", pixel_mode="review")
        assert cfg.header_mode is HeaderMode.OFF
        assert cfg.pixel_mode is PixelMode.REVIEW

    @pytest.mark.parametrize("bad", ["", "REDACTED", "scan", "none"])
    def test_an_unknown_value_is_refused_at_construction(self, tmp_path, bad):
        with pytest.raises(ValueError):
            config(tmp_path, pixel_mode=bad)

    def test_a_contradiction_warns_rather_than_resolving_quietly(self, tmp_path):
        with pytest.warns(DeprecationWarning, match="pixel_mode wins"):
            cfg = config(tmp_path, enable_ocr=False, pixel_mode="redact")
        assert cfg.pixel_mode is PixelMode.REDACT
        assert cfg.enable_ocr is True

    def test_agreement_does_not_warn(self, tmp_path):
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            config(tmp_path, enable_ocr=False, pixel_mode="off")
            config(tmp_path, mode="scan", pixel_mode="review")


class TestTheFourCornersAreExpressible:
    """The thing 7d exists for, stated as the four the user asked for."""

    @pytest.mark.parametrize("header,pixel", [
        ("review", "off"),      # header review
        ("redact", "off"),      # header-only de-identification
        ("off",    "review"),   # pixel review
        ("off",    "redact"),   # pixel-only de-identification
        ("redact", "redact"),   # both -- the old `redact`
        ("redact", "review"),   # the old `scan`
    ])
    def test_each_combination_constructs(self, tmp_path, header, pixel):
        cfg = config(tmp_path, header_mode=header, pixel_mode=pixel)
        assert cfg.header_mode.value == header
        assert cfg.pixel_mode.value == pixel

    def test_pixel_redaction_without_header_work_was_the_missing_one(self,
                                                                     tmp_path):
        """Not expressible before 7d at all, by any combination of settings."""
        cfg = config(tmp_path, header_mode="off", pixel_mode="redact")
        assert cfg.enable_ocr is True
        assert cfg.mark_pii_mode is False
        assert cfg.header_mode is HeaderMode.OFF


class TestTheCarrierStillCarries:
    def test_header_mode_is_a_pipeline_field(self):
        assert "header_mode" in PIPELINE_FIELDS

    def test_pixel_mode_is_not(self):
        """It has no pipeline parameter; it *derives* the two that exist.

        Three parameters expressing one thing is how ``mode`` and
        ``mark_pii_mode`` came to disagree in the first place.
        """
        assert "pixel_mode" not in PIPELINE_FIELDS

    def test_the_resolved_enum_is_what_gets_forwarded(self, tmp_path):
        kwargs = config(tmp_path, header_mode="review").to_pipeline_kwargs()
        assert kwargs["header_mode"] is HeaderMode.REVIEW


# ───────────────────────────────────────────────────────────────────────────
# What the header axis actually does
# ───────────────────────────────────────────────────────────────────────────
RECIPE = recipe_with(blank=("InstitutionName",), set_year=("StudyDate",))


def run(header_mode, **kw):
    ds = make_dataset(patient_id="PT001234", patient_name="DOE^JANE",
                      extra={"InstitutionName": "St Elsewhere",
                             "StudyDate": "20230418"})
    processor = build_processor(RECIPE, enable_ocr=False,
                                header_mode=header_mode, **kw)
    audit, payload = processor.process_bytes(dataset_bytes(ds), "unit.dcm")
    import io

    import pydicom
    return audit, pydicom.dcmread(io.BytesIO(payload), force=True)


class TestHeaderRedact:
    def test_the_recipe_is_applied(self):
        _audit, out = run(HeaderMode.REDACT)
        assert not out.InstitutionName

    def test_that_is_the_default(self):
        processor = build_processor(RECIPE, enable_ocr=False)
        assert processor.header_mode is HeaderMode.REDACT


class TestHeaderOff:
    def test_the_recipe_is_not_applied(self):
        _audit, out = run(HeaderMode.OFF)
        assert out.InstitutionName == "St Elsewhere"

    def test_nothing_is_recorded_as_blanked(self):
        audit, _out = run(HeaderMode.OFF)
        assert audit.tags_blanked == []
        assert audit.tags_replaced == {}

    def test_no_header_values_are_collected(self):
        audit, _out = run(HeaderMode.OFF)
        assert audit.header_values == {}

    def test_the_patient_id_is_left_alone(self, tmp_path):
        """A lookup table would rewrite it under redact; here it must not."""
        table = tmp_path / "t.csv"
        table.write_text("patient_id,blinded_id\nPT001234,BLIND_0001\n",
                         encoding="utf-8")
        _audit, out = run(HeaderMode.OFF, lookup_table=str(table))
        assert str(out.PatientID) == "PT001234"

    def test_the_resolution_is_still_recorded(self, tmp_path):
        """Off means "change nothing", not "decide nothing".

        The resolution chooses the output path and whether the file is
        skipped. Gating it would make header_mode quietly change which files
        a run processes.
        """
        table = tmp_path / "t.csv"
        table.write_text("patient_id,blinded_id\nPT001234,BLIND_0001\n",
                         encoding="utf-8")
        audit, _out = run(HeaderMode.OFF, lookup_table=str(table))
        assert audit.id_resolution, "the decision was still made and recorded"
        assert audit.id_resolution.get("replacement") == "BLIND_0001"


class TestHeaderReview:
    def test_nothing_is_changed(self):
        _audit, out = run(HeaderMode.REVIEW)
        assert out.InstitutionName == "St Elsewhere"
        assert str(out.StudyDate) == "20230418"

    def test_the_recipe_s_tags_are_recorded(self):
        audit, _out = run(HeaderMode.REVIEW)
        assert audit.header_values["InstitutionName"] == "St Elsewhere"
        assert audit.header_values["StudyDate"] == "20230418"

    def test_the_patient_pair_is_always_included(self):
        """Even when the recipe does not name them.

        The production recipe omits both deliberately, so the lookup table can
        rewrite them -- a header review that skipped them would miss the two
        tags most worth reviewing.
        """
        audit, _out = run(HeaderMode.REVIEW)
        assert audit.header_values["PatientID"] == "PT001234"
        assert audit.header_values["PatientName"] == "DOE^JANE"

    def test_an_absent_tag_is_none_not_missing(self):
        """"Empty across the batch" and "we never looked" are different answers.

        6a's lesson: a report that merges them is worse than no report.
        """
        ds = make_dataset(extra={"InstitutionName": "St Elsewhere"})
        processor = build_processor(
            recipe_with(blank=("InstitutionName", "OperatorsName")),
            enable_ocr=False, header_mode=HeaderMode.REVIEW)
        audit, _payload = processor.process_bytes(dataset_bytes(ds), "u.dcm")

        assert audit.header_values["OperatorsName"] is None
        assert "OperatorsName" in audit.header_values

    def test_the_values_reach_the_audit_file(self, tmp_path):
        """A guard from an earlier phase caught this being left out."""
        from deid_lab.audit.logger import AuditLogger

        audit, _out = run(HeaderMode.REVIEW)
        row = AuditLogger(str(tmp_path))._audit_to_dict(audit)
        assert row["header_values"]["PatientID"] == "PT001234"

    def test_an_ordinary_run_carries_none_of_it(self):
        """PHI by construction, so it must not appear unless asked for."""
        for mode in (HeaderMode.REDACT, HeaderMode.OFF):
            audit, _out = run(mode)
            assert audit.header_values == {}, mode


# ───────────────────────────────────────────────────────────────────────────
class TestPreflight:
    def test_both_axes_off_warns_that_nothing_happens(self, tmp_path):
        report = config(tmp_path, header_mode="off", pixel_mode="off").validate()
        assert any(f.check == "run-changes-nothing" for f in report.findings)

    def test_box_rules_make_it_a_real_run(self, tmp_path):
        rules = tmp_path / "b.json"
        rules.write_text("[]", encoding="utf-8")
        report = config(tmp_path, header_mode="off", pixel_mode="off",
                        bounding_box_rules=str(rules)).validate()
        assert not any(f.check == "run-changes-nothing" for f in report.findings)

    @pytest.mark.parametrize("header,pixel", [
        ("redact", "off"), ("off", "redact"), ("review", "off"),
    ])
    def test_one_axis_doing_something_is_enough(self, tmp_path, header, pixel):
        report = config(tmp_path, header_mode=header, pixel_mode=pixel).validate()
        assert not any(f.check == "run-changes-nothing" for f in report.findings)

    def test_header_review_says_the_audit_carries_phi(self, tmp_path):
        report = config(tmp_path, header_mode="review").validate()
        finding = next(f for f in report.findings
                       if f.check == "header-review-audit-carries-phi")
        assert "repository" in finding.remedy

    def test_it_is_not_an_error(self, tmp_path):
        """Review is a supported run, not a misconfiguration."""
        report = config(tmp_path, header_mode="review").validate()
        assert not any(f.check == "header-review-audit-carries-phi"
                       for f in report.errors)

    def test_nothing_is_said_when_not_reviewing(self, tmp_path):
        report = config(tmp_path, header_mode="redact").validate()
        assert not any(f.check == "header-review-audit-carries-phi"
                       for f in report.findings)


class TestTheCliReachesBothAxes:
    def _invoke(self, tmp_path, monkeypatch, extra):
        from click.testing import CliRunner

        from deid_lab import cli

        recipe = tmp_path / "r.dicom"
        recipe.write_text("FORMAT dicom\n\n%header\n\nBLANK InstitutionName\n",
                          encoding="utf-8")
        (tmp_path / "in").mkdir()
        captured = {}
        real = cli.RunConfig

        def spy(**kwargs):
            captured.update(kwargs)
            return real(**kwargs)

        monkeypatch.setattr(cli, "RunConfig", spy)
        monkeypatch.setattr(cli, "DeidRunner", lambda *a, **k: None)
        CliRunner().invoke(cli.cli, [
            "scan", "--recipe", str(recipe), "--input", str(tmp_path / "in"),
            *extra])
        return captured

    @pytest.mark.parametrize("value", ["off", "review", "redact"])
    def test_header_mode_reaches_the_config(self, tmp_path, monkeypatch, value):
        captured = self._invoke(tmp_path, monkeypatch, ["--header-mode", value])
        assert captured.get("header_mode") is HeaderMode(value)

    @pytest.mark.parametrize("value", ["off", "review", "redact"])
    def test_pixel_mode_reaches_the_config(self, tmp_path, monkeypatch, value):
        captured = self._invoke(tmp_path, monkeypatch, ["--pixel-mode", value])
        assert captured.get("pixel_mode") is PixelMode(value)

    def test_neither_given_leaves_the_subcommand_in_charge(self, tmp_path,
                                                           monkeypatch):
        captured = self._invoke(tmp_path, monkeypatch, [])
        assert captured.get("header_mode") is None
        assert captured.get("pixel_mode") is None

    def test_the_subcommand_then_decides(self, tmp_path):
        """`scan` is a preset for --pixel-mode review, not a third axis."""
        assert config(tmp_path, mode="scan").pixel_mode is PixelMode.REVIEW
        assert config(tmp_path, mode="redact").pixel_mode is PixelMode.REDACT
