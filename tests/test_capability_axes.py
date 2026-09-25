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
from deid_lab.types import HeaderMode, PixelMode, PixelScope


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
        ("redact", False, PixelMode.REDACT),   # box-only redaction
        ("scan",   True,  PixelMode.MARK),
        ("scan",   False, PixelMode.MARK),
    ])
    def test_the_pixel_axis_is_derived_from_mode_alone(self, tmp_path, mode,
                                                       enable_ocr, expected):
        """``enable_ocr`` deliberately does not participate.

        It says which *detector* runs, not what the run is *for*. The first
        version of this derivation read ``enable_ocr=False`` as ``OFF``, which
        made ``enable_ocr=False`` plus bounding-box rules -- the box-only
        redaction path, the fallback for burned-in text OCR cannot reach --
        draw nothing at all. Twenty-one tests caught it.
        """
        cfg = config(tmp_path, mode=mode, enable_ocr=enable_ocr)
        assert cfg.pixel_mode is expected

    @pytest.mark.parametrize("mode,enable_ocr", [
        ("redact", True), ("redact", False), ("scan", True), ("scan", False),
    ])
    def test_mark_pii_mode_is_unchanged_for_every_one(self, tmp_path, mode,
                                                      enable_ocr):
        """``mark_pii_mode`` used to be ``mode == "scan"``, full stop.

        Note that ``enable_ocr`` never entered into it, which is the other
        thing the first derivation got wrong: it made ``scan`` with OCR off
        report ``mark_pii_mode=False`` where it had always been ``True``.
        """
        cfg = config(tmp_path, mode=mode, enable_ocr=enable_ocr)
        assert cfg.mark_pii_mode == (mode == "scan")

    @pytest.mark.parametrize("mode", ["scan", "redact"])
    def test_ocr_stays_off_when_it_was_asked_to_be(self, tmp_path, mode):
        """The axis must not switch a detector back on."""
        cfg = config(tmp_path, mode=mode, enable_ocr=False)
        assert cfg.enable_ocr is False
        assert cfg.to_pipeline_kwargs()["enable_ocr"] is False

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

    def test_off_is_the_one_axis_value_that_constrains_the_detector(self,
                                                                    tmp_path):
        """No pixel work at all means no OCR either -- and only that case."""
        assert config(tmp_path, pixel_mode="off").enable_ocr is False
        assert config(tmp_path, pixel_mode="off", enable_ocr=True).enable_ocr is False

    @pytest.mark.parametrize("axis", ["review", "redact"])
    def test_the_other_two_leave_the_detector_alone(self, tmp_path, axis):
        assert config(tmp_path, pixel_mode=axis, enable_ocr=True).enable_ocr is True
        assert config(tmp_path, pixel_mode=axis, enable_ocr=False).enable_ocr is False

    def test_a_string_is_accepted(self, tmp_path):
        """A notebook writes ``pixel_mode="review"``, not an enum import."""
        cfg = config(tmp_path, header_mode="off", pixel_mode="review")
        assert cfg.header_mode is HeaderMode.OFF
        assert cfg.pixel_mode is PixelMode.REVIEW

    @pytest.mark.parametrize("bad", ["", "REDACTED", "scan", "none"])
    def test_an_unknown_value_is_refused_at_construction(self, tmp_path, bad):
        with pytest.raises(ValueError):
            config(tmp_path, pixel_mode=bad)

    def test_an_axis_with_ocr_off_is_not_a_contradiction(self, tmp_path):
        """It is the box-only redaction path, and it must not warn.

        An earlier version treated this as a conflict and warned, because it
        thought ``enable_ocr`` expressed the axis. It expresses the detector.
        """
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            cfg = config(tmp_path, enable_ocr=False, pixel_mode="redact")
        assert cfg.pixel_mode is PixelMode.REDACT
        assert cfg.enable_ocr is False


class TestTheScopeAxis:
    """``pixel_scope`` is what the action covers. The old flag is not.

    ⚠️ ``detect_all_text`` is **asymmetric**, and retiring that asymmetry is
    why this axis exists. It widened the action for marking -- bug #12 was
    that scan drew PII-only regardless of it -- and never widened it for
    redaction, where ``redact_preclassified`` tested ``box.pii_type`` inline
    with no parameter to pass. So the legacy bridge is per-mode. An explicit
    ``pixel_scope`` is symmetric and means exactly what it says.
    """

    def test_the_default_is_pii(self, tmp_path):
        assert config(tmp_path).pixel_scope is PixelScope.PII

    def test_the_old_flag_widens_marking(self, tmp_path):
        """Preserves bug #12's fix."""
        cfg = config(tmp_path, mode="scan", detect_all_text=True)
        assert cfg.pixel_scope is PixelScope.ALL_TEXT

    def test_the_old_flag_does_not_widen_redaction(self, tmp_path):
        """``redact --detect-all-text`` obscures PII and logs everything.

        Folding the flag into the scope would have turned that into "obscure
        everything" -- over-redaction arriving through a flag whose meaning
        nobody changed. An existing test pinning the old behaviour is what
        caught it.
        """
        cfg = config(tmp_path, mode="redact", detect_all_text=True)
        assert cfg.pixel_scope is PixelScope.PII
        assert cfg.detect_all_text is True, "still logged, just not obscured"

    @pytest.mark.parametrize("mode", ["scan", "redact"])
    def test_an_explicit_scope_is_symmetric(self, tmp_path, mode):
        for scope in ("pii", "all_text"):
            cfg = config(tmp_path, mode=mode, pixel_scope=scope)
            assert cfg.pixel_scope.value == scope

    def test_the_axis_wins_over_the_old_flag(self, tmp_path):
        cfg = config(tmp_path, mode="scan", detect_all_text=True,
                     pixel_scope="pii")
        assert cfg.pixel_scope is PixelScope.PII

    def test_an_all_text_scope_implies_all_text_reporting(self, tmp_path):
        """A run obscuring every region wants every region listed."""
        processor = build_processor(enable_ocr=False, pixel_mode="redact",
                                    pixel_scope="all_text")
        assert processor.detect_all_text is True

    @pytest.mark.parametrize("bad", ["", "all", "ALL_TEXT ", "everything"])
    def test_an_unknown_scope_is_refused(self, tmp_path, bad):
        with pytest.raises(ValueError):
            config(tmp_path, pixel_scope=bad)

    def test_it_is_carried_to_the_pipeline(self, tmp_path):
        kwargs = config(tmp_path, pixel_scope="all_text").to_pipeline_kwargs()
        assert kwargs["pixel_scope"] is PixelScope.ALL_TEXT


class TestTheSevenPixelBehaviours:
    """The full matrix, named as the operator asked for it."""

    @pytest.mark.parametrize("label,mode,scope", [
        ("1 nothing",         "off",    None),
        ("2 review all text", "review", "all_text"),
        ("3 review pii",      "review", "pii"),
        ("4 mark all text",   "mark",   "all_text"),
        ("5 mark only pii",   "mark",   "pii"),
        ("6 redact all text", "redact", "all_text"),
        ("7 redact only pii", "redact", "pii"),
    ])
    def test_each_is_expressible(self, tmp_path, label, mode, scope):
        kw = {"pixel_mode": mode}
        if scope is not None:
            kw["pixel_scope"] = scope
        cfg = config(tmp_path, **kw)
        assert cfg.pixel_mode.value == mode, label
        if scope is not None:
            assert cfg.pixel_scope.value == scope, label

    def test_off_needs_no_scope(self, tmp_path):
        """Scope is meaningless when nothing is acted on; it must not error."""
        cfg = config(tmp_path, pixel_mode="off")
        assert cfg.pixel_mode is PixelMode.OFF
        assert cfg.enable_ocr is False


class TestReviewTouchesNoPixels:
    """Behaviours 2 and 3, which did not exist before 7d-ii.

    Every branch used to end in ``dcm.PixelData = ...``, so "report without
    changing anything" had nowhere to live. It now has exactly one place --
    :meth:`DICOMProcessor._commit_pixels` -- which ``review`` refuses.
    """

    def _run(self, pixel_mode, **kw):
        from conftest import StubOCR, StubPII

        ds = make_dataset(rows=32, cols=64)
        processor = build_processor(ocr=StubOCR(), pii=StubPII(),
                                    pixel_mode=pixel_mode, **kw)
        before = ds.pixel_array.copy()
        audit, payload = processor.process_bytes(dataset_bytes(ds), "u.dcm")
        return audit, payload, before

    def _read(self, payload):
        import io

        import pydicom
        return pydicom.dcmread(io.BytesIO(payload), force=True)

    def test_review_leaves_the_pixels_byte_identical(self):
        import numpy as np

        _audit, payload, before = self._run("review")
        assert np.array_equal(self._read(payload).pixel_array, before)

    def test_mark_does_not(self):
        """The contrast that makes the test above mean something."""
        import numpy as np

        _audit, payload, before = self._run("mark")
        assert not np.array_equal(self._read(payload).pixel_array, before)

    def test_review_still_reports_what_it_found(self):
        """Untouched pixels, not an untouched audit -- that is the point."""
        audit, _payload, _before = self._run("review")
        assert audit.detected_pii, "a review that reports nothing is not one"

    def test_review_reports_the_same_findings_as_mark(self):
        """Only the pixels differ between the two."""
        review, _p, _b = self._run("review")
        mark, _p2, _b2 = self._run("mark")
        assert [d.get("text") for d in review.detected_pii] ==                [d.get("text") for d in mark.detected_pii]

    def test_review_reports_it_did_not_modify_the_file(self):
        """Not cosmetic: ``pixel_modified`` is what decides decompression.

        A review that claimed to have changed pixels would send a compressed
        file through ``decompress_if_needed`` and inflate it ~12x for nothing
        -- defect #23 by a different route.
        """
        import io

        import pydicom
        from conftest import StubOCR, StubPII
        from deid_lab.types import FileAuditLog

        ds = make_dataset(rows=32, cols=64)
        dcm = pydicom.dcmread(io.BytesIO(dataset_bytes(ds)), force=True)
        audit = FileAuditLog(file_path="u.dcm", file_type="dicom",
                             input_hash="")
        processor = build_processor(ocr=StubOCR(), pii=StubPII(),
                                    pixel_mode="review")

        modified = processor._apply_pixel_redaction(dcm, audit, "u.dcm")

        assert modified is False
        assert processor._needs_uncompressed(dcm, modified) is False

    def test_review_claims_no_redacted_regions(self):
        """A review must not report regions it did not redact.

        Caught by a mutation that routed ``review`` into the redaction
        branches. The pixels still came out unchanged, because
        ``_commit_pixels`` refuses the write -- but the audit filled up with
        ``pixel_regions_redacted`` for redactions that never happened, which
        is the worse half of the bug: a report claiming more protection than
        the file has.
        """
        audit, _payload, _before = self._run("review")
        assert audit.pixel_regions_redacted == []

    def test_review_does_not_draw_and_discard(self):
        """The marking call is skipped, not made and thrown away.

        Output-equivalent either way, so this asserts the call. Worth it:
        ``draw_boxes_on_pii`` copies the frame and renders a label per box,
        on every frame of every file, for a result ``_commit_pixels`` then
        refuses.
        """
        from deid_lab.redaction.ocr_pii import PixelRedactor

        calls = []
        original = PixelRedactor.draw_boxes_on_pii

        def spy(*args, **kwargs):
            calls.append(kwargs.get("scope"))
            return original(*args, **kwargs)

        PixelRedactor.draw_boxes_on_pii = staticmethod(spy)
        try:
            self._run("review")
            assert calls == [], "review drew boxes it was going to discard"
            self._run("mark")
            assert calls, "and mark must still draw them"
        finally:
            PixelRedactor.draw_boxes_on_pii = staticmethod(original)

    def test_review_never_calls_the_redactor(self):
        """Not just "the output is unchanged" -- the fill is never run.

        Output-equivalent today, because ``_commit_pixels`` refuses the write
        whatever the array holds. But a review that fills the in-memory array
        is one refactor away from writing it, and the thing being protected is
        the promise that a review cannot alter a file. Caught by a mutation
        that removed the early-out in ``_act_on_frame``.
        """
        from deid_lab.redaction.ocr_pii import PixelRedactor

        calls = []
        original = PixelRedactor.redact_preclassified

        def spy(*args, **kwargs):
            calls.append(kwargs.get("scope"))
            return original(*args, **kwargs)

        PixelRedactor.redact_preclassified = staticmethod(spy)
        try:
            self._run("review")
            assert calls == [], "review ran the redactor"
            self._run("redact")
            assert calls, "and redact must still run it"
        finally:
            PixelRedactor.redact_preclassified = staticmethod(original)

    def test_all_text_review_reports_more_than_pii_review(self):
        """Behaviour 2 against behaviour 3."""
        pii, _p, _b = self._run("review", pixel_scope="pii")
        allt, _p2, _b2 = self._run("review", pixel_scope="all_text")
        assert len(allt.detected_text) >= len(pii.detected_text)


class TestRedactAllText:
    """Behaviour 6, which had no parameter to ask for it.

    ``redact_preclassified`` tested ``box.pii_type`` inline, so the scope was
    welded into the redactor and there was nothing to pass.
    """

    def _redact(self, scope):
        import numpy as np

        from deid_lab.redaction.ocr_pii import PixelRedactor, TextBox

        image = np.full((32, 64), 200, dtype=np.uint8)
        boxes = [
            TextBox(x=0, y=0, width=10, height=8, text="JANE", pii_type="name"),
            TextBox(x=20, y=0, width=10, height=8, text="2.4cm", pii_type=None),
        ]
        regions = PixelRedactor.redact_preclassified(
            image, boxes, fill_value=0, scope=scope)
        return image, regions

    def test_pii_scope_leaves_the_measurement(self):
        import numpy as np

        image, regions = self._redact(PixelScope.PII)
        assert len(regions) == 1
        assert np.all(image[0:8, 0:10] == 0), "the name went"
        assert np.all(image[0:8, 20:30] == 200), "the measurement stayed"

    def test_all_text_scope_takes_both(self):
        import numpy as np

        image, regions = self._redact(PixelScope.ALL_TEXT)
        assert len(regions) == 2
        assert np.all(image[0:8, 0:10] == 0)
        assert np.all(image[0:8, 20:30] == 0), "the measurement went too"

    def test_the_default_is_still_pii(self):
        """An un-updated caller keeps the narrower selection."""
        image, regions = self._redact(None)
        assert len(regions) == 1

    def test_preflight_warns_about_it(self, tmp_path):
        """Destructive and invisible in the report, so it is said up front."""
        report = config(tmp_path, pixel_mode="redact",
                        pixel_scope="all_text").validate()
        finding = next(f for f in report.findings
                       if f.check == "redacting-all-text")
        assert "not only the PII" in finding.message
        assert "measurements" in finding.message

    @pytest.mark.parametrize("mode,scope", [
        ("redact", "pii"), ("mark", "all_text"), ("review", "all_text"),
    ])
    def test_nothing_else_warns(self, tmp_path, mode, scope):
        report = config(tmp_path, pixel_mode=mode, pixel_scope=scope).validate()
        assert not [f for f in report.findings if f.check == "redacting-all-text"]


class TestSelectBoxesIsTheOnePlace:
    """One answer to "which boxes", for all three actions."""

    def _boxes(self):
        from deid_lab.redaction.ocr_pii import TextBox
        return [
            TextBox(x=0, y=0, width=4, height=4, text="a", pii_type="name"),
            TextBox(x=8, y=0, width=4, height=4, text="b", pii_type=None),
            TextBox(x=16, y=0, width=4, height=4, text="c", pii_type="date"),
        ]

    def test_pii_selects_the_classified(self):
        from deid_lab.redaction.ocr_pii import PixelRedactor

        picked = PixelRedactor.select_boxes(self._boxes(), PixelScope.PII)
        assert [b.text for b in picked] == ["a", "c"]

    def test_all_text_selects_everything(self):
        from deid_lab.redaction.ocr_pii import PixelRedactor

        picked = PixelRedactor.select_boxes(self._boxes(), PixelScope.ALL_TEXT)
        assert [b.text for b in picked] == ["a", "b", "c"]

    def test_none_means_pii(self):
        from deid_lab.redaction.ocr_pii import PixelRedactor

        assert len(PixelRedactor.select_boxes(self._boxes(), None)) == 2

    def test_it_does_not_mutate_the_input(self):
        from deid_lab.redaction.ocr_pii import PixelRedactor

        boxes = self._boxes()
        PixelRedactor.select_boxes(boxes, PixelScope.ALL_TEXT).clear()
        assert len(boxes) == 3


class TestTagBoxesDrawOnlyUnderRedact:
    """Manually defined boxes are a redaction mechanism.

    :class:`BoxMode` defaults to ``FILLED``, and ``FILLED`` is what
    ``triage.rule_for_group`` and ``triage.rules_from_recipe`` both emit -- so
    a rule that fires obscures part of the image, which destroys the thing a
    review is reviewing. Before 7d they were drawn under every mode, because
    they hung off ``bounding_box_rules`` being supplied rather than off what
    the run was for.
    """

    def _rule(self):
        from deid_lab.types import BoundingBoxRule, BoxMode, Coordinate
        return BoundingBoxRule(
            name="corner", conditions=[],
            boxes=[Coordinate(x=0, y=0, width=8, height=8)],
            mode=BoxMode.FILLED)

    #: A filled box writes 0 here, so the image must not already be 0 --
    #: ``make_dataset`` produces all-zero pixels and the first version of
    #: these tests passed for every mode because of it.
    BACKGROUND = 200

    def _run(self, pixel_mode):
        import numpy as np

        ds = make_dataset(rows=16, cols=16)
        ds.PixelData = np.full((16, 16), self.BACKGROUND,
                               dtype=np.uint8).tobytes()
        processor = build_processor(
            enable_ocr=False, pixel_mode=pixel_mode,
            bounding_box_rules=[self._rule()])
        return processor.process_bytes(dataset_bytes(ds), "unit.dcm")

    def test_redact_draws_them(self):
        import io

        import numpy as np
        import pydicom

        audit, payload = self._run("redact")
        out = pydicom.dcmread(io.BytesIO(payload), force=True)
        assert np.all(out.pixel_array[:8, :8] == 0), "the box was drawn"
        assert np.all(out.pixel_array[8:, 8:] == self.BACKGROUND), (
            "and only where the rule said")
        assert audit.tag_based_boxes_drawn
        assert audit.tag_based_boxes_skipped == ""

    @pytest.mark.parametrize("mode", ["review", "mark", "off"])
    def test_the_others_do_not(self, mode):
        import io

        import numpy as np
        import pydicom

        audit, payload = self._run(mode)
        out = pydicom.dcmread(io.BytesIO(payload), force=True)
        assert np.all(out.pixel_array == self.BACKGROUND), (
            f"{mode} obscured pixels with a redaction rule"
        )
        assert not audit.tag_based_boxes_drawn

    @pytest.mark.parametrize("mode", ["review", "mark", "off"])
    def test_the_skip_is_recorded_rather_than_silent(self, mode):
        """"Drew no boxes" and "did not try" must stay distinguishable.

        The pair this project has repeatedly found merged.
        """
        audit, _payload = self._run(mode)
        assert audit.tag_based_boxes_skipped == mode

    def test_the_skip_reaches_the_audit_file(self, tmp_path):
        from deid_lab.audit.logger import AuditLogger

        audit, _payload = self._run("review")
        row = AuditLogger(str(tmp_path))._audit_to_dict(audit)
        assert row["tag_based_boxes_skipped"] == "review"

    def test_a_run_with_no_rules_records_no_skip(self):
        """The field must mean "rules existed and were not tried"."""
        ds = make_dataset(rows=16, cols=16)
        processor = build_processor(enable_ocr=False, pixel_mode="review")
        audit, _payload = processor.process_bytes(dataset_bytes(ds), "u.dcm")
        assert audit.tag_based_boxes_skipped == ""


class TestOffDisablesTheDetectorInTheProcessorToo:
    """``RunConfig`` is not the only way a processor gets built.

    The notebook and ``tools/`` construct ``DICOMProcessor`` directly, so the
    axis has to hold there as well -- a mutation that dropped this survived
    because every test went through the config.
    """

    def test_off_wins_over_an_explicit_enable_ocr(self):
        """Constructed directly, not through ``build_processor``.

        That helper sets ``enable_ocr`` *after* construction so the stubs can
        stand in for the models, which bypasses the reconciliation this is
        about -- and made the first version of this test fail for a reason
        that had nothing to do with the code.
        """
        from deid_lab.processors.dicom import DICOMProcessor
        from deid_lab.types import Recipe

        processor = DICOMProcessor(Recipe(), enable_ocr=True, pixel_mode="off")
        assert processor.enable_ocr is False

    @pytest.mark.parametrize("mode", ["review", "mark", "redact"])
    def test_the_others_leave_it_alone(self, mode):
        assert build_processor(enable_ocr=False, pixel_mode=mode).enable_ocr is False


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

    def test_pixel_mode_is_one_too(self):
        """It has to be: the processor cannot derive it from what it had.

        The first attempt kept it out and rebuilt it from ``enable_ocr`` and
        ``mark_pii_mode``. That works only while ``enable_ocr=False`` implies
        "no pixel work" -- and it does not, because box-only redaction is
        exactly that combination.
        """
        assert "pixel_mode" in PIPELINE_FIELDS

    def test_mark_pii_mode_is_still_carried_beside_it(self):
        """Kept, and kept in step -- the processor derives it from the axis."""
        assert "mark_pii_mode" in PIPELINE_FIELDS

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
        (tmp_path / "in").mkdir(exist_ok=True)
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

    @pytest.mark.parametrize("value", ["off", "review", "mark", "redact"])
    def test_pixel_mode_reaches_the_config(self, tmp_path, monkeypatch, value):
        captured = self._invoke(tmp_path, monkeypatch, ["--pixel-mode", value])
        assert captured.get("pixel_mode") is PixelMode(value)

    @pytest.mark.parametrize("value", ["pii", "all_text"])
    def test_pixel_scope_reaches_the_config(self, tmp_path, monkeypatch, value):
        captured = self._invoke(tmp_path, monkeypatch, ["--pixel-scope", value])
        assert captured.get("pixel_scope") is PixelScope(value)

    def test_all_seven_behaviours_are_one_command_each(self, tmp_path,
                                                       monkeypatch):
        """The acceptance criterion, for the axis this phase added.

        Every one of the seven has to be a single ``deid-lab`` invocation, or
        the notebook will need logic the backend does not have.
        """
        seven = [
            ["--pixel-mode", "off"],
            ["--pixel-mode", "review", "--pixel-scope", "all_text"],
            ["--pixel-mode", "review", "--pixel-scope", "pii"],
            ["--pixel-mode", "mark", "--pixel-scope", "all_text"],
            ["--pixel-mode", "mark", "--pixel-scope", "pii"],
            ["--pixel-mode", "redact", "--pixel-scope", "all_text"],
            ["--pixel-mode", "redact", "--pixel-scope", "pii"],
        ]
        seen = set()
        for argv in seven:
            captured = self._invoke(tmp_path, monkeypatch, argv)
            assert captured, f"{argv} did not build a config"
            seen.add((captured["pixel_mode"], captured.get("pixel_scope")))
        assert len(seen) == 7, "each spelling must reach a distinct config"

    def test_neither_given_leaves_the_subcommand_in_charge(self, tmp_path,
                                                           monkeypatch):
        captured = self._invoke(tmp_path, monkeypatch, [])
        assert captured.get("header_mode") is None
        assert captured.get("pixel_mode") is None

    def test_the_subcommand_then_decides(self, tmp_path):
        """`scan` is a preset for --pixel-mode mark, not a third axis.

        It marks rather than reviews: scan mode has always drawn outline
        boxes into PixelData. ``review`` -- report without touching the
        pixels -- is the behaviour 7d-ii adds, and no subcommand means it.
        """
        assert config(tmp_path, mode="scan").pixel_mode is PixelMode.MARK
        assert config(tmp_path, mode="redact").pixel_mode is PixelMode.REDACT
