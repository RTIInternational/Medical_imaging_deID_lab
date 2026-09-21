"""Characterisation: DICOMProcessor header de-identification (Phase 0a).

Pins the behaviour of ``_apply_header_actions`` -- BLANK, REPLACE func:set_year,
regex REMOVE, and the lookup-table / skip_unmatched early return -- so the
Phase 3/4 refactor can be shown not to change it.
"""
from __future__ import annotations

import pytest

from conftest import build_processor, dataset_bytes, make_dataset, recipe_with


class TestBlank:
    """BLANK sets the element to an empty value and records the tag name."""

    def test_blanks_present_tags_and_records_them(self, tmp_path):
        recipe = recipe_with(blank=["PatientBirthDate", "InstitutionName",
                                    "ReferringPhysicianName"])
        ds = make_dataset(
            dates={"PatientBirthDate": "19760616"},
            extra={
                "InstitutionName": "General Hospital",
                "ReferringPhysicianName": "SMITH^JOHN",
            },
        )
        processor = build_processor(recipe, enable_ocr=False)

        audit, out_bytes = processor.process_bytes(dataset_bytes(ds), "unit.dcm")

        assert audit.success is True
        assert out_bytes is not None
        # All three recorded, in recipe order
        assert audit.tags_blanked == [
            "PatientBirthDate", "InstitutionName", "ReferringPhysicianName",
        ]

        # And the values really are gone from the written file
        import io
        import pydicom

        result = pydicom.dcmread(io.BytesIO(out_bytes), force=True)
        for tag in ("PatientBirthDate", "InstitutionName",
                    "ReferringPhysicianName"):
            assert tag in result, f"{tag} should still exist as an empty element"
            value = result[tag].value
            assert value in (None, ""), f"{tag} = {value!r}, expected empty"

    def test_absent_tags_are_skipped_silently(self):
        """A tag missing from the dataset is not blanked and not recorded.

        ``_apply_header_actions`` guards every action with ``hasattr``, so a
        recipe naming tags the file does not carry is a no-op rather than an
        error.  This is what makes the recipe idempotent across datasets.
        """
        recipe = recipe_with(blank=["PatientBirthDate", "InstitutionName"])
        ds = make_dataset(dates={"PatientBirthDate": "19760616"})
        # InstitutionName deliberately not set
        processor = build_processor(recipe, enable_ocr=False)

        audit, _ = processor.process_bytes(dataset_bytes(ds), "unit.dcm")

        assert audit.success is True
        assert audit.tags_blanked == ["PatientBirthDate"]
        assert "InstitutionName" not in audit.tags_blanked

    def test_blanking_an_already_blank_tag_is_stable(self):
        """Re-running the recipe on its own output changes nothing.

        This is the property that makes in-place re-processing safe.
        """
        recipe = recipe_with(blank=["InstitutionName"])
        ds = make_dataset(extra={"InstitutionName": ""})
        processor = build_processor(recipe, enable_ocr=False)

        first, first_bytes = processor.process_bytes(dataset_bytes(ds), "unit.dcm")
        second, second_bytes = processor.process_bytes(first_bytes, "unit.dcm")

        assert first.tags_blanked == ["InstitutionName"]
        assert second.tags_blanked == ["InstitutionName"]
        # The element is empty both times
        import io
        import pydicom

        result = pydicom.dcmread(io.BytesIO(second_bytes), force=True)
        assert result["InstitutionName"].value in (None, "")


class TestReplaceSetYear:
    """REPLACE ... func:set_year scrubs a date to 1 January of its year."""

    DATE_TAGS = ["StudyDate", "SeriesDate", "AcquisitionDate", "ContentDate",
                 "PatientBirthDate"]

    def test_scrubs_dates_to_first_of_year(self):
        recipe = recipe_with(set_year=self.DATE_TAGS)
        ds = make_dataset(
            dates={
                "StudyDate": "20231115",
                "SeriesDate": "20231115",
                "AcquisitionDate": "19991231",
                "ContentDate": "20000229",
                "PatientBirthDate": "19760616",
            }
        )
        processor = build_processor(recipe, enable_ocr=False)

        audit, out_bytes = processor.process_bytes(dataset_bytes(ds), "unit.dcm")

        assert audit.success is True
        assert audit.tags_replaced == {
            "StudyDate": "20230101",
            "SeriesDate": "20230101",
            "AcquisitionDate": "19990101",
            "ContentDate": "20000101",
            "PatientBirthDate": "19760101",
        }

        import io
        import pydicom

        result = pydicom.dcmread(io.BytesIO(out_bytes), force=True)
        assert result.StudyDate == "20230101"
        assert result.PatientBirthDate == "19760101"

    def test_is_idempotent_across_reruns(self):
        """Scrubbing an already-scrubbed date is a fixed point.

        Load-bearing for in-place re-processing: a second pass over the
        pipeline's own output must not walk the date backwards.
        """
        recipe = recipe_with(set_year=["StudyDate"])
        ds = make_dataset(dates={"StudyDate": "20231115"})
        processor = build_processor(recipe, enable_ocr=False)

        first, first_bytes = processor.process_bytes(dataset_bytes(ds), "a.dcm")
        second, second_bytes = processor.process_bytes(first_bytes, "a.dcm")
        third, _ = processor.process_bytes(second_bytes, "a.dcm")

        assert first.tags_replaced["StudyDate"] == "20230101"
        assert second.tags_replaced["StudyDate"] == "20230101"
        assert third.tags_replaced["StudyDate"] == "20230101"

    def test_year_extracted_from_longer_values(self):
        """The scrubber searches for a 19xx/20xx run anywhere in the value."""
        recipe = recipe_with(set_year=["AcquisitionDateTime", "StudyDate"])
        ds = make_dataset(
            dates={
                "AcquisitionDateTime": "20231115143022.000000",
                "StudyDate": "1976-06-16",
            }
        )
        processor = build_processor(recipe, enable_ocr=False)

        audit, _ = processor.process_bytes(dataset_bytes(ds), "unit.dcm")

        assert audit.tags_replaced["AcquisitionDateTime"] == "20230101"
        assert audit.tags_replaced["StudyDate"] == "19760101"

    def test_years_outside_the_modern_window_are_preserved(self):
        """Bug #9 -- any four-digit year scrubs, not only 19xx and 20xx.

        The matcher used to be ``(19|20)\\d{2}``, so a pre-1900 date found no
        year and fell through to ``00000101``.  That is worse than not
        scrubbing: it discards the real year while recording the tag as
        successfully replaced, so the audit claims a scrub that lost data.
        """
        recipe = recipe_with(set_year=["StudyDate"])
        ds = make_dataset(dates={"StudyDate": "18991231"})
        processor = build_processor(recipe, enable_ocr=False)

        audit, _ = processor.process_bytes(dataset_bytes(ds), "unit.dcm")

        assert audit.tags_replaced["StudyDate"] == "18990101"

    def test_year_zero_only_when_there_is_no_year_at_all(self):
        """The fallback survives, but now only for values with no 4-digit run."""
        recipe = recipe_with(set_year=["StudyDate"])
        ds = make_dataset(dates={"StudyDate": "NOT A DATE"})
        processor = build_processor(recipe, enable_ocr=False)

        audit, _ = processor.process_bytes(dataset_bytes(ds), "unit.dcm")

        assert audit.tags_replaced["StudyDate"] == "00000101"

    def test_empty_date_is_left_alone_and_not_recorded(self):
        """An already-empty date is skipped by the ``if current_value`` guard.

        So a file whose dates were blanked by an earlier pass gains no
        spurious ``00000101`` values, and the audit does not claim a
        replacement that never happened.
        """
        recipe = recipe_with(set_year=["StudyDate", "SeriesDate"])
        ds = make_dataset(dates={"StudyDate": "", "SeriesDate": "20231115"})
        processor = build_processor(recipe, enable_ocr=False)

        audit, out_bytes = processor.process_bytes(dataset_bytes(ds), "unit.dcm")

        assert "StudyDate" not in audit.tags_replaced
        assert audit.tags_replaced == {"SeriesDate": "20230101"}

        import io
        import pydicom

        result = pydicom.dcmread(io.BytesIO(out_bytes), force=True)
        assert result["StudyDate"].value in (None, "")

    UNSUPPORTED_REPLACE_VALUES = [
        "20200101",     # a literal date
        "ANON",         # a literal string
        "func:nope",    # func: naming nothing registered
        "set_year",     # the right name, missing the func: prefix
    ]

    @pytest.mark.parametrize("value", UNSUPPORTED_REPLACE_VALUES)
    def test_an_unsupported_replace_value_leaves_the_tag_alone(self, value):
        """Only registered ``func:`` values apply; the rest are no-ops.

        Literals stay unimplemented **by design**: ``REPLACE PatientID
        ANON001`` would write one identifier into every file in a cohort,
        merging patients. Per-patient values are the lookup table's job.

        ``set_year`` without the prefix is here because the registry looks up
        by exact value: accepting a bare name would make ``func:`` decorative,
        and then a typo'd prefix would work by accident.
        """
        from deid_lab.types import ActionType, HeaderAction, Recipe

        recipe = Recipe(header_actions=[
            HeaderAction(tag_name="StudyDate",
                         action_type=ActionType.REPLACE, value=value),
        ])
        ds = make_dataset(dates={"StudyDate": "20231115"})
        processor = build_processor(recipe, enable_ocr=False)

        audit, out_bytes = processor.process_bytes(dataset_bytes(ds), "unit.dcm")

        assert audit.success is True
        assert audit.tags_replaced == {}, "nothing was replaced"

        import io
        import pydicom

        result = pydicom.dcmread(io.BytesIO(out_bytes), force=True)
        assert result.StudyDate == "20231115", "value survives untouched"

    @pytest.mark.parametrize("value", UNSUPPORTED_REPLACE_VALUES)
    def test_an_unsupported_replace_value_is_not_silent(self, value, caplog):
        """Phase 4c. It used to do nothing *and say nothing*.

        ``_apply_header_actions`` had no ``else`` branch under REPLACE, so the
        line parsed, was carried in the ``Recipe``, and vanished. A recipe
        that protected nothing was indistinguishable from one that worked.
        The warning names what *is* implemented, so the message is actionable
        without reading the source.
        """
        import logging

        from deid_lab.types import ActionType, HeaderAction, Recipe

        recipe = Recipe(header_actions=[
            HeaderAction(tag_name="StudyDate",
                         action_type=ActionType.REPLACE, value=value),
        ])
        processor = build_processor(recipe, enable_ocr=False)

        with caplog.at_level(logging.WARNING, logger="deid_lab.processors.dicom"):
            processor.process_bytes(
                dataset_bytes(make_dataset(dates={"StudyDate": "20231115"})),
                "unit.dcm",
            )

        assert value in caplog.text
        assert "func:set_year" in caplog.text, "says what is implemented"


class TestRegexRemove:
    """REMOVE contains:<pattern> deletes tags whose 8-hex-digit id matches.

    The id is built as ``f"{group:04x}{elem:04x}"`` -- lowercase, zero-padded,
    no parentheses or comma -- and tested with ``re.fullmatch``.  A pattern is
    either a ``gggg,eeee`` tag spec (``x`` = one hex wildcard) or a regex; see
    :mod:`deid_lab.recipe.tag_patterns`.

    The two regexes used here are the ones shipped in
    ``recipes/example_recipe.dicom``:

        ^.{3}[13579].{4}$   odd group number, i.e. any private tag
        ^60.{2}[34]000$     overlay data / overlay comments
    """

    PRIVATE_RE = r"^.{3}[13579].{4}$"
    OVERLAY_RE = r"^60.{2}[34]000$"

    @staticmethod
    def _dataset_with_removable_tags():
        ds = make_dataset(dates={"StudyDate": "20231115"})
        # Private tags live in odd-numbered groups
        ds.add_new(0x00090010, "LO", "ACME PRIVATE CREATOR")
        ds.add_new(0x00091001, "LO", "internal serial 4471")
        # Overlay comments / overlay data
        ds.add_new(0x60004000, "LT", "burned-in overlay note")
        ds.add_new(0x60003000, "OW", b"\x00\x01")
        return ds

    def test_removes_matching_tags_and_records_them(self):
        recipe = recipe_with(remove=[self.PRIVATE_RE, self.OVERLAY_RE])
        processor = build_processor(recipe, enable_ocr=False)

        audit, out_bytes = processor.process_bytes(
            dataset_bytes(self._dataset_with_removable_tags()), "unit.dcm"
        )

        assert audit.success is True
        assert set(audit.tags_removed) == {
            "(0009,0010)", "(0009,1001)", "(6000,4000)", "(6000,3000)",
        }

        import io
        import pydicom

        result = pydicom.dcmread(io.BytesIO(out_bytes), force=True)
        for tag in (0x00090010, 0x00091001, 0x60004000, 0x60003000):
            assert tag not in result, f"{tag:08X} should have been removed"

    def test_non_matching_tags_survive(self):
        """Even-group standard tags, including PixelData, are untouched."""
        recipe = recipe_with(remove=[self.PRIVATE_RE, self.OVERLAY_RE])
        processor = build_processor(recipe, enable_ocr=False)

        audit, out_bytes = processor.process_bytes(
            dataset_bytes(self._dataset_with_removable_tags()), "unit.dcm"
        )

        import io
        import pydicom

        result = pydicom.dcmread(io.BytesIO(out_bytes), force=True)
        assert result.PatientID == "PT001234"
        assert result.StudyDate == "20231115"
        assert result.Rows == 64
        assert "PixelData" in result

    def test_is_idempotent_across_reruns(self):
        """A second pass finds nothing left to remove."""
        recipe = recipe_with(remove=[self.PRIVATE_RE, self.OVERLAY_RE])
        processor = build_processor(recipe, enable_ocr=False)

        first, first_bytes = processor.process_bytes(
            dataset_bytes(self._dataset_with_removable_tags()), "a.dcm"
        )
        second, _ = processor.process_bytes(first_bytes, "a.dcm")

        assert len(first.tags_removed) == 4
        assert second.tags_removed == [], "nothing left to remove on rerun"

    def test_a_bare_group_id_now_matches_nothing(self):
        """Bug #10 -- matching is full, so a bare ``6000`` no longer widens.

        Under the old ``re.match`` this removed every element in group 6000,
        because comparison stopped after four characters. A pattern meant to
        name one tag silently took a whole group, and the run reported
        success either way. Whole-group removal must now be asked for --
        see the tag-spec test below.
        """
        recipe = recipe_with(remove=["6000"])
        processor = build_processor(recipe, enable_ocr=False)

        audit, _ = processor.process_bytes(
            dataset_bytes(self._dataset_with_removable_tags()), "unit.dcm"
        )

        assert audit.success is True
        assert audit.tags_removed == [], "a 4-char pattern cannot match an 8-char id"

    def test_tag_spec_removes_exactly_one_tag(self):
        recipe = recipe_with(remove=["6000,4000"])
        processor = build_processor(recipe, enable_ocr=False)

        audit, _ = processor.process_bytes(
            dataset_bytes(self._dataset_with_removable_tags()), "unit.dcm"
        )

        assert audit.tags_removed == ["(6000,4000)"], "(6000,3000) survives"

    def test_tag_spec_wildcard_removes_a_whole_group(self):
        """``x`` is a single-hex wildcard, so ``6000,xxxx`` is the group."""
        recipe = recipe_with(remove=["6000,xxxx"])
        processor = build_processor(recipe, enable_ocr=False)

        audit, _ = processor.process_bytes(
            dataset_bytes(self._dataset_with_removable_tags()), "unit.dcm"
        )

        assert set(audit.tags_removed) == {"(6000,4000)", "(6000,3000)"}

    def test_tag_spec_is_case_insensitive(self):
        """A recipe may be written upper-case; ids are matched lower-case.

        Note the two spellings in play: matching builds the id with
        ``{:04x}`` (lower), while the audit records ``str(tag)``, which
        pydicom renders upper.  Both appear below deliberately -- the
        earlier tests never surfaced it because their tag ids are all digits.
        """
        ds = self._dataset_with_removable_tags()
        ds.add_new(0x200D0010, "LO", "vendor private block")
        recipe = recipe_with(remove=["200D,XXXX"])
        processor = build_processor(recipe, enable_ocr=False)

        audit, _ = processor.process_bytes(dataset_bytes(ds), "unit.dcm")

        assert audit.tags_removed == ["(200D,0010)"]

    def test_anchored_regexes_are_unaffected(self):
        """The three shipped ``^...$`` patterns already asked for a full match."""
        recipe = recipe_with(remove=[self.PRIVATE_RE, self.OVERLAY_RE])
        processor = build_processor(recipe, enable_ocr=False)

        audit, _ = processor.process_bytes(
            dataset_bytes(self._dataset_with_removable_tags()), "unit.dcm"
        )

        assert set(audit.tags_removed) == {
            "(0009,0010)", "(0009,1001)", "(6000,4000)", "(6000,3000)",
        }

    def test_invalid_regex_is_swallowed_and_processing_continues(self):
        """A malformed pattern is caught per-removal, logged, and skipped.

        The valid pattern in the same recipe still applies, and the file is
        still written successfully.  Note the failure is invisible in the
        audit log -- ``audit.errors`` stays empty -- so a typo'd REMOVE
        pattern silently protects nothing.
        """
        recipe = recipe_with(remove=["[unclosed", self.OVERLAY_RE])
        processor = build_processor(recipe, enable_ocr=False)

        audit, out_bytes = processor.process_bytes(
            dataset_bytes(self._dataset_with_removable_tags()), "unit.dcm"
        )

        assert audit.success is True
        assert audit.errors == [], "the bad pattern leaves no trace in the audit"
        # The good pattern still ran
        assert set(audit.tags_removed) == {"(6000,4000)", "(6000,3000)"}
        # ...and the private tags the broken pattern was meant to catch remain
        import io
        import pydicom

        result = pydicom.dcmread(io.BytesIO(out_bytes), force=True)
        assert 0x00090010 in result

    def test_file_meta_group_is_not_reachable(self):
        """``dcm.keys()`` excludes file_meta, so (0002,xxxx) is never removed.

        A pattern matching group 0002 cannot strip the transfer syntax out
        from under the writer.
        """
        recipe = recipe_with(remove=[r"^0002.{4}$"])
        processor = build_processor(recipe, enable_ocr=False)

        audit, out_bytes = processor.process_bytes(
            dataset_bytes(self._dataset_with_removable_tags()), "unit.dcm"
        )

        assert audit.tags_removed == []

        import io
        import pydicom

        result = pydicom.dcmread(io.BytesIO(out_bytes), force=True)
        assert result.file_meta.TransferSyntaxUID is not None
