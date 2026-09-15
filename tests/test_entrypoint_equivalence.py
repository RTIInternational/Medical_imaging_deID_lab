"""process_file vs process_bytes equivalence.

The two entry points are ~95% duplicated and Phase 5 merges them.  These
tests pin what must stay identical afterwards.

Written in Phase 0a as characterisation, when they disagreed about
preamble-less DICOM: ``process_file`` called ``dcmread(path)`` with no
``force``, so a file lacking the 128-byte preamble and ``DICM`` prefix raised
``InvalidDicomError``, while ``process_bytes`` passed ``force=True`` and
parsed the same content. Same file, two doors, opposite outcomes -- and since
those files are common here, the strict door left real DICOM
un-de-identified.

Phase 2h converged them on the permissive reading behind one shared advisory
check. ``TestPreambleHandlingAgrees`` is now a specification of that, and
also pins the floor: a *corrupted* prefix is still refused, by both.
"""
from __future__ import annotations

import hashlib

from conftest import (
    StubOCR,
    StubPII,
    build_processor,
    dataset_bytes,
    make_dataset,
    recipe_with,
)


def _recipe():
    return recipe_with(
        blank=["InstitutionName"],
        set_year=["StudyDate"],
        remove=[r"^60.{2}[34]000$"],
    )


def _dataset():
    ds = make_dataset(
        frames=6,
        frame_fill=lambda i: 10 + i,
        dates={"StudyDate": "20231115"},
        extra={"InstitutionName": "General Hospital"},
    )
    ds.add_new(0x60004000, "LT", "burned-in overlay note")
    return ds


class TestAuditEquivalence:
    """Identical input must produce an identical audit through either door."""

    def test_header_and_pixel_audit_fields_match(self, tmp_path):
        payload = dataset_bytes(_dataset())
        path = tmp_path / "in.dcm"
        path.write_bytes(payload)
        out_path = tmp_path / "out.dcm"

        by_file = build_processor(
            _recipe(), ocr=StubOCR(), pii=StubPII(), detect_all_text=True,
        ).process_file(str(path), str(out_path))

        by_bytes, out_bytes = build_processor(
            _recipe(), ocr=StubOCR(), pii=StubPII(), detect_all_text=True,
        ).process_bytes(payload, "in.dcm")

        assert by_file.success is by_bytes.success is True
        assert by_file.tags_blanked == by_bytes.tags_blanked
        assert by_file.tags_replaced == by_bytes.tags_replaced
        assert by_file.tags_removed == by_bytes.tags_removed
        assert by_file.pixel_regions_redacted == by_bytes.pixel_regions_redacted
        assert by_file.detected_pii == by_bytes.detected_pii
        assert by_file.detected_text == by_bytes.detected_text
        assert by_file.file_type == by_bytes.file_type == "dicom"

    def test_hashes_match_and_output_is_byte_identical(self, tmp_path):
        payload = dataset_bytes(_dataset())
        path = tmp_path / "in.dcm"
        path.write_bytes(payload)
        out_path = tmp_path / "out.dcm"

        by_file = build_processor(
            _recipe(), ocr=StubOCR(), pii=StubPII(),
        ).process_file(str(path), str(out_path))

        by_bytes, out_bytes = build_processor(
            _recipe(), ocr=StubOCR(), pii=StubPII(),
        ).process_bytes(payload, "in.dcm")

        # input_hash: one hashes the file, the other the buffer -- same bytes
        assert by_file.input_hash == by_bytes.input_hash
        assert by_bytes.input_hash == hashlib.sha256(payload).hexdigest()

        # output_hash: the writers must agree, byte for byte
        assert by_file.output_hash == by_bytes.output_hash
        assert out_path.read_bytes() == out_bytes

    def test_file_path_field_carries_whatever_label_was_given(self, tmp_path):
        """The one audit field that differs by design."""
        payload = dataset_bytes(_dataset())
        path = tmp_path / "in.dcm"
        path.write_bytes(payload)

        by_file = build_processor(ocr=StubOCR(), pii=StubPII()).process_file(
            str(path), str(tmp_path / "out.dcm")
        )
        by_bytes, _ = build_processor(ocr=StubOCR(), pii=StubPII()).process_bytes(
            payload, "s3://bucket/key/in.dcm"
        )

        assert by_file.file_path == str(path)
        assert by_bytes.file_path == "s3://bucket/key/in.dcm"

    def test_skip_unmatched_short_circuits_identically(self, tmp_path):
        payload = dataset_bytes(make_dataset(patient_id="PT001234"))
        path = tmp_path / "in.dcm"
        path.write_bytes(payload)
        out_path = tmp_path / "out.dcm"

        kwargs = dict(
            lookup_table_dict={"PT999999": "BLIND_0001"}, skip_unmatched=True,
        )
        by_file = build_processor(
            ocr=StubOCR(), pii=StubPII(), **kwargs
        ).process_file(str(path), str(out_path))
        by_bytes, out_bytes = build_processor(
            ocr=StubOCR(), pii=StubPII(), **kwargs
        ).process_bytes(payload, "in.dcm")

        assert by_file.success is by_bytes.success is False
        assert by_file.errors == by_bytes.errors == [
            "Skipped: PatientID not found in lookup table"
        ]
        assert out_bytes is None
        assert not out_path.exists(), "no file written on skip"


class TestPreambleHandlingAgrees:
    """Bug #8 -- both doors accept preamble-less DICOM.

    They used to disagree: ``process_file`` read without ``force=True``, so
    pydicom raised ``InvalidDicomError`` on a file with no 128-byte preamble,
    while the same content passed through ``process_bytes`` untroubled. Since
    such files are common here -- and are found by content, not by name -- the
    strict door meant real DICOM went un-de-identified. Recorded as a failure,
    but only for whoever read the audit.

    Both now read with ``force=True`` behind one shared advisory check, so
    there is no spelling of "read this file" that silently protects less.
    """

    @staticmethod
    def _preamble_less(payload: bytes) -> bytes:
        """Drop the 128-byte preamble and the DICM prefix."""
        assert payload[128:132] == b"DICM"
        return payload[132:]

    def test_process_bytes_parses_it(self):
        payload = self._preamble_less(dataset_bytes(_dataset()))
        processor = build_processor(_recipe(), ocr=StubOCR(), pii=StubPII())

        audit, out_bytes = processor.process_bytes(payload, "no-preamble.dcm")

        assert audit.success is True, "force=True carries it through"
        assert out_bytes is not None
        assert audit.tags_blanked == ["InstitutionName"]
        # The written output gains a proper preamble
        assert out_bytes[128:132] == b"DICM"

    def test_process_file_parses_it_too(self, tmp_path):
        payload = self._preamble_less(dataset_bytes(_dataset()))
        path = tmp_path / "no-preamble.dcm"
        path.write_bytes(payload)
        out_path = tmp_path / "out.dcm"
        processor = build_processor(_recipe(), ocr=StubOCR(), pii=StubPII())

        audit = processor.process_file(str(path), str(out_path))

        assert audit.success is True, "no longer refused"
        assert audit.errors == []
        assert audit.tags_blanked == ["InstitutionName"], "it was de-identified"
        assert out_path.exists()
        assert out_path.read_bytes()[128:132] == b"DICM", "output gains a preamble"

    def test_both_doors_warn_about_the_missing_prefix(self, tmp_path, caplog):
        """Permissive, not silent: the same advisory fires on both paths."""
        import logging

        payload = self._preamble_less(dataset_bytes(_dataset()))
        path = tmp_path / "no-preamble.dcm"
        path.write_bytes(payload)

        with caplog.at_level(logging.WARNING, logger="deid_lab.processors.dicom"):
            build_processor(_recipe(), ocr=StubOCR(), pii=StubPII()).process_file(
                str(path), str(tmp_path / "a.dcm")
            )
            from_file = [r for r in caplog.records if "DICM magic bytes" in r.message]

            caplog.clear()
            build_processor(_recipe(), ocr=StubOCR(), pii=StubPII()).process_bytes(
                payload, "no-preamble.dcm"
            )
            from_bytes = [r for r in caplog.records if "DICM magic bytes" in r.message]

        assert from_file and from_bytes, "both paths warn"

    def test_both_doors_produce_the_same_de_identified_output(self, tmp_path):
        """The point of the fix: one file, one outcome, whichever door."""
        payload = self._preamble_less(dataset_bytes(_dataset()))
        path = tmp_path / "no-preamble.dcm"
        path.write_bytes(payload)
        via_file = tmp_path / "via_file.dcm"

        file_audit = build_processor(
            _recipe(), ocr=StubOCR(), pii=StubPII()
        ).process_file(str(path), str(via_file))
        bytes_audit, via_bytes = build_processor(
            _recipe(), ocr=StubOCR(), pii=StubPII()
        ).process_bytes(payload, str(path))

        assert file_audit.success == bytes_audit.success is True
        assert file_audit.tags_blanked == bytes_audit.tags_blanked
        assert file_audit.output_hash == bytes_audit.output_hash
        assert via_file.read_bytes() == via_bytes, "byte-identical"

    def test_a_corrupted_prefix_is_still_refused_by_both(self, tmp_path):
        """force=True is not "accept anything" -- the floor still holds.

        With the prefix overwritten rather than absent, pydicom reads the
        preamble region as dataset content and yields Command Set elements
        that dcmwrite refuses. Both doors must fail the same way, or the
        warning would become a predictor of success on one of them.
        """
        payload = bytearray(dataset_bytes(_dataset()))
        payload[128:132] = b"XXXX"
        path = tmp_path / "corrupt.dcm"
        path.write_bytes(bytes(payload))

        file_audit = build_processor(
            _recipe(), ocr=StubOCR(), pii=StubPII()
        ).process_file(str(path), str(tmp_path / "out.dcm"))
        bytes_audit, out_bytes = build_processor(
            _recipe(), ocr=StubOCR(), pii=StubPII()
        ).process_bytes(bytes(payload), "corrupt.dcm")

        assert file_audit.success is False
        assert bytes_audit.success is False
        assert out_bytes is None
        assert "Command Set elements" in file_audit.errors[0]
        assert "Command Set elements" in bytes_audit.errors[0]


class TestProcessBytesOutputPath:
    def test_writing_to_disk_also_returns_the_bytes(self, tmp_path):
        payload = dataset_bytes(_dataset())
        out_path = tmp_path / "nested" / "deep" / "out.dcm"
        processor = build_processor(_recipe(), ocr=StubOCR(), pii=StubPII())

        audit, out_bytes = processor.process_bytes(
            payload, "in.dcm", output_path=str(out_path)
        )

        assert audit.success is True
        assert out_path.exists(), "intermediate directories created"
        assert out_path.read_bytes() == out_bytes
        assert audit.output_hash == hashlib.sha256(out_bytes).hexdigest()

    def test_preamble_less_input_warns_but_still_succeeds(self, caplog):
        """The magic-byte check warns; ``force=True`` then parses it anyway.

        This is the realistic case -- extension-less, preamble-less DICOM as
        found in this data.  The warning is advisory, not a rejection.
        """
        import logging

        payload = dataset_bytes(_dataset())[132:]  # drop preamble + DICM
        processor = build_processor(_recipe(), ocr=StubOCR(), pii=StubPII())

        with caplog.at_level(logging.WARNING, logger="deid_lab.processors.dicom"):
            audit, out_bytes = processor.process_bytes(payload, "no-preamble.dcm")

        assert any("DICM magic bytes" in r.message for r in caplog.records)
        assert audit.success is True
        assert out_bytes is not None
        assert audit.tags_blanked == ["InstitutionName"]

    def test_the_warning_does_not_predict_success(self, caplog):
        """A file whose DICM prefix is *corrupted* rather than absent fails.

        With ``force=True`` pydicom reads the 128-byte preamble region as
        dataset content, yielding Command Set elements (0000,eeee) that
        ``dcmwrite`` refuses.  So the magic-byte warning fires in both this
        case and the recoverable one above -- it flags suspicion, not outcome,
        and callers cannot use it to decide whether a file will process.
        """
        import logging

        payload = bytearray(dataset_bytes(_dataset()))
        payload[128:132] = b"XXXX"
        processor = build_processor(_recipe(), ocr=StubOCR(), pii=StubPII())

        with caplog.at_level(logging.WARNING, logger="deid_lab.processors.dicom"):
            audit, out_bytes = processor.process_bytes(bytes(payload), "odd.dcm")

        assert any("DICM magic bytes" in r.message for r in caplog.records)
        assert audit.success is False
        assert out_bytes is None
        assert len(audit.errors) == 1
        assert "Command Set elements" in audit.errors[0]


class TestNonPixelPath:
    def test_a_dataset_without_pixel_data_still_de_identifies(self, tmp_path):
        """OCR is skipped entirely; header actions still apply."""
        ds = make_dataset(dates={"StudyDate": "20231115"},
                          extra={"InstitutionName": "General Hospital"})
        del ds.PixelData
        payload = dataset_bytes(ds)
        path = tmp_path / "nopix.dcm"
        path.write_bytes(payload)

        ocr = StubOCR()
        audit = build_processor(
            _recipe(), ocr=ocr, pii=StubPII(),
        ).process_file(str(path), str(tmp_path / "out.dcm"))

        assert audit.success is True
        assert ocr.call_count == 0, "no pixel data, no OCR"
        assert audit.tags_blanked == ["InstitutionName"]
        assert audit.tags_replaced == {"StudyDate": "20230101"}
        assert audit.pixel_regions_redacted == []
