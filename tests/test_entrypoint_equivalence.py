"""Characterisation: process_file vs process_bytes equivalence (Phase 0a).

The two entry points are ~95% duplicated and Phase 4 merges them.  These tests
pin what must stay identical afterwards -- and the two places where they
legitimately differ today.

The important divergence: ``process_file`` calls ``dcmread(path)`` with no
``force``, so a DICOM lacking the 128-byte preamble and ``DICM`` prefix raises
``InvalidDicomError``.  ``process_bytes`` passes ``force=True`` and parses it.
Same file, two entry points, opposite outcomes.
"""
from __future__ import annotations

import hashlib

import numpy as np
import pytest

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


class TestPreambleDivergence:
    """XFAIL_AFTER_PHASE4 -- the two doors disagree on preamble-less DICOM.

    Extension-less, preamble-less files are common in this data.  Whichever
    behaviour Phase 4's merged implementation picks, it changes one of these.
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

    def test_process_file_refuses_it(self, tmp_path):
        payload = self._preamble_less(dataset_bytes(_dataset()))
        path = tmp_path / "no-preamble.dcm"
        path.write_bytes(payload)
        out_path = tmp_path / "out.dcm"
        processor = build_processor(_recipe(), ocr=StubOCR(), pii=StubPII())

        audit = processor.process_file(str(path), str(out_path))

        assert audit.success is False
        assert len(audit.errors) == 1
        assert "DICM" in audit.errors[0] or "File Meta Information" in audit.errors[0]
        assert not out_path.exists()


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
