"""Tests for deid_lab.utils.dicom_detection."""
import os
import tempfile

import pytest

from deid_lab.utils.dicom_detection import (
    has_dicom_magic,
    is_dicom_content,
    is_dicom_file,
    DICOM_EXTENSIONS,
)


class TestHasDicomMagic:
    def test_valid_dicom_magic(self):
        data = b"\x00" * 128 + b"DICM" + b"\x00" * 100
        assert has_dicom_magic(data) is True

    def test_missing_magic(self):
        data = b"\x00" * 200
        assert has_dicom_magic(data) is False

    def test_too_short(self):
        data = b"\x00" * 100
        assert has_dicom_magic(data) is False

    def test_empty_bytes(self):
        assert has_dicom_magic(b"") is False

    def test_magic_at_wrong_offset(self):
        data = b"DICM" + b"\x00" * 200
        assert has_dicom_magic(data) is False


class TestIsDicomContent:
    def test_valid(self):
        data = b"\x00" * 128 + b"DICM" + b"\x00" * 100
        assert is_dicom_content(data) is True

    def test_invalid(self):
        assert is_dicom_content(b"not dicom data") is False


class TestIsDicomFile:
    def test_dcm_extension(self):
        assert is_dicom_file("scan.dcm", probe_content=False) is True

    def test_dicom_extension(self):
        assert is_dicom_file("scan.dicom", probe_content=False) is True

    def test_ima_extension(self):
        assert is_dicom_file("scan.ima", probe_content=False) is True

    def test_uid_style_filename(self):
        assert is_dicom_file("1.2.840.113619.2.55.3.604", probe_content=False) is True

    def test_non_dicom_extension(self):
        assert is_dicom_file("readme.txt", probe_content=False) is False

    def test_hidden_file_no_extension(self):
        assert is_dicom_file(".gitignore", probe_content=False) is False

    def test_probe_content_valid_dicom(self):
        with tempfile.NamedTemporaryFile(suffix="", delete=False) as f:
            f.write(b"\x00" * 128 + b"DICM" + b"\x00" * 100)
            f.flush()
            path = f.name
        try:
            assert is_dicom_file(path, probe_content=True) is True
        finally:
            os.unlink(path)

    def test_probe_content_not_dicom(self):
        with tempfile.NamedTemporaryFile(suffix="", delete=False) as f:
            f.write(b"This is a plain text file with no DICOM magic\n" * 10)
            f.flush()
            path = f.name
        try:
            assert is_dicom_file(path, probe_content=True) is False
        finally:
            os.unlink(path)

    def test_probe_content_disabled(self):
        # An extensionless, non-UID file with probe_content=False should return False
        assert is_dicom_file("some_random_file", probe_content=False) is False

    def test_extensions_set(self):
        assert ".dcm" in DICOM_EXTENSIONS
        assert ".dicom" in DICOM_EXTENSIONS
        assert ".ima" in DICOM_EXTENSIONS
