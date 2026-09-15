"""Compression is serialised across threads (bug #5).

Encoding from several threads at once killed the interpreter with a Windows
access violation (0xC0000005) -- no traceback, no exception, the process
simply vanished. That cannot be reproduced in a test, because reproducing it
would take the test runner with it. What these tests pin instead is the
guard:

  * ``compress`` really is called while the lock is held -- not merely that a
    lock object exists somewhere;
  * the lock is *released* when compression fails, which is the failure mode
    the guard itself could introduce. A lock leaked on the error path would
    deadlock every later compression, turning a cosmetic fallback into a
    hang.

JPEG 2000 has one encoder plugin here (pylibjpeg, over OpenJPEG's C
library), which is the native path the crash came from. These tests use RLE
where they need real encoding: it is handled by pydicom itself, so the
concurrency test exercises the lock without hammering the library the lock
exists to protect.
"""
from __future__ import annotations

import threading
from concurrent.futures import ThreadPoolExecutor

import pydicom
import pydicom.pixels
import pytest

from conftest import build_processor, dataset_bytes, make_dataset
from deid_lab.processors import dicom as dicom_module


class TestTheLockExists:
    def test_it_is_a_real_lock_at_module_scope(self):
        assert isinstance(dicom_module._ENCODE_LOCK, type(threading.Lock()))

    def test_it_is_shared_not_per_instance(self):
        """Per-processor locks would not serialise anything across workers."""
        first = build_processor(enable_ocr=False, compression="rle")
        second = build_processor(enable_ocr=False, compression="rle")

        assert first is not second
        # There is no per-instance lock to diverge from the module one.
        assert not hasattr(first, "_encode_lock")


class TestCompressRunsUnderTheLock:
    def test_the_lock_is_held_while_compress_runs(self, monkeypatch):
        """The point of the commit: not that a lock exists, but that it is used."""
        held = []

        def spy(dcm, uid, **kwargs):
            # A held non-reentrant lock cannot be acquired again.  Release
            # immediately if it *was* free, so a failure here does not leak
            # the lock into the tests that follow.
            acquired = dicom_module._ENCODE_LOCK.acquire(blocking=False)
            if acquired:
                dicom_module._ENCODE_LOCK.release()
            held.append(not acquired)

        monkeypatch.setattr(pydicom.pixels, "compress", spy)
        processor = build_processor(enable_ocr=False, compression="rle")

        processor.process_bytes(dataset_bytes(make_dataset()), "u.dcm")

        assert held == [True], "compress ran, and the lock was held while it did"

    def test_the_lock_is_free_again_afterwards(self, monkeypatch):
        monkeypatch.setattr(pydicom.pixels, "compress", lambda dcm, uid, **kw: None)
        processor = build_processor(enable_ocr=False, compression="rle")

        processor.process_bytes(dataset_bytes(make_dataset()), "u.dcm")

        assert dicom_module._ENCODE_LOCK.acquire(blocking=False), "not leaked"
        dicom_module._ENCODE_LOCK.release()

    def test_a_failing_compress_still_releases_the_lock(self, monkeypatch):
        """The deadlock this guard could have introduced.

        Compression failure is already handled by falling back to
        uncompressed. If the lock leaked on that path, the next file to be
        compressed would block forever.
        """
        def boom(dcm, uid, **kwargs):
            raise RuntimeError("encoder unavailable")

        monkeypatch.setattr(pydicom.pixels, "compress", boom)
        processor = build_processor(enable_ocr=False, compression="rle")

        audit, out_bytes = processor.process_bytes(
            dataset_bytes(make_dataset()), "u.dcm"
        )

        assert audit.success is True, "falls back to uncompressed, as before"
        assert out_bytes is not None
        assert dicom_module._ENCODE_LOCK.acquire(blocking=False), (
            "lock leaked on the error path -- every later compression would hang"
        )
        dicom_module._ENCODE_LOCK.release()

    def test_no_lock_is_taken_when_compression_is_off(self, monkeypatch):
        """compression='none' returns before the encoder, so it pays nothing."""
        calls = []
        monkeypatch.setattr(
            pydicom.pixels, "compress", lambda dcm, uid, **kw: calls.append(uid)
        )
        processor = build_processor(enable_ocr=False, compression="none")

        processor.process_bytes(dataset_bytes(make_dataset()), "u.dcm")

        assert calls == []


class TestConcurrentCompression:
    """Real encoding from several threads, using pydicom's own RLE encoder."""

    @pytest.mark.slow
    def test_every_thread_produces_valid_output(self):
        payload = dataset_bytes(make_dataset(rows=32, cols=32))

        def run(index):
            processor = build_processor(enable_ocr=False, compression="rle")
            audit, out_bytes = processor.process_bytes(payload, f"{index}.dcm")
            return audit.success, out_bytes

        with ThreadPoolExecutor(max_workers=8) as pool:
            results = list(pool.map(run, range(16)))

        assert all(ok for ok, _ in results), "no thread failed"
        assert all(data for _, data in results), "every thread produced bytes"

        # And each is a readable DICOM with the expected transfer syntax.
        for _ok, data in results:
            import io

            result = pydicom.dcmread(io.BytesIO(data), force=True)
            assert result.file_meta.TransferSyntaxUID.name == "RLE Lossless"

    @pytest.mark.slow
    def test_threaded_pixels_match_single_threaded_pixels(self):
        """Serialisation must not change what is encoded, only when.

        Compared on decoded pixels, not on bytes: a compressed file is not
        byte-reproducible, because pydicom's ``compress()`` assigns a fresh
        SOPInstanceUID on every call -- see
        ``TestCompressedOutputIsNotByteReproducible`` below.
        """
        import io

        payload = dataset_bytes(make_dataset(rows=32, cols=32))

        def run(_):
            processor = build_processor(enable_ocr=False, compression="rle")
            return processor.process_bytes(payload, "u.dcm")[1]

        expected = pydicom.dcmread(io.BytesIO(run(0)), force=True).pixel_array
        with ThreadPoolExecutor(max_workers=4) as pool:
            concurrent = list(pool.map(run, range(8)))

        for data in concurrent:
            got = pydicom.dcmread(io.BytesIO(data), force=True).pixel_array
            assert got.shape == expected.shape
            assert (got == expected).all(), "identical pixels regardless of concurrency"


class TestCompressedOutputIsNotByteReproducible:
    """Found while writing the concurrency test above; not a bug #5 symptom.

    pydicom's ``compress()`` assigns a new SOPInstanceUID each call -- a
    compressed instance is a new representation, so arguably it should. The
    consequence is worth knowing: with any compression enabled, running the
    same input through twice produces different bytes and a different
    ``audit.output_hash``, so a run cannot be verified by repeating it.
    Uncompressed output is reproducible.
    """

    def test_uncompressed_output_is_reproducible(self):
        payload = dataset_bytes(make_dataset(rows=16, cols=16))

        first = build_processor(enable_ocr=False).process_bytes(payload, "u.dcm")[1]
        second = build_processor(enable_ocr=False).process_bytes(payload, "u.dcm")[1]

        assert first == second, "byte-identical with compression off"

    def test_compressed_output_gets_a_new_sop_instance_uid(self):
        import io

        payload = dataset_bytes(make_dataset(rows=16, cols=16))
        original = pydicom.dcmread(io.BytesIO(payload), force=True).SOPInstanceUID

        uids = set()
        for _ in range(2):
            out = build_processor(
                enable_ocr=False, compression="rle"
            ).process_bytes(payload, "u.dcm")[1]
            uids.add(pydicom.dcmread(io.BytesIO(out), force=True).SOPInstanceUID)

        assert len(uids) == 2, "a fresh UID per compress() call"
        assert original not in uids, "and neither is the input's"
